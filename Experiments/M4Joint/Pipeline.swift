extension QwenDecoder {
  func bindCPU(_ positions: Bool) throws {
    precondition(contextLength == 2048 && tape == nil)
    if positions {
      // Resize all histories *before* giving C++ their addresses.
      try allocateVerificationState()
      precondition(historyExtension == 32 && limitGPU == 40)
    }
    for (index, layer) in layers.enumerated() {
      switch layer {
      case .recurrent(let h, let m):
        bindState(Int32(index), h.pointer, m.pointer)
        if positions { bindUpdates(Int32(index), tape!.delta[index]!.updates.pointer) }
      case .attention(let a):
        bindState(Int32(index), a.keys.pointer, a.values.pointer)
      }
    }
    // Resolve embedding tensors before the CPU can read embeddings at
    // the same time as a background Metal command buffer is being encoded.
    _ = try weights.row(Self.root + ".embed_tokens", 0)
    for key in weights.index.keys
    where (key.hasPrefix("language_model.") || key.hasPrefix("mtp."))
      && !key.contains("embed_tokens") && !key.contains("ple_embedding")
    {
      guard key.hasSuffix(".weight") || key.hasSuffix(".dt_bias") || key.hasSuffix(".A_log") else {
        continue
      }
      let name = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
      let t = try weights.tensor(key)
      let shape = t.spec.shape
      if t.spec.dtype == "BF16" {
        bindTensor(name, t.address, nil, nil, Int32(shape.first!), Int32(shape.last!), 16, 0)
      } else {
        let q = try weights.quantization(name)
        let s = try weights.tensor(name + ".scales")
        let b = try weights.tensor(name + ".biases")
        let cols = shape.last! * 32 / q.bits
        precondition(
          t.spec.dtype == "U32" && cols % q.group == 0 && s.byteCount == b.byteCount
            && s.byteCount * q.group * q.bits == t.byteCount * 16)
        bindTensor(
          name, t.address, s.address, b.address, Int32(shape[shape.count - 2]), Int32(cols),
          Int32(q.bits), Int32(q.group))
      }
    }
  }
}
private final class Encoding {
  var result: ResultType?
  typealias ResultType = Swift.Result<MTLCommandBuffer, Error>
}
private final class Job {
  let range: Range<Int>, inputs: Slice, start: Double, cmd: MTLCommandBuffer
  private(set) var sent = false
  init(_ r: Range<Int>, _ s: Slice, _ t: Double, _ c: MTLCommandBuffer) {
    range = r
    inputs = s
    start = t
    cmd = c
  }
  func send() {
    if !sent {
      cmd.commit()
      sent = true
    }
  }
  func drain() {
    if sent && cmd.status != .completed { cmd.waitUntilCompleted() }
  }
}
// Work on a single response. The GPU owns the first layers and always
// runs earlier tokens first. CPU workers own the remaining layers. Never
// start the CPU on a speculative chunk unless its very first token is known
// to be correct. CPU work can consequently keep its existing undo buffers.
extension QwenDecoder {
  // Each next group already has a known first input. Start its first
  // two layers while the CPU repairs MTP state and drafts the rest.
  private func startNext(_ token: Int, _ scratch: Slice, _ ple: Slice) throws -> MTLCommandBuffer {
    let log = tape!
    _ = ngram.read([token][...], previous: previous, into: ple, overlap: false)
    try prepare(token, streams: scratch)
    try graph.begin(verification: true)
    invalid = true
    defer { if invalid { graph.discard() } }
    for i in 0..<2 {
      try encodeLayer(i, streams: scratch, pleInput: ple, position: position, tokens: 1,
                      pending: log.pending, recording: true, fold: log.foldBase)
    }
    let cmd = try graph.flushPart()
    invalid = false
    cmd.commit()
    return cmd
  }
  private func encodeTarget(
    _ tokens: Int, scratch: Slice, pleInput: Slice, offset: Int,
    saving snapshot: SavedPosition? = nil, early: Bool = false
  ) throws
    -> (MTLCommandBuffer, Slice?)
  {
    let streams = scratch
    let position = self.position + offset
    guard let log = tape, recording, !invalid else { throw EngineError("Missing verification log") }
    let pending = log.pending + offset
    precondition(pending + tokens <= 40 || (offset == 0 && log.foldBase))
    try graph.begin(verification: true, before: snapshot?.save)
    invalid = true
    defer { if invalid { graph.discard() } }
    for i in 0..<limitGPU {
      if early && i < 2 {
        precondition(offset == 0 && snapshot == nil && limitGPU == 24)
        if tokens == 1 { continue }
        // Folding writes the leader update into nextUpdates. The rest of
        // the group consumes it before finalizeFront swaps all layers.
        let delta = log.foldBase ? log.delta[i] : nil
        if let d = delta { swap(&d.updates, &d.nextUpdates) }
        defer { if let d = delta { swap(&d.updates, &d.nextUpdates) } }
        try encodeLayer(i, streams: streams.advanced(32768), pleInput: pleInput.advanced(8192),
                        position: position + 1, tokens: tokens - 1,
                        pending: log.foldBase ? 1 : pending + 1, recording: true, fold: false)
      } else {
        try encodeLayer(
          i, streams: streams, pleInput: pleInput, position: position, tokens: tokens,
          pending: pending, recording: recording, fold: recording && log.foldBase)
      }
    }
    let scores: Slice?
    if limitGPU == 40 {
      graph.resetScratch()
      let (x, _) = try graph.mix(
        Self.root + ".hyper_connection_mixer", streams: streams, final: true, tokens: tokens)
      scores = try graph.linear("language_model.lm_head", x, tokens: tokens)
    } else {
      scores = nil
    }
    let command = try graph.flushPart()
    invalid = false
    return (command, scores)
  }
  private func encodeLayer(
    _ i: Int, streams: Slice, pleInput: Slice, position: Int, tokens: Int, pending: Int,
    recording: Bool, fold: Bool
  ) throws {
    let state = layers[i]
    graph.resetScratch()
    let name = Self.root + ".layers." + String(i)
    if i == 1 {
      try injectPLE(streams: streams, pleInput: pleInput, position: position, tokens: tokens)
      graph.resetScratch()
    }
    let (x, gate) = try graph.mix(
      name + ".attn_hyper_connection", streams: streams, tokens: tokens)
    let value: Slice
    switch state {
    case .recurrent(let history, let matrix):
      value = try graph.recurrent(
        x, name + ".linear_attn", history, matrix, position: position, tokens: tokens,
        historySlots: 3 + historyExtension, tape: recording || pending > 0 ? tape?.delta[i] : nil,
        pending: pending, recording: recording, foldBase: fold)
    case .attention(let state):
      value = try state.apply(
        x, name: name + ".self_attn", graph: graph, position: position, tokens: tokens, sums: nil)
    }
    try graph.dispatch("inject_streams", [streams, value, gate!, streams], [], tokens * 8192)
    let (y, second) = try graph.mix(
      name + ".mlp_hyper_connection", streams: streams, tokens: tokens)
    let mlp = try graph.feedForward(y, name + ".mlp", layer: i, tokens: tokens).output
    try graph.dispatch("inject_streams", [streams, mlp, second!, streams], [], tokens * 8192)
  }

  private func finalizeFront() {
    let log = tape!
    if log.foldBase {
      for (i, delta) in log.delta where i < limitGPU { swap(&delta.updates, &delta.nextUpdates) }
      log.foldBase = false
      log.pending = 0
    }
  }
  func advance(
    _ request: Chain, _ plan: Plan, _ aux: Worker, _ draft: NativeDraft?, _ remaining: Int,
    _ queued: inout Chain?
  ) throws -> [Int] {
    if !recording {
      try beginVerification(length: request.limit)
    } else {
      precondition(tape!.start == position && !plan.serial)
    }
    func extend(_ end: Int) throws {
      guard end > request.tokens.count else { return }
      let start = now()
      try draft!.block(request, through: end)
      aux.draftTimes.append([start, now(), Double(end)])
    }
    try extend(plan.serial ? request.limit : min(plan.chunk, request.limit))
    if plan.serial { draft?.rewind(request) }
    var ids = request.tokens
    var confirmed = [Int]()
    var submitted = 0
    var stop = false
    func finishCPU(_ slice: Range<Int>, _ next: Job?) throws {
      precondition(!stop && slice.lowerBound == confirmed.count)
      let offset = slice.lowerBound
      let n = slice.count
      if let next {
        var picks = [Int32](repeating: 0, count: 8)
        for i in 0..<n { picks[i] = Int32(ids[offset + 1 + i]) }
        hintAhead(
          picks, Unmanaged.passUnretained(next).toOpaque(),
          { p in
            Unmanaged<Job>.fromOpaque(p!).takeUnretainedValue().send()
          })
      }
      let begin = now()
      decodeCPU(
        Int32(position + offset), streams.pointer.advanced(by: offset * 8192 * 4),
        aux.logits.pointer, Int32(n))
      let end = now()
      hintAhead(nil, nil, nil)
      if let failure = aux.projection?.failure { throw failure }
      let values = UnsafeBufferPointer(
        start: aux.logits.pointer.assumingMemoryBound(to: Float.self), count: n * 248320)
      if plan.verify { aux.append(values) }
      var committed = 0
      for j in 0..<n {
        let out = Int(selectBest(values.baseAddress!.advanced(by: j * 248320), 248320))
        precondition(out >= 0 && out < 248320)
        confirmed.append(out)
        committed += 1
        if offset + j + 1 == ids.count || ids[offset + j + 1] != out {
          stop = true
          break
        }
      }
      if plan.useHistory {
        var picks = [Int32](repeating: 0, count: 64)
        for j in 0..<n {
          guard recentRows(values.baseAddress!.advanced(by: j * 248320), &picks) >= 0 else {
            throw EngineError("Invalid candidate scores")
          }
          for id in picks { draft?.remember(Int(id)) }
        }
      }
      finishBatch(Int32(committed), Int32(n))
      aux.host.append([begin, end, Double(offset), Double(n), Double(committed)])
    }
    // Encode independent command buffers in order. One queue owns all
    // front-layer history. Each part gets separate CPU-written inputs.
    var work = [Job]()
    defer { work.forEach { $0.drain() } }
    func queuePart(_ start: Int, _ width: Int, saving snapshot: SavedPosition? = nil) throws {
      let range = start..<min(start + width, ids.count)
      let scratch = aux.front[work.count]
      let input = aux.ple[work.count]
      let a = now()
      let warm = start == 0 && aux.early != nil
      let preparedCount = warm ? 1 : 0
      if preparedCount < range.count {
        let last = Array((previous + ids.prefix(start + preparedCount)).suffix(2))
        let rest = ids[range].dropFirst(preparedCount)
        _ = ngram.read(rest, previous: last, into: input.advanced(preparedCount * 8192), overlap: false)
        for (t, id) in rest.enumerated() {
          try prepare(id, streams: scratch.advanced((t + preparedCount) * 32768))
        }
      }
      let cmd: MTLCommandBuffer
      if start == 0, let prepared = aux.preencoded {
        cmd = prepared
        aux.preencoded = nil
      } else {
        cmd = try autoreleasepool {
          try encodeTarget(
            range.count, scratch: scratch, pleInput: input, offset: start,
            saving: snapshot, early: warm
          ).0
        }
      }
      if start == 0 { finalizeFront() }
      work.append(Job(range, scratch, a, cmd))
    }
    try queuePart(0, plan.chunk)
    work[0].send()
    var nextBase = work[0].range.upperBound
    while nextBase < request.limit {
      // Start the GPU quickly. Later groups may reuse one fetch across
      // four positions if both proposals entering the group are strong.
      if !plan.serial {
        try extend(min(nextBase + (plan.adaptive ? 2 : plan.chunk), request.limit))
        ids = request.tokens
      }
      if ids.count <= nextBase { break }
      let paired = plan.adaptive && ids.count - nextBase >= 2
      let combine = paired && request.prob[nextBase - 1] * request.prob[nextBase] >= plan.trust
      let width = plan.adaptive ? (combine ? 4 : 2) : plan.chunk
      if !plan.serial && combine {
        try extend(min(nextBase + width, request.limit))
        ids = request.tokens
      }
      try queuePart(nextBase, width)
      nextBase = work.last!.range.upperBound
      if !plan.serial && work.count == 2 { work[1].send() }
    }
    if !plan.serial { draft?.rewind(request) }
    var backup: [Int]?
    var snapshot: SavedPosition?
    var usedAlternative = false
    if let storage = aux.archive, work.count == 1, let alternative = try draft?.sibling(request) {
      precondition(ids.count == 2 && request.limit >= 3)
      aux.alternatives += 1
      backup = alternative
      snapshot = savePosition(storage)
      let primary = ids
      ids = [primary[0]] + alternative
      try queuePart(1, 2, saving: snapshot)
      ids = primary
      if !plan.serial { work[1].send() }
    }
    for (i, job) in work.enumerated() {
      let range = job.range
      let start = range.lowerBound
      if !stop {
        job.send()
        if !plan.serial && i + 1 < work.count { work[i + 1].send() }
      }
      guard job.sent else { break }
      submitted = range.upperBound
      job.drain()
      let cmd = job.cmd
      if i == 0, let early = aux.early {
        aux.early = nil
        if early.status != .completed { early.waitUntilCompleted() }
        guard early.status == .completed && early.gpuStartTime > 0 else {
          throw early.error ?? EngineError("First two layers failed")
        }
        aux.anchorWork.append([early.gpuStartTime, early.gpuEndTime, Double(aux.fronts.count)])
      }
      guard cmd.status == .completed && cmd.gpuStartTime > 0 else {
        throw cmd.error ?? EngineError("Missing GPU work")
      }
      aux.fronts.append([job.start, now(), Double(start), Double(range.count), stop ? 1 : 0])
      graph.intervals.append([cmd.gpuStartTime, cmd.gpuEndTime])
      if stop { continue }
      memcpy(
        streams.pointer.advanced(by: start * 8192 * 4), job.inputs.pointer, range.count * 8192 * 4)
      // A provisional match in the first 16K logits can release a second
      // job. Selection still checks the full output matrix.
      let ahead = !plan.serial && plan.lead == 2 && i + 2 < work.count ? work[i + 2] : nil
      aux.projection?.attach(i + 1 < work.count ? work[i + 1].cmd : nil)
      do {
        defer { aux.projection?.detach() }
        try finishCPU(range, ahead)
      }
      if i == 0, let backup, confirmed.count == 1, confirmed[0] == backup[0] {
        // The first prediction failed, but the verifier selected the
        // rival. Its leading context is exactly the accepted anchor.
        usedAlternative = true
        aux.selectedAlternatives += 1
        ids = [ids[0]] + backup
        request.tokens = ids
        stop = false
      }
      if stop {
        let n = confirmed.count
        let accepted = ids.prefix(n)
        recording = false
        tape!.pending += n
        precondition(tape!.pending <= 40)
        position += n
        previous = Array((previous + accepted).suffix(2))
        guard let draft else { continue }
        func history() throws {
          if request.saved > 0 { try draft.accepted(accepted) } else { try draft.observe(accepted) }
        }
        if !plan.serial && remaining > n && ![248044, 248046].contains(confirmed.last!) {
          let next = Chain(confirmed.last!, min(plan.width + 1, remaining - n), plan)
          let end = min(plan.chunk, next.limit)
          try beginVerification(length: next.limit)
          let job = Encoding()
          let scratch = aux.front[0]
          let input = aux.ple[0]
          precondition(aux.early == nil)
          // A rival can still restore a recurrent slot. In that case the next
          // group must wait until it is known which slots survived.
          let early = plan.profile == .overlap && snapshot == nil && end > 1
          if early { aux.early = try startNext(next.tokens[0], scratch, input) }
          // The early command owns only slot zero and runs in queue order.
          // Encode the remainder here. It waits to be submitted until the
          // other slots are ready and the previous commands have drained.
          let group = DispatchGroup()
          DispatchQueue.global(qos: .userInitiated).async(group: group) {
            job.result = Encoding.ResultType {
              try autoreleasepool {
                try self.encodeTarget(end, scratch: scratch, pleInput: input, offset: 0, early: early).0
              }
            }
          }
          do {
            try history()
            let begin = now()
            try draft.block(next, through: end)
            aux.draftTimes.append([begin, now(), Double(end)])
          } catch {
            group.wait()
            throw error
          }
          group.wait()
          let ready = try job.result!.get()
          if next.tokens.count == end { aux.preencoded = ready }
          queued = next
        } else {
          try history()
        }
      }
    }
    let n = confirmed.count
    if let snapshot, !usedAlternative, submitted > 2 {
      // The alternate command has drained. The anchor is common, so only
      // a committed second slot can require restoration.
      if n == 2 { snapshot.restore() }
      submitted = 2
    }
    precondition(1 <= n && n <= submitted && submitted <= ids.count)
    // Within 2048 positions the GPU never pools attention keys. Each
    // rejected key/value slot is overwritten before it can be observed.
    return confirmed
  }
}

// Only position+1 can be overwritten in the original two-token group.
// Its rival runs on the same Metal queue, after the first group's state
// writes. Keep the overwritten slots until CPU verification has finished.
private final class SavedPosition {
  private let storage: Slice
  private var entries = [(Slice, Int, Int)]()
  private var used = 0
  init(_ storage: Slice) { self.storage = storage }
  func keep(_ slot: Slice, _ size: Int) {
    precondition(used + size <= storage.buffer.length)
    entries.append((slot, used, size))
    used += size
  }
  func save(_ command: MTLCommandBuffer) {
    let encoder = command.makeBlitCommandEncoder()!
    for (slice, offset, size) in entries {
      encoder.copy(
        from: slice.buffer, sourceOffset: slice.offset, to: storage.buffer,
        destinationOffset: storage.offset + offset, size: size)
    }
    encoder.endEncoding()
  }
  func restore() {
    for (slice, offset, size) in entries {
      memcpy(slice.pointer, storage.pointer + offset, size)
    }
  }
}

extension QwenDecoder {
  private func savePosition(_ storage: Slice) -> SavedPosition {
    let journal = tape!
    precondition(!journal.foldBase && recording && journal.pending + 3 <= 40)
    let slot = position + 1
    let snapshot = SavedPosition(storage)
    snapshot.keep(pleHistory.advanced(slot % (9 + historyExtension) * 32768), 32768)
    for i in 0..<limitGPU {
      switch layers[i] {
      case .recurrent(let history, _):
        snapshot.keep(history.advanced(slot % (3 + historyExtension) * 32768), 32768)
        let bytes = (2048 + 32 + 4096) * 4
        snapshot.keep(journal.delta[i]!.updates.advanced((journal.pending + 1) * bytes), bytes)
      case .attention(let state):
        snapshot.keep(state.keys.advanced(slot * 1024), 1024)
        snapshot.keep(state.values.advanced(slot * 1024), 1024)
      }
    }
    return snapshot
  }
}
