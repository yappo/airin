// Assign all 40 layers of a position to one processor. A schedule can use
// absolute positions or start a fresh pair of groups after a correction.
// Neither processor may read a state the other can still be changing.
private let layerSpan = 2

// Commands share a queue and GPU scratch, but touch disjoint layers while
// the CPU is ahead. No wait is encoded into a command's measured duration.
private final class StageEncoding { var result: Result<MetalStages, Error>? }
private final class MetalStages {
  var leader = false
  var commands: [MTLCommandBuffer]
  var released = 0
  // Only a GPU leader followed by provisional CPU work can cancel it.
  // The leader has no dependencies on the following CPU group's writes.
  var expected = [Int]()
  private(set) var cutoff = 0
  let logits: Slice

  func cannotContinue(at mark: Int) -> Bool {
    if expected.isEmpty || commands.last!.status != .completed { return false }
    let scores = logits.pointer.assumingMemoryBound(to: Float.self)
    defer { expected.removeAll() }
    for (j, id) in expected.enumerated() {
      let winner = Int(selectBest(scores.advanced(by: j * 248320), 248320))
      if winner != id {
        cutoff = mark
        return true
      }
    }
    return false
  }
  init(_ work: [MTLCommandBuffer], _ output: Slice) {
    commands = work
    logits = output
  }
  func send(_ ready: Int) {
    while released < commands.count && min((released + 1) * layerSpan, 40) <= ready {
      commands[released].commit()
      released += 1
    }
  }
  var waits = [[Double]]()
  func receive(_ layer: Int) {
    if layer % layerSpan != 0 { return }
    let slot = layer / layerSpan
    precondition(released > slot)
    let cmd = commands[slot]
    if cmd.status != .completed {
      let t = now()
      cmd.waitUntilCompleted()
      waits.append([t, now(), Double(layer)])
    }
    precondition(cmd.status == .completed)
  }
  func drain(_ graph: MetalGraph) throws {
    precondition(released == commands.count)
    commands.last!.waitUntilCompleted()
    for cmd in commands {
      if cmd.status != .completed { cmd.waitUntilCompleted() }
      guard cmd.status == .completed && cmd.gpuStartTime > 0 else {
        throw cmd.error ?? EngineError("Missing following GPU command")
      }
      graph.intervals.append([cmd.gpuStartTime, cmd.gpuEndTime])
    }
  }
}

extension QwenDecoder {
  private func encodeFollower(
    _ tokens: Int, _ offset: Int, _ pending: Int, _ input: Slice, _ fold: Bool
  ) throws -> MetalStages {
    let streams = self.streams.advanced(offset * 32768)
    let position = self.position + offset
    precondition(pending >= 0 && pending + tokens <= 16)
    var commands = [MTLCommandBuffer]()
    invalid = true
    defer { if invalid { graph.discard() } }
    for i in 0..<40 {
      if i % layerSpan == 0 { try graph.begin(verification: true) }
      try encodeLayer(
        i, streams: streams, pleInput: input, position: position, tokens: tokens,
        pending: pending, recording: true, fold: fold)
      if (i + 1) % layerSpan == 0 && i < 39 { commands.append(try graph.flushPart()) }
    }
    graph.resetScratch()
    let (x, _) = try graph.mix(
      Self.root + ".hyper_connection_mixer", streams: streams, final: true, tokens: tokens)
    let result = try graph.linear("language_model.lm_head", x, tokens: tokens)

    commands.append(try graph.flushPart())
    invalid = false
    return MetalStages(commands, result)
  }

  func verifyPositions(
    _ request: Chain, _ plan: Plan, _ aux: Worker, _ draft: NativeDraft?, step: Int? = nil
  ) throws
    -> [Int]
  {
    let width = plan.target.span
    precondition(width == 2 || width == 4)
    let log = tape!
    let phase: Int
    if plan.relay {
      phase = step ?? width
    } else {
      phase = plan.target == .cpu ? 0 : aux.confirmedCount % (2 * width)
    }
    let gpuFirst = phase >= width
    let lead = width - phase % width
    let end = min(lead + (plan.target == .cpu ? 0 : width), request.limit)
    request.block = lead
    let input = aux.ple[0]
    guard input.offset + end * 8192 <= input.buffer.length else {
      throw EngineError("Both position groups must fit in the shared PLE input")
    }
    let firstPass = gpuFirst && !plan.serial ? min(lead, end) : end
    let eagerGPU = gpuFirst ? firstPass : max(0, end - lead)
    let eagerOffset = gpuFirst ? 0 : lead
    let eagerBase = gpuFirst ? log.pending : lead - 1
    let encoder = DispatchGroup()
    let pending = StageEncoding()
    if eagerGPU > 0 && !plan.serial {
      // Only the encoder touches the graph. Drafting uses separate
      // CPU state and the already resolved embedding tensors.
      DispatchQueue.global(qos: .userInitiated).async(group: encoder) {
        pending.result = Result {
          try autoreleasepool {
            try self.encodeFollower(
              eagerGPU, eagerOffset, eagerBase,
              input.advanced(eagerOffset * 8192), gpuFirst)
          }
        }
      }
    }
    func extend(_ through: Int) throws {
      if let draft, request.tokens.count < through && !request.ended {
        let t = now()
        try draft.block(request, through: through)
        aux.draftTimes.append([t, now(), Double(through)])
      }
    }
    func fill(_ lo: Int) throws {
      let ids = request.tokens
      guard lo < ids.count else { return }
      let history = Array((previous + ids.prefix(lo)).suffix(2))
      _ = ngram.read(ids[lo...], previous: history, into: input.advanced(lo * 8192), overlap: false)
      for j in lo..<ids.count {
        try prepare(ids[j], streams: streams.advanced(j * 32768))
      }
    }
    do {
      try extend(firstPass)
      try fill(0)
    } catch {
      encoder.wait()
      throw error
    }
    encoder.wait()
    let firstWidth = request.tokens.count
    let onGPU = gpuFirst ? min(lead, firstWidth) : max(0, firstWidth - lead)
    let gpuOffset = gpuFirst ? 0 : min(lead, firstWidth)
    let cpuOffset = gpuFirst ? onGPU : 0
    let base = gpuFirst ? log.pending : gpuOffset - 1
    let following: MetalStages?
    if let result = pending.result, onGPU == eagerGPU {
      following = try result.get()
    } else {
      if case .failure(let error)? = pending.result { throw error }
      pending.result = nil
      following =
        onGPU > 0
        ? try encodeFollower(onGPU, gpuOffset, base, input.advanced(gpuOffset * 8192), gpuFirst)
        : nil
    }
    let timelineStart = graph.intervals.count
    var span = [Double]()
    if onGPU > 0 { invalidateGPUKeys(Int32(position + gpuOffset), Int32(onGPU)) }
    if gpuFirst {
      guard let following else { throw EngineError("No GPU leader") }
      for (i, delta) in log.delta {
        swap(&delta.updates, &delta.nextUpdates)
        bindUpdates(Int32(i), delta.updates.pointer)
      }
      following.send(40)
      if plan.serial {
        try following.drain(graph)
      } else {
        do {
          try extend(end)
          try fill(firstWidth)
        } catch {
          try following.drain(graph)
          throw error
        }
      }
    }
    draft?.rewind(request)
    let ids = request.tokens
    let n = ids.count
    let onCPU = n - onGPU
    precondition(0 <= onCPU && onCPU <= width && 0 <= onGPU && onGPU <= width)
    var skipCPU = false
    var chance = -1.0
    if plan.relay && onCPU > 0 && gpuFirst, let following {
      following.expected = Array(ids[1...onGPU])
      // Starting the CPU side requires every prediction up to and
      // including the first CPU input to survive. The estimate affects
      // scheduling only. Neither state nor token selection uses it.
      precondition(request.prob.count >= onGPU)
      chance = request.prob.prefix(onGPU).reduce(1, *)
      if plan.delayUncertain && chance < 0.8 {
        let begin = now()
        following.commands.last!.waitUntilCompleted()
        aux.deferredSeconds += now() - begin
        guard following.commands.last!.status == .completed else {
          throw following.commands.last!.error ?? EngineError("GPU leader did not finish")
        }
      }
      // Even the serial control can skip the entire rejected suffix.
      skipCPU = following.cannotContinue(at: -1)
    }
    if onCPU > 0 && !skipCPU {
      let shared = plan.serial ? nil : following
      shared?.leader = gpuFirst
      let context = shared.map { Unmanaged.passUnretained($0).toOpaque() }
      let callback: LayerCallback = { context, depth in
        let job = Unmanaged<MetalStages>.fromOpaque(context!).takeUnretainedValue()
        if job.leader {
          if depth < 40 { job.receive(Int(depth)) }
          return job.cannotContinue(at: Int(depth) + 1) ? 1 : 0
        }
        job.send(Int(depth))
        return 0
      }
      if !plan.relay || following != nil { aux.projection?.attach(following?.commands.last) }
      let t = now()
      decodePositions(
        Int32(position + cpuOffset), streams.pointer.advanced(by: cpuOffset * 32768),
        aux.logits.pointer, Int32(onCPU), input.pointer.advanced(by: cpuOffset * 8192),
        pleHistory.pointer, Int32(log.pending), Int32(gpuFirst ? onGPU + 1 : 0),
        context, context == nil ? nil : callback)
      span = [t, now(), Double(cpuOffset), Double(onCPU)]
      aux.projection?.detach()
    }
    if let following, !(plan.serial && gpuFirst) {
      following.send(40)
      try following.drain(graph)
      aux.waits += following.waits
    }
    if let failure = aux.projection?.failure { throw failure }
    var confirmed = [Int]()
    var stop = false
    func verify(_ storage: Slice, _ width: Int) throws {
      let p = storage.pointer.assumingMemoryBound(to: Float.self)
      if plan.verify && !plan.relay { aux.append(UnsafeBufferPointer(start: p, count: width * 248320)) }
      for j in 0..<width {
        let logits = p.advanced(by: j * 248320)
        if stop && plan.relay { break }
        let token: Int
        if plan.useHistory {
          var rows = [Int32](repeating: 0, count: 64)
          token = Int(recentRows(logits, &rows))
          guard token >= 0 else { throw EngineError("Invalid candidate scores") }
          if plan.relay {
            for id in rows { aux.candidates.append(Int(id)) }
          } else {
            for id in rows { draft?.remember(Int(id)) }
          }
        } else {
          if stop { break }
          token = Int(selectBest(logits, 248320))
        }
        if stop { continue }
        // Relay can abandon the CPU suffix at different depths depending on
        // timing. Hash the entire vocabulary for every actual decision.
        if plan.relay && plan.verify { aux.append(UnsafeBufferPointer(start: logits, count: 248320)) }
        guard token >= 0 else { throw EngineError("Missing target winner") }
        confirmed.append(token)
        stop = confirmed.count == n || ids[confirmed.count] != token
      }
    }
    if gpuFirst, let following { try verify(following.logits, onGPU) }
    let cutoff = following?.cutoff ?? 0
    if plan.relay {
      aux.cutoffs.append(cutoff)
      aux.confidence.append(chance)
    }
    if cutoff != 0 {
      precondition(plan.relay && gpuFirst && onCPU > 0 && stop && confirmed.count <= onGPU)
    }
    if onCPU > 0 && cutoff == 0 { try verify(aux.logits, onCPU) }
    if !gpuFirst, let following { try verify(following.logits, onGPU) }
    let count = confirmed.count
    precondition(count > 0 && count <= n)
    if onCPU > 0 && !skipCPU {
      span.append(Double(max(0, min(onCPU, count - cpuOffset))))
      aux.host.append(span)
    }
    if let following {
      aux.fronts.append([
        following.commands.first!.gpuStartTime, following.commands.last!.gpuEndTime,
        Double(gpuOffset), Double(onGPU), count <= gpuOffset ? 1 : 0,
      ])
    }
    aux.phases.append([phase, onCPU, onGPU, count, timelineStart, graph.intervals.count])
    log.pending = gpuFirst ? count : count - 1
    precondition(log.pending >= 0 && log.pending <= 8)
    aux.confirmedCount += count
    let accepted = ids.prefix(count)
    position += count
    previous = Array((previous + accepted).suffix(2))
    if let draft {
      if plan.relay {
        precondition(aux.candidates.count == 64 * count)
        for id in aux.candidates { draft.remember(id) }
      }
      if request.saved > 0 { try draft.accepted(accepted) } else { try draft.observe(accepted) }
    }
    return confirmed
  }
}

extension QwenDecoder {
  func verifyRelay(_ request: Chain, _ plan: Plan, _ aux: Worker, _ draft: NativeDraft) throws
    -> [Int]
  {
    aux.candidates.removeAll(keepingCapacity: true)
    guard plan.profile == .reference else { return try verifyPositions(request, plan, aux, draft) }

    // Produce the same proposals independently, then verify each input
    // with a single-position call. No previous run supplies placements.
    let width = plan.target.span
    let scratch = aux.acceptedStreams!
    request.block = width
    let start = now()
    try draft.block(request, through: min(2 * width, request.limit))
    aux.draftTimes.append([start, now(), Double(request.tokens.count)])
    draft.rewind(request)
    var confirmed = [Int]()
    for j in request.tokens.indices {
      let individual = Chain(request.tokens[j], 1, plan)
      let result = try verifyPositions(individual, plan, aux, nil, step: (width + j) % (2 * width))
      precondition(result.count == 1)
      memcpy(scratch.pointer.advanced(by: j * 32768), streams.pointer, 32768)
      confirmed.append(result[0])
      if j + 1 == request.tokens.count || request.tokens[j + 1] != result[0] { break }
    }
    memcpy(streams.pointer, scratch.pointer, confirmed.count * 32768)
    precondition(aux.candidates.count == 64 * confirmed.count)
    for id in aux.candidates { draft.remember(id) }
    let accepted = request.tokens.prefix(confirmed.count)
    if request.saved > 0 { try draft.accepted(accepted) } else { try draft.observe(accepted) }
    return confirmed
  }
}
