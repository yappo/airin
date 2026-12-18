import Foundation

// The native MTP head owns its attention cache. Target sampling always
// decides which tokens to expose. Rebuild the draft history on committed tokens.
final class NativeDraft {
  // The decoder serves one request at a time. Keep just its scratch storage
  // between requests. The positions, candidate IDs and history below always
  // belong to a fresh NativeDraft.
  final class Storage {
    let attention: AttentionState
    let embeddings, inputHidden, outputHidden, lastHidden, idsBuffer: Slice

    init(_ model: QwenDecoder) throws {
      let graph = model.graph
      attention = try AttentionState(graph: graph, contextLength: model.contextLength)
      embeddings = try graph.allocate(model.prefillWidth * 2048)
      inputHidden = try graph.allocate(model.prefillWidth * 8192)
      outputHidden = try graph.allocate(model.prefillWidth * 8192)
      lastHidden = try graph.allocate(8192)
      idsBuffer = try graph.allocate(NativeDraft.historyCapacity)
    }
  }

  private let model: QwenDecoder
  let storage: Storage
  private var attention: AttentionState { storage.attention }
  private var embeddings: Slice { storage.embeddings }
  private var inputHidden: Slice { storage.inputHidden }
  private var outputHidden: Slice { storage.outputHidden }
  private var lastHidden: Slice { storage.lastHidden }
  private var idsBuffer: Slice { storage.idsBuffer }
  // The first vocabulary rows and recent target candidates are shared
  // by every task. Only the draft head uses this smaller projection.
  private static let fixedRows = 2048
  private static let historyCapacity = fixedRows + 3840
  private var ids = [Int](), known = Set<Int>(), replaceSlot = NativeDraft.fixedRows
  private var history = HistoryDraft()
  func remember(_ id: Int) {
    guard known.insert(id).inserted else { return }
    let slot: Int
    if ids.count < Self.historyCapacity {
      slot = ids.count
      ids.append(id)
    } else {
      slot = replaceSlot
      known.remove(ids[slot])
      ids[slot] = id
      replaceSlot = slot + 1 == Self.historyCapacity ? Self.fixedRows : slot + 1
    }
    idsBuffer.pointer.assumingMemoryBound(to: UInt32.self)[slot] = UInt32(id)
  }
  private var observedAnchor: Int?
  private var hasHidden = false
  private var count = 0
  private(set) var gpuTime = DraftGPUTime()

  init(_ model: QwenDecoder, storage: Storage? = nil) throws {
    self.model = model
    self.storage = try storage ?? Storage(model)
    reset()
  }
  func reset() {
    history = HistoryDraft()
    ids.removeAll(keepingCapacity: true)
    known.removeAll(keepingCapacity: true)
    replaceSlot = Self.fixedRows
    for id in 0..<Self.fixedRows { remember(id) }
    hasHidden = false
    count = 0
    observedAnchor = nil
  }

  private func forward(_ tokens: ArraySlice<Int>, hidden: Slice, predict: Bool) throws -> [Float]? {
    // The MTP pass runs outside QwenDecoder's per-batch autorelease pool.
    // Release completed encoders and their buffers even on a long-lived worker.
    try autoreleasepool { try encode(tokens, hidden:hidden, predict:predict) }
  }

  private func encode(_ tokens: ArraySlice<Int>, hidden: Slice, predict: Bool) throws -> [Float]? {
    let graph = model.graph
    let n = tokens.count
    guard n > 0, n <= model.prefillWidth, count + n <= model.contextLength else {
      throw EngineError("Invalid MTP batch")
    }
    for (i, token) in tokens.enumerated() {
      let row = try model.weights.row(QwenDecoder.root + ".embed_tokens", token)
      row.withUnsafeBytes { b in
        _ = memcpy(embeddings.pointer.advanced(by: i * 8192), b.baseAddress!, 8192)
      }
    }
    let before = graph.commandGPUSeconds
    try graph.begin()
    let e = try graph.norm(
      embeddings, weight: "mtp.pre_fc_norm_embedding", groups: 1, width: 2048, shared: true,
      tokens: n)
    let pe = try graph.linear("mtp.fc_embedding", e, tokens: n)
    let h = try graph.norm(
      hidden, weight: "mtp.pre_fc_norm_hidden", groups: 1, width: 8192, shared: true, tokens: n)
    let panel = try graph.preparePanel(h, columns: 2048, tokens: 4 * n)
    let ph = try graph.linear("mtp.fc_hidden", panel, tokens: 4 * n)
    try graph.dispatch("mtp_fuse", [pe, ph, outputHidden], [], n * 8192)
    graph.resetScratch()
    let name = "mtp.layers.0"
    let (a, gate) = try graph.mix(name + ".attn_hyper_connection", streams: outputHidden, tokens: n)
    let candidateCount = ids.count
    let result: Slice?
    if predict {
      let v = try attention.apply(
        a, name: name + ".self_attn", graph: graph, position: count, tokens: n)
      try graph.dispatch("inject_streams", [outputHidden, v, gate!, outputHidden], [], n * 8192)
      graph.resetScratch()
      let (z, second) = try graph.mix(
        name + ".mlp_hyper_connection", streams: outputHidden, tokens: n)
      let mlp = try graph.feedForward(z, name + ".mlp", layer: 0, tokens: n).output
      try graph.dispatch("inject_streams", [outputHidden, mlp, second!, outputHidden], [], n * 8192)
      graph.resetScratch()
      let (r, _) = try graph.mix(
        "mtp.hyper_connection_mixer", streams: outputHidden.advanced((n - 1) * 8192 * 4),
        final: true)
      result = try graph.draftVocabulary(r, ids: idsBuffer, count: candidateCount)
    } else {
      // The next proposal starts from the actual target hidden state. Only the
      // attention cache of these committed tokens survives to that proposal.
      try attention.observe(a,name:name+".self_attn",graph:graph,position:count,tokens:n)
      result = nil
    }
    try graph.finish()
    if graph.measuresDecodeGPU {
      let seconds = graph.commandGPUSeconds - before
      if predict { gpuTime.proposing += seconds }
      else { gpuTime.updatingHistory += seconds }
    }
    count += n
    if let result {
      return Array(UnsafeBufferPointer(start:result.pointer.assumingMemoryBound(to:Float.self),count:candidateCount))
    }
    return nil
  }

  func observe(_ tokens: ArraySlice<Int>) throws {
    let n = tokens.count
    let bytes = 8192 * 4
    guard n > 0, n <= model.prefillWidth else { throw EngineError("Invalid MTP observation") }
    for token in tokens { remember(token); history.append(token) }
    let target = model.streams
    if let anchor = observedAnchor {
      guard anchor == tokens.first else { throw EngineError("Uncommitted MTP anchor") }
      observedAnchor = nil
      if n > 1 { _ = try forward(tokens.dropFirst(), hidden: target, predict: false) }
    } else if hasHidden {
      memcpy(inputHidden.pointer, lastHidden.pointer, bytes)
      if n > 1 { memcpy(inputHidden.pointer.advanced(by: bytes), target.pointer, (n - 1) * bytes) }
      _ = try forward(tokens, hidden: inputHidden, predict: false)
    } else if n > 1 {
      _ = try forward(tokens.dropFirst(), hidden: target, predict: false)
    }
    memcpy(lastHidden.pointer, target.pointer.advanced(by: (n - 1) * bytes), bytes)
    hasHidden = true
  }
  func propose<G: RandomNumberGenerator>(
    anchor: Int, limit: Int, stops: Set<Int>, generator: inout G
  ) throws -> [Int] {
    guard hasHidden, limit > 0 else { return [] }
    let repeated = history.continuePrefix([anchor], limit:limit).prefix { !stops.contains($0) }
    if !repeated.isEmpty { return Array(repeated) }
    var savedCount = count
    var sum = Data(bytes: attention.sum.pointer, count: 512)
    defer {
      count = savedCount
      sum.withUnsafeBytes { s in _ = memcpy(attention.sum.pointer, s.baseAddress!, 512) }
    }
    var token = anchor
    var result = [Int]()
    for i in 0..<limit {
      guard
        let scores = try forward(
          [token][...], hidden: i == 0 ? lastHidden : outputHidden, predict: true)
      else { break }
      if i == 0 {
        observedAnchor = anchor
        savedCount = count
        sum = Data(bytes: attention.sum.pointer, count: 512)
      }
      // Draft probabilities only. The independent target sampler checks every proposal.
      var top = [(id: Int, score: Float)]()
      let candidateIDs = idsBuffer.pointer.assumingMemoryBound(to: UInt32.self)
      for (index, score) in scores.enumerated() where score.isFinite {
        let id = Int(candidateIDs[index])
        if let last = top.last, top.count == 20,
          score < last.score || (score == last.score && id >= last.id)
        {
          continue
        }
        let slot =
          top.firstIndex { $0.score < score || ($0.score == score && $0.id > id) } ?? top.count
        top.insert((id, score), at: slot)
        if top.count > 20 { top.removeLast() }
      }
      guard let first = top.first else { throw EngineError("No finite draft logits") }
      let weights = top.map { exp(Double($0.score - first.score)) }
      let cutoff = weights.reduce(0, +) * 0.95
      var total = 0.0
      var count = 0
      for w in weights {
        total += w
        count += 1
        if total >= cutoff { break }
      }
      let race = RaceSampler.race(top.map { $0.id }, weights, count:count, key:generator.next())
      let next = top[race.index].id
      if stops.contains(next) { break }
      let probability = weights[race.index] / total
      if !result.isEmpty {
        let margin = log(race.second / race.first)
        if margin < 0.37 || (probability < 0.38 && margin < 1.5) { break }
      }
      result.append(next)
      token = next
      let extra = history.continuePrefix([anchor] + result, limit:limit - result.count)
      if !extra.isEmpty {
        result += extra.prefix { !stops.contains($0) }
        break
      }
      // A second proposal still fits in the target's first four-position tile.
      // Require more confidence as the chain grows, and a single remaining
      // choice before starting a second tile.
      if result.count == 1 && probability < 0.65 { break }
      if result.count == 2 && probability < 0.80 { break }
      if result.count >= 3 && probability < 1 { break }
    }
    return result
  }
}

// A suffix match can replace several serial draft passes. Restrict it
// to this request's committed context, including observations from tools.
struct HistoryDraft {
  private var tokens = [Int]()
  private var pairs = [UInt64: [Int]]()
  private func key(_ a: Int, _ b: Int) -> UInt64 { (UInt64(a) << 32) | UInt64(b) }
  mutating func append(_ token: Int) {
    if let previous = tokens.last { pairs[key(previous, token), default: []].append(tokens.count) }
    tokens.append(token)
  }
  func continuePrefix(_ prefix: [Int], limit: Int) -> [Int] {
    guard limit > 0, !prefix.isEmpty else { return [] }
    let endIndex = tokens.count + prefix.count - 1
    guard endIndex >= 9 else { return [] }
    func token(at index: Int) -> Int {
      index < tokens.count ? tokens[index] : prefix[index - tokens.count]
    }
    guard let matches = pairs[key(token(at:endIndex-1), token(at:endIndex))] else { return [] }
    var best = 9, next = 0
    for end in matches.suffix(48).reversed() where end + 1 < tokens.count {
      var size = 2
      while size < 48, end >= size, endIndex >= size, tokens[end-size] == token(at:endIndex-size) {
        size += 1
      }
      if size > best {
        best = size
        next = end + 1
      }
    }
    guard next > 0 else { return [] }
    return Array(tokens[next..<min(next + limit,tokens.count)])
  }
}

extension NativeDraft {
    func promptRegions(count: Int) -> [(Slice,Int)] {
        // The first input supplies a hidden state, so MTP starts at token two.
        attention.promptRegions(count:count - 1) + [(lastHidden,8192 * 4)]
    }

    func resumeToolPrefix(_ tokens: [Int]) {
        for token in tokens { remember(token); history.append(token) }
        count = tokens.count - 1
        hasHidden = true
        observedAnchor = nil
    }
}
