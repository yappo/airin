import Foundation

// The native MTP head owns its attention cache. Target sampling always
// decides which tokens to expose. Rebuild the draft history on committed tokens.
final class NativeDraft {
  private let model: QwenDecoder
  private let attention: AttentionState
  private let embeddings, inputHidden, outputHidden, lastHidden: Slice
  private let idsBuffer: Slice
  private static let historyCapacity = 4096
  static let maxSuccessors = 64
  static let swiftSuccessors: [Int: [Int]] = {
    guard let url = Bundle.module.url(forResource: "swift-successors", withExtension: "json"),
          let data = try? Data(contentsOf: url),
          let rows = try? JSONDecoder().decode([Int: [Int]].self, from: data),
          rows.values.allSatisfy({ $0.count <= maxSuccessors && $0.allSatisfy { (0..<248044).contains($0) } })
    else { return [:] }
    return rows
  }()
  private var ids = [Int](), known = Set<Int>(), replaceSlot = 256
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
      replaceSlot = slot + 1 == Self.historyCapacity ? 256 : slot + 1
    }
    idsBuffer.pointer.assumingMemoryBound(to: UInt32.self)[slot] = UInt32(id)
  }
  private var observedAnchor: Int?
  private var hasHidden = false
  private var count = 0
  private(set) var gpuTime = DraftGPUTime()

  init(_ model: QwenDecoder) throws {
    self.model = model
    let graph = model.graph
    attention = try AttentionState(graph: graph, contextLength: model.contextLength)
    embeddings = try graph.allocate(16 * 2048)
    inputHidden = try graph.allocate(16 * 8192)
    outputHidden = try graph.allocate(16 * 8192)
    lastHidden = try graph.allocate(8192)
    idsBuffer = try graph.allocate(Self.historyCapacity + Self.maxSuccessors)
    for id in 0..<256 { remember(id) }
  }
  func reset() {
    hasHidden = false
    count = 0
    observedAnchor = nil
  }

  private func forward(_ tokens: ArraySlice<Int>, hidden: Slice, predict: Bool) throws -> [Float]? {
    let graph = model.graph
    let n = tokens.count
    guard n > 0, n <= 16, count + n <= model.contextLength else {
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
    let ph = try graph.linear("mtp.fc_hidden", h, tokens: 4 * n)
    try graph.dispatch("mtp_fuse", [pe, ph, outputHidden], [], n * 8192)
    graph.resetScratch()
    let name = "mtp.layers.0"
    let (a, gate) = try graph.mix(name + ".attn_hyper_connection", streams: outputHidden, tokens: n)
    let v = try attention.apply(
      a, name: name + ".self_attn", graph: graph, position: count, tokens: n)
    try graph.dispatch("inject_streams", [outputHidden, v, gate!, outputHidden], [], n * 8192)
    graph.resetScratch()
    let (z, second) = try graph.mix(
      name + ".mlp_hyper_connection", streams: outputHidden, tokens: n)
    let mlp = try graph.feedForward(z, name + ".mlp", layer: 0, tokens: n).output
    try graph.dispatch("inject_streams", [outputHidden, mlp, second!, outputHidden], [], n * 8192)
    graph.resetScratch()
    var result: Slice?
    var candidateCount = ids.count
    if predict {
      let (r, _) = try graph.mix(
        "mtp.hyper_connection_mixer", streams: outputHidden.advanced((n - 1) * 8192 * 4),
        final: true)
      // Transient successors follow the history in the same buffer. A rejected
      // proposal must never enter the persistent history or evict a known ID.
      let candidateIDs = idsBuffer.pointer.assumingMemoryBound(to: UInt32.self)
      if let last = tokens.last, let successors = Self.swiftSuccessors[last] {
        for id in successors where !known.contains(id) {
          candidateIDs[candidateCount] = UInt32(id)
          candidateCount += 1
        }
      }
      result = try graph.draftVocabulary(r, ids: idsBuffer, count: candidateCount)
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
    guard n > 0, n <= 16 else { throw EngineError("Invalid MTP observation") }
    for token in tokens { remember(token) }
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
    anchor: Int, limit: Int, stops: Set<Int>, generator: inout G, history: HistoryDraft
  ) throws -> [Int] {
    guard hasHidden, limit > 0 else { return [] }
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
      let next = RaceSampler.draw(top.map { $0.id }, weights, count:count, key:generator.next())
      if stops.contains(next) { break }
      result.append(next)
      token = next
      do {
        let extra = history.continuePrefix(
          [anchor] + result, limit: limit - result.count, minimum: 4)
        if !extra.isEmpty {
          result += extra.prefix { !stops.contains($0) }
          break
        }
        let probability = weights[top.firstIndex { $0.id == next }!] / total
        if probability < 0.60 || (result.count >= 3 && probability < 0.90) { break }
      }
    }
    return result
  }
}

struct HistoryDraft {
  private var tokens = [Int]()
  private var pairs = [UInt64: [Int]]()
  private func key(_ a: Int, _ b: Int) -> UInt64 { (UInt64(a) << 32) | UInt64(b) }
  mutating func append(_ token: Int) {
    if let previous = tokens.last { pairs[key(previous, token), default: []].append(tokens.count) }
    tokens.append(token)
  }
  func continuePrefix(_ prefix: [Int], limit: Int, minimum: Int = 3) -> [Int]
  {
    guard limit > 0, !prefix.isEmpty else { return [] }
    let endIndex = tokens.count + prefix.count - 1
    guard endIndex >= 1 else { return [] }
    func token(at index: Int) -> Int {
      index < tokens.count ? tokens[index] : prefix[index - tokens.count]
    }
    guard let matches = pairs[key(token(at: endIndex - 1), token(at: endIndex))] else { return [] }
    var best = 1
    var next = 0
    for end in matches.suffix(48).reversed() where end + 1 < tokens.count {
      var size = 2
      while size < 48, end >= size, endIndex >= size,
        tokens[end - size] == token(at: endIndex - size)
      { size += 1 }
      if size > best {
        best = size
        next = end + 1
      }
    }
    guard best >= minimum else { return [] }
    let span = min(limit, best == 3 ? 2 : (best < 6 ? 3 : limit))
    return Array(tokens[next..<min(next + span, tokens.count)])
  }
}
