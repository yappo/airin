extension NativeDraft {
  func useCPUForProposals() {
    precondition(!host && hasHidden)
    host = true
  }

  private func runHost(_ tokens: ArraySlice<Int>, hidden: Slice, predict: Bool) throws -> [Float]? {
    let n = tokens.count
    precondition((1...8).contains(n) && (!predict || n == 1) && count + n <= model.contextLength)
    for (i, token) in tokens.enumerated() {
      let row = try model.weights.row(QwenDecoder.root + ".embed_tokens", token)
      row.withUnsafeBytes { source in
        _ = memcpy(embeddings.pointer.advanced(by: i * 8192), source.baseAddress!, 8192)
      }
    }
    defer { count += n }
    if predict {
      var scores = [Float](repeating: 0, count: ids.count)
      scores.withUnsafeMutableBytes {
        draftCPU(
          Int32(count), embeddings.pointer, hidden.pointer, attention.keys.pointer,
          attention.values.pointer,
          idsBuffer.pointer, Int32(ids.count), $0.baseAddress!, outputHidden.pointer)
      }
      return scores
    }
    observeCPU(
      Int32(count), Int32(n), embeddings.pointer, hidden.pointer,
      attention.keys.pointer, attention.values.pointer)
    return nil
  }

}

extension NativeDraft {
  // All of these queries use the one request's own speculative state.
  // Keep drafting through whole groups only when previous predictions
  // are confident. Never drop a target token based on a draft score.
  func block(_ request: Chain, through end: Int) throws {
    precondition(host && hasHidden && count + max(0, end - request.tokens.count) < 2048)
    while request.tokens.count < end && !request.ended {
      let i = request.tokens.count - 1
      if request.boundary {
        let complete = i + 1 == request.block
        if complete { request.searched = true }
        setBoundarySearch(complete ? 2 : i == 0 ? 1 : 0)
      }
      _ = try forward(
        [request.tokens[i]][...], hidden: i == 0 ? lastHidden : outputHidden, predict: true)!
      if i == 0 {
        if request.boundary && request.limit >= 3 && secondStrength() >= 0.12 {
          let candidate = Int(secondProposal())
          if candidate >= 0 && ![248044, 248046].contains(candidate) {
            request.alternate = candidate
            request.savedHidden = Data(bytes: outputHidden.pointer, count: 8192 * 4)
          }
        }
        observedAnchor = request.tokens[0]
        request.saved = count
      }
      let next = Int(proposeWinner())
      let probability = proposeStrength()
      request.prob.append(probability)
      if next == 248044 || next == 248046 {
        request.ended = true
        break
      }
      let boundary = request.byPosition ? i + 1 == request.block : (i + 1) % request.block == 0
      request.confidence *= probability
      if boundary && request.filter > 0 {
        if request.confidence < request.filter {
          request.ended = true
          break
        }
        request.confidence = 1.0
      }
      if i > 0 && !boundary && request.floor > 0 && probability < request.floor {
        request.ended = true
        break
      }
      request.tokens.append(next)
    }
  }
  // Alternative to the first prediction. Speculation may only replace
  // the proposal. The verifier decides which prefix to commit.
  func sibling(_ request: Chain) throws -> [Int]? {
    guard request.ended, request.tokens.count == 2, let alternate = request.alternate,
      let hidden = request.savedHidden
    else { return nil }
    rewind(request)
    defer { rewind(request) }
    hidden.withUnsafeBytes { p in
      _ = memcpy(outputHidden.pointer, p.baseAddress!, p.count)
    }
    setBoundarySearch(0)
    _ = try forward([alternate][...], hidden: outputHidden, predict: true)
    let second = Int(proposeWinner())
    return [248044, 248046].contains(second) ? nil : [alternate, second]
  }
  func rewind(_ request: Chain) {
    if request.saved > 0 { count = request.saved }
  }
  func accepted(_ tokens: ArraySlice<Int>) throws {
    let n = tokens.count
    guard n > 0, observedAnchor == tokens.first else { throw EngineError("Lost draft anchor") }
    for token in tokens {
      remember(token)
      history.append(token)
    }
    observedAnchor = nil
    var i = 1
    while i < n {
      let end = min(i + 8, n)
      let range =
        tokens.index(
          tokens.startIndex, offsetBy: i)..<tokens.index(tokens.startIndex, offsetBy: end)
      _ = try forward(
        tokens[range], hidden: model.streams.advanced((i - 1) * 32768), predict: false)
      i = end
    }
    memcpy(lastHidden.pointer, model.streams.pointer.advanced(by: (n - 1) * 32768), 32768)
    hasHidden = true
  }
}
final class Chain {
  let byPosition, boundary: Bool
  var alternate: Int?
  var savedHidden: Data?
  var searched = false
  var block: Int
  let limit: Int
  let filter, floor: Double
  var tokens: [Int], prob = [Double](), saved = 0, ended = false, confidence = 1.0
  init(_ anchor: Int, _ count: Int, _ plan: Plan) {
    tokens = [anchor]
    byPosition = plan.byPosition
    boundary = plan.boundary
    block = plan.adaptive ? 2 : plan.chunk
    limit = count
    filter = plan.filter
    floor = plan.floor
    precondition(block >= 1 && count <= 16)
  }
}
