private final class Prepared {
  typealias Payload = (MTLCommandBuffer, Slice?)
  let ready = DispatchGroup()
  var result: Result<Payload, Error>?
}
private struct ForecastJob {
  let cmd: MTLCommandBuffer
  let range: Range<Int>
  let scores: Slice
  let inputs: Slice
  let encoded: Double
}

extension QwenDecoder {
  // The CPU only submits draft tokens. Every confirmed score, including
  // the final vocabulary projection, comes from the unmodified GPU weights.
  func forecast(_ request: Chain, _ plan: Plan, _ aux: Worker, _ draft: NativeDraft?) throws
    -> [Int]
  {
    try beginVerification(length: request.limit)
    var known = [Int]()
    var cache = [Int]()
    var idx = 0
    func extend(_ n: Int) throws {
      guard request.tokens.count < n && !request.ended else { return }
      let start = now()
      let first = request.tokens.count
      try draft!.block(request, through: n)
      let stop = now()
      aux.draftTimes.append([start, stop, Double(n)])
      aux.host.append([start, stop, Double(first), Double(n)])
    }
    func preparePart(_ base: Int) throws -> ForecastJob? {
      guard base < request.limit && (base == 0 || !request.ended) else { return nil }
      precondition(idx < aux.front.count && idx < aux.ple.count)
      let width = min(plan.chunk, request.limit - base)
      let scratch = aux.front[idx]
      let input = aux.ple[idx]
      let a = now()
      let prep = Prepared()
      if base == 0 && width > 1 {
        DispatchQueue.global(qos: .userInitiated).async(group: prep.ready) {
          prep.result = Result {
            try autoreleasepool {
              try self.encodeTarget(width, scratch: scratch, pleInput: input, offset: base)
            }
          }
        }
      }
      do {
        try extend(base + width)
        // Keep the confidence gate every four proposals. If the first
        // group survived it, reuse one weight stream to score up to eight
        // positions. A second such group can be drafted during verification.
        if plan.twoPanels && !request.ended && request.tokens.count == base + 4 {
          try extend(min(base + 8, request.limit))
        }
        if base > 0 && plan.adaptive && request.tokens.count - base >= 2
          && request.prob[base - 1] * request.prob[base] >= plan.trust
        {
          try extend(min(base + 4, request.limit))
        }
      } catch {
        prep.ready.wait()
        throw error
      }
      prep.ready.wait()
      guard request.tokens.count > base else { return nil }
      let r = base..<request.tokens.count
      let history = Array((previous + request.tokens.prefix(base)).suffix(2))
      _ = ngram.read(request.tokens[r], previous: history, into: input, overlap: false)
      for (t, id) in request.tokens[r].enumerated() {
        try prepare(id, streams: scratch.advanced(t * 32768))
      }
      let encoded: Prepared.Payload
      if let built = prep.result, r.count == width {
        encoded = try built.get()
      } else {
        encoded = try autoreleasepool {
          try encodeTarget(r.count, scratch: scratch, pleInput: input, offset: base)
        }
      }
      if base == 0 { finalizeFront() }
      idx += 1
      guard let scores = encoded.1 else { throw EngineError("Missing target output") }
      return ForecastJob(cmd: encoded.0, range: r, scores: scores, inputs: scratch, encoded: a)
    }
    guard var job = try preparePart(0) else { throw EngineError("Missing first proposal") }
    while true {
      let r = job.range
      let cmd = job.cmd
      cmd.commit()
      var next: ForecastJob?
      if !plan.serial {
        do { next = try preparePart(r.upperBound) } catch {
          cmd.waitUntilCompleted()
          throw error
        }
      }
      cmd.waitUntilCompleted()
      guard cmd.status == .completed && cmd.gpuStartTime > 0 else {
        throw cmd.error ?? EngineError("Missing verification")
      }
      graph.intervals.append([cmd.gpuStartTime, cmd.gpuEndTime])
      // Both schedules issue exactly the same proposals. Commands for a
      // rejected speculative suffix have never been submitted to Metal.
      if plan.serial { next = try preparePart(r.upperBound) }
      let values = UnsafeBufferPointer(
        start: job.scores.pointer.assumingMemoryBound(to: Float.self), count: r.count * 248320)
      if plan.verify { aux.append(values) }
      memcpy(
        streams.pointer.advanced(by: r.lowerBound * 32768), job.inputs.pointer, r.count * 32768)
      var stop = false
      let previousCount = known.count
      for j in 0..<r.count {
        let best = Int(selectBest(values.baseAddress!.advanced(by: j * 248320), 248320))
        precondition(best >= 0 && best < 248320)
        if plan.verify {
          aux.appendDecision(values.baseAddress!.advanced(by: j * 248320))
        }
        known.append(best)
        if known.count == request.tokens.count || request.tokens[known.count] != best {
          stop = true
          break
        }
      }
      aux.fronts.append([
        job.encoded, now(), Double(r.lowerBound), Double(r.count), 0,
        Double(known.count - previousCount),
      ])
      if plan.useHistory {
        var rows = [Int32](repeating: 0, count: 64)
        for j in 0..<r.count {
          guard recentRows(values.baseAddress!.advanced(by: j * 248320), &rows) >= 0 else {
            throw EngineError("Invalid candidate scores")
          }
          cache.append(contentsOf: rows.map(Int.init))
        }
      }
      if stop { break }
      guard let next else { throw EngineError("No continuation") }
      job = next
    }
    recording = false
    tape!.pending += known.count
    precondition(tape!.pending <= 40)
    let accepted = request.tokens.prefix(known.count)
    position += known.count
    previous = Array((previous + accepted).suffix(2))
    if let draft {
      draft.rewind(request)
      for id in cache { draft.remember(id) }
      if request.saved > 0 { try draft.accepted(accepted) } else { try draft.observe(accepted) }
    }
    return known
  }
}
