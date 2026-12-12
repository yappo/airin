import Foundation

public enum AgentGeneration: String, Sendable {
    case standard
    case verified

    static func selected(_ requested: Self?, expertWeights: String,
                         environmentMode: String? = ProcessInfo.processInfo.environment["QWEN_AGENT_DECODING"]) throws -> Self {
        let mode: Self
        if let requested {
            mode = requested
        } else if let value = environmentMode {
            guard let parsed = Self(rawValue:value) else { throw EngineError("Choose standard or verified generation") }
            mode = parsed
        } else {
            mode = expertWeights == ExpertWeightMode.mapped.rawValue ? .verified : .standard
        }
        guard mode != .verified || expertWeights == ExpertWeightMode.mapped.rawValue else {
            throw EngineError("Verified generation requires all expert weights on the GPU")
        }
        return mode
    }
}

/// The draft may propose continuation tokens. Only the independently sampled
/// target can commit them, including when the draft uses an incomplete vocabulary.
final class VerifiedGeneration {
    let draft: NativeDraft
    private let decoder: QwenDecoder
    private let stopIDs: Set<Int>

    init(decoder: QwenDecoder, stopIDs: Set<Int>, storage: NativeDraft.Storage? = nil) throws {
        self.decoder = decoder
        self.stopIDs = stopIDs
        draft = try NativeDraft(decoder,storage:storage)
    }

    func reset() {
        draft.reset()
    }

    func observe(_ tokens: ArraySlice<Int>) throws {
        try draft.observe(tokens)
    }

    func advance(anchor: Int, limit: Int, generator: inout SamplingGenerator,
                 sample: (UnsafeBufferPointer<Float>, inout SamplingGenerator) throws -> Int) throws
        -> (tokens: [Int], scores: [Float], proposed: Int, targetBatchWidths: [Int]) {
        guard limit > 0 else { throw EngineError("No room for the next token") }
        // At most two tiles per verification. A lone fifth position does
        // not amortize the cost of starting the second tile on the M4.
        var peek = generator
        var guesses = try draft.propose(anchor:anchor, limit:min(7,limit-1), stops:stopIDs, generator:&peek)
        if guesses.count == 4 { guesses.removeLast() }
        let batch = [anchor] + guesses
        var accepted = 1
        let lastScores: [Float]
        if guesses.isEmpty {
            lastScores = try decoder.step(anchor)
        } else {
            lastScores = try decoder.withVerificationScores(batch[...]) { scores in
                let vocabulary = scores.count / batch.count
                for guess in guesses {
                    var next = generator
                    let start = (accepted - 1) * vocabulary
                    let row = UnsafeBufferPointer(rebasing:scores[start..<start + vocabulary])
                    guard try sample(row, &next) == guess else { break }
                    generator = next
                    accepted += 1
                }
                // Only this row is needed after the draft reuses the scratch buffer.
                let start = (accepted - 1) * vocabulary
                return Array(scores[start..<start + vocabulary])
            }
        }

        let confirmed = Array(batch.prefix(accepted))
        if !guesses.isEmpty {
            try decoder.commitVerification(confirmed, of:batch.count)
        }
        try observe(confirmed[...])
        return (confirmed, lastScores, guesses.count, [batch.count])
    }

    func resumeToolPrefix(_ tokens: [Int]) {
        draft.resumeToolPrefix(tokens)
    }
}
