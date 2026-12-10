import Foundation

public enum AgentGeneration: String, Sendable {
    case standard
    case verified

    static func selected(_ requested: Self?, expertWeights: String) throws -> Self {
        let mode: Self
        if let requested {
            mode = requested
        } else if let value = ProcessInfo.processInfo.environment["QWEN_AGENT_DECODING"] {
            guard let parsed = Self(rawValue:value) else { throw EngineError("Choose standard or verified generation") }
            mode = parsed
        } else {
            mode = .standard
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
    private var history = HistoryDraft()
    private let decoder: QwenDecoder
    private let stopIDs: Set<Int>

    init(decoder: QwenDecoder, stopIDs: Set<Int>) throws {
        self.decoder = decoder
        self.stopIDs = stopIDs
        draft = try NativeDraft(decoder)
    }

    func reset() {
        draft.reset()
        history = HistoryDraft()
    }

    func observe(_ tokens: ArraySlice<Int>) throws {
        try draft.observe(tokens)
        for token in tokens { history.append(token) }
    }

    func advance(anchor: Int, limit: Int, generator: inout SamplingGenerator,
                 sample: (ArraySlice<Float>, inout SamplingGenerator) throws -> Int) throws
        -> (tokens: [Int], scores: [Float], proposed: Int) {
        let maximum = min(7, limit - 1)
        var guesses = history.continuePrefix([anchor], limit:maximum)
        guesses = Array(guesses.prefix { !stopIDs.contains($0) })
        if guesses.isEmpty && maximum > 0 {
            var peek = generator
            guesses = try draft.propose(anchor:anchor,limit:maximum,stops:stopIDs,generator:&peek,history:history)
        }
        if guesses.isEmpty {
            let scores = try decoder.step(anchor)
            try observe([anchor][...])
            return ([anchor],scores,0)
        }

        let block = [anchor] + guesses
        try decoder.beginVerification(length:block.count)
        let allScores = try decoder.prefillChunk(block[...],logits:true,allScores:true)
        let vocabulary = allScores.count / block.count
        var confirmed = [anchor]
        for (i,guess) in guesses.enumerated() {
            var next = generator
            let scores = allScores[i*vocabulary..<(i+1)*vocabulary]
            guard try sample(scores,&next) == guess else { break }
            generator = next
            confirmed.append(guess)
        }

        try decoder.commitVerification(confirmed,of:block.count)
        try observe(confirmed[...])
        let last = (confirmed.count-1) * vocabulary
        return (confirmed,Array(allScores[last..<last+vocabulary]),guesses.count)
    }
}
