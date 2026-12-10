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
        -> (tokens: [Int], scores: [Float], proposed: Int, targetBatchWidths: [Int]) {
        let maximum = min(7, limit - 1)
        var guesses = history.continuePrefix([anchor], limit:maximum)
        guesses = Array(guesses.prefix { !stopIDs.contains($0) })
        if guesses.isEmpty && maximum > 0 {
            var peek = generator
            guesses = try draft.propose(anchor:anchor,limit:maximum,stops:stopIDs,generator:&peek,history:history)
        }
        let block = [anchor] + guesses
        var confirmed = [Int](), lastScores = [Float](), widths = [Int]()
        // The final score of the first batch can reject the next guess before
        // its position or any following position goes through the target.
        for batch in [block.prefix(3), block.dropFirst(3)] where !batch.isEmpty {
            if !confirmed.isEmpty {
                var next = generator
                guard try sample(lastScores[...], &next) == batch[batch.startIndex] else { break }
                generator = next
            }

            let scores: [Float]
            if batch.count == 1 {
                scores = try decoder.step(batch[batch.startIndex])
            } else {
                try decoder.beginVerification(length:batch.count)
                scores = try decoder.prefillChunk(batch, logits:true, allScores:true)
            }
            widths.append(batch.count)
            let vocabulary = scores.count / batch.count
            var accepted = 1
            for guess in batch.dropFirst() {
                var next = generator
                let start = (accepted - 1) * vocabulary
                guard try sample(scores[start..<start + vocabulary], &next) == guess else { break }
                generator = next
                accepted += 1
            }

            let prefix = batch.prefix(accepted)
            if batch.count > 1 {
                try decoder.commitVerification(Array(prefix), of:batch.count)
            }
            try observe(prefix)
            confirmed.append(contentsOf:prefix)
            let start = (accepted - 1) * vocabulary
            lastScores = scores.count == vocabulary ? scores : Array(scores[start..<start + vocabulary])
            if accepted < batch.count { break }
        }
        return (confirmed, lastScores, guesses.count, widths)
    }
}
