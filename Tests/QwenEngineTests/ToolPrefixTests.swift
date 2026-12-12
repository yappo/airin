import Foundation
import Testing
@testable import QwenEngine

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func toolPrefixRestoresAllScoresAfterRingGrowthAndRejection() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let agent = try CodingAgent(modelDirectory:URL(fileURLWithPath:path),contextLength:8192,expertWeightMode:.mapped)
    let decoder = agent.decoder
    let instructions = try agent.tokenizer.toolInstructions(effort:"high")
    let prefix = Array(instructions.prefix(decoder.prefillWidth * 2))
    for project in ["A", "B"] {
        let full = try agent.tokenizer.agentPrompt("依頼",effort:"high",projectInstructions:project)
        #expect(full.starts(with:instructions))
    }
    let low = try agent.tokenizer.toolInstructions(effort:"low")
    #expect(!low.starts(with:prefix))
    let stops: Set<Int> = [248044,248046]
    func next(_ verifier: VerifiedGeneration) throws -> ([Float],[Int]) {
        let suffix = [17, 27, 39, 109, 82]
        let scores = try decoder.prefill(suffix[...])
        try verifier.observe(suffix[...])
        var generator = SamplingGenerator(state: 144)
        let id = try agent.sample(scores[...], using:&generator, verified:true, remember:verifier.draft)
        let round = try verifier.advance(anchor:id,limit:8,generator:&generator) {
            try agent.sample($0,using:&$1,verified:true,remember:verifier.draft)
        }
        return (scores + round.scores, round.tokens + [round.proposed] + round.targetBatchWidths)
    }
    let original = try VerifiedGeneration(decoder:decoder,stopIDs:stops)
    for offset in [0,decoder.prefillWidth] {
        let chunk = prefix[offset..<offset+decoder.prefillWidth]
        _ = try decoder.prefill(chunk,logits:false)
        try original.observe(chunk)
    }
    let cache = try ToolPrefix(tokens:prefix,decoder:decoder,verifier:original)
    let expected = try next(original)
    try decoder.beginVerification(length:8)
    _ = try decoder.prefillChunk(Array(213...220)[...],logits:false)
    try decoder.commitVerification([213],of:8)
    #expect(throws: EngineError.self) { try cache.restore(decoder:decoder,verifier:original) }
    decoder.reset()
    let restored = try VerifiedGeneration(decoder:decoder,stopIDs:stops)
    try cache.restore(decoder:decoder,verifier:restored)
    let actual = try next(restored)
    #expect(actual.1 == expected.1)
    #expect(actual.0.withUnsafeBytes { a in expected.0.withUnsafeBytes { a.elementsEqual($0) } })
}
