import Foundation
import Testing
@testable import QwenEngine

private struct ReplayTurn: Decodable {
    let input, output, terminal: [Int]
}

// The prefix includes tool results and earlier assistant messages. Only after
// sampling do we compare against the held-out continuation.
@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_REPLAY_TRANSCRIPT"] != nil))
func verifiedGenerationMatchesHeldOutContinuation() throws {
    let env = ProcessInfo.processInfo.environment
    let model = try #require(env["QWEN_PREFILL_PARITY_MODEL"])
    let transcript = try #require(env["QWEN_REPLAY_TRANSCRIPT"])
    let destination = try #require(env["QWEN_REPLAY_METRICS"])
    let seed = try #require(env["QWEN_REPLAY_SEED"].flatMap(UInt64.init))
    let limit = try #require(env["QWEN_REPLAY_COUNT"].flatMap(Int.init))
    let records = try String(contentsOfFile: transcript, encoding: .utf8)
        .split(separator: "\n").map { try JSONDecoder().decode(ReplayTurn.self, from: Data($0.utf8)) }
    let last = try #require(records.last)
    try #require(records.count >= 2 && limit > 0 && limit <= last.output.count)

    let agent = try CodingAgent(modelDirectory: URL(fileURLWithPath: model),
                                contextLength: 32768, expertWeightMode: .mapped)
    let decoder = agent.decoder, graph = decoder.graph
    try #require(graph.measuresDecodeGPU)
    let stops: Set<Int> = try [agent.tokenizer.special("<|im_end|>"), agent.tokenizer.special("<|endoftext|>")]
    let verifier = try VerifiedGeneration(decoder: decoder, stopIDs: stops)
    var generator = SamplingGenerator(state: seed)
    var prefix = [Int]()
    for (turn, following) in zip(records, records.dropFirst()) {
        // Sampling a stop consumes one random field. The next input includes
        // the template's turn separator, even if the model sampled end-of-text.
        try #require(turn.terminal.count == 1 && stops.contains(turn.terminal.first ?? -1))
        try #require(stops.contains(following.input.first ?? -1), "Expected an uninterrupted transcript")
        prefix += turn.input
        prefix += turn.output
        for _ in 0..<(turn.output.count + 1) { _ = generator.next() }
    }
    prefix += last.input
    try #require(!prefix.isEmpty && prefix.count <= decoder.remainingTokens - limit)
    var scores = [Float]()
    var metrics = RunMetrics(contextTokens: decoder.contextLength)
    let prefillStart = ProcessInfo.processInfo.systemUptime
    for start in stride(from: 0, to: prefix.count, by: decoder.prefillWidth) {
        let end = min(prefix.count, start + decoder.prefillWidth)
        scores = try decoder.prefill(prefix[start..<end], logits: end == prefix.count)
        try verifier.observe(prefix[start..<end])
    }
    metrics.prefillSeconds = ProcessInfo.processInfo.systemUptime - prefillStart
    metrics.inputTokens = prefix.count
    metrics.sample(decoder)

    let profileInterval = try #require(Int(env["QWEN_REPLAY_PROFILE_EVERY"] ?? "0"))
    try #require(profileInterval >= 0)
    let profiler = profileInterval > 0 ? try MetalStageProfiler(device: graph.device) : nil
    var confirmed = [Int](), windows = [DecodeMeasurement]()
    while confirmed.count < limit {
        profiler?.resetRound()
        let profiling = profileInterval > 0 && windows.count.isMultiple(of: profileInterval)
        decoder.targetStageProfiler = profiling ? profiler : nil
        let before = ProcessInfo.processInfo.systemUptime
        let gpu = graph.commandGPUSeconds, missing = graph.missingGPUIntervals, draft = verifier.draft.gpuTime
        let id = try agent.sample(scores[...], using: &generator, verified: true, remember: verifier.draft)
        guard !stops.contains(id) else { throw EngineError("Replay ended after \(confirmed.count) tokens") }
        let room = min(limit - confirmed.count, 128 - confirmed.count % 128)
        let round = try verifier.advance(anchor: id, limit: room, generator: &generator) {
            try agent.sample($0, using: &$1, verified: true, remember: verifier.draft)
        }
        let end = ProcessInfo.processInfo.systemUptime
        try #require(missing == graph.missingGPUIntervals)
        let profiles = decoder.targetStageProfiler?.batches
        if let profiles {
            try #require(profiles.map(\.width) == round.targetBatchWidths)
            try #require(profiles.allSatisfy { !$0.stageNanoseconds.isEmpty && $0.stageNanoseconds.values.contains { $0 > 0 } })
        }
        windows.append(DecodeMeasurement(startUptime: before, endUptime: end,
                                         gpuSeconds: graph.commandGPUSeconds - gpu, confirmedTokens: round.tokens.count,
                                         draftGPUTime: verifier.draft.gpuTime.since(draft), proposedDraftTokens: round.proposed,
                                         targetBatchWidths: round.targetBatchWidths, targetBatchProfiles: profiles))
        scores = round.scores
        confirmed += round.tokens
        metrics.decodeSeconds += end - before
    }
    let matched = zip(confirmed, last.output).prefix(while: ==).count
    try #require(matched == limit, "The first differing generated token is at offset \(matched)")
    metrics.generatedTokens = confirmed.count
    metrics.decodeMeasurements = windows
    metrics.swapAfterBytes = systemSwapUsedBytes()
    metrics.sample(decoder)
    try JSONEncoder().encode(metrics).write(to: URL(fileURLWithPath: destination), options: .atomic)
}
