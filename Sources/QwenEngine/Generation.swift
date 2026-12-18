import Foundation

extension CodingAgent {
    static func samplingSeed(_ seed: UInt64?) throws -> UInt64 {
        let initialSeed: UInt64
        if let seed { initialSeed = seed }
        else if let value = ProcessInfo.processInfo.environment["QWEN_AGENT_SEED"] {
            guard let parsed = UInt64(value) else { throw EngineError("QWEN_AGENT_SEED must be an unsigned 64-bit integer") }
            initialSeed = parsed
        } else { initialSeed = UInt64.random(in:UInt64.min...UInt64.max) }
        return initialSeed
    }

    /// Short, constrained inferences have no tool cache, history or visible
    /// text stream. They must not count as user-facing answer generation.
    func decisionLogits(_ input: [Int], check: () throws -> Void) throws -> [Float] {
        guard input.count + 1 < decoder.contextLength else { throw EngineError("Message exceeds the context limit.") }
        decoder.reset()
        var logits = [Float]()
        for i in stride(from: 0, to: input.count, by: decoder.prefillWidth) {
            try check()
            let end = min(input.count, i + decoder.prefillWidth)
            logits = try decoder.prefill(input[i..<end], logits: end == input.count)
        }
        return logits
    }

    /// Input, sampling, verification and timing are shared by project and chat turns.
    /// Interrupting a project with a new instruction invalidates the unfinished turn.
    func generateTurn(_ pending: [Int], effort: String, stops: Set<Int>, verified: VerifiedGeneration?,
                      generator: inout SamplingGenerator, metrics: inout RunMetrics, stop: StopToken,
                      event: (AgentEvent) -> Void, prefixScope: ToolPrefix.Scope, toolInstructions: [Int],
                      toolTimer: ToolTimer? = nil, interruptForUpdates: Bool = true,
                      partial: ((String) -> Void)? = nil) throws -> ([Int], Bool)? {
        let graph = decoder.graph
        let cacheable = toolInstructions.count >= 16 && toolInstructions.count < pending.count
            && decoder.remainingTokens == decoder.contextLength && pending.starts(with:toolInstructions)
        var restored = 0
        if cacheable, let verified, let toolPrefix = toolPrefixes[prefixScope], toolPrefix.tokens == toolInstructions {
            try stop.check()
            let start = ProcessInfo.processInfo.systemUptime
            try toolPrefix.restore(decoder:decoder,verifier:verified)
            metrics.prefixRestoreSeconds += ProcessInfo.processInfo.systemUptime - start
            restored = toolInstructions.count
            metrics.cachedInputTokens += restored
        }
        toolTimer?.begin(pending, cached: restored)
        let recorder = inferenceRecorder
        recorder?.begin(previous: decoder.contextLength - decoder.remainingTokens - restored,
                        prompt: pending, restored: restored, thinking: effort != "off",
                        metrics: metrics, now: ProcessInfo.processInfo.systemUptime)
        defer { recorder?.send(metrics, now: ProcessInfo.processInfo.systemUptime) }
        event(AgentEvent(operation:"progress",message:"Reading \(restored) / \(pending.count) tokens",success:true))
        var logits = [Float]()
        for offset in stride(from: restored, to: pending.count, by: decoder.prefillWidth) {
            let end = min(offset + decoder.prefillWidth, pending.count)
            try stop.check()
            if interruptForUpdates && stop.hasInstructions { return nil }
            let start = ProcessInfo.processInfo.systemUptime
            logits = try decoder.prefill(pending[offset..<end],logits:end == pending.count)
            try verified?.observe(pending[offset..<end])
            let finish = ProcessInfo.processInfo.systemUptime
            metrics.prefillSeconds += finish - start
            metrics.inputTokens += end - offset
            toolTimer?.read(end - offset, seconds: finish - start)
            recorder?.read(through: end, metrics: metrics, now: finish)
            if cacheable, end == toolInstructions.count, let verified {
                let capture = ProcessInfo.processInfo.systemUptime
                toolPrefixes[prefixScope] = nil
                toolPrefixes[prefixScope] = try ToolPrefix(tokens:toolInstructions,decoder:decoder,verifier:verified)
                metrics.prefixCaptureSeconds += ProcessInfo.processInfo.systemUptime - capture
            }
            if end.isMultiple(of:64), metrics.prefillSeconds > 0 {
                metrics.sample(decoder)
                let speed = String(format:"%.1f",Double(metrics.inputTokens)/metrics.prefillSeconds)
                event(AgentEvent(operation:"progress",message:"Reading \(end) / \(pending.count) tokens (\(speed) tok/s)",success:true))
            }
        }
        let firstMeasurement = metrics.decodeMeasurements?.count
        var answer = [Int]()
        var ended = false
        var streamed = 0
        while decoder.remainingTokens > 0 {
            try stop.check()
            if interruptForUpdates && stop.hasInstructions { return nil }
            let start = ProcessInfo.processInfo.systemUptime
            let previousGPU = graph.commandGPUSeconds
            let previousMissing = graph.missingGPUIntervals
            let previousDraft = graph.measuresDecodeGPU ? verified?.draft.gpuTime : nil
            let id = try sample(logits[...],using:&generator,verified:verified != nil,remember:verified?.draft)
            if stops.contains(id) { ended = true; break }
            let count: Int
            var proposed: Int?, targetBatchWidths: [Int]?
            if let verified {
                let limit = min(decoder.remainingTokens, 128 - metrics.generatedTokens % 128, 128 - answer.count % 128)
                let round = try verified.advance(anchor:id,limit:limit,generator:&generator) { scores,next in
                    try sample(scores,using:&next,verified:true,remember:verified.draft)
                }
                answer += round.tokens
                logits = round.scores
                count = round.tokens.count
                proposed = round.proposed
                targetBatchWidths = round.targetBatchWidths
                if round.proposed > 0 {
                    metrics.verification?.rounds += 1
                    metrics.verification?.proposedTokens += round.proposed
                    metrics.verification?.acceptedTokens += count - 1
                }
            } else {
                answer.append(id)
                logits = try decoder.step(id)
                count = 1
            }
            let finish = ProcessInfo.processInfo.systemUptime
            metrics.decodeSeconds += finish - start
            toolTimer?.generated(answer.suffix(count), seconds: finish - start, proposed: proposed)
            if graph.measuresDecodeGPU {
                let gpuSeconds = graph.missingGPUIntervals == previousMissing ? graph.commandGPUSeconds - previousGPU : nil
                let draftTime = gpuSeconds == nil ? nil : previousDraft.flatMap { verified?.draft.gpuTime.since($0) }
                metrics.decodeMeasurements?.append(DecodeMeasurement(startUptime:start, endUptime:finish,
                                                                   gpuSeconds:gpuSeconds, confirmedTokens:count,
                                                                   draftGPUTime:draftTime, proposedDraftTokens:proposed,
                                                                   targetBatchWidths:targetBatchWidths))
            }
            if let partial, answer.count - streamed >= 8,
               let text = tokenizer.completeText(answer[streamed...]) {
                partial(text)
                streamed = answer.count
            }
            metrics.generatedTokens += count
            recorder?.generated(answer.suffix(count), metrics: metrics, now: finish)
            if metrics.generatedTokens.isMultiple(of:128) {
                metrics.decodeSecondsAt128TokenIntervals.append(metrics.decodeSeconds)
                metrics.sample(decoder)
            }
            metrics.longestReplyTokens = max(metrics.longestReplyTokens,answer.count)
            if answer.count.isMultiple(of:128), metrics.decodeSeconds > 0 {
                let speed = String(format:"%.1f",Double(metrics.generatedTokens)/metrics.decodeSeconds)
                event(AgentEvent(operation:"progress",message:"Generating \(answer.count) tokens (\(speed) tok/s)",success:true))
            }
        }
        if let partial, streamed < answer.count {
            partial(tokenizer.decode(Array(answer[streamed...])))
        }
        if let firstMeasurement, let end = metrics.decodeMeasurements?.count, end > firstMeasurement {
            let kinds = tokenizer.measurementKinds(answer, thinking:effort != "off")
            var offset = 0
            for i in firstMeasurement..<end {
                let limit = offset + metrics.decodeMeasurements![i].confirmedTokens
                let kind = kinds[offset]
                metrics.decodeMeasurements![i].outputKind = kinds[offset..<limit].allSatisfy { $0 == kind } ? kind : "boundary"
                offset = limit
            }
        }
        toolTimer?.completed(answer)
        return (answer, ended)
    }
}
