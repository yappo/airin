import Foundation
import Testing
@testable import QwenEngine

private let markers = InferenceRecorder.Markers(endThinking: 10, openTool: 11, closeTool: 12, userFrame: [13, 14])

@Test func inferenceCountsOnlyCommittedTokensAcrossBoundariesAndRefreshes() throws {
    var values = [InferenceSnapshot]()
    let recorder = InferenceRecorder(markers: markers, kvBytes: 42) { values.append($0) }
    var metrics = RunMetrics(contextTokens: 8192)
    metrics.cachedInputTokens = 64
    var prompt = Array(repeating: 0, count: 96)
    prompt[76...77] = [13, 14]
    recorder.begin(previous: 0, prompt: prompt, restored: 64, thinking: true, metrics: metrics, now: 0)
    #expect(values.last?.context.used == 64)
    #expect(values.last?.promptPosition == 64)
    metrics.inputTokens = 32
    metrics.prefillSeconds = 0.12
    recorder.read(through: 96, metrics: metrics, now: 0.13)
    metrics.verification = VerificationMetrics(rounds: 3, proposedTokens: 12, acceptedTokens: 5)
    metrics.generatedTokens = 8
    metrics.decodeSeconds = 0.2
    recorder.generated([1, 10, 2, 11, 3, 4, 12, 5][...], metrics: metrics, now: 0.33)
    let first = try #require(values.last)
    #expect(first.turn == 1 && first.phase == .answer)
    #expect(first.inputTokens == 32 && first.cachedInputTokens == 64)
    #expect(first.context.instructions == 12 && first.context.prompt == 20)
    #expect(first.generatedTokens == 8)
    #expect(first.reasoningTokens == 2 && first.toolTokens == 4 && first.answerTokens == 2)
    #expect(first.accepted == 5 && first.proposed == 12 && first.rounds == 3)
    #expect(first.context.used == 104 && first.kvBufferBytes == 42)
    #expect(first.validKVBytes(capacity: 8192) == nil)
    recorder.begin(previous: 104, prompt: Array(repeating: 1, count: 48), restored: 0, thinking: true, metrics: metrics, now: 20)
    metrics.inputTokens += 48
    recorder.read(through: 48, metrics: metrics, now: 21)
    metrics.generatedTokens += 1
    recorder.generated([1][...], metrics: metrics, now: 22)
    let second = try #require(values.last)
    #expect(second.phase == .reasoning)
    #expect(second.context.toolResults == 48 && second.context.used == 153)
    metrics.contextRefreshes += 1
    recorder.begin(previous: 0, prompt: Array(repeating: 2, count: 25), restored: 0, thinking: true, metrics: metrics, now: 23)
    metrics.inputTokens += 25
    recorder.read(through: 25, metrics: metrics, now: 24)
    let last = try #require(values.last)
    #expect(last.turn == 3 && last.refreshes == 1)
    #expect(last.context.prompt == 25 && last.context.used == 25)
    #expect(last.context.instructions == 0)
    #expect(last.context.toolResults == 0 && last.context.reused == 0)
    #expect(last.inputTokens == 105 && last.generatedTokens == 9)
}

@Test func inferenceUpdatesAreBoundedAndFlushShortOrInterruptedTurns() throws {
    var values = [InferenceSnapshot]()
    let recorder = InferenceRecorder(markers: markers, kvBytes: 0) { values.append($0) }
    var metrics = RunMetrics(contextTokens: 8192)
    recorder.begin(previous: 36, prompt: Array(repeating: 0, count: 100), restored: 0, thinking: false, metrics: metrics, now: 0)
    for i in 1...100 {
        metrics.inputTokens += 1
        recorder.read(through: i, metrics: metrics, now: Double(i) / 1000)
    }
    #expect(values.count == 2)
    for i in 1...1000 {
        metrics.generatedTokens += 1
        let token = i < 500 ? 0 : i.isMultiple(of: 2) ? 11 : 12
        recorder.generated([token][...], metrics: metrics, now: 0.1 + Double(i) / 1000)
    }
    recorder.send(metrics, now: 1.15)
    #expect(values.count <= 6)
    let last = try #require(values.last)
    #expect(last.generatedTokens == 1000 && last.reasoningTokens == 0)
    #expect(last.toolTokens == 501 && last.answerTokens == 499)
    #expect(last.context.reused == 36 && last.context.used == 1136)
    #expect(last.phase == .toolCall)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_TOKENIZER_DIR"] != nil))
func inferenceSeparatesCommonInstructionsFromProjectAndChatFrames() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_TOKENIZER_DIR"])
    let tokenizer = try QwenTokenizer(directory: URL(fileURLWithPath: path))
    let frame = try [tokenizer.special("<|im_start|>")] + tokenizer.encode("user\n")
    let boundaries = InferenceRecorder.Markers(endThinking: nil, openTool: nil, closeTool: nil, userFrame: frame)
    for mode in ToolMode.allCases {
        let fixed = try tokenizer.toolInstructions(effort: "high", access: ToolAccess(mode: mode))
        let project = try tokenizer.agentPrompt("確認", effort: "high", projectInstructions: "説明", instructions: fixed)
        #expect(boundaries.instructionLength(in: project) == fixed.count)
    }
    let system = "文字列 <|im_start|>user\n は単なる例です。"
    let chat = try tokenizer.chatPrompt("確認", system: system, effort: "off")
    let common = try tokenizer.frame(role: "system", content: "Reasoning effort is set to off.")
        + tokenizer.frame(role: "system", content: system)
    #expect(boundaries.instructionLength(in: chat) == common.count)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_MONITOR_MODEL"] != nil))
func monitorMatchesLiveChatAndDoesNotChangeOutput() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_MONITOR_MODEL"])
    let agent = try CodingAgent(modelDirectory: URL(fileURLWithPath: path), contextLength: 8192,
                                expertWeightMode: .mapped)
    let prompt = "次の文字列だけをそのまま返してください。北海道と沖縄、山と海、川と湖。"
    var updates = [InferenceSnapshot]()
    for mode in [AgentGeneration.verified, .standard] {
        agent.observeInference(nil)
        let reference = try agent.chat(prompt, seed: 981, generation: mode)
        updates.removeAll()
        agent.observeInference { updates.append($0) }
        let reply = try agent.chat(prompt, seed: 981, generation: mode)
        let last = try #require(updates.last)
        #expect(reply.text == reference.text)
        #expect(last.inputTokens == reply.metrics.inputTokens)
        #expect(last.generatedTokens == reply.metrics.generatedTokens)
        #expect(last.context.used == reply.metrics.peakContextTokens)
        #expect(last.context.instructions > 0 && last.context.prompt > 0)
        #expect(last.prefillSeconds == reply.metrics.prefillSeconds)
        #expect(last.decodeSeconds == reply.metrics.decodeSeconds)
        #expect(last.answerTokens == last.generatedTokens)
        #expect(last.accepted == (reply.metrics.verification?.acceptedTokens ?? 0))
        #expect(last.kvBufferBytes == 160 << 20)
        #expect(last.validKVBytes(capacity: 8192) == reply.metrics.peakContextTokens * 20 * 1024)
        print("monitor chat \(mode.rawValue) input=\(last.inputTokens) output=\(last.generatedTokens) context=\(last.context.used) snapshots=\(updates.count)")
        updates.removeAll()
        agent.observeInference { updates.append($0) }
        let next = try agent.chat("最初の地名だけ答えて。", continuing: true, generation: mode)
        #expect(updates.last?.context.reused == last.context.used)
        #expect(updates.last?.context.instructions == 0)
        #expect(updates.last?.context.used == next.metrics.peakContextTokens)
        #expect(updates.last?.inputTokens == next.metrics.inputTokens)
    }
}
