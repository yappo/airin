import Foundation
import Metal
import Testing
@testable import QwenEngine

// A busy loop can hide memory pressure that appears when Metal releases
// the mapped pages between requests. Exercise the normal 32K conversation
// both immediately and after real pauses. Keep the time asleep out of TPS.
@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_IDLE_CHAT_REPORT"] != nil))
func chatResumesAfterIdleWithTheSameAnswers() throws {
    let env = ProcessInfo.processInfo.environment
    let model = try #require(env["QWEN_PREFILL_PARITY_MODEL"])
    let report = URL(fileURLWithPath:try #require(env["QWEN_IDLE_CHAT_REPORT"]))
    try Data().write(to:report, options:.withoutOverwriting)
    let file = try FileHandle(forWritingTo:report)
    defer { try? file.close() }
    let agent = try CodingAgent(modelDirectory:URL(fileURLWithPath:model), expertWeightMode:.mapped)
    let device = agent.decoder.graph.device
    var monitor = try ContextMemoryGuard.start(on:device)
    let messages = [
        "火曜日に東京を出発し、仙台で水曜と木曜に研修を受け、金曜日に帰ります。水曜日の夕食は予約済みです。曜日ごとの予定を日本語で短く整理してください。",
        "帰るのが木曜の夜に変わりました。夕食を予約した曜日と、研修を受ける曜日も入れて新しい予定表を作ってください。",
        "更新後の帰宅日を家族に伝える短い文面だけを作ってください。送信はしません。"
    ]
    struct Turn: Encodable {
        let pause: Int
        let index: Int
        let start, end: Double
        let reply: ChatReply
    }
    var reference = [ChatReply]()
    for pause in [0,22] {
        var position = 0
        for (i, message) in messages.enumerated() {
            if i > 0 {
                for _ in 0..<(pause * 4) {
                    Thread.sleep(forTimeInterval:0.25)
                    try monitor.check(device)
                }
            }
            try monitor.check(device)
            let start = ProcessInfo.processInfo.systemUptime
            var access = ToolAccess()
            access.context = TurnContext(message, now: Date(timeIntervalSince1970: 1_800_000_000 + Double(i) * 50))
            let reply = try agent.chat(message, continuing:i > 0, seed:i == 0 ? 207196387 : nil, generation:.verified, access: access)
            let turn = Turn(pause:pause,index:i,start:start,end:ProcessInfo.processInfo.systemUptime,reply:reply)
            try file.write(contentsOf:JSONEncoder().encode(turn) + [10])
            try file.synchronize()
            try monitor.check(device)
            #expect(!reply.text.isEmpty)
            #expect(reply.metrics.verification != nil)
            position += reply.metrics.inputTokens + reply.metrics.cachedInputTokens + reply.metrics.generatedTokens
            #expect(reply.metrics.peakContextTokens == position)
            if pause == 0 {
                reference.append(reply)
            } else {
                #expect(reply.text == reference[i].text)
                #expect(reply.metrics.inputTokens + reply.metrics.cachedInputTokens == reference[i].metrics.inputTokens)
                #expect((reply.metrics.cachedInputTokens > 0) == (i == 0))
                #expect(reply.metrics.generatedTokens == reference[i].metrics.generatedTokens)
            }
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func chatAppendsOnlyNewInputAndResetsBetweenConversations() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let agent = try CodingAgent(modelDirectory: URL(fileURLWithPath: path), contextLength: 8192,
                                expertWeightMode: .mapped)
    let first = "次の文字列だけをそのまま返してください。北海道と沖縄、山と海、川と湖。"
    let second = "直前の回答の最初の地名だけを答えてください。"
    #expect(throws: EngineError.self) { try agent.chat(second, continuing:true) }
    #expect(throws: EngineError.self) { try agent.chat("  ") }

    let tokyo = try #require(TimeZone(identifier: "Asia/Tokyo"))
    let date = try #require(ISO8601DateFormatter().date(from: "2026-12-14T14:58:00Z"))
    let before = TurnContext(first, now: date, timeZone: tokyo)
    let after = TurnContext(second, now: date.addingTimeInterval(900), timeZone: tokyo)
    var access = ToolAccess()
    access.context = before
    var fragments = [String]()
    let initial = try agent.chat(first, seed:981, generation:.verified, access: access, partial:{ fragments.append($0) })
    #expect(!initial.text.isEmpty)
    #expect(fragments.joined().trimmingCharacters(in:.whitespacesAndNewlines) == initial.text)
    let input = try agent.tokenizer.replayChat([], request: first, context: before)
    #expect(initial.metrics.inputTokens == input.count)
    #expect(initial.metrics.peakContextTokens == input.count + initial.metrics.generatedTokens)
    #expect(initial.metrics.verification != nil)

    access.context = after
    let next = try agent.chat(second, continuing:true, access: access)
    let followUpCount = try 1 + agent.tokenizer.encode("\n").count +
        agent.tokenizer.question(second, context: after).count + agent.tokenizer.assistantPrefix(effort:"off").count
    #expect(next.metrics.inputTokens == followUpCount)
    #expect(next.metrics.peakContextTokens == initial.metrics.peakContextTokens + followUpCount + next.metrics.generatedTokens)
    #expect(next.seed == initial.seed)

    let storage = try #require(agent.conversation?.verified?.draft.storage)
    access.context = before
    let reset = try agent.chat(first, seed:981, generation:.verified, access: access)
    #expect(reset.text == initial.text)
    #expect(reset.metrics.cachedInputTokens > 0)
    #expect(reset.metrics.inputTokens + reset.metrics.cachedInputTokens == input.count)
    #expect(next.metrics.cachedInputTokens == 0)
    let prefix = try #require(agent.toolPrefixes[.chat])
    let fixed = try agent.tokenizer.chatInstructions(web: .off, japanese: before.japanese)
    #expect(fixed.starts(with: prefix.tokens))
    #expect(prefix.tokens.count.isMultiple(of: agent.decoder.prefillWidth))
    #expect(reset.metrics.peakContextTokens == initial.metrics.peakContextTokens)
    #expect(agent.conversation?.verified?.draft.storage === storage)
    // The preceding conversation must not keep an additional 8K MTP cache alive.
    #expect(reset.metrics.metalAllocatedBytes < next.metrics.metalAllocatedBytes + 8 * 1024 * 1024)
    let stop = StopToken()
    #expect(throws: CancellationError.self) {
        try agent.chat(second, continuing:true, stop:stop, event:{ _ in stop.cancel() })
    }
    #expect(throws: EngineError.self) { try agent.chat(second, continuing:true) }

    let ids = agent.tokenizer.encode("🪿")
    #expect(agent.tokenizer.completeText(ids[...]) == "🪿")
    if ids.count > 1 {
        #expect(agent.tokenizer.completeText(ids.dropLast()) == nil)
    }

    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:directory, withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:directory) }
    // Cancellation while interpreting the user message must precede any
    // workspace access. After the objective is accepted we still record metrics.
    let deciding = StopToken()
    #expect(throws: CancellationError.self) {
        try agent.implement("テキストを読み込むCLIを作る", workspace:directory, generation:.verified, stop:deciding) {
            if $0.operation == "progress" { deciding.cancel() }
        }
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
    let projectStop = StopToken()
    #expect(throws: CancellationError.self) {
        try agent.implement("テキストを読み込むCLIを作る", workspace:directory, generation:.verified, stop:projectStop) {
            if $0.operation == "objective" { projectStop.cancel() }
        }
    }
    let files = try FileManager.default.contentsOfDirectory(at:directory.appendingPathComponent(".qwen-agent"),
                                                            includingPropertiesForKeys:nil)
    let metrics = try #require(files.first { $0.lastPathComponent.hasPrefix("metrics-") })
    let fields = try #require(try JSONSerialization.jsonObject(with:Data(contentsOf:metrics)) as? [String:Any])
    #expect(fields["inputTokens"] as? Int == 0)
    #expect(fields["peakContextTokens"] as? Int == 0)
    #expect(throws: EngineError.self) { try agent.chat(second, continuing:true) }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func replayUsesChatFramesForEveryCompletedExchange() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let tokenizer = try QwenTokenizer(directory: URL(fileURLWithPath: path))
    let history = [
        ChatExchange(request: "到着は金曜です。", answer: "金曜に到着します。"),
        ChatExchange(request: "木曜に変更しました。", answer: "出発は不明で、到着は木曜です。")
    ]
    let next = "到着する曜日は？"
    let context = TurnContext(next, now: Date(timeIntervalSince1970: 1_800_000_000))
    var expected = try tokenizer.chatPrompt(history[0].request, system: Conversation.japanese, effort: "off")
    for (i, turn) in history.enumerated() {
        expected += tokenizer.encode(turn.answer)
        expected.append(try tokenizer.special("<|im_end|>"))
        expected += tokenizer.encode("\n")
        if i == 1 { expected += try tokenizer.frame(role: "system", content: context.questionInstruction) }
        expected += try tokenizer.frame(role: "user", content: i == 0 ? history[1].request : next)
        expected += try tokenizer.assistantPrefix(effort: "off")
    }
    let input = try tokenizer.replayChat(history, request: next, context: context)
    #expect(input == expected)
    let fresh = try tokenizer.chatInstructions(web: .off, japanese: true) + tokenizer.question(next, context: context)
        + tokenizer.assistantPrefix(effort: "off")
    #expect(try tokenizer.replayChat([], request: next, context: context) == fresh)
    let english = try tokenizer.chatInstructions(web: .off, japanese: false)
    #expect(try tokenizer.chatSystem(Conversation.system, effort: "off") == english)
    #expect(!fresh.starts(with: english))
    #expect(tokenizer.decode(input).components(separatedBy: context.instruction).count == 2)
}
