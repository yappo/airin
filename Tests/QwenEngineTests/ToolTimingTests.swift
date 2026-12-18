import Foundation
import Testing
@testable import QwenEngine

@Test func toolTimingUsesCommittedTokensAndSeparatesInputAndHumanWaits() throws {
    var reports = [ToolTiming.Sample]()
    let timing = ToolTiming(.measured) { reports.append($0) }
    let timer = ToolTimer(timing, endThinking: 10)
    timer.begin([42, 43, 44], cached: 1)
    timer.read(2, seconds: 15)
    timer.generated([1, 2][...], seconds: 30)
    // Nonzero slice origin, with a rejected proposal and a tool in the same round.
    timer.generated([1, 2, 10, 11, 3, 12].suffix(4), seconds: 4, proposed: 4)
    timer.generated([10, 5][...], seconds: 5)
    timer.completed([1, 2, 10, 11, 3, 12, 10, 5])
    #expect(timer.feedback().isEmpty)
    timer.startCall(at: 1)
    timer.waited(8)
    timer.result(at: 10)
    timer.startCall(at: 11)
    timer.waited(2)
    timer.result(at: 14)
    #expect(timer.feedback() == "\nreasoning 31秒, decode 8秒, tool 3秒")
    timer.publish()
    let row = try #require(reports.first)
    #expect(row.inputTokens == 2 && row.cachedTokens == 1 && row.prefillSeconds == 15)
    #expect(row.reasoningTokens == 3 && row.decodeTokens == 5)
    #expect(row.proposed == 4 && row.accepted == 3)
    #expect(row.reasoningSeconds + row.decodeSeconds == 39)
    #expect(row.boundaryTokens == 4 && row.boundaryReasoningTokens == 1 && row.boundarySeconds == 4)
    #expect(row.calls == 2 && row.toolSeconds == 3 && row.waitSeconds == 10)
    #expect(row.inputHash.count == 64 && row.outputHash?.count == 64)
    let next = ToolTimer(timing, endThinking: nil)
    next.generated([1, 10, 2][...], seconds: 2)
    next.startCall(at: 20)
    next.result(at: 20.2)
    #expect(next.feedback() == "\nreasoning 0秒, decode 2秒, tool 0秒")
    #expect(next.sample.decodeTokens == 3 && next.sample.boundarySeconds == 0)
}

@Test func toolTimingHandlesAnExactBoundaryAndSilentAndMaskedControls() {
    for mode in [ToolTiming.Feedback.silent, .masked, .measured] {
        let timer = ToolTimer(ToolTiming(mode), endThinking: 9)
        timer.generated([1, 9][...], seconds: 0.75)
        timer.generated([2, 3, 4][...], seconds: 1.5)
        timer.startCall(at: 2)
        timer.result(at: 2.5)
        #expect(timer.sample.reasoningSeconds == 0.75 && timer.sample.decodeSeconds == 1.5)
        #expect(timer.sample.toolSeconds == 0.5 && timer.sample.boundarySeconds == 0)
        switch mode {
        case .masked: #expect(timer.feedback() == "\nreasoning —秒, decode —秒, tool —秒")
        case .silent: #expect(timer.feedback().isEmpty)
        case .measured: #expect(timer.feedback() == "\nreasoning 1秒, decode 2秒, tool 1秒")
        }
    }
}

@Test func toolTimingCapturesEvenSynchronousApprovalAndQuestionWaits() throws {
    let access = ToolAccess(mode: .confirm) { prompt in
        Thread.sleep(forTimeInterval: 0.01)
        prompt.respond(prompt.kind == .permission ? .allowOnce : .answer("yes"))
    }
    try withWorkspace(access: access) { ws in
        let timer = ToolTimer(ToolTiming(.silent), endThinking: nil)
        ws.toolTimer = timer
        timer.startCall()
        try ws.authorize(.create, tool: "write_file", title: "Test", details: "")
        #expect(try ws.clarify("Proceed?") == "yes")
        timer.result()
        #expect(timer.sample.waitSeconds >= 0.019)
    }
}
