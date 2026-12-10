import Foundation
import Testing
@testable import QwenEngine

private let model = URL(fileURLWithPath:ProcessInfo.processInfo.environment["QWEN_TOKENIZER_DIR"] ?? ".models/Qwen4-35B-A3B-oQ4e-mtp")
@Test(.enabled(if: FileManager.default.fileExists(atPath:model.appendingPathComponent("tiktoken.model").path)))
func toolConversationRepairsACompilerError() throws {
    let tokenizer = try QwenTokenizer(directory:model), fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:root,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:root) }
    let ws = try CodingWorkspace(root:root,stop:StopToken())
    let turns = ToolTurns(tokenizer:tokenizer,effort:"high",ws:ws)
    var events = [AgentEvent]()
    let think = try tokenizer.special("</think>"), open = try tokenizer.special("<tool_call>"), close = try tokenizer.special("</tool_call>")
    func call(_ name: String, _ args: [(String,String)] = []) -> [Int] {
        let body = args.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
        return [open] + tokenizer.encode("\n<function=\(name)>\n"+body+"</function>\n") + [close]
    }
    func reply(_ ids:[Int]) throws -> [Int] {
        let result = try turns.consume([think] + ids) { events.append($0) }
        guard case let .next(next) = result else { throw EngineError("Premature completion") }
        return next
    }
    let premature = try reply(tokenizer.encode("できました"))
    #expect(tokenizer.decode(premature).contains("Completion needs"))
    let bad = try reply(call("write_file",[("path","main.swift"),("content","print(undefinedSymbol)\n")]) + call("build"))
    #expect(tokenizer.decode(bad).contains("undefinedSymbol"))
    #expect(events.last?.success == false)
    let success = try reply(call("write_file",[("path","main.swift"),("content","print(\"verified\")\n")]) + call("build") + call("run_program",[("arguments","[]"),("stdin","")]))
    #expect(tokenizer.decode(success).contains("exit 0\nverified"))
    let final = try turns.consume([think] + tokenizer.encode("実行して verified を確認しました")) { events.append($0) }
    guard case .finished = final else { throw EngineError("Verified completion missing") }
    #expect(events.last?.operation == "complete")
    let staleWrite = call("write_file",[("path","stale.swift"),("content","print(0)")])
    let cancelled = try turns.consume([think]+staleWrite) { result in
        if result.operation == "start" { ws.stop.addInstruction("別の仕様を使う") }
    }
    guard case let .next(next) = cancelled, next.isEmpty else { throw EngineError("The superseded call should be discarded") }
    #expect(!fm.fileExists(atPath:root.appendingPathComponent("stale.swift").path))
    #expect(ws.stop.takeInstructions() == ["別の仕様を使う"])
}

