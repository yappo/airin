import Foundation
import Testing
@testable import QwenEngine

@Test func resumePreservesInstructionsAndRequiresFreshRead() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:root,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:root) }
    do {
        let workspace = try CodingWorkspace(root:root,stop:StopToken())
        #expect(try workspace.sessionRequest("最初の依頼") == "最初の依頼")
        let call = ToolCall(name:"write_file",arguments:["path":"main.swift","content":"print(1)\n"])
        let event = try AgentTools.execute(call,in:workspace)
        try workspace.record(event)
        let file = try #require(event.artifact)
        let patch = try String(contentsOf:workspace.state.appendingPathComponent(file),encoding:.utf8)
        #expect(patch.contains("--- /dev/null\n+++ b/main.swift\n"))
        #expect(throws: EngineError.self) { try CodingWorkspace(root:root,stop:StopToken(),resume:true) }
    }
    try "print(2)\n".write(to:root.appendingPathComponent("main.swift"),atomically:true,encoding:.utf8)
    do {
        let workspace = try CodingWorkspace(root:root,stop:StopToken(),resume:true)
        let prompt = try workspace.sessionRequest("追加の仕様")
        #expect(prompt.contains("最初の依頼"))
        #expect(prompt.contains("追加の仕様"))
        #expect(workspace.changed.contains("main.swift"))
        #expect(throws: EngineError.self) { try workspace.write("main.swift",content:"print(3)\n") }
        #expect(try workspace.read("main.swift") == "print(2)\n")
        try workspace.write("main.swift",content:"print(3)\n")
    }
    let reopened = try CodingWorkspace(root:root,stop:StopToken(),resume:true)
    #expect(try reopened.sessionRequest("").contains("追加の仕様"))
}

@Test func cancelledSessionDoesNotStartCompiler() throws {
    let fm = FileManager.default, stop = StopToken()
    let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:dir,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:dir) }
    let workspace = try CodingWorkspace(root:dir,stop:stop)
    try workspace.write("main.swift",content:"print(1)\n")
    stop.cancel()
    #expect(throws: CancellationError.self) { try workspace.build() }
}

@Test func recoveryKeepsUnresolvedInputBeyondRecentHistory() throws {
    let fm = FileManager.default
    let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:dir,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:dir) }
    let ws = try CodingWorkspace(root:dir,stop:StopToken())
    _ = try ws.sessionRequest("入力を処理するCLI")
    func run(_ ending: String, passed: Bool) throws {
        let call = ToolCall(name:"run_program",arguments:["stdin":"a\nb","line_ending":ending])
        let id = UUID().uuidString
        try ws.record(AgentEvent(operation:"start",message:call.summary,success:true,callID:id,arguments:call.arguments))
        try ws.record(AgentEvent(operation:"run_program",message:passed ? "exit 0" : "exit 2",success:passed,callID:id))
    }
    try run("crlf",passed:false)
    try run("lf",passed:true)
    for _ in 0..<24 { try ws.record(AgentEvent(operation:"list_files",message:"main.swift",success:true)) }
    let context = try ws.recoveryRequest()
    #expect(context.contains("line_ending=crlf"))
    #expect(context.contains("exit 2"))
    #expect(!context.contains("line_ending=lf"))
    try run("crlf",passed:true)
    #expect(try !ws.recoveryRequest().contains("Program checks whose latest run"))
}

