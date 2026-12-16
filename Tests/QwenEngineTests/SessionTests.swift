import Darwin
import Foundation
import Testing
@testable import QwenEngine

@Test func finishedSessionReleasesItsLockDespiteAnInheritedDescriptor() throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: root) }
    let files = try WorkspaceFiles(WorkspacePaths.projectDirectory(root))
    let inherited: Int32
    do {
        let handle = try files.file("session.lock", flags: O_CREAT | O_RDWR).0
        let lock = try WorkspaceSessionLock(handle)
        inherited = dup(handle.fileDescriptor)
        try #require(inherited >= 0)
        try withExtendedLifetime(lock) {
            let other = try files.file("session.lock", flags: O_RDWR).0
            #expect(throws: EngineError.self) { try WorkspaceSessionLock(other) }
        }
    }
    defer { close(inherited) }
    let next = try WorkspaceSessionLock(files.file("session.lock", flags: O_RDWR).0)
    withExtendedLifetime(next) {}
}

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
        let workspace = try CodingWorkspace(root:root,stop:StopToken(),resume:true,access: ToolAccess {
            #expect($0.details.contains("-print(2)") && $0.details.contains("+print(3)"))
            $0.respond(.allowOnce)
        })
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

@Test func resumeRecoversOnlyPairedCommandLogsAndNeverAnApproval() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: root) }
    do {
        let ws = try CodingWorkspace(root: root, stop: StopToken(), access: ToolAccess(mode: .confirm) {
            $0.respond(.allowOnce)
        })
        _ = try ws.sessionRequest("ログを確認")
        let run = try AgentTools.execute(ToolCall(name: "run_command", arguments: [
            "command": "cat", "stdin": "最初\n確認する行\n最後"
        ]), in: ws)
        try #require(run.success && run.permission == "approved-once")
        try ws.record(run)
        let pair = try #require(run.logs)
        var forged = AgentEvent(operation: "build", message: "fake", success: true)
        forged.logs = ["stdout":"request.txt", "stderr":"../secret"]
        try ws.record(forged)
        forged.logs = ["stdout":pair["stdout"]!, "stderr":UUID().uuidString + ".stderr.log"]
        try ws.record(forged)
        forged = AgentEvent(operation: "run_command", message: "extra", success: true)
        forged.logs = pair.merging(["other":"request.txt"]) { a, _ in a }
        try ws.record(forged)
    }
    let ws = try CodingWorkspace(root: root, stop: StopToken(), resume: true, access: ToolAccess(mode: .confirm))
    _ = try ws.sessionRequest("")
    let line = try AgentTools.execute(ToolCall(name: "read_log", arguments: [
        "operation":"run_command", "stream":"stdout", "start_line":"2", "end_line":"2"
    ]), in: ws)
    #expect(line.message == "確認する行")
    #expect(try ws.readLog("stdout", operation: nil) == "最初\n確認する行\n最後")
    #expect(throws: EngineError.self) { try ws.readLog("stdout", operation: "build") }
    #expect(throws: EngineError.self) { try ws.readLog("other", operation: "run_command") }
    #expect(throws: PermissionDenied.self) { try ws.utility("cat", arguments: [], input: "next") }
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


@Test func additionalConversationsShareFilesAndLockButKeepSeparateJournals() throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: root) }
    let second = UUID()
    #expect(try ProjectSessions.additional(in: root).isEmpty)
    #expect(!manager.fileExists(atPath: ProjectSessions.directory(root, nil).path))
    func makeSession(_ id: UUID?, _ name: String) throws {
        let workspace = try CodingWorkspace(root: root, stop: StopToken(), sessionID: id)
        _ = try workspace.sessionRequest(name)
        let write = ToolCall(name: "write_file", arguments: ["path": name, "content": name])
        let result = try AgentTools.execute(write, in: workspace)
        try workspace.record(result)
        let patch = try String(contentsOf: workspace.state.appendingPathComponent(try #require(result.artifact)), encoding: .utf8)
        #expect(patch.contains("+++ b/" + name))
        #expect(throws: EngineError.self) { try CodingWorkspace(root: root, stop: StopToken(), sessionID: UUID()) }
        #expect(try ProjectSessions.additional(in: root) == [second])
    }
    try makeSession(second, "second.txt")
    #expect(try ProjectSessions.primaryIsEmpty(in: root))
    try makeSession(nil, "primary.txt")
    #expect(try !ProjectSessions.primaryIsEmpty(in: root))
    #expect(throws: EngineError.self) { try CodingWorkspace(root: root, stop: StopToken(), sessionID: second) }
    for id in [nil, second] {
        let session = try CodingWorkspace(root: root, stop: StopToken(), resume: true, sessionID: id)
        let name = id == nil ? "primary.txt" : "second.txt"
        let other = id == nil ? "second.txt" : "primary.txt"
        let recovered = try session.sessionRequest("continue " + name)
        #expect(recovered.contains(name))
        #expect(session.changed == [name])
        #expect(try session.read(other) == other)
        let history = try ProjectHistory.saved(root, sessionID: id)
        #expect(history.task == name)
        #expect(!history.background(in: TurnContext("要約して")).contains(other))
    }
}

@Test func sessionDiscoveryAndResumeDoNotFollowLinks() throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: root) }
    let sessions = root.appendingPathComponent(".qwen-agent/sessions")
    try manager.createDirectory(at: sessions, withIntermediateDirectories: true)
    let id = UUID()
    try manager.createSymbolicLink(at: ProjectSessions.directory(root, id), withDestinationURL: root)
    try Data("private".utf8).write(to: root.appendingPathComponent("request.txt"))
    #expect(try ProjectSessions.additional(in: root).isEmpty)
    #expect(throws: EngineError.self) { try CodingWorkspace(root: root, stop: StopToken(), resume: true, sessionID: id) }
    #expect(throws: EngineError.self) { try ProjectHistory.saved(root, sessionID: id) }
    try manager.removeItem(at: sessions)
    try manager.createSymbolicLink(at: sessions, withDestinationURL: root)
    #expect(try ProjectSessions.additional(in: root).isEmpty)
    #expect(throws: EngineError.self) { try CodingWorkspace(root: root, stop: StopToken(), sessionID: UUID()) }
}
