import Foundation
import Testing
@testable import QwenEngine

/// Only populate the test's temporary, empty checkout. No global config,
/// hooks, external remotes or files from the developer's checkout.
private func populateCheckout(_ root: URL) throws {
    func git(_ arguments: String...) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.currentDirectoryURL = root
        process.arguments = arguments
        process.environment = ["PATH":"/usr/bin:/bin", "HOME":root.path, "GIT_CONFIG_NOSYSTEM":"1", "GIT_CONFIG_GLOBAL":"/dev/null"]
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        try #require(process.terminationStatus == 0)
    }
    try git("init", "--template=", "-b", "main")
    let text = root.appendingPathComponent("内容.txt")
    try Data("original\n".utf8).write(to: text)
    let deleted = root.appendingPathComponent("deleted.txt")
    try Data("will be deleted".utf8).write(to: deleted)
    try FileManager.default.createSymbolicLink(atPath: root.appendingPathComponent("alias").path,
                                              withDestinationPath: "内容.txt")
    try git("add", "--", "内容.txt", "deleted.txt", "alias")
    try git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "Fixture")
    try FileManager.default.removeItem(at: deleted)
    try Data("index\n".utf8).write(to: text)
    try git("add", "--", "内容.txt")
    try Data("current\n".utf8).write(to: text)
    try Data("new".utf8).write(to: root.appendingPathComponent("other.py"))
    try Data("fixture".utf8).write(to: root.appendingPathComponent(".env"))
    // Even a config Git cannot parse must have no effect on the private view.
    try Data("[invalid\n".utf8).write(to: root.appendingPathComponent(".git/config"))
}

@Test func gitInspectionReadsTheIndexAndObjectsWithoutUsingRepositoryConfig() throws {
    try withWorkspace(access: ToolAccess(mode: .readOnly) { request in
        #expect(request.kind == .permission)
        #expect(request.tool == "git_diff" || request.tool == "git_status")
        #expect(request.details.contains("--no-optional-locks"))
        request.respond(.allowOnce)
    }) { ws in
        try populateCheckout(ws.root)
        let index = ws.root.appendingPathComponent(".git/index")
        let initial = try Data(contentsOf: index)
        let status = try AgentTools.execute(ToolCall(name: "git_status", arguments: [:]), in: ws)
        #expect(status.permission == "approved-once")
        #expect(status.message.contains("first column = staged, second column = unstaged"))
        #expect(status.message.contains("MM 内容.txt"))
        #expect(status.message.contains("?? other.py"))
        #expect(status.message.contains(" D deleted.txt"))
        #expect(!status.message.contains("alias"))
        #expect(!status.message.contains(".env"))
        let diff = try AgentTools.execute(ToolCall(name: "git_diff", arguments: ["path":"内容.txt"]), in: ws)
        #expect(diff.message.contains("Unstaged changes: Git index (staged snapshot) → working tree."))
        #expect(diff.message.contains("old (-) 1 → new (+) 1"))
        #expect(diff.message.contains("-index\n+current"))
        let staged = try AgentTools.execute(ToolCall(name: "git_diff", arguments: ["path":"内容.txt", "staged":"true"]), in: ws)
        #expect(staged.message.contains("Staged changes: HEAD"))
        #expect(staged.message.contains("-original\n+index"))
        #expect(try Data(contentsOf: index) == initial)
        #expect(!FileManager.default.fileExists(atPath: ws.root.appendingPathComponent(".qwen-agent").path))
        #expect(throws: EngineError.self) { try ws.repository(path: ".env", staged: nil) }
        #expect(throws: EngineError.self) { try ws.repository(path: ".git/config", staged: nil) }
        #expect(throws: EngineError.self) { try ws.repository(path: "内容.txt", staged: "--extra") }
    }
}

@Test func gitLineRangesDistinguishInsertionsReplacementsAndDeletions() throws {
    try withWorkspace(access: ToolAccess(mode: .readOnly) { $0.respond(.allowOnce) }) { ws in
        try populateCheckout(ws.root)
        let path = ws.root.appendingPathComponent("内容.txt")
        try Data("first\nsecond\nindex\n".utf8).write(to: path)
        let insertion = try ws.repository(path: "内容.txt", staged: nil)
        #expect(insertion.contains("old (-) none → new (+) 1–2"))
        #expect(insertion.contains("@@ -0,0 +1,2 @@"))
        try Data("changed\nnew\n".utf8).write(to: path)
        #expect(try ws.repository(path: "内容.txt", staged: nil).contains("old (-) 1 → new (+) 1–2"))
        try Data().write(to: path)
        #expect(try ws.repository(path: "内容.txt", staged: nil).contains("old (-) 1 → new (+) none"))
        try Data("index\n".utf8).write(to: path)
        #expect(try ws.repository(path: "内容.txt", staged: nil).contains("No tracked differences"))
    }
}

@Test func gitNeedsExplicitApprovalEvenInAutomaticEditingMode() throws {
    try withWorkspace(access: ToolAccess(mode: .workspace)) { ws in
        try populateCheckout(ws.root)
        #expect(throws: PermissionDenied.self) { try ws.repository(path: nil, staged: nil) }
        #expect(throws: PermissionDenied.self) { try ws.repository(path: "内容.txt", staged: nil) }
        #expect(throws: EngineError.self) { try ws.utility("git", arguments: ["status"], input: "") }
    }
}
