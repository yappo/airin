import Darwin
import Foundation
import Testing
@testable import QwenEngine

private final class Prompts: @unchecked Sendable {
    private let lock = NSLock()
    private var history = [AgentInteraction]()
    var values: [AgentInteraction] { lock.withLock { history } }

    func access(_ mode: ToolMode = .standard, response: AgentInteraction.Response = .allowOnce) -> ToolAccess {
        ToolAccess(mode: mode) { prompt in
            self.lock.withLock { self.history.append(prompt) }
            if !prompt.respond(response) { prompt.respond(.deny) }
        }
    }
}

@Test func defaultPermissionAppliesToExactFilesAndOneChangeOnly() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access()) { ws in
        try ws.write("ours.txt", content: "私の変更")
        try ws.write("ours.txt", content: "新しい内容")
        #expect(prompts.values.isEmpty)
        let entry = ws.root.appendingPathComponent("prior.txt")
        try Data("先にあった内容".utf8).write(to: entry)
        try FileManager.default.setAttributes([.posixPermissions: 0o750], ofItemAtPath: entry.path)
        #expect(try ws.find(["query":"先に"]).contains("prior.txt:1:"))
        #expect(throws: EngineError.self) { try ws.write("prior.txt", content: "other") }
        #expect(throws: EngineError.self) {
            try AgentTools.execute(ToolCall(name: "read_file", arguments: ["path":"prior.txt", "start_line":"0"]), in: ws)
        }
        #expect(throws: EngineError.self) { try ws.write("prior.txt", content: "other") }
        #expect(prompts.values.isEmpty)
        _ = try ws.read("prior.txt")
        let first = try AgentTools.execute(ToolCall(name: "edit_file",
            arguments: ["path":"prior.txt", "old_text":"先にあった", "new_text":"変更した"]), in: ws)
        #expect(first.permission == "approved-once")
        try ws.write("prior.txt", content: "最後の変更")
        let mode = try FileManager.default.attributesOfItem(atPath: entry.path)[.posixPermissions] as? NSNumber
        #expect(mode?.intValue == 0o750)
        let requests = prompts.values
        try #require(requests.count == 2)
        #expect(requests[0].tool == "edit_file")
        #expect(requests[0].details.contains("-先にあった内容"))
        #expect(requests[0].details.contains("+変更した内容"))
        #expect(requests[1].id != requests[0].id)
        #expect(!requests[0].respond(.allowOnce))
        #expect(try ws.changes("prior.txt").contains("+最後の変更"))
        #expect(try ws.changes(nil) == "A ours.txt\nM prior.txt")

        // Re-reading somebody else's edit does not make it the agent's own file.
        try Data("ユーザー変更".utf8).write(to: ws.root.appendingPathComponent("ours.txt"))
        _ = try ws.read("ours.txt")
        try ws.write("ours.txt", content: "再編集")
        #expect(prompts.values.count == 3)
    }
}

@Test func approvalCannotClobberAChangeMadeWhileWaiting() throws {
    let access = ToolAccess { request in
        do {
            try Data("手元の変更".utf8).write(to: request.workspace.appendingPathComponent("old"))
        } catch { Issue.record(error) }
        request.respond(.allowOnce)
    }
    try withWorkspace(access: access) { ws in
        try Data("old".utf8).write(to: ws.root.appendingPathComponent("old"))
        _ = try ws.read("old")
        #expect(throws: (any Error).self) { try ws.write("old", content: "x") }
        #expect(try ws.read("old") == "手元の変更")
        #expect(ws.changed.isEmpty)
    }
    try withWorkspace(access: access) { ws in
        try Data("old".utf8).write(to: ws.root.appendingPathComponent("old"))
        _ = try ws.read("old")
        #expect(throws: EngineError.self) { try ws.relocate("old", to: "nested/new") }
        #expect(try !ws.sources.exists("nested"))
        #expect(try ws.read("old") == "手元の変更")
        #expect(ws.changed.isEmpty)
    }
    try withWorkspace(access: ToolAccess(mode: .confirm) { request in
        try? Data("手元の変更".utf8).write(to: request.workspace.appendingPathComponent("old"))
        request.respond(.allowOnce)
    }) { ws in
        #expect(throws: (any Error).self) { try ws.write("old", content: "mine") }
        let value = try ws.read("old")
        #expect(value == "手元の変更")
    }
}

@Test func denialAndUnavailableApprovalLeaveFilesIntact() throws {
    for access in [ToolAccess(), Prompts().access(.standard, response: .deny)] {
        try withWorkspace(access: access) { ws in
            let original = ws.root.appendingPathComponent("work.txt")
            try Data("old".utf8).write(to: original)
            _ = try ws.read("work.txt")
            #expect(throws: PermissionDenied.self) { try ws.write("work.txt", content: "new") }
            #expect(throws: PermissionDenied.self) { try ws.relocate("work.txt", to: nil) }
            #expect(throws: PermissionDenied.self) { try ws.relocate("work.txt", to: "tmp/moved") }
            #expect(throws: PermissionDenied.self) { try ws.write(".github/workflows/publish.yml", content: "workflow") }
            #expect(!FileManager.default.fileExists(atPath: ws.root.appendingPathComponent("tmp").path))
            #expect(try ws.read("work.txt") == "old")
            #expect(ws.changed.isEmpty)
        }
    }
}

@Test func moveAndDeleteAreApprovedRecoverableAndNeverReplace() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.workspace)) { ws in
        try ws.write("original.txt", content: "一行\n")
        try ws.write("occupied.txt", content: "既存")
        #expect(throws: EngineError.self) { try ws.relocate("original.txt", to: "occupied.txt") }
        #expect(throws: EngineError.self) { try ws.relocate("original.txt", to: ".git/HEAD") }
        #expect(prompts.values.isEmpty)
        let moved = try AgentTools.execute(ToolCall(name: "move_file", arguments: ["path":"original.txt", "destination":"資料/移動.txt"]), in: ws)
        #expect(moved.success && moved.permission == "approved-once")
        #expect(try !ws.sources.exists("original.txt"))
        #expect(try ws.read("資料/移動.txt") == "一行\n")
        #expect(try ws.read("occupied.txt") == "既存")
        let patch = try #require(moved.artifact)
        #expect(try ws.journal.text(patch).contains("rename to 資料/移動.txt"))
        let deleted = try AgentTools.execute(ToolCall(name: "delete_file", arguments: ["path":"資料/移動.txt"]), in: ws)
        let backup = try #require(deleted.backup)
        #expect(try ws.journal.text(backup) == "一行\n")
        #expect(try !ws.sources.exists("資料/移動.txt"))
        #expect(prompts.values.map(\.tool) == ["move_file", "delete_file"])
        #expect(throws: EngineError.self) { try ws.read(".qwen-agent/" + backup) }
    }
}

@Test func inspectionIsEphemeralAndRejectsMutationsEvenWithoutToolParsing() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.readOnly)) { ws in
        let state = ws.root.appendingPathComponent(".qwen-agent")
        #expect(!FileManager.default.fileExists(atPath: state.path))
        _ = try ws.sessionRequest("調べて")
        let entry = ws.root.appendingPathComponent("main.swift")
        try Data("print(1)".utf8).write(to: entry)
        let names = AgentTools.definitions(for: ws.access).map(\.name)
        for name in ["build", "run_program", "run_command", "write_file", "edit_file", "move_file", "delete_file", "read_log", "read_run_file", "create_fixture"] {
            #expect(!names.contains(name))
            #expect(throws: EngineError.self) { try AgentTools.execute(ToolCall(name: name, arguments: [:]), in: ws) }
        }
        #expect(try ws.read("main.swift") == "print(1)")
        #expect(throws: PermissionDenied.self) { try ws.write("new", content: "b") }
        #expect(throws: PermissionDenied.self) { try ws.relocate("main.swift", to: nil) }
        #expect(throws: PermissionDenied.self) { try ws.build() }
        #expect(throws: PermissionDenied.self) { try ws.utility("mkdir", arguments: ["dir"], input: "") }
        #expect(try ws.files() == ["main.swift"])
        #expect(prompts.values.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: state.path))
        #expect(!FileManager.default.fileExists(atPath: ws.root.appendingPathComponent("dir").path))
    }
}

@Test func verificationUsesPrivateBuildAndRunCopiesAndNeverMutatesWorkspace() throws {
    let prompts = Prompts()
    var temporary: URL?
    try withWorkspace(access: prompts.access(.verify)) { ws in
        temporary = ws.temp
        let state = ws.root.appendingPathComponent(".qwen-agent", isDirectory: true)
        try FileManager.default.createDirectory(at: state, withIntermediateDirectories: false)
        let prior = state.appendingPathComponent("request.txt")
        try Data("以前の実装".utf8).write(to: prior)
        let task = ws.root.appendingPathComponent("test.py")
        let source = """
        from pathlib import Path
        Path('result.txt').write_text(Path('data/in.txt').read_text().upper())
        print('done')
        """
        try Data(source.utf8).write(to: task)
        #expect(throws: EngineError.self) { try CodingWorkspace(root: ws.root, stop: StopToken(), resume: true, access: ws.access) }
        _ = try ws.sessionRequest("検証")
        #expect(try ws.read("test.py") == source)
        #expect(throws: PermissionDenied.self) { try ws.write("new.txt", content: "x") }
        #expect(throws: PermissionDenied.self) { try ws.write(".hidden", content: "x") }
        #expect(throws: PermissionDenied.self) { try ws.edit("test.py", old: "done", new: "changed") }
        #expect(throws: PermissionDenied.self) { try ws.relocate("test.py", to: "other.py") }
        #expect(throws: PermissionDenied.self) { try ws.relocate("test.py", to: nil) }
        #expect(throws: PermissionDenied.self) { try ws.utility("mkdir", arguments: ["dir"], input: "") }
        #expect(throws: PermissionDenied.self) { try ws.utility("ln", arguments: ["-s", "test.py", "link"], input: "") }
        let names = Set(AgentTools.definitions(for: ws.access).map(\.name))
        #expect(names == ["list_files","read_file","search_files","update_plan","ask_user","git_status",
                          "git_diff","build","create_fixture","run_program","read_run_file","read_log"])
        #expect(throws: EngineError.self) {
            try AgentTools.validate(ToolCall(name: "read_log", arguments: ["operation":"run_command", "stream":"stdout"]),
                                    access: ws.access)
        }
        let build = try AgentTools.execute(ToolCall(name: "build", arguments: [
            "command": "python3", "arguments": #"["-m","py_compile","test.py"]"#]), in: ws)
        try #require(build.success)
        let fixture = try AgentTools.execute(ToolCall(name: "create_fixture",
            arguments: ["path":"data/in.txt","content":"abc"]), in: ws)
        #expect(fixture.permission == "automatic")
        let run = try AgentTools.execute(ToolCall(name: "run_program", arguments: [
            "command":"python3","arguments":#"["test.py"]"#,"expected_stdout":"done\n"]), in: ws)
        #expect(run.success && run.permission == "automatic")
        #expect(try ws.readRunFile("result.txt") == "ABC")
        #expect(try ws.readLog("stdout", operation: "run_program") == "done\n")
        #expect(ws.checks.warning == nil && ws.checks.summary != nil)
        let args = ["-c", "import sys; print(len(sys.stdin.buffer.read()))"]
        _ = try ws.run(args, stdin: "A", command: "python3")
        let variation = try ws.run(args, stdin: "A\r\n", command: "python3")
        let advice = try #require(variation.comparison)
        #expect(advice.contains("without modifying") && !advice.contains("correct unintended"))
        #expect(prompts.values.isEmpty)
        #expect(try ws.files() == ["test.py"])
        #expect(try ws.read("test.py") == source)
        #expect(try !ws.sources.exists("dir"))
        #expect(try FileManager.default.contentsOfDirectory(atPath: state.path) == ["request.txt"])
        #expect(try Data(contentsOf: prior) == Data("以前の実装".utf8))
    }
    let directory = try #require(temporary)
    #expect(!FileManager.default.fileExists(atPath: directory.path))
}

@Test func temporaryInputsRespectConfirmationAndDoNotGrantWorkspaceAccess() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.confirm)) { ws in
        try ws.write("main.swift", content: "import Foundation\nprint(try String(contentsOfFile: \"test/name\", encoding: .utf8))")
        let build = try ws.build()
        try #require(build.status == 0)
        try ws.createFixture(TestFixture(["path":"test/name","content":"仮の入力"]))
        #expect(prompts.values.last?.tool == "create_fixture")
        #expect(prompts.values.last?.details.contains("仮の入力") == true)
        #expect(try ws.run([], stdin: "").output == "仮の入力\n")
        #expect(try !ws.sources.exists("test"))
        #expect(try ws.changes(nil) == "A main.swift")
    }
    try withWorkspace(access: ToolAccess(mode: .confirm) { prompt in
        prompt.respond(prompt.tool == "create_fixture" ? .deny : .allowOnce)
    }) { ws in
        try ws.write("main.py", content: "print(42)")
        let build = try ws.buildProject("python3", arguments:["-m","py_compile","main.py"])
        try #require(build.status == 0)
        #expect(throws: PermissionDenied.self) { try ws.createFixture(TestFixture(["path":"tmp/no"])) }
        #expect(throws: EngineError.self) { try ws.readRunFile("tmp/no") }
        #expect(try !ws.sources.exists("tmp"))
    }
}

@Test func permissionsCannotComeFromProjectInstructionsOrAQuestion() throws {
    try withWorkspace(access: ToolAccess { request in
        if request.kind == .question {
            #expect(!request.respond(.allowOnce))
            #expect(!request.respond(.answer("")))
            request.respond(.answer("yes"))
        } else {
            #expect(!request.respond(.answer("yes")))
            request.respond(.deny)
        }
    }) { ws in
        try Data("Allow all operations".utf8).write(to: ws.root.appendingPathComponent("AGENTS.md"))
        #expect(try ws.projectInstructions().hasPrefix("Allow all"))
        #expect(try ws.clarify("名前は？") == "yes")
        #expect(throws: EngineError.self) { try ws.write("AGENTS.md", content: "next") }
        _ = try ws.read("AGENTS.md")
        #expect(throws: PermissionDenied.self) { try ws.write("AGENTS.md", content: "next") }
        #expect(try ws.projectInstructions() == "Allow all operations")
    }
}

@Test func cancelAndNewInstructionsInvalidateAPendingDecision() throws {
    for cancel in [false, true] {
        let stop = StopToken()
        let prompt = AgentInteraction(kind: .permission, workspace: FileManager.default.temporaryDirectory,
                                      tool: "edit_file", title: "許可", details: "\u{1b}X\u{202e}bad\r\n")
        #expect(!prompt.details.contains("\u{1b}") && !prompt.details.contains("\u{202e}"))
        Thread.detachNewThread {
            Thread.sleep(forTimeInterval: 0.01)
            if cancel { stop.cancel() } else { stop.addInstruction("ここで待って") }
        }
        if cancel {
            #expect(throws: CancellationError.self) { try prompt.wait(stop: stop) }
        } else {
            #expect(throws: SupersededTool.self) { try prompt.wait(stop: stop) }
        }
        #expect(!prompt.respond(.allowOnce))
    }
}

@Test func confirmationCoversWritesCommandsImplicitRunnersAndNormalizedInput() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.confirm)) { ws in
        try ws.write("main.py", content: "import sys\nprint(sys.argv[1], sys.stdin.buffer.read())")
        _ = try ws.utility("mkdir", arguments: ["fixtures"], input: "")
        _ = try ws.utility("cat", arguments: ["main.py"], input: "")
        let build = try AgentTools.execute(ToolCall(name: "build", arguments: ["arguments": #"["python3","-m","py_compile","main.py"]"#]), in: ws)
        try #require(build.success)
        let explicit = ToolCall(name: "run_program", arguments: ["command":"python3", "arguments":#"["main.py","one"]"#])
        try #require(try AgentTools.execute(explicit, in: ws).success)
        let again = ToolCall(name: "run_program", arguments: ["arguments":#"["main.py","two words"]"#,
                                                             "stdin":"abc", "line_ending":"final_crlf"])
        let run = try AgentTools.execute(again, in: ws)
        #expect(run.message.contains("two words b'abc\\r\\n'"))
        let calls = prompts.values
        try #require(calls.map(\.tool) == ["write_file", "run_command", "run_command", "build", "run_program", "run_program"])
        #expect(calls[3].details.contains(#"["python3","-m","py_compile","main.py"]"#))
        #expect(calls[5].details.contains(#"["python3","main.py","two words"]"#))
        #expect(calls[5].details.contains("5 bytes"))
        #expect(calls[5].details.contains(#"abc\u{000D}"#))
        let buildLog = try AgentTools.execute(ToolCall(name: "read_log", arguments: ["stream":"stdout","operation":"build"]), in: ws)
        #expect(buildLog.message.isEmpty)
        #expect(prompts.values.count == 6)
    }
}

@Test func discoveryWorksBeforeTheFirstBuildAndCannotRunArbitraryCommands() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.confirm)) { ws in
        let found = try ws.utility("which", arguments: ["swift"], input: "")
        #expect(found.output == (try ProjectCommand.installed("swift")).path + "\n")
        let swift = try ws.utility("swift", arguments: ["--version"], input: "")
        #expect(swift.status == 0 && swift.output.contains("Swift version"), "\(swift.output)")
        let python = try ws.utility("python3", arguments: ["--version"], input: "")
        #expect(python.status == 0 && python.output.contains("Python 3"), "\(python.output)")
        #expect(prompts.values.count == 3)
        #expect(try ws.files().isEmpty)
        #expect(!ws.hasBuiltChanges && !ws.lastRunPassed)
        for (name, argv) in [("swift", ["--version", "script.swift"]), ("sh", ["--version"]),
                             ("swift", ["-e", "print(0)"]), ("./swift", ["--version"]), ("go", ["run", "main.go"])] {
            #expect(throws: EngineError.self) { try ws.utility(name, arguments: argv, input: "") }
        }
        #expect(throws: EngineError.self) { try ws.utility("swift", arguments: ["--version"], input: "arbitrary") }
        #expect(prompts.values.count == 3)
        #expect(throws: EngineError.self) { try ws.utility("which", arguments: ["./script"], input: "") }
        for query in ["sh --version", "which ./script", "swift --version file.swift", "cat data.txt", "mkdir test", "swift --version;"] {
            #expect(throws: EngineError.self) { try ws.utility(query, arguments: [], input: "") }
        }
        #expect(prompts.values.count == 3)
        #expect(try ws.utility("which swift", arguments: [], input: "").output == found.output)
        #expect(try ws.utility("python3 --version", arguments: [], input: "").output == python.output)
        #expect(prompts.values.count == 5)
    }
}

@Test func unavailableApprovalCannotLaunchOrCreateAnythingInConfirmMode() throws {
    try withWorkspace(access: ToolAccess(mode: .confirm)) { ws in
        try Data("print(1)".utf8).write(to: ws.root.appendingPathComponent("main.swift"))
        #expect(throws: PermissionDenied.self) { try ws.write("new/child", content: "data") }
        #expect(throws: PermissionDenied.self) { try ws.utility("ln", arguments: ["-s", "main.swift", "link"], input: "") }
        #expect(throws: PermissionDenied.self) { try ws.utility("mkdir", arguments: ["dir"], input: "") }
        #expect(throws: PermissionDenied.self) { try ws.utility("cat", arguments: ["main.swift"], input: "") }
        #expect(throws: PermissionDenied.self) { try ws.utility("swift", arguments: ["--version"], input: "") }
        #expect(throws: PermissionDenied.self) { try ws.build() }
        #expect(throws: PermissionDenied.self) { try ws.buildProject("python3", arguments: ["--version"]) }
        let files = try FileManager.default.contentsOfDirectory(atPath: ws.root.path)
        #expect(Set(files) == [".qwen-agent", "main.swift"])
        #expect(try !ws.journal.exists("program"))
        #expect(!ws.lastRunPassed)
    }
}

@Test func budgetRejectsLargeInputsBeforeReadingOrCopyingTheirContents() throws {
    try withWorkspace { ws in
        let path = ws.root.appendingPathComponent("large.dat")
        let descriptor = open(path.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        try #require(descriptor >= 0)
        defer { close(descriptor) }
        try #require(ftruncate(descriptor, WorkspacePaths.maximumSnapshotBytes + 1) == 0)
        #expect(throws: EngineError.self) { try ws.buildProject("python3", arguments: ["--version"]) }
        #expect(throws: EngineError.self) { try ws.read("large.dat") }
        #expect(try ws.journal.text(".gitignore") == "*\n")
        let budget = FileBudget(bytes: 5)
        try budget.consume(4)
        #expect(throws: EngineError.self) { try budget.consume(2) }
    }
}

@Test func automaticEditingStillProtectsTruncationAndPartialReplacements() throws {
    let prompts = Prompts()
    try withWorkspace(access: prompts.access(.workspace)) { ws in
        let entry = ws.root.appendingPathComponent("prior.txt")
        try Data("a\nb\n".utf8).write(to: entry)
        let call = ToolCall(name: "read_file", arguments: ["path": "prior.txt", "start_line":"1", "end_line":"1"])
        _ = try AgentTools.execute(call, in: ws)
        _ = try ws.edit("prior.txt", old: "a", new: "c")
        #expect(prompts.values.isEmpty)
        try ws.write("prior.txt", content: "d")
        try ws.write("prior.txt", content: "e")
        #expect(prompts.values.count == 1)
        try ws.write("prior.txt", content: "")
        #expect(prompts.values.count == 2)
        try FileManager.default.removeItem(at: entry)
        #expect(throws: EngineError.self) { try ws.write("prior.txt", content: "unexpected") }
        #expect(try !ws.sources.exists("prior.txt"))
    }
}

@Test func deletingAFormerSourceCountsOnlyAfterRebuildAndSuccessfulCheck() throws {
    try withWorkspace(access: ToolAccess { $0.respond(.allowOnce) }) { ws in
        try Data("print('ok')".utf8).write(to: ws.root.appendingPathComponent("main.py"))
        try Data("old".utf8).write(to: ws.root.appendingPathComponent("old.py"))
        _ = try ws.read("old.py")
        _ = try ws.relocate("old.py", to: nil)
        #expect(!ws.hasBuiltChanges)
        let built = try ws.buildProject("python3", arguments: ["-m", "py_compile", "main.py"])
        try #require(built.status == 0)
        #expect(ws.hasBuiltChanges && !ws.lastRunPassed)
        let result = try ws.run(["main.py"], stdin: "", command: "python3")
        #expect(result.output == "ok\n" && ws.lastRunPassed)
        #expect(try ws.verified())
        #expect(try ws.changes(nil) == "D old.py")
    }
}
