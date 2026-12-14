import Darwin
import Foundation
import Testing
@testable import QwenEngine

@Test func privateFilesAreOmittedFromSearchUtilitiesAndProjectCopies() throws {
    try withWorkspace { ws in
        let names = [".env", ".ENV.local", ".ssh/config", ".git/config", "nested/.aws/credentials", "secret.pem", ".npmrc"]
        let manager = FileManager.default
        for name in names {
            let file = ws.root.appendingPathComponent(name)
            try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("secret-fixture".utf8).write(to: file)
            #expect(throws: EngineError.self) { try ws.read(name) }
            #expect(throws: EngineError.self) { try ws.write(name, content: "invalid") }
        }
        try ws.write("src/通常.txt", content: "public-fixture")
        #expect(try ws.files() == ["src/通常.txt"])
        #expect(try ws.find(["query":"secret-fixture"]).isEmpty)
        let cat = try ws.utility("cat", arguments: [".env"], input: "")
        #expect(cat.status != 0 && !cat.output.contains("secret-fixture"))
        let other = try ws.utility("cat", arguments: [ws.root.path + "/.env"], input: "")
        #expect(other.status != 0 && !other.output.contains("secret-fixture"))
        let sorted = try ws.utility("sort", arguments: ["-o", "src/通常.txt"], input: "write")
        #expect(sorted.status != 0)
        #expect(try ws.read("src/通常.txt") == "public-fixture")
        let script = #"""
        import os, sys, socket
        for name in sys.argv[1:]:
            try:
                f = open(name, 'rb')
            except OSError:
                pass
            else:
                sys.exit(10)
        assert os.getenv("SSH_AUTH_SOCK") is None
        assert os.getenv("USER") is None
        try:
            sock = socket.socket()
            sock.bind(("127.0.0.1",0))
        except PermissionError:
            print("isolated")
        else:
            sys.exit(11)
        """#
        try ws.write("check.py", content: script)
        let args = ["check.py"] + names + [ws.root.path + "/.env", ws.state.path + "/session.lock"]
        let build = try ws.buildProject("python3", arguments: args)
        try #require(build.status == 0, "\(build.output)")
        let run = try ws.run(args, stdin: "", command: "python3")
        #expect(run.status == 0 && run.output == "isolated\n", "\(run.output)")
    }
}

@Test func swiftProgramHasPrivatePersistentFixturesAndCannotEditSources() throws {
    try withWorkspace { ws in
        let code = #"""
        import Foundation
        let file = URL(fileURLWithPath: "保存.txt")
        if let previous = try? String(contentsOf: file, encoding: .utf8) { print(previous) }
        try "残る".write(to: file, atomically: true, encoding: .utf8)
        try "copy".write(toFile: "main.swift", atomically: true, encoding: .utf8)
        do {
            try "outside".write(toFile: CommandLine.arguments[1], atomically: false, encoding: .utf8)
            exit(3)
        } catch { print("ok") }
        """#
        try ws.write("main.swift", content: code)
        let build = try ws.build()
        try #require(build.status == 0, "\(build.output)")
        let first = try ws.run([ws.root.path + "/main.swift"], stdin: "")
        #expect(first.status == 0 && first.output == "ok\n", "\(first.output)")
        let second = try ws.run([ws.state.path + "/forbidden"], stdin: "")
        #expect(second.status == 0 && second.output == "残る\nok\n", "\(second.output)")
        #expect(try ws.read("main.swift") == code)
        #expect(try !ws.sources.exists("保存.txt"))
        #expect(try !ws.journal.exists("forbidden"))
        #expect(try ws.verified())
    }
}

@Test func hardLinksSpecialFilesAndSwappedParentsAreRejected() throws {
    try withWorkspace { ws in
        let target = ws.state.appendingPathComponent("other")
        try Data("private".utf8).write(to: target)
        let manager = FileManager.default
        try manager.linkItem(at: target, to: ws.root.appendingPathComponent("alias"))
        #expect(mkfifo(ws.root.appendingPathComponent("pipe").path, 0o600) == 0)
        for name in ["alias", "pipe"] {
            #expect(throws: EngineError.self) { try ws.read(name) }
            #expect(throws: EngineError.self) { try ws.write(name, content: "X") }
        }
        #expect(try ws.files().isEmpty)
    }
    try withWorkspace(access: ToolAccess(mode: .confirm) { request in
        let manager = FileManager.default
        do {
            let parent = request.workspace.appendingPathComponent("parent")
            try manager.moveItem(at: parent, to: request.workspace.appendingPathComponent("saved"))
            try manager.createSymbolicLink(at: parent, withDestinationURL: request.workspace.appendingPathComponent(".qwen-agent"))
        } catch { Issue.record(error) }
        request.respond(.allowOnce)
    }) { ws in
        try FileManager.default.createDirectory(at: ws.root.appendingPathComponent("parent"), withIntermediateDirectories: false)
        #expect(throws: EngineError.self) { try ws.write("parent/stolen", content: "no") }
        #expect(try !ws.journal.exists("stolen"))
    }
}

@Test func resumeDoesNotFollowSubstitutedJournalOrLock() throws {
    let manager = FileManager.default
    for name in ["request.txt", "instructions.txt", "events.jsonl", "session.lock", "program"] {
        let root = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try manager.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: root) }
        do {
            let ws = try CodingWorkspace(root: root, stop: StopToken())
            _ = try ws.sessionRequest("test")
        }
        let target = root.appendingPathComponent("target")
        try Data("untouched".utf8).write(to: target)
        let link = root.appendingPathComponent(".qwen-agent/" + name)
        if manager.fileExists(atPath: link.path) { try manager.removeItem(at: link) }
        try manager.createSymbolicLink(at: link, withDestinationURL: target)
        #expect(throws: EngineError.self) { try CodingWorkspace(root: root, stop: StopToken(), resume: true) }
        #expect(try String(contentsOf: target, encoding: .utf8) == "untouched")
    }
}

@Test func pathValidationAndTheFilesystemAgreeOnEverySlash() throws {
    try withWorkspace { ws in
        let mark = "\u{0301}"
        for name in ["../" + mark + "file", "/" + mark + "abs", ".git/" + mark + "config",
                     "safe/../" + mark + "x", ".qwen-agent/" + mark + "x", "a//" + mark + "b"] {
            #expect(throws: EngineError.self) { try WorkspacePaths.validate(name) }
            #expect(throws: EngineError.self) { try ws.read(name) }
        }
        #expect(throws: EngineError.self) { try ws.sources.exists("../" + mark + "unrelated") }
        #expect(throws: EngineError.self) {
            try ws.utility("ln", arguments: ["-s", "../" + mark + "outside", "link"], input: "")
        }
        let name = "src/一/二/" + mark + "合法.txt"
        try ws.write(name, content: "最初\r\n最後\r\n")
        #expect(try ws.read(name) == "最初\r\n最後\r\n")
        #expect(try ws.find(["path": "src/一/二", "pattern":"*.txt"]) == name)
        let patch = try ws.changes(name)
        #expect(patch.contains("@@ -0,0 +1,2 @@"))
        #expect(!patch.contains("No newline"))
    }
}

@Test func filteredSearchAndLogsSupportRetrievalBeyondPreviews() throws {
    try withWorkspace { ws in
        let values = (1...54).map { "match \($0)" }.joined(separator: "\n")
        try ws.write("a/記録.txt", content: values)
        try ws.write("a/note.md", content: values)
        try ws.write("b/記録.txt", content: values)
        func find(_ args: [String:String]) throws -> String {
            try AgentTools.execute(ToolCall(name: "search_files", arguments: args), in: ws).message
        }
        #expect(try find(["query":"match", "path":"a", "pattern":"*.txt"]).hasSuffix("offset=50"))
        let page = try find(["query":"match", "path":"a", "pattern":"*.txt", "offset":"50"])
        #expect(page.hasPrefix("a/記録.txt:51: match 51"))
        #expect(page.split(separator: "\n").count == 4)
        #expect(throws: EngineError.self) { try find(["query":"x", "path":".."]) }
        #expect(throws: EngineError.self) { try find(["query":"x", "path":"a/note.md"]) }
        #expect(throws: EngineError.self) { try find(["query":"x", "path":".qwen-agent"]) }
        #expect(throws: EngineError.self) { try find(["query":"x", "offset":"-1"]) }
        try ws.write("a/長文.log", content: String(repeating: String(repeating: "字", count: 300) + "\n", count: 55))
        var position = 0
        while position < 55 {
            let text = try find(["path":"a", "pattern":"*.log", "query":"字", "offset":String(position)])
            #expect(!ToolTurns.needsPreview(text))
            let results = text.split(separator: "\n").filter { $0.hasPrefix("a/長文.log:") }
            try #require(results.first?.hasPrefix("a/長文.log:\(position + 1):") == true)
            position += results.count
            if position < 55 { #expect(text.hasSuffix("offset=\(position)")) }
        }
        #expect(position == 55)
        let contents = String(repeating: "X", count: 7000) + "\n診断\n" + String(repeating: "Y", count: 7000)
        let output = try AgentTools.execute(ToolCall(name: "run_command", arguments: ["command":"cat", "stdin":contents]), in: ws)
        #expect(!output.message.contains("診断"))
        let line = try AgentTools.execute(ToolCall(name: "read_log", arguments: ["stream":"stdout", "start_line":"2", "end_line":"2"]), in: ws)
        #expect(line.message == "診断")
        for stream in ["../../any", "events.jsonl", "request.txt"] {
            #expect(throws: EngineError.self) { try AgentTools.execute(ToolCall(name: "read_log", arguments: ["stream":stream]), in: ws) }
        }
        #expect(throws: EngineError.self) { try ws.utility("cat", arguments: ["path\0suffix"], input: "") }
    }
}

@Test func installedLanguageDriversStillOperateOnIsolatedCopies() throws {
    let examples: [(String, String, String, [String], String, [String])] = [
        ("perl", "main.pl", "print qq(ok\\n);", ["-c", "main.pl"], "perl", ["main.pl"]),
        ("ruby", "main.rb", "puts 'ok'", ["-c", "main.rb"], "ruby", ["main.rb"]),
        ("go", "main.go", "package main\nfunc main() { print(\"ok\\n\") }\n",
            ["build", "-o", "program", "main.go"], "./program", [])
    ]
    for (driver, file, program, buildArgs, runner, runArgs) in examples {
        try withWorkspace { ws in
            guard (try? ProjectCommand.executable(driver, in: ws.root)) != nil else { return }
            try ws.write(file, content: program)
            let build = try ws.buildProject(driver, arguments: buildArgs)
            try #require(build.status == 0, "\(driver) \(build.output)")
            let run = try ws.run(runArgs, stdin: "", command: runner)
            #expect(run.status == 0 && run.output.contains("ok\n"), "\(driver) \(run.output)")
        }
    }
}

@Test func explicitRunnersKeepTestDataWithoutReplacingTheBuild() throws {
    try withWorkspace { ws in
        let program = #"""
        import os, pathlib, sys
        data = pathlib.Path("test.json")
        if sys.argv[1] == "write":
            data.write_text("42")
        elif sys.argv[1] == "change":
            pathlib.Path("main.py").write_text("print('wrong')")
        elif sys.argv[1] == "new":
            pathlib.Path("second").write_text("#!/bin/sh\necho wrong\n")
            os.chmod("second", 0o755)
        else:
            print(data.read_text() if data.exists() else "absent")
        """#
        try ws.write("main.py", content: program)
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "main.py"])
        try #require(build.status == 0)
        let inspect = ToolCall(name: "read_run_file", arguments: ["path": "test.json"])
        #expect(throws: EngineError.self) { try AgentTools.execute(inspect, in: ws) }
        #expect(try ws.run(["main.py", "write"], stdin: "", command: "python3").status == 0)
        #expect(try AgentTools.execute(inspect, in: ws).message == "42")
        #expect(throws: EngineError.self) { try ws.read("test.json") }
        #expect(try ws.run(["main.py", "read"], stdin: "").output == "42\n")
        #expect(try !ws.sources.exists("test.json"))
        let image = try #require(build.artifact)
        #expect(try !ws.journal.exists(image + "/test.json"))
        #expect(try ws.run(["main.py", "new"], stdin: "").status == 0)
        #expect(throws: EngineError.self) { try ws.run([], stdin: "", command: "./second") }
        #expect(try ws.run(["main.py", "change"], stdin: "").status == 0)
        #expect(throws: EngineError.self) { try ws.run(["main.py", "read"], stdin: "") }
        #expect(try ws.read("main.py") == program)
        #expect(try ws.journal.text(image + "/main.py") == program)
        _ = try ws.buildProject("python3", arguments: ["-m", "py_compile", "main.py"])
        #expect(throws: EngineError.self) { try AgentTools.execute(inspect, in: ws) }
        #expect(try ws.run(["main.py", "read"], stdin: "", command: "python3").output == "absent\n")
    }
}

@Test func disposableTestInputsStayInTheRunCopyAndAreDiscardedOnRebuild() throws {
    try withWorkspace { ws in
        let fixture = ToolCall(name: "create_fixture", arguments: ["path":"cases/sub/.hidden", "content":"雪\n"])
        #expect(throws: EngineError.self) { try AgentTools.execute(fixture, in: ws) }
        #expect(throws: EngineError.self) {
            try AgentTools.execute(ToolCall(name: "write_file", arguments: fixture.arguments), in: ws)
        }
        #expect(throws: PermissionDenied.self) { try ws.write("cases/sub/.hidden", content: "blocked") }
        try ws.write("probe.py", content: #"""
        import os, sys
        from pathlib import Path
        root = Path("cases")
        assert (root / "sub" / ".hidden").read_text() == "雪\n"
        assert (root / "empty").is_dir()
        link = root / "sub" / "parent"
        assert link.is_symlink() and link.resolve() == root.resolve()
        if len(sys.argv) > 1:
            link.unlink()
            os.symlink(".", link)
        print("ok")
        """#)
        let args = ["-m","py_compile","probe.py"]
        let build = try ws.buildProject("python3", arguments: args)
        try #require(build.status == 0)
        let created = try AgentTools.execute(fixture, in: ws)
        #expect(created.permission == "automatic" && created.success)
        #expect(try ws.readRunFile("cases/sub/.hidden") == "雪\n")
        #expect(throws: EngineError.self) { try AgentTools.execute(fixture, in: ws) }
        for bad in [["path":"probe.py"], ["path":"cases/.env"], ["path":"../out"], ["path":"cases/.git/config"],
                    ["path":"cases/escape", "kind":"symlink","target":"../../other"],
                    ["path":"cases/key", "kind":"symlink","target":"../.env"],
                    ["path":"cases/key", "kind":"symlink","target":"/tmp"],
                    ["path":"cases/name", "kind":"directory","content":"wrong"]] {
            #expect(throws: EngineError.self) { try ws.createFixture(TestFixture(bad)) }
        }
        try ws.createFixture(TestFixture(["path":"cases/empty","kind":"directory"]))
        try ws.createFixture(TestFixture(["path":"cases/sub/parent","kind":"symlink","target":".."]))
        let argv = ["probe.py"]
        #expect(try ws.run(argv, stdin: "", command:"python3").output == "ok\n")
        #expect(try ws.run(argv, stdin: "").output == "ok\n")
        #expect(try !ws.sources.exists("cases"))
        let image = try #require(build.artifact)
        #expect(try !ws.journal.exists(image + "/cases"))
        #expect(try ws.run(argv + ["retarget"], stdin: "").status == 0)
        #expect(throws: EngineError.self) { try ws.run(argv, stdin: "") }
        _ = try ws.buildProject("python3", arguments: args)
        #expect(throws: EngineError.self) { try ws.readRunFile("cases/sub/.hidden") }
        #expect(try ws.files() == ["probe.py"])
    }
}

@Test func runFileReadsDoNotFollowLinksOrAuthorizeWorkspaceChanges() throws {
    try withWorkspace(access: ToolAccess(mode: .workspace)) { ws in
        try Data("original".utf8).write(to: ws.root.appendingPathComponent("input"))
        try ws.write("generate.py", content: #"""
        import os, pathlib
        pathlib.Path("out.txt").write_text("line 1\nline 2\nline 3")
        pathlib.Path(".env").write_text("secret")
        os.symlink("out.txt", "link")
        pathlib.Path("data").write_text("multi")
        os.link("data", "another")
        """#)
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "generate.py"])
        try #require(build.status == 0)
        let run = try ws.run(["generate.py"], stdin: "", command: "python3")
        try #require(run.status == 0, "\(run.output)")
        #expect(try ws.readRunFile("input") == "original")
        #expect(throws: EngineError.self) { try ws.write("input", content: "overwritten") }
        for name in ["link", "data", "another", ".env", "../out.txt", ".qwen-agent/events.jsonl"] {
            #expect(throws: EngineError.self) { try ws.readRunFile(name) }
        }
        let inspect = ToolCall(name: "read_run_file", arguments: ["path": "out.txt", "start_line": "2", "end_line": "2"])
        #expect(try AgentTools.execute(inspect, in: ws).message == "line 2")
        try ws.write("next.txt", content: "new")
        #expect(throws: EngineError.self) { try AgentTools.execute(inspect, in: ws) }
        #expect(try ws.read("input") == "original")
    }
}

@Test func aLocalSwiftPackageBuildsAndRunsInsideTheHostSandbox() throws {
    try withWorkspace { ws in
        try Data("private".utf8).write(to: ws.root.appendingPathComponent(".env"))
        try ws.write("Package.swift", content: """
        // swift-tools-version: 5.9
        import PackageDescription
        import Foundation
        precondition((try? String(contentsOfFile: "\(ws.root.path)/.env", encoding: .utf8)) == nil)
        let package = Package(name: "Demo", targets: [.executableTarget(name: "Demo")])
        """)
        try ws.write("Sources/Demo/main.swift", content: "print(42)\n")
        #expect(throws: EngineError.self) { try ws.build() }
        let options = ProjectCommand.swiftPackageOptions
        let hint = ProjectCommand.buildHint("swift", arguments: ["build"], output: "sandbox_apply: Operation not permitted")
        #expect(hint?.contains(options.joined(separator: " ")) == true)
        #expect(ProjectCommand.buildHint("swift", arguments: ["build"], output: "unknown method") == nil)
        let built = try ws.buildProject("swift", arguments: ["build"] + options)
        try #require(built.status == 0, "\(built.output)")
        let result = try ws.run([], stdin: "", command: "./.build/debug/Demo")
        #expect(result.status == 0 && result.output == "42\n", "\(result.output)")
        #expect(try !ws.sources.exists(".build"))
        #expect(try ws.files() == ["Package.swift", "Sources/Demo/main.swift"])
    }
}

@Test func expectedOutputChecksBothUnmodifiedStreamsEvenBeyondThePreview() throws {
    try withWorkspace { ws in
        try ws.write("output.py", content: #"""
        import sys
        if len(sys.argv) > 1:
            sys.stderr.write('not found\n')
            sys.exit(2)
        sys.stdout.buffer.write(sys.stdin.buffer.read())
        """#)
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "output.py"])
        try #require(build.status == 0)
        func check(_ input: String, stdout: String, stderr: String = "", error: Bool = false) throws -> AgentEvent {
            try AgentTools.execute(ToolCall(name: "run_program", arguments: [
                "command": "python3", "arguments": error ? #"["output.py", "bad"]"# : #"["output.py"]"#,
                "stdin": input, "expected_stdout": stdout, "expected_stderr": stderr, "expected_exit": error ? "2" : "0"
            ]), in: ws)
        }
        let text = "若葉\r\n"
        let bad = try check(text, stdout: "若葉\n", stderr: "error")
        #expect(!bad.success && !ws.lastRunPassed)
        #expect(ws.lastProjectRunner == nil)
        #expect(bad.message.hasPrefix("exit 0 (output mismatch)"))
        #expect(bad.message.contains("stdout differs at byte offset 6"))
        #expect(bad.message.contains(#""one\ntwo\n""#))
        #expect(bad.message.contains("stderr differs at byte offset 0"))
        #expect(try ws.readLog("stdout", operation: "run_program") == text)
        let differentContent = try check("4\n", stdout: "5\n")
        #expect(!differentContent.success && differentContent.message.contains("stdout differs at byte offset 0"))
        #expect(!differentContent.message.contains("literal newlines"))
        let escaped = try check("4\n", stdout: #"4\n"#)
        #expect(!escaped.success && !ws.lastRunPassed)
        #expect(escaped.message.contains("literal newlines"))
        #expect(escaped.message.contains("<parameter=expected_stdout>\n\"4\\n\"\n</parameter>"))
        #expect(!differentContent.message.contains("<parameter=expected_stdout>"))
        let literal = try check(#"4\n"#, stdout: #"4\n"#)
        #expect(literal.success && !literal.message.contains("literal newlines"))
        let expected = "\"雪\"\\path\r\n"
        let unicode = try check(expected, stdout: #""雪"\path\r\n"#)
        #expect(!unicode.success)
        let start = try #require(unicode.message.range(of: "<parameter=expected_stdout>"))
        let end = try #require(unicode.message.range(of: "</parameter>"))
        let encoded = String(unicode.message[start.lowerBound..<end.upperBound])
        let corrected = try AgentTools.parse("<function=run_program>\n" + encoded + "\n</function>")
        let decoded = try #require(corrected.arguments["expected_stdout"])
        #expect(try check(expected, stdout: decoded).success)
        let missing = try check("4\n", stdout: "4")
        #expect(!missing.success && !ws.lastRunPassed && missing.message.contains("literal newlines"))
        #expect(!missing.message.contains("<parameter=expected_stdout>"))
        #expect(try ws.readLog("stdout", operation: "run_program") == "4\n")
        let multi = try check("a\t5\n語\t3\n", stdout: #"a\t5\n語\t3\n"#)
        #expect(!multi.success && !ws.lastRunPassed)
        #expect(multi.message.contains("<parameter=expected_stdout>\n\"a\\t5\\n語\\t3\\n\"\n</parameter>"))
        #expect(try !check("a\t5\n語\t4\n", stdout: #"a\t5\n語\t3\n"#).message.contains("<parameter=expected_stdout>"))
        #expect(try !check("a\t5\nb", stdout: #"a\t5\\nb"#).message.contains("<parameter=expected_stdout>"))
        #expect(try check("4\n", stdout: "4\n").success)
        #expect(try check(text, stdout: text).success)
        #expect(ws.lastRunPassed)
        #expect(ws.lastProjectRunner == "python3")
        #expect(try check("", stdout: "", stderr: "not found\n", error: true).success)
        #expect(try !check("", stdout: "", error: true).success)
        #expect(!ws.lastRunPassed)
        #expect(try check("", stdout: "", stderr: "not found\n", error: true).success)
        #expect(ws.lastRunPassed)
        let edge = String(repeating: "a", count: 8000)
        let long = try check(edge + "b" + edge, stdout: edge + "c" + edge)
        #expect(!long.success && long.message.contains("stdout differs at byte offset 8000"))
        #expect(!ws.lastRunPassed)
        #expect(try check("", stdout: "", stderr: "not found\n", error: true).success)
        #expect(!ws.lastRunPassed)
        #expect(try !check("é", stdout: "e\u{301}").success)
        #expect(try check("", stdout: "").success)
        #expect(ws.lastRunPassed)
        try #require(try ws.buildProject("python3", arguments: ["-m", "py_compile", "output.py"]).status == 0)
        #expect(try check("", stdout: "", stderr: "not found\n", error: true).success)
        #expect(!ws.lastRunPassed)
    }
}

@Test func outputDifferencesShowWholeScalarsAndKeepExactByteOffsets() throws {
    try withWorkspace { ws in
        func difference(_ wanted: String, _ actual: Data) throws -> String {
            let name = UUID().uuidString + ".stderr.log"
            try ws.journal.write(name, data: actual)
            var result = ProcessResult(status: 0, output: "", logs: ["stderr": name])
            try result.check("stderr", expected: wanted, in: ws.journal)
            #expect(!result.matches(exit: 0))
            #expect(try ws.journal.read(name) == actual)
            return try #require(result.outputMismatches["stderr"])
        }

        let message = try difference("フォルダ\n", Data("フォルタ\u{3099}\n".utf8))
        #expect(message.contains("stderr differs at byte offset 10"))
        #expect(message.contains("From byte offset 9:"))
        #expect(message.contains("expected E3 83 80 0A, got E3 82 BF E3 82 99 0A"))
        #expect(!message.contains("\u{FFFD}"))
        let tail = String(repeating: "語", count: 40)
        let emoji = try difference("a🦊" + tail, Data(("a🦋" + tail).utf8))
        #expect(emoji.contains("byte offset 4") && emoji.contains("From byte offset 1:"))
        #expect(emoji.contains("🦊") && emoji.contains("🦋") && !emoji.contains("\u{FFFD}"))
        let binary = try difference("abc", Data([0x61, 0xff, 0x62]))
        #expect(binary.contains("got hex FF 62"))
        for limit in [80, 160, 240] {
            for width in 1...3 {
                let prefix = String(repeating: "a", count: limit - width)
                let data = Data(("x" + prefix + "🦊").utf8).dropFirst()
                #expect(ToolPreview.prefix(data, limit: limit) == Data(prefix.utf8))
            }
        }
    }
}

@Test func runEvidenceReflectsOnlyTheCommandsAndInputsActuallyObserved() throws {
    try withWorkspace { ws in
        try ws.write("echo.py", content: "import sys\nsys.stdout.buffer.write(sys.stdin.buffer.read())\n")
        try #require(try ws.buildProject("python3", arguments: ["-m", "py_compile", "echo.py"]).status == 0)
        _ = try ws.run(["echo.py"], stdin: "日本語\n", command: "python3", expectedStdout: "日本語")
        _ = try ws.run(["echo.py"], stdin: "日本語\n", command: "python3", expectedStdout: "日本語\n")
        _ = try ws.run(["echo.py"], stdin: "", command: "python3")
        let summary = try #require(ws.comparisons.runSummary)
        #expect(summary.contains("Program runs on this copy: 3"))
        #expect(summary.contains("of 2 runs with expected output"))
        #expect(summary.contains("matched in 1"))
        #expect(summary.contains("LF: 2, CRLF: 0"))
        #expect(summary.contains("No input: 1"))
        #expect(ws.comparisons.runDetails.first?.contains("Output mismatch") == true)
        for i in 4...14 {
            _ = try ws.run(["echo.py", "\(i)"], stdin: "行\u{202E}末\n" + String(repeating: "A", count: 400), command: "python3")
        }
        #expect(ws.comparisons.runSummary?.contains("Program runs on this copy: 14") == true)
        #expect(ws.comparisons.runDetails.count == 12)
        #expect(ws.comparisons.runDetails.first?.hasPrefix("3. ") == true)
        let last = try #require(ws.comparisons.runDetails.last)
        #expect(!last.contains("\u{202E}"))
        #expect(last.contains(#"14. ["python3","echo.py","14"]"#))
        #expect(last.contains("… ("))
        #expect(!last.contains(String(repeating: "A", count: 170)))
        try ws.write("note", content: "source changed")
        #expect(ws.comparisons.runDetails.isEmpty && ws.comparisons.runSummary == nil)
    }
}

@Test func comparisonsSeparateArgumentsTextExpectedStreamsAndBuilds() throws {
    try withWorkspace { ws in
        try ws.write("echo.py", content: "import sys\nsys.stderr.buffer.write(sys.stdin.buffer.read())\n")
        let buildArgs = ["-m", "py_compile", "echo.py"]
        let build = try ws.buildProject("python3", arguments: buildArgs)
        try #require(build.status == 0)
        let args = ["echo.py"]
        #expect(try ws.run(args, stdin: "a", command: "python3").comparison == nil)
        #expect(try ws.run(args + ["other"], stdin: "a\n").comparison == nil)
        #expect(try ws.run(args, stdin: "a \n").comparison == nil)
        #expect(try ws.run(args, stdin: "a\n\n").comparison == nil)
        let check = try ws.run(args, stdin: "a\r\n", expectedStdout: "")
        #expect(check.comparison?.contains("stderr:") == true)
        #expect(check.comparison?.contains("stdout:") == false)
        #expect(try ws.run(args, stdin: "a\r\n", expectedStdout: "").comparison == nil)
        #expect(ws.comparisons.takeReview() != nil)
        #expect(ws.comparisons.takeReview() == nil)
        #expect(ws.comparisons.notice?.contains("Standard error") == true)
        #expect(try ws.run(args, stdin: "a\n", expectedStderr: "a\n").comparison == nil)
        #expect(ws.comparisons.notice != nil)
        #expect(try ws.run(args, stdin: "a\r\n", expectedStderr: "a\r\n").comparison == nil)
        #expect(ws.comparisons.notice == nil)
        #expect(try ws.run(args, stdin: "a").comparison != nil)
        #expect(try ws.run(args, stdin: "a", expectedStderr: "a").comparison == nil)
        #expect(ws.comparisons.takeReview() == nil)
        #expect(try ws.run(args, stdin: "a\n").comparison != nil)
        _ = try ws.buildProject("python3", arguments: buildArgs)
        #expect(ws.comparisons.takeReview() == nil)
        #expect(ws.comparisons.notice == nil)
        #expect(try ws.run(args, stdin: "a", command: "python3").comparison == nil)
    }
}

@Test func completionNoticesRequireAnExactRecheckOfEachStream() throws {
    try withWorkspace { ws in
        try ws.write("copy.py", content: "import sys\nsys.stdout.buffer.write(sys.stdin.buffer.read())")
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "copy.py"])
        try #require(build.status == 0)
        let args = ["copy.py"]
        let failed = try ws.run(args, stdin: "x", command: "python3", expectedStdout: "y", expectedStderr: "e")
        #expect(failed.outputMismatches.count == 2)
        #expect(ws.comparisons.notice?.contains("Unresolved output mismatches: 2") == true)
        _ = try ws.run(args, stdin: "x", command: "python3")
        #expect(ws.lastRunPassed && ws.comparisons.notice?.contains("Unresolved output mismatches: 2") == true)
        try ws.createFixture(TestFixture(["path": "more-data.txt", "content": "別のテスト"]))
        #expect(ws.comparisons.notice?.contains("Unresolved output mismatches: 2") == true)
        #expect(try ws.run(args, stdin: "x\n").comparison == nil)
        _ = try ws.run(args + ["other"], stdin: "x", expectedStdout: "x", expectedStderr: "")
        _ = try ws.run(args, stdin: "z", expectedStdout: "z", expectedStderr: "")
        #expect(ws.comparisons.notice?.contains("Unresolved output mismatches: 2") == true)
        _ = try ws.run(args, stdin: "x", expectedStdout: "x")
        #expect(ws.comparisons.notice?.contains("Unresolved output mismatches: 1") == true)
        _ = try ws.run(args, stdin: "x", expectedStderr: "")
        #expect(ws.comparisons.notice == nil)
    }
}

@Test func outputLimitsAndSignalsCannotSatisfyAnExpectedExitCode() throws {
    try withWorkspace { ws in
        try ws.write("check.py", content: """
        import signal, sys
        if sys.argv[1] == 'output':
            sys.stdout.write('x' * 2300000)
            sys.stderr.write('y' * 2300000)
        elif sys.argv[1] == 'signal':
            signal.raise_signal(signal.SIGTERM)
        """)
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "check.py"])
        try #require(build.status == 0)
        #expect(try ws.run(["check.py", "ok"], stdin: "", command: "python3").status == 0)
        #expect(ws.lastRunPassed)
        let signalled = try ws.run(["check.py", "signal"], stdin: "", expectedExit: SIGTERM)
        #expect(signalled.status == -1 && signalled.output.contains("Terminated by signal"))
        #expect(!ws.lastRunPassed)
        let excess = try ws.run(["check.py", "output"], stdin: "")
        #expect(excess.status == -1 && excess.output.contains("output limit"))
        #expect(excess.output.utf8.count < 25_000)
        #expect(!ws.lastRunPassed)
    }
}

@Test func cancellingACommandStopsItsProcessGroup() throws {
    try withWorkspace { ws in
        let program = #"""
        import subprocess, sys, time, os
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        print(os.getpid(), child.pid, flush=True)
        open("children.ready", "w").close()
        time.sleep(20)
        """#
        try ws.write("wait.py", content: program)
        let temp = ws.temp, stop = ws.stop
        // Other synchronous tests may occupy the shared dispatch pool.
        // Start an independent observer before launching this command and
        // require that it actually saw the parent and child running.
        let watching = DispatchSemaphore(value: 0), observed = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            let fm = FileManager.default
            watching.signal()
            let deadline = ContinuousClock.now.advanced(by: .seconds(15))
            while ContinuousClock.now < deadline {
                if let paths = try? fm.subpathsOfDirectory(atPath: temp.path),
                   paths.contains(where: { $0.hasSuffix("/children.ready") }) {
                    observed.signal()
                    break
                }
                Thread.sleep(forTimeInterval: 0.01)
            }
            stop.cancel()
        }
        try #require(watching.wait(timeout: .now() + 5) == .success)
        #expect(throws: CancellationError.self) { try ws.buildProject("python3", arguments: ["wait.py"]) }
        try #require(observed.wait(timeout: .now()) == .success)
        let logs = try FileManager.default.contentsOfDirectory(atPath: ws.state.path)
        let entry = try #require(logs.first { $0.hasSuffix(".stdout.log") })
        let pids = try ws.journal.text(entry).split(whereSeparator: \.isWhitespace).compactMap { Int32($0) }
        try #require(pids.count == 2)
        for pid in pids {
            for _ in 0..<100 where kill(pid, 0) == 0 { Thread.sleep(forTimeInterval: 0.01) }
            #expect(kill(pid, 0) != 0 && errno == ESRCH)
        }
    }
}
