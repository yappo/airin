import Foundation
import Testing
@testable import QwenEngine

private let model = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QWEN_TOKENIZER_DIR"] ?? ".models/Qwen4-35B-A3B-oQ4e-mtp")
private func tool(_ tokenizer: QwenTokenizer, _ name: String, _ args: [(String, String)] = []) throws -> [Int] {
    let parameters = args.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
    return try [tokenizer.special("<tool_call>")] + tokenizer.encode("\n<function=\(name)>\n" + parameters + "</function>\n") +
        [tokenizer.special("</tool_call>")]
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func readOnlyConversationRequiresEvidenceAndCannotCallHiddenTools() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess(mode: .readOnly)) { ws in
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let prompt = try tokenizer.toolInstructions(effort: "off", access: ws.access)
        let text = tokenizer.decode(prompt)
        #expect(!text.contains("write_file") && !text.contains("run_program") && !text.contains("ask_user"))
        #expect(text.contains("read_file"))
        var events = [AgentEvent]()
        _ = try turns.consume(tokenizer.encode("結果")) { events.append($0) }
        #expect(events.last?.operation == "verification")
        _ = try turns.consume(tool(tokenizer, "write_file", [("path", "bad"), ("content", "no")])) { events.append($0) }
        #expect(events.last?.operation == "tool_error")
        #expect(try ws.files().isEmpty)
        _ = try turns.consume(tool(tokenizer, "list_files")) { events.append($0) }
        let final = try turns.consume(tokenizer.encode("ファイルは見つかりません。")) { events.append($0) }
        guard case .finished = final else { Issue.record("Expected a read-only conclusion"); return }
        #expect(!ws.lastRunPassed)
        #expect(events.last?.operation == "complete")
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func verificationRequiresACommandAndReportsItsFailureWithoutDemandingEdits() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess(mode: .verify)) { ws in
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        _ = try ws.sessionRequest("テストしてください。")
        let source = "print('error 841')\nraise SystemExit(7)\n"
        try Data(source.utf8).write(to: ws.root.appendingPathComponent("test.py"))
        let prompt = tokenizer.decode(try tokenizer.toolInstructions(effort: "off", access: ws.access))
        #expect(!prompt.contains("write_file") && !prompt.contains("run_command") && !prompt.contains("edit_file"))
        #expect(prompt.contains("run_program") && prompt.contains("read_log"))
        let build = try tool(tokenizer, "build", [("command","python3"), ("arguments", #"["test.py"]"#)])
        let forbidden = try tool(tokenizer, "run_command", [("command","mkdir"), ("arguments", #"["dir"]"#)])
        let answer = tokenizer.encode("テストを実行しました。")
        var events = [AgentEvent]()
        _ = try turns.consume(build + forbidden) { events.append($0) }
        #expect(events.map(\.operation) == ["tool_error"])
        #expect(ws.checks.summary == nil)
        _ = try turns.consume(tool(tokenizer, "read_file", [("path","test.py")])) { _ in }
        _ = try turns.consume(answer) { events.append($0) }
        #expect(events.last?.operation == "verification")
        #expect(events.last?.message.contains("isolated copy") == true)
        _ = try turns.consume(build) { events.append($0) }
        let failure = try #require(events.last)
        #expect(!failure.success && failure.message.contains("error 841"))
        #expect(!ws.hasBuiltChanges)
        let final = try turns.consume(answer) { events.append($0) }
        guard case let .finished(report) = final else { Issue.record("Failure was not reportable"); return }
        #expect(report.contains("exited with 7"))
        #expect(report.contains("Builds: 1. Program runs: 0"))
        #expect(try !ws.sources.exists("dir"))
        #expect(try ws.read("test.py") == source)
        #expect(!FileManager.default.fileExists(atPath: ws.root.appendingPathComponent(".qwen-agent").path))
        try ws.appendInstruction("もう一度確認してください。")
        #expect(try ws.recoveryRequest().contains("without editing"))
        #expect(ws.checks.summary == nil)
        _ = try turns.consume(answer) { events.append($0) }
        #expect(events.last?.operation == "verification")
        // A missing tool is a reportable blocker. A fabricated success or a
        // different command should not be required to end this request.
        let missing = try tool(tokenizer, "build", [("command", "absent-verifier-" + UUID().uuidString)])
        _ = try turns.consume(missing) { events.append($0) }
        #expect(events.last?.operation == "tool_error")
        let reply = try turns.consume(tokenizer.encode("指定のコマンドが見つかりません。")) { events.append($0) }
        guard case let .finished(report) = reply else { Issue.record("Failed to report a missing command"); return }
        #expect(report.contains("No build or test results available"))
        #expect(!report.contains("回実行しました"))
        #expect(events.last?.comparison != nil)
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func verificationAcceptsObservedDifferencesWithoutRequestingMoreRuns() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess(mode: .verify)) { ws in
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        _ = try ws.sessionRequest("LF と CRLF でそれぞれ一度実行して、出力を報告してください。")
        let source = "import sys\nprint(sys.stdin.buffer.read().hex())\n"
        try Data(source.utf8).write(to: ws.root.appendingPathComponent("probe.py"))
        let prompt = tokenizer.decode(try tokenizer.toolInstructions(effort: "off", access: ws.access))
        #expect(prompt.contains("repetition counts"))
        var events = [AgentEvent]()
        let build = try tool(tokenizer, "build", [("command","python3"), ("arguments", #"["-m","py_compile","probe.py"]"#)])
        for ending in ["lf", "crlf"] {
            let ambiguous = try tool(tokenizer, "run_program", [("command","python3"), ("arguments", #"["probe.py"]"#),
                                                               ("stdin", "x"), ("line_ending", ending)])
            var rejected = [AgentEvent]()
            _ = try turns.consume(build + ambiguous) { rejected.append($0) }
            #expect(rejected.map(\.operation) == ["tool_error"])
            #expect(rejected.last?.message.contains("final_" + ending) == true)
            #expect(ws.checks.summary == nil && ws.comparisons.runSummary == nil)
            for text in ["a\n", "a\r", "a\r\nb"] {
                try AgentTools.validate(ToolCall(name: "run_program", arguments: ["stdin":text,"line_ending":ending]), access: ws.access)
            }
        }
        try AgentTools.validate(ToolCall(name: "run_program", arguments: ["stdin":"x","line_ending":"as_is"]), access: ws.access)
        _ = try turns.consume(build) { events.append($0) }
        try #require(events.last?.success == true)
        for ending in ["final_lf", "final_crlf"] {
            let run = try tool(tokenizer, "run_program", [("command","python3"), ("arguments", #"["probe.py"]"#),
                                                         ("stdin", "x"), ("line_ending", ending)])
            let result = try turns.consume(run) { events.append($0) }
            guard case .next(let tokens) = result else { Issue.record("Missing result"); return }
            let feedback = tokenizer.decode(tokens)
            #expect(!feedback.contains("boundary inputs") && !feedback.contains("retest"))
            if ending == "final_crlf" {
                #expect(feedback.contains(#"stdout: "780a\n" → "780d0a\n""#))
                #expect(feedback.contains("Stay within the requested checks"))
            }
        }
        let report = try turns.consume(tokenizer.encode("LF では 780a、CRLF では 780d0a でした。")) { events.append($0) }
        guard case .finished(let reply) = report else { Issue.record("Unnecessary extra review"); return }
        #expect(reply.contains("LF: 1, CRLF: 1"))
        #expect(reply.contains("Output varied"))
        #expect(events.last?.runDetails?.count == 2)
        #expect(events.map(\.operation) == ["start", "build", "start", "run_program", "start", "run_program", "complete"])
        #expect(try ws.files() == ["probe.py"])
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func deniedOrIncompleteToolBatchCannotRunLaterOperations() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess(mode: .confirm) { request in request.respond(.deny) }) { ws in
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let first = try tool(tokenizer, "write_file", [("path","x"), ("content","new")])
        let second = try tool(tokenizer, "write_file", [("path","y"), ("content","new")])
        var events = [AgentEvent]()
        _ = try turns.consume(first + second.dropLast()) { events.append($0) }
        #expect(events.map(\.operation) == ["tool_error"])
        for invalid in [try tool(tokenizer, "read_file", [("path", ".env")]),
                        try tool(tokenizer, "read_file", [("path", "x"), ("start_line", "0")]),
                        try tool(tokenizer, "run_program", [("expected_exit", "-1")]),
                        try tool(tokenizer, "run_program", [("line_ending", "unknown")]),
                        try tool(tokenizer, "read_log", [("stream", "unavailable")]),
                        try tool(tokenizer, "build", [("arguments", "[false]")])] {
            events.removeAll()
            _ = try turns.consume(first + invalid) { events.append($0) }
            #expect(events.map(\.operation) == ["tool_error"])
        }
        events.removeAll()
        #expect(throws: PermissionDenied.self) {
            try turns.consume(first + second) { events.append($0) }
        }
        #expect(events.map(\.operation) == ["start", "denied"])
        #expect(events.first?.callID == events.last?.callID)
        #expect(events.last?.permission == "denied")
        #expect(try ws.files().isEmpty)
        let journal = try ws.journal.text("events.jsonl")
        #expect(journal.contains("denied"))
        #expect(!journal.contains("write_file y"))
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func unattendedProtectedPathsAreUnavailableBeforeAnyBatchChanges() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess(mode: .workspace)) { ws in
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let first = try tool(tokenizer, "write_file", [("path","sample.txt"), ("content","test")])
        for hidden in [try tool(tokenizer, "write_file", [("path","data/.hidden"), ("content","test")]),
                       try tool(tokenizer, "run_command", [("command","mkdir"), ("arguments", #"["-p","data/.hidden"]"#)]),
                       try tool(tokenizer, "run_command", [("command","ln"), ("arguments", #"["-s","sample.txt",".hidden"]"#)])] {
            var events = [AgentEvent]()
            _ = try turns.consume(first + hidden) { events.append($0) }
            #expect(events.map(\.operation) == ["tool_error"])
            #expect(events.first?.message.contains("create_fixture") == true)
        }
        #expect(try ws.files().isEmpty)
        #expect(try !ws.sources.exists("data"))
        #expect(throws: PermissionDenied.self) { try ws.write("data/.hidden", content: "test") }
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func clarificationIsABarrierAndSurvivesContextRefreshWithThePlan() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace(access: ToolAccess { request in request.respond(.answer("分です")) }) { ws in
        _ = try ws.sessionRequest("時間を表示する CLI")
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let plan = try tool(tokenizer, "update_plan", [("plan","単位を確認して実装する")])
        let question = try tool(tokenizer, "ask_user", [("question","表示する単位は？")])
        let stale = try tool(tokenizer, "write_file", [("path","seconds.txt"), ("content","seconds")])
        let reply = try turns.consume(plan + question + stale) { _ in }
        guard case let .next(tokens) = reply else { Issue.record("Missing user response"); return }
        #expect(tokenizer.decode(tokens).contains("分です"))
        #expect(try !ws.sources.exists("seconds.txt"))
        for _ in 0..<30 { try ws.record(AgentEvent(operation: "list_files", message: "", success: true)) }
        let recovered = try ws.recoveryRequest()
        #expect(recovered.contains("単位を確認して実装する"))
        #expect(recovered.contains("表示する単位は？"))
        #expect(recovered.contains("分です"))
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func differentOutputAcrossInputFormatsGetsOneReviewWithoutAutomaticExecution() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace { ws in
        try ws.write("size.py", content: "import sys\nprint(len(sys.stdin.buffer.read()))\n")
        let build = try ws.buildProject("python3", arguments: ["-m", "py_compile", "size.py"])
        try #require(build.status == 0)
        #expect(try ws.run(["size.py"], stdin: "xyz", command: "python3").output == "3\n")
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let test = try tool(tokenizer, "run_program", [("arguments", #"["size.py"]"#), ("stdin","xyz"), ("line_ending","final_crlf")])
        let later = try tool(tokenizer, "write_file", [("path","stale"), ("content","unreviewed")])
        var events = [AgentEvent]()
        let result = try turns.consume(test + later) { events.append($0) }
        guard case let .next(response) = result else { Issue.record("Missing results"); return }
        #expect(events.last?.success == true)
        #expect(events.last?.comparison?.contains(#"stdout: "3\n" → "5\n""#) == true)
        #expect(tokenizer.decode(response).contains("differed only in line endings"))
        #expect(try !ws.sources.exists("stale"))
        let answer = tokenizer.encode("バイト数を数えました。")
        _ = try turns.consume(answer) { events.append($0) }
        #expect(events.last?.operation == "verification")
        let finish = try turns.consume(tokenizer.encode("バイト数は改行なしで3、CRLFを含めると5です。")) { events.append($0) }
        guard case let .finished(reported) = finish else { Issue.record("Review repeated"); return }
        #expect(events.map(\.operation) == ["start","run_program","verification","complete"])
        let done = try #require(events.last)
        #expect(!done.message.contains("Verification Log"))
        #expect(done.comparison?.contains(#"Standard output (No trailing newline → CRLF) "3\n" → "5\n""#) == true)
        #expect(done.executionSummary?.contains("CRLF: 1") == true)
        #expect(done.executionSummary?.contains("No trailing newline: 1") == true)
        #expect(done.runDetails?.count == 2)
        #expect(done.runDetails?.last?.contains(#"Standard input: "xyz\r\n""#) == true)
        #expect(done.runDetails?.last?.contains(#"Standard output: "5\n""#) == true)
        #expect(reported == done.reportedText)
        #expect(reported.contains("Verification Log"))
        #expect(!reported.contains("xyz"))
        let saved = try JSONDecoder().decode(AgentEvent.self, from: JSONEncoder().encode(done))
        #expect(saved.reportedText == reported)
        #expect(saved.runDetails == done.runDetails)
        _ = try ws.buildProject("python3", arguments: ["-m", "py_compile", "size.py"])
        #expect(ws.comparisons.runSummary == nil && ws.comparisons.runDetails.isEmpty)
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: model.appendingPathComponent("tiktoken.model").path)))
func completionRequiresNormalAndLatestRunOnSameBuildAndRunner() throws {
    let tokenizer = try QwenTokenizer(directory: model)
    try withWorkspace { ws in
        try ws.write("app.py", content: "import sys\nsys.exit(2 if len(sys.argv) > 1 else 0)\n")
        try #require(try ws.buildProject("python3", arguments: ["-m", "py_compile", "app.py"]).status == 0)
        let turns = ToolTurns(tokenizer: tokenizer, effort: "off", ws: ws)
        let summary = tokenizer.encode("確認しました。")
        var events = [AgentEvent]()
        func attempt() throws -> TurnResult {
            try turns.consume(summary) { events.append($0) }
        }
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2, command: "python3")
        _ = try attempt()
        #expect(events.last?.message.contains("already built") == true)
        _ = try ws.run(["app.py"], stdin: "")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2, expectedStderr: "missing")
        _ = try attempt()
        #expect(events.last?.operation == "verification")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2, expectedStderr: "")
        #expect(ws.lastRunPassed)
        _ = try ws.run([], stdin: "", expectedExit: 1, command: "false")
        #expect(!ws.lastRunPassed)
        _ = try ws.run(["app.py"], stdin: "", command: "python3")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2)
        try ws.appendInstruction("もう一度確認してください。")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2)
        #expect(!ws.lastRunPassed)
        _ = try ws.run(["app.py"], stdin: "")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2, expectedStderr: "bad")
        _ = try ws.run(["app.py", "bad"], stdin: "", expectedExit: 2, expectedStderr: "")
        guard case .finished = try attempt() else { Issue.record("Corrected check did not finish"); return }
        #expect(events.map(\.operation) == ["verification", "verification", "complete"])
    }
}

@Test func toolSchemasAreValidAndMatchModes() throws {
    let interactive = ToolAccess { _ in }
    #expect(AgentTools.system.contains("No interactive approval"))
    #expect(!AgentTools.system(for: interactive).contains("No interactive approval"))
    #expect(AgentTools.system(for: ToolAccess(mode: .confirm)).contains("All writes and executions require approval"))
    #expect(AgentTools.system(for: ToolAccess(mode: .workspace)).contains("Edits to previously read files are allowed"))
    let definitions = AgentTools.definitions(for: interactive)
    #expect(definitions.count == 18)
    #expect(definitions.count == Set(definitions.map(\.name)).count)
    for definition in definitions {
        let schema = try #require(try JSONSerialization.jsonObject(with: Data(definition.schema.utf8)) as? [String: Any])
        let function = try #require(schema["function"] as? [String: Any])
        #expect(function["name"] as? String == definition.name)
        let parameters = try #require(function["parameters"] as? [String: Any])
        let properties = try #require(parameters["properties"] as? [String: Any])
        #expect(Set(properties.keys) == Set(definition.parameters.map(\.0)))
        let required = try #require(parameters["required"] as? [String])
        #expect(Set(required) == Set(properties.keys).subtracting(definition.optional))
    }
    let absent = Set(definitions.map(\.name)).subtracting(AgentTools.definitions.map(\.name))
    #expect(absent == ["ask_user", "git_status", "git_diff", "move_file", "delete_file"])
    for tool in absent {
        #expect(throws: EngineError.self) {
            try AgentTools.validate(ToolCall(name: tool, arguments: [:]), access: ToolAccess(mode: .workspace))
        }
    }
}
