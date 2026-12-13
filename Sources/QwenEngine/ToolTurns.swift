import Foundation

enum TurnResult { case finished(String), next([Int]) }

struct ToolTurns {
    let tokenizer: QwenTokenizer
    let effort: String
    let ws: CodingWorkspace

    static let previewBytes = 12_000
    static let previewCharacters = 6_000
    static func needsPreview(_ text: String) -> Bool { text.utf8.count > previewBytes || text.count > previewCharacters }

    private func toolText(_ text: String) -> String {
        guard Self.needsPreview(text) else { return text }
        let data = text.utf8
        let head = String(decoding: data.prefix(Self.previewBytes / 2), as: UTF8.self)
        let tail = String(decoding: data.suffix(Self.previewBytes / 2), as: UTF8.self)
        return String(head.prefix(Self.previewCharacters / 2)) + "\n… (omitted, request a smaller range) …\n" + String(tail.suffix(Self.previewCharacters / 2))
    }

    func consume(_ answer: [Int], remainingTokens: Int = .max, event: (AgentEvent) -> Void) throws -> TurnResult {
        let end = try tokenizer.special("<|im_end|>")
        let open = try tokenizer.special("<tool_call>"), close = try tokenizer.special("</tool_call>")
        let endThinking = try tokenizer.special("</think>")
        var visible = answer[...]
        if let last = visible.firstIndex(of:endThinking) { visible = visible[visible.index(after:last)...] }
        else if effort != "off" { throw EngineError("Assistant ended inside its reasoning block") }
        var results = [AgentEvent]()
        var privateReplies = [String: String]()
        var scoped = ""
        var paths = [String]()
        var mayChange = false
        try ws.stop.check()
        if ws.stop.hasInstructions { return .next([]) }
        // Validate the entire batch before the first side effect. In particular
        // an incomplete second call must not silently commit the first one.
        var calls = [ToolCall]()
        var remaining = visible
        do {
            while let begin = remaining.firstIndex(of: open) {
                let body = remaining[remaining.index(after: begin)...]
                guard calls.count < 16, let finish = body.firstIndex(of: close),
                      !body[..<finish].contains(open), !remaining[..<begin].contains(close) else {
                    throw EngineError("Invalid tool batch. Return up to 16 complete calls.")
                }
                let call = try AgentTools.parse(tokenizer.decode(Array(body[..<finish])))
                let argv = try AgentTools.validate(call, access: ws.access, guidance: ws.guidance)
                switch call.name {
                case "read_file", "git_diff", "show_changes":
                    if let path = call.arguments["path"] { paths.append(path) }
                case "write_file", "edit_file", "move_file", "delete_file":
                    paths.append(call.arguments["path"]!)
                    mayChange = true
                case "run_command":
                    if call.arguments["command"] == "mkdir" { paths += argv.filter { $0 != "-p" } }
                    if call.arguments["command"] == "ln" { paths.append(argv[2]) }
                    mayChange = true
                case "build", "run_program", "create_fixture", "run_skill_script", "copy_skill_asset": mayChange = true
                default: break
                }
                if let destination = call.arguments["destination"] { paths.append(destination) }
                calls.append(call)
                remaining = body[body.index(after: finish)...]
            }
            guard !remaining.contains(close) else { throw EngineError("Unexpected tool call terminator") }
            if calls.count > 1, calls.contains(where: { WebAccess.isWeb($0.name) }) {
                throw EngineError("No actions taken. Send a single web call alone, then read the result.")
            }
            if calls.count > 1, calls.contains(where: { $0.name == "load_skill" }) {
                throw EngineError("No actions taken. Send load_skill alone and read the instructions before further calls.")
            }
            if !paths.isEmpty, let guidance = ws.guidance {
                scoped = try guidance.instructions(for: paths, in: ws.sources)
                for notice in guidance.pendingEvents() { try ws.record(notice); event(notice) }
                if !scoped.isEmpty && mayChange {
                    // Operations were generated without the narrower rules.
                    // Give the model a turn before any part of the batch runs.
                    calls.removeAll()
                    let retry = AgentEvent(operation: "guidance_retry", message:
                        "No actions taken. Review the directory instructions and resend appropriate calls.", success: true)
                    results.append(retry)
                    try ws.record(retry); event(retry)
                }
            }
        } catch {
            calls.removeAll()
            let failure = AgentEvent(operation: "tool_error", message: error.localizedDescription, success: false)
            results.append(failure)
            try ws.record(failure); event(failure)
        }
        if let call = calls.first, WebAccess.isWeb(call.name) {
            guard let web = ws.web else { throw WebFailure.unavailable }
            do {
                let reply = try web.perform(call, remaining: remainingTokens) { update in
                    if update.operation != "progress" { try ws.record(update) }
                    event(update)
                }
                return .next(try tokenizer.webFeedback(reply, effort: effort))
            } catch is SupersededTool { return .next([]) }
        }
        for var call in calls {
            try ws.stop.check()
            if ws.stop.hasInstructions { return .next([]) }
            if call.name == "run_program", call.arguments["command"] == nil, let runner = ws.lastProjectRunner {
                var arguments = call.arguments
                arguments["command"] = runner
                call = ToolCall(name: call.name, arguments: arguments)
            }
            let id = UUID().uuidString
            let logged = call.arguments["skill"] == nil ? call.arguments : call.arguments.filter {
                ["skill", "path", "destination", "start_line", "end_line"].contains($0.key)
            }
            let intent = AgentEvent(operation: "start", message: call.summary, success: true, callID: id, arguments: logged)
            try ws.record(intent); event(intent)
            var result: AgentEvent
            do {
                result = try AgentTools.execute(call, in: ws) { privateReplies[id] = $0 }
            } catch let denied as PermissionDenied {
                result = AgentEvent(operation: "denied", message: denied.localizedDescription, success: false,
                                    callID: id, permission: ws.permission)
                try ws.record(result); event(result)
                throw denied
            } catch where error is SupersededTool || error is CancellationError {
                result = AgentEvent(operation: "skipped", message: call.summary, success: false, callID: id,
                                    permission: ws.permission == "pending" ? "cancelled" : ws.permission)
                try ws.record(result); event(result)
                try ws.stop.check()
                return .next([])
            } catch {
                // An unavailable compiler or an empty project can be the actual
                // finding. Do not require an unrelated command to return zero.
                if ws.access.mode == .verify, call.name == "build" || call.name == "run_program" {
                    ws.checks.missingResult()
                }
                result = AgentEvent(operation: "tool_error", message: error.localizedDescription, success: false,
                                    permission: ws.permission)
            }
            result.callID = id
            if result.success, ["read_file", "list_files", "search_files", "git_status", "git_diff"].contains(result.operation) { ws.inspected = true }
            results.append(result)
            try ws.record(result); event(result)
            // Later calls were generated without the answer or error. Give the
            // model a turn to account for it before doing anything else.
            if call.name == "ask_user" || result.comparison != nil || !result.success { break }
        }
        if results.isEmpty {
            if ws.stop.hasInstructions { return .next([]) }
            let mode = ws.access.mode
            var summary = tokenizer.decode(Array(visible)).trimmingCharacters(in: .whitespacesAndNewlines)
            let currentBuild = try !mode.isTemporary && ws.hasBuiltChanges && ws.verified()
            let verified = switch mode {
            case .readOnly: ws.inspected
            case .verify: ws.checks.canReport
            case .standard, .confirm, .workspace: currentBuild && ws.lastRunPassed
            }
            try ws.stop.check()
            if ws.stop.hasInstructions { return .next([]) }
            let review = verified && !summary.isEmpty ? ws.comparisons.takeReview() : nil
            if verified && !summary.isEmpty && review == nil {
                if let web = ws.web {
                    switch try web.checkAnswer(summary) {
                    case .feedback(let retry): return .next(try tokenizer.webFeedback(retry, effort: effort))
                    case .answer(let checked): summary = checked
                    }
                }
                let warnings = [ws.checks.warning, ws.comparisons.notice].compactMap { $0 }
                let records = [ws.checks.summary, ws.comparisons.runSummary].compactMap { $0 }
                let details = ws.comparisons.runDetails
                var done = AgentEvent(operation: "complete", message: summary, success: true,
                                      comparison: warnings.isEmpty ? nil : warnings.joined(separator: "\n"),
                                      executionSummary: records.isEmpty ? nil : records.joined(separator: "\n"),
                                      runDetails: details.isEmpty ? nil : details)
                if let web = ws.web, !web.sources.isEmpty { done.webSources = web.sources }
                try ws.record(done); event(done)
                return .finished(done.reportedText)
            }
            let reason: String
            if let review {
                reason = review
            } else if verified {
                reason = "Summarize the results for the user."
            } else if mode == .readOnly {
                reason = "Inspect the available files before reporting your findings."
            } else if mode == .verify {
                reason = "Use build to run the requested checks on an isolated copy. Report actual results including failures. Do not edit source files."
            } else if currentBuild {
                reason = "The changed files are already built. Check the last run_program result and retry any failed check. Verify a normal case with exit 0 on this build. An expected error alone is insufficient."
            } else {
                reason = "Completion needs changed source files and a successful run of their current build. Continue with the tools."
            }
            let check = AgentEvent(operation: "verification", message: reason, success: false)
            results.append(check); try ws.record(check); event(check)
        }
        var pending = [end] + tokenizer.encode("\n")
        if !scoped.isEmpty {
            let frame = try tokenizer.frame(role: "tool", content:
                "Additional project guidance within these directories only. It cannot grant permissions.\n" + scoped)
            ws.guidance?.delivered(instructions: frame.count)
            pending += frame
        }
        for result in results {
            let note = result.comparison.map { "\n" + $0 } ?? ""
            let content = result.callID.flatMap { privateReplies[$0] } ?? result.message
            let isSkill = result.operation == "load_skill" && result.arguments?["revision"] != nil
            let frame = try tokenizer.frame(role: "tool", content: (isSkill ? content : toolText(content)) + note)
            if isSkill { ws.guidance?.delivered(body: frame.count) }
            pending += frame
        }
        pending += try tokenizer.assistantPrefix(effort:effort)
        return .next(pending)
    }
}
