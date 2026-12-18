import Foundation

enum TurnResult { case finished(String), next([Int]) }

/// Keep only bounded fingerprints in memory. A different result, a real
/// change, a requested repetition, or a newly scoped task breaks a cycle.
struct ToolProgress {
    private struct Batch: Equatable {
        let calls: Int
        let results: Int
    }
    private var recent = [Batch]()
    private var invalidBatches = 0

    mutating func rejectedBatch() -> Bool {
        invalidBatches += 1
        return invalidBatches >= 3
    }
    private(set) var lastResult: (name: String, success: Bool)?

    func wouldRepeat(_ calls: [ToolCall]) -> Bool {
        for size in 1...4 where recent.count >= size * 2 {
            let latest = recent.suffix(size)
            if latest.first?.calls == calls.hashValue && latest.elementsEqual(recent.dropLast(size).suffix(size)) {
                return true
            }
        }
        return false
    }

    mutating func record(_ calls: [ToolCall], results: [AgentEvent]) {
        invalidBatches = 0
        guard let last = results.last else { return }
        lastResult = (last.operation, last.success)
        let changes = ["write_file", "edit_file", "move_file", "delete_file", "create_fixture", "copy_skill_asset", "ask_user"]
        if results.contains(where: { $0.success && changes.contains($0.operation) }) {
            recent.removeAll()
            return
        }
        var digest = Hasher()
        for result in results {
            digest.combine(result.operation)
            digest.combine(result.message)
            digest.combine(result.success)
        }
        recent.append(Batch(calls: calls.hashValue, results: digest.finalize()))
        if recent.count > 8 { recent.removeFirst() }
    }
}

struct ToolTurns {
    let tokenizer: QwenTokenizer
    let effort: String
    let ws: CodingWorkspace
    var finalize: ((String) throws -> String)?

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

    private func halt(_ message: String, event: (AgentEvent) -> Void) throws -> Never {
        try ws.stop.checkBeforeAction()
        let notice = AgentEvent(operation: "stopped", message: message, success: false,
                                arguments: ["recorded": "true"])
        try ws.record(notice)
        event(notice)
        throw EngineError(message)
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
            if ws.access.routed && ws.progress.rejectedBatch() {
                try halt(ws.access.text(
                    "Stopped after three invalid proposals in a row. None of those proposals ran.",
                    "実行できない操作が3回続けて提案されたため、停止しました。この3回の提案はどれも実行していません。"),
                    event: event)
            }
        }
        ws.currentPurpose = nil
        if ws.access.routed, !calls.isEmpty {
            let requestedRepetition = ws.access.allowsRepeatedCheck && calls.contains {
                $0.name == "run_program" || $0.name == "build"
            }
            if !requestedRepetition && ws.progress.wouldRepeat(calls) {
                try ws.stop.checkBeforeAction()
                var message = ws.access.text("Stopped before repeating actions with unchanged results.",
                                             "同じ操作で結果が変わらなかったため、繰り返す前に停止しました。")
                if let result = ws.progress.lastResult {
                    let title = AgentEvent.toolTitle(result.name, japanese: ws.access.context?.japanese == true)
                    message += ws.access.text(" Last result: ", " 直近の結果　") + title + " · " +
                        (result.success ? ws.access.text("Succeeded", "成功") : ws.access.text("Failed", "失敗"))
                }
                try halt(message, event: event)
            }
            if let start = visible.firstIndex(of: open) {
                let text = tokenizer.decode(Array(visible[..<start])).trimmingCharacters(in: .whitespacesAndNewlines)
                if let text = ws.access.publicPurpose(text, for: calls.map(\.name)) {
                    ws.currentPurpose = text
                    // Web declarations are shown by the matching live prompt.
                    // Neither lookup text nor notes derived from fetched pages
                    // are added to the saved project journal.
                    if !calls.contains(where: { WebAccess.isWeb($0.name) }), ws.web?.used != true {
                        let update = AgentEvent(operation: "comment", message: text, success: true)
                        try ws.record(update)
                        event(update)
                    }
                }
            }
        }
        if let call = calls.first, WebAccess.isWeb(call.name) {
            guard let web = ws.web else { throw WebFailure.unavailable }
            web.purpose = ws.currentPurpose
            do {
                let reply = try web.perform(call, remaining: remainingTokens, timer: ws.toolTimer) { update in
                    if update.operation != "progress" { try ws.record(update) }
                    event(update)
                }
                let content = reply + (ws.access.context?.refresh() ?? "") + (ws.toolTimer?.feedback() ?? "")
                return .next(try tokenizer.webFeedback(content, effort: effort))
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
                ws.toolTimer?.startCall()
                defer { ws.toolTimer?.result() }
                result = try withoutActuallyEscaping(event) { publish in
                    defer { ws.executionBegan = nil }
                    if ws.access.routed {
                        ws.executionBegan = {
                            publish(AgentEvent(operation: "progress", message: ws.access.text("Running", "実行中"),
                                               success: true, callID: id))
                        }
                        if ["list_files", "read_file", "search_files", "show_changes", "read_log", "read_run_file",
                            "read_skill_resource", "load_skill", "update_plan"].contains(call.name) {
                            try ws.willExecute()
                        }
                    }
                    return try AgentTools.execute(call, in: ws) { privateReplies[id] = $0 }
                }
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
                if ws.access.mode == .verify, !(error is RepeatedCheck), call.name == "build" || call.name == "run_program" {
                    ws.checks.missingResult()
                }
                result = AgentEvent(operation: "tool_error", message: error.localizedDescription, success: false,
                                    permission: ws.permission)
            }
            result.callID = id
            if result.success, ["read_file", "search_files", "git_status", "git_diff"].contains(result.operation)
                || (result.operation == "list_files" && !ws.access.routed) { ws.inspected = true }
            if ws.access.routed {
                if (call.name == "read_file" && !result.success) ||
                    (result.operation == "list_files" && result.message.isEmpty) { ws.unavailableSource = true }
                if result.success { ws.reviewAttempts = 0 }
            }
            results.append(result)
            try ws.record(result); event(result)
            // Later calls were generated without the answer or error. Give the
            // model a turn to account for it before doing anything else.
            if call.name == "ask_user" || result.comparison != nil || !result.success { break }
        }
        if ws.access.routed && !calls.isEmpty { ws.progress.record(calls, results: results) }
        if results.isEmpty {
            if ws.stop.hasInstructions { return .next([]) }
            let mode = ws.access.mode
            var summary = tokenizer.decode(Array(visible)).trimmingCharacters(in: .whitespacesAndNewlines)
            let currentBuild = try !mode.isTemporary && ws.hasBuiltChanges && ws.verified()
            let noChange = ws.access.routed && ws.inspected && ws.changed.isEmpty && ws.removed.isEmpty
            let verified = switch mode {
            case .readOnly: ws.inspected || ws.unavailableSource
            case .verify: ws.checks.canReport
            case .standard, .confirm, .workspace: noChange || (currentBuild && ws.lastRunPassed)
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
                summary = try finalize?(summary) ?? summary
                try ws.stop.checkBeforeAction()
                let warnings = [ws.checks.warning, ws.comparisons.notice].compactMap { $0 }
                let records = [ws.checks.summary(runsOnCurrentCopy: ws.comparisons.runs), ws.comparisons.runSummary].compactMap { $0 }
                let details = ws.comparisons.runDetails
                var done = AgentEvent(operation: "complete", message: summary, success: true,
                                      comparison: warnings.isEmpty ? nil : warnings.joined(separator: "\n"),
                                      executionSummary: records.isEmpty ? nil : records.joined(separator: "\n"),
                                      runDetails: details.isEmpty ? nil : details)
                if let context = ws.access.context {
                    done.arguments = ["language": context.language, "mode": mode.rawValue]
                }
                if let web = ws.web, !web.sources.isEmpty { done.webSources = web.sources }
                try ws.record(done); event(done)
                return .finished(done.reportedText)
            }
            ws.reviewAttempts += 1
            if ws.access.routed && ws.reviewAttempts >= 3 {
                try halt(ws.access.text(
                    "Could not establish the required evidence. Stopped without claiming completion.",
                    "依頼を完了するための根拠を確認できませんでした。未確認のまま作業を停止しました。"),
                    event: event)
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
            } else if ws.access.routed && ws.changed.isEmpty && ws.removed.isEmpty {
                reason = "Inspect the relevant source first. If no edit is necessary or work is blocked, explain why without making unrelated changes."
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
        for (index, result) in results.enumerated() {
            let note = result.comparison.map { "\n" + $0 } ?? ""
            let content = result.callID.flatMap { privateReplies[$0] } ?? result.message
            let isSkill = result.operation == "load_skill" && result.arguments?["revision"] != nil
            var check = ""
            if ws.access.routed, ws.access.mode == .verify, ["build", "run_program"].contains(result.operation) {
                check = "\nOnly report observed results for this command. A failed check is a valid result. Never repeat a completed check unless explicitly requested."
                if result.operation == "build" && result.success && ws.access.requestedCommand == nil {
                    check += " Compilation or a syntax check alone does not demonstrate a program ran. If the user requested execution and this only prepared the build, use run_program on the isolated copy."
                }
            }
            let timing = index == results.count - 1 ? ws.toolTimer?.feedback() ?? "" : ""
            let frame = try tokenizer.frame(role: "tool", content: (isSkill ? content : toolText(content)) + note + check + timing)
            if isSkill { ws.guidance?.delivered(body: frame.count) }
            pending += frame
        }
        if let clock = ws.access.context?.refresh(), !clock.isEmpty {
            pending += try tokenizer.frame(role: "system", content: clock)
        }
        pending += try tokenizer.assistantPrefix(effort:effort)
        return .next(pending)
    }
}
