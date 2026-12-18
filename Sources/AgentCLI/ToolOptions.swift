import Darwin
import Foundation
import QwenEngine

struct ChatOptions {
    let prompts: [String]
    let json: Bool
    let web: WebAccess

    init(_ arguments: [String], interactive: Bool = ToolOptions.interactive) throws {
        var remaining = arguments[...], json = false
        var flags = [String: String]()
        while let option = remaining.first, option.hasPrefix("--") {
            remaining = remaining.dropFirst()
            if option == "--" { break }
            if option == "--json", !json { json = true; continue }
            let pair = option.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let key = String(pair[0])
            guard WebAccess.flags.contains(key), flags[key] == nil,
                  let value = pair.count == 2 ? String(pair[1]) : remaining.popFirst(),
                  !value.isEmpty, !ToolMode.isOptionToken(value) else {
                throw EngineError("Invalid chat option or value. Insert -- before a prompt that starts with --.")
            }
            flags[key] = value
        }
        guard !remaining.isEmpty else { throw EngineError("Enter a message.") }
        self.prompts = Array(remaining)
        self.json = json
        self.web = try WebAccess.parse(flags, interactive: interactive)
    }
}

struct ToolOptions {
    private(set) var sessionID: UUID?
    let mode: ToolMode
    let effort: String
    private(set) var toolTiming: ToolTiming?
    let guidance: GuidanceOptions
    let web: WebAccess

    init(_ arguments: [String], command: String, request: String = "") throws {
        guard !ToolMode.isOptionToken(request) else {
            throw EngineError("Provide a request before the options. Pass an empty string to resume without further instructions.")
        }
        var remaining = arguments[...]
        if !["instructions","skills"].contains(command), let first = remaining.first, ["high", "off", "low", "xhigh"].contains(first) {
            effort = first
            remaining = remaining.dropFirst()
        } else { effort = "high" }
        var timing: String?
        var permission: ToolMode?
        var profile: GuidanceMode?
        var skills: [String] = []
        var webOptions = [String: String]()
        let listing = command == "instructions" || command == "skills"
        while let option = remaining.popFirst() {
            let fields = option.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let key = String(fields[0])
            let value = fields.count == 2 ? String(fields[1]) : remaining.popFirst()
            guard let value, !value.isEmpty, !ToolMode.isOptionToken(value) else {
                throw EngineError("Provide a value for \(option).")
            }
            switch key {
            case "--session" where (command == "implement" || command == "resume") && sessionID == nil:
                guard let id = UUID(uuidString: value) else { throw EngineError("Use --session with a session UUID.") }
                sessionID = id
            case "--tool-timing" where !listing && timing == nil:
                guard value == "off" || value == "measured" else {
                    throw EngineError("Use off or measured for --tool-timing.")
                }
                timing = value
                if value == "measured" { toolTiming = ToolTiming(.measured) }
            case "--permissions" where permission == nil && !listing:
                guard let selected = ToolMode(rawValue: value) else {
                    throw EngineError("Use standard, confirm, workspace, read-only or verify for --permissions.")
                }
                permission = selected
            case "--guidance" where profile == nil:
                guard let selected = GuidanceMode(rawValue: value) else {
                    throw EngineError("Use workspace, codex or off for --guidance.")
                }
                profile = selected
            case "--skill" where !listing:
                skills.append(value)
            case _ where !listing && WebAccess.flags.contains(key) && webOptions[key] == nil:
                webOptions[key] = value
            default: throw EngineError("Unknown or duplicate option: \(option)")
            }
        }
        guard profile != .off || skills.isEmpty else { throw EngineError("Cannot combine --guidance off with --skill.") }
        guidance = GuidanceOptions(mode: profile ?? .workspace, skills: skills)
        web = try WebAccess.parse(webOptions, interactive: !listing && Self.interactive)
        mode = permission ?? (command == "inspect" ? .readOnly : command == "verify" ? .verify : .standard)
        if command == "inspect" && mode != .readOnly { throw EngineError("inspect requires read-only mode.") }
        if command == "verify" && mode != .verify { throw EngineError("verify requires verify mode.") }
        if command == "resume" && mode.isTemporary { throw EngineError("Use inspect or verify to leave the saved request unchanged.") }
    }

    static var interactive: Bool {
        // Piped input, EOF and background jobs must not grant permissions.
        isatty(STDIN_FILENO) == 1 && isatty(STDERR_FILENO) == 1 && tcgetpgrp(STDIN_FILENO) == getpgrp()
    }

    func access(stop: StopToken) -> ToolAccess {
        var access = terminal(stop: stop)
        access.web = web
        return access
    }

    private func terminal(stop: StopToken) -> ToolAccess {
        guard Self.interactive else { return ToolAccess(mode: mode) }
        return ToolAccess(mode: mode) { prompt in
            let asking = prompt.kind == .question
            func text(_ en: String, _ ja: String) -> String { prompt.japanese ? ja : en }
            var instruction = asking
                ? text("Enter your answer or press Return to skip. Do not include secrets.",
                       "回答を入力してください。空のままReturnを押すとスキップします。機密情報は入力しないでください。")
                : text("Type yes to allow this operation once. Any other response stops the task.",
                       "今回だけ許可する場合は yes と入力してください。それ以外の入力で作業を停止します。")
            if let query = prompt.webQuery {
                instruction = text("Search query: ", "検索語　") + query + "\n" + instruction +
                    text("\nTo change the query, type edit followed by a space and the new query.",
                         "\n検索語を変更して送信する場合は edit の後に空白と新しい検索語を入力してください。")
                if prompt.allowBackupChoice {
                    instruction += text("\nType yes+parallel to allow Parallel as a fallback for rate limits or temporary failures.\nFallback objective: ",
                        "\n利用制限や一時的な失敗時にParallelへの送信も許可する場合は yes+parallel と入力してください。\n追加で送信する目的文　") + WebAccess.backupPurpose(query)
                }
            }
            let heading = "\n\(prompt.purpose)\n\(prompt.title) [\(prompt.tool)]\n\(prompt.displayWorkspace)\n\n"
            guard tcgetpgrp(STDIN_FILENO) == getpgrp(), tcflush(STDIN_FILENO, TCIFLUSH) == 0 else {
                prompt.respond(.deny)
                return
            }
            FileHandle.standardError.write(Data((heading + prompt.details + "\n\n" + instruction + "\n> ").utf8))
            guard let text = Self.line(stop: stop) else { prompt.respond(.deny); return }
            if asking {
                if !prompt.respond(.answer(text)) { prompt.respond(.deny) }
            } else if let query = prompt.webQuery, text == "yes+parallel" || text.hasPrefix("edit ") {
                let value = text.hasPrefix("edit ") ? String(text.dropFirst(5)) : query
                if !prompt.respond(.search(query: value, allowParallel: text == "yes+parallel")) { prompt.respond(.deny) }
            } else {
                prompt.respond(text == "yes" ? .allowOnce : .deny)
            }
        }
    }

    static func line(stop: StopToken) -> String? {
        var descriptor = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        var bytes = [UInt8](repeating: 0, count: 8194)
        while !stop.isCancelled {
            let ready = poll(&descriptor, 1, 100)
            if ready == 0 || (ready < 0 && errno == EINTR) { continue }
            guard ready > 0, descriptor.revents & Int16(POLLIN) != 0, tcgetpgrp(STDIN_FILENO) == getpgrp() else { return nil }
            let count = bytes.withUnsafeMutableBytes { Darwin.read(STDIN_FILENO, $0.baseAddress, $0.count) }
            guard count > 0, bytes[count - 1] == 10 else { return nil }
            return String(bytes: bytes.prefix(count - 1), encoding: .utf8)
        }
        return nil
    }
}
