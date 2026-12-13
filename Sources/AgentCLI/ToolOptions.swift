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
                throw EngineError("相談のオプションまたは値が不正です。依頼文が -- で始まる場合は直前に -- を置いてください。")
            }
            flags[key] = value
        }
        guard !remaining.isEmpty else { throw EngineError("相談する内容を入力してください。") }
        self.prompts = Array(remaining)
        self.json = json
        self.web = try WebAccess.parse(flags, interactive: interactive)
    }
}

struct ToolOptions {
    let mode: ToolMode
    let effort: String
    let guidance: GuidanceOptions
    let web: WebAccess

    init(_ arguments: [String], command: String, request: String = "") throws {
        guard !ToolMode.isOptionToken(request) else {
            throw EngineError("オプションの前に依頼文を指定してください。追加指示なしで再開する場合は空文字列を指定します。")
        }
        var remaining = arguments[...]
        if !["instructions","skills"].contains(command), let first = remaining.first, ["high", "off", "low", "xhigh"].contains(first) {
            effort = first
            remaining = remaining.dropFirst()
        } else { effort = "high" }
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
                throw EngineError("オプション \(option) の値を指定してください。")
            }
            switch key {
            case "--permissions" where permission == nil && !listing:
                guard let selected = ToolMode(rawValue: value) else {
                    throw EngineError("--permissions には standard、confirm、workspace、read-only、verify のいずれかを指定してください。")
                }
                permission = selected
            case "--guidance" where profile == nil:
                guard let selected = GuidanceMode(rawValue: value) else {
                    throw EngineError("--guidance には workspace、codex、off のいずれかを指定してください。")
                }
                profile = selected
            case "--skill" where !listing:
                skills.append(value)
            case _ where !listing && WebAccess.flags.contains(key) && webOptions[key] == nil:
                webOptions[key] = value
            default: throw EngineError("不明または重複したオプションです。\(option)")
            }
        }
        guard profile != .off || skills.isEmpty else { throw EngineError("--guidance off と --skill は同時に指定できません。") }
        guidance = GuidanceOptions(mode: profile ?? .workspace, skills: skills)
        web = try WebAccess.parse(webOptions, interactive: !listing && Self.interactive)
        mode = permission ?? (command == "inspect" ? .readOnly : command == "verify" ? .verify : .standard)
        if command == "inspect" && mode != .readOnly { throw EngineError("inspect は読み取り専用です。") }
        if command == "verify" && mode != .verify { throw EngineError("verify は検証専用です。") }
        if command == "resume" && mode.isTemporary { throw EngineError("保存済みの依頼を変えずに調査や検証をするには inspect または verify を使ってください。") }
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
            var instruction = asking
                ? "回答を入力してください。空のまま Return でスキップします。秘密情報は入力しないでください。"
                : "今回だけ許可する場合は yes と入力してください。それ以外は拒否して停止します。"
            if let query = prompt.webQuery {
                instruction = "検索語　\(query)\n" + instruction + "\n検索語を修正して送る場合は edit の後に空白と検索語を入力してください。"
                if prompt.allowBackupChoice {
                    instruction += "\n上限や一時障害時に限り Parallel にも送ってよい場合は yes+parallel と入力してください。\n予備の目的文　" + WebAccess.backupPurpose(query)
                }
            }
            let heading = "\n\(prompt.title) [\(prompt.tool)]\n\(prompt.displayWorkspace)\n\n"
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
