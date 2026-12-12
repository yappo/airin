import Darwin
import Foundation
import QwenEngine

struct ToolOptions {
    let mode: ToolMode
    let effort: String

    init(_ arguments: [String], command: String, request: String = "") throws {
        guard !ToolMode.isOptionToken(request) else {
            throw EngineError("オプションの前に依頼文を指定してください。追加指示なしで再開する場合は空文字列を指定します。")
        }
        var remaining = arguments[...]
        if let first = remaining.first, ["high", "off", "low", "xhigh"].contains(first) {
            effort = first
            remaining = remaining.dropFirst()
        } else { effort = "high" }
        if remaining.isEmpty {
            mode = switch command {
            case "inspect": .readOnly
            case "verify": .verify
            default: .standard
            }
        } else {
            let name: String?
            if remaining.count == 1, let option = remaining.first, option.hasPrefix("--permissions=") {
                name = String(option.dropFirst("--permissions=".count))
            } else {
                name = remaining.count == 2 && remaining.first == "--permissions" ? remaining.last : nil
            }
            guard let name, let selected = ToolMode(rawValue: name) else {
                throw EngineError("--permissions には standard、confirm、workspace、read-only、verify のいずれかを指定してください。")
            }
            mode = selected
        }
        if command == "inspect" && mode != .readOnly { throw EngineError("inspect は読み取り専用です。") }
        if command == "verify" && mode != .verify { throw EngineError("verify は検証専用です。") }
        if command == "resume" && mode.isTemporary { throw EngineError("保存済みの依頼を変えずに調査や検証をするには inspect または verify を使ってください。") }
    }

    func access(stop: StopToken) -> ToolAccess {
        // Piped input, EOF and background jobs must not grant permissions.
        guard isatty(STDIN_FILENO) == 1, isatty(STDERR_FILENO) == 1,
              tcgetpgrp(STDIN_FILENO) == getpgrp() else { return ToolAccess(mode: mode) }
        return ToolAccess(mode: mode) { prompt in
            let asking = prompt.kind == .question
            let instruction = asking
                ? "回答を入力してください。空のまま Return でスキップします。秘密情報は入力しないでください。"
                : "今回だけ許可する場合は yes と入力してください。それ以外は拒否して停止します。"
            let heading = "\n\(prompt.title) [\(prompt.tool)]\n\(prompt.displayWorkspace)\n\n"
            guard tcgetpgrp(STDIN_FILENO) == getpgrp(), tcflush(STDIN_FILENO, TCIFLUSH) == 0 else {
                prompt.respond(.deny)
                return
            }
            FileHandle.standardError.write(Data((heading + prompt.details + "\n\n" + instruction + "\n> ").utf8))
            guard let text = Self.line(stop: stop) else { prompt.respond(.deny); return }
            if asking {
                if !prompt.respond(.answer(text)) { prompt.respond(.deny) }
            } else {
                prompt.respond(text == "yes" ? .allowOnce : .deny)
            }
        }
    }

    private static func line(stop: StopToken) -> String? {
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
