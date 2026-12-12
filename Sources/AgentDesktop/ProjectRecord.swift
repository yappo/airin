import Foundation
import QwenEngine

/// A tool starts and finishes in separate journal entries. Keep one stable row
/// even when a call was interrupted or when an older journal omits the ID.
struct Activity: Identifiable, Sendable {
    let id = UUID()
    var start: AgentEvent?
    var result: AgentEvent?
    var interrupted = false

    var operation: String {
        if let result, !["tool_error", "skipped"].contains(result.operation) { return result.operation }
        return start?.message.split(separator: " ").first.map(String.init) ?? result?.operation ?? ""
    }

    var path: String? {
        if let path = start?.arguments?["path"] { return path }
        guard let text = result?.message, text.hasPrefix("Wrote ") else { return nil }
        return text.dropFirst(6).split(separator: "\n").first.map(String.init)
    }

    var patch: String? {
        guard ["write_file", "edit_file"].contains(operation), result?.success == true,
              let file = result?.artifact, file.hasSuffix(".patch") else { return nil }
        return file
    }

    var product: String? {
        guard operation == "build", result?.success == true else { return nil }
        return result?.artifact ?? "program"
    }

    var isCheck: Bool { ["build", "run_program", "run_command"].contains(operation) }
    var title: String {
        switch operation {
        case "list_files": "ファイル一覧"
        case "read_file": "読み込み"
        case "search_files": "検索"
        case "write_file": "書き込み"
        case "edit_file": "編集"
        case "build": "ビルド"
        case "run_program": "実行"
        case "run_command": "コマンド"
        case "context": "文脈の上限に到達"
        case "verification": "検証を継続"
        case "tool_error": "操作に失敗"
        default: operation
        }
    }

    var detail: String {
        if let path { return path }
        if let query = start?.arguments?["query"] { return query }
        if isCheck {
            let args = start?.arguments ?? [:]
            let argv = try? JSONDecoder().decode([String].self, from: Data((args["arguments"] ?? "[]").utf8))
            let program = args["command"] ?? (operation == "run_program" ? "program" : "")
            var command = ([program] + (argv ?? [])).joined(separator: " ").trimmingCharacters(in: .whitespaces)
            if operation == "run_program", start?.arguments != nil {
                var input = args["stdin"] ?? ""
                if args["line_ending"]?.hasPrefix("final_") == true && input.utf8.last != 10 { input.append("\n") }
                let example = String(input.prefix(60).map { $0.isNewline ? "↵" : $0 })
                command += input.isEmpty ? " · 入力なし" : " · " + example + (input.count > 60 ? "…" : "")
            }
            if !command.isEmpty { return command }
            if operation == "build" { return "Swift" }
        }
        if operation == "list_files", let result, result.success {
            return "\(result.message.split(separator: "\n").count) 件"
        }
        return ""
    }

    var outcome: String {
        if interrupted { return "中断" }
        guard let result else { return "処理中" }
        if result.operation == "skipped" { return "取り消し" }
        if isCheck, let exit = result.message.split(separator: "\n").first(where: { $0.hasPrefix("exit ") }) {
            return String(exit)
        }
        return result.success ? "完了" : "未完了"
    }
}

struct ProjectRecord: Sendable {
    var request = ""
    var activities = [Activity]()
    var notice: String?
    var savedInstructions = ""
    var canResume: Bool { !request.isEmpty }
    var completed: Bool { activities.last?.result?.operation == "complete" }
    var changes: [Activity] { activities.filter { $0.patch != nil } }
    var checks: [Activity] { activities.filter(\.isCheck) }
    struct FileChange: Identifiable {
        let id: String
        let latest: Activity
        var earlier = [Activity]()
    }

    var files: [FileChange] {
        var groups = [FileChange]()
        var indices = [String: Int]()
        for item in changes.reversed() {
            let path = item.path ?? item.patch ?? "変更差分"
            if let i = indices[path] {
                groups[i].earlier.append(item)
            } else {
                indices[path] = groups.count
                groups.append(FileChange(id: path, latest: item))
            }
        }
        return groups
    }

    mutating func append(_ event: AgentEvent) {
        if event.operation == "start" {
            activities.append(Activity(start: event))
        } else if let id = event.callID, let index = activities.lastIndex(where: {
            $0.result == nil && $0.start?.callID == id && !$0.interrupted
        }) {
            activities[index].result = event
        } else {
            activities.append(Activity(result: event))
        }
    }

    mutating func finish() {
        for i in activities.indices where activities[i].result == nil { activities[i].interrupted = true }
    }

    static func load(_ directory: URL) throws -> ProjectRecord {
        let files = SessionFiles(directory: directory)
        guard (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw EngineError("作業フォルダが見つかりません。別のフォルダを選んでください。")
        }
        guard files.exists else { return ProjectRecord() }
        guard let request = try? files.read("request.txt", limit: 1 << 20),
              !request.truncated, !request.text.isEmpty else {
            throw EngineError("保存された依頼を読み込めません。.qwen-agent の内容を確認するか、別のフォルダを選んでください。")
        }
        var record = ProjectRecord(request: request.text)
        if files.contains("events.jsonl") {
            let journal = try files.read("events.jsonl", limit: 16 << 20, tail: true)
            var incomplete = journal.truncated
            let decoder = JSONDecoder()
            for line in journal.text.split(separator: "\n") {
                guard let event = try? decoder.decode(AgentEvent.self, from: Data(line.utf8)) else {
                    incomplete = true
                    continue
                }
                record.append(event)
            }
            if incomplete { record.notice = "履歴の一部を省略しました。元の記録は作業フォルダに残っています。" }
        }
        // Older versions wrote follow-ups sent on resume only to instructions.txt.
        // Do not invent timestamps or a position in the journal for those messages.
        if files.contains("instructions.txt") {
            let saved = try files.read("instructions.txt", limit: 1 << 20)
            let journaled = record.activities.compactMap { item -> String? in
                guard item.operation == "instruction" else { return nil }
                return item.result?.message
            }.joined(separator: "\n")
            let text = saved.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if text != journaled.trimmingCharacters(in: .whitespacesAndNewlines) {
                record.savedInstructions = text + (saved.truncated ? "\n…（先頭1 MiBのみ表示）" : "")
            }
        }
        record.finish()
        return record
    }

}

/// Journal names come from a user-selected directory. Display only local,
/// regular files and keep previews bounded, including after reopening a project.
struct SessionFiles: Sendable {
    let directory: URL
    var state: URL { directory.appendingPathComponent(".qwen-agent", isDirectory: true) }
    var exists: Bool {
        FileManager.default.fileExists(atPath: state.path) ||
            (try? FileManager.default.destinationOfSymbolicLink(atPath: state.path)) != nil
    }

    func contains(_ name: String) -> Bool {
        FileManager.default.fileExists(atPath: state.appendingPathComponent(name).path)
    }

    func source(_ name: String) throws -> URL {
        let failure = EngineError("作業フォルダ内に元のファイルが見つかりません。")
        var file = directory
        for part in name.split(separator: "/", omittingEmptySubsequences: false) {
            guard !part.isEmpty, !part.utf8.contains(0), ![".", "..", ".git", ".qwen-agent"].contains(part.lowercased())
            else { throw failure }
            file.appendPathComponent(String(part))
            guard (try? file.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false else { throw failure }
        }
        guard (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { throw failure }
        return file
    }

    func url(_ name: String, folder: Bool = false) throws -> URL {
        let error = EngineError("記録が見つからないか、ファイルの種類が正しくありません。")
        guard !name.isEmpty, name != ".", name != "..", !name.contains("/"), !name.utf8.contains(0),
              (try? state.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false else { throw error }
        let file = state.appendingPathComponent(name)
        let info = try file.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .isDirectoryKey])
        guard info.isSymbolicLink == false, (folder ? info.isDirectory : info.isRegularFile) == true else { throw error }
        return file
    }

    func read(_ name: String, limit: Int, tail: Bool = false) throws -> (text: String, truncated: Bool) {
        let handle = try FileHandle(forReadingFrom: url(name))
        defer { try? handle.close() }
        let size = try handle.seekToEnd()
        let truncated = size > limit
        try handle.seek(toOffset: tail && truncated ? size - UInt64(limit) : 0)
        let data = try handle.read(upToCount: limit) ?? Data()
        return (String(decoding: data, as: UTF8.self), truncated)
    }
}
