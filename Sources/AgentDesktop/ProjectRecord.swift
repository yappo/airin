import Darwin
import Foundation
import QwenEngine

/// A tool starts and finishes in separate journal entries. Keep one stable row
/// even when a call was interrupted or when an older journal omits the ID.
struct Activity: Identifiable, Sendable {
    let id = UUID()
    var start: AgentEvent?
    var result: AgentEvent?
    var interrupted = false
    var executing = false
    var japanese = false
    var temporary = false

    func text(_ en: String, _ ja: String) -> String { japanese ? ja : en }

    var operation: String {
        if let result, !["tool_error", "skipped", "denied"].contains(result.operation) { return result.operation }
        return start?.message.split(separator: " ").first.map(String.init) ?? result?.operation ?? ""
    }

    var path: String? {
        if ["move_file", "copy_skill_asset"].contains(operation), let name = start?.arguments?["destination"] ?? result?.arguments?["destination"] { return name }
        if let path = start?.arguments?["path"] { return path }
        guard let text = result?.message, text.hasPrefix("Wrote ") else { return nil }
        return text.dropFirst(6).split(separator: "\n").first.map(String.init)
    }

    var patch: String? {
        guard ["write_file", "edit_file", "move_file", "delete_file", "copy_skill_asset"].contains(operation), result?.success == true,
              let file = result?.artifact, file.hasSuffix(".patch") else { return nil }
        return file
    }

    var product: String? {
        guard operation == "build", result?.success == true else { return nil }
        return result?.artifact ?? "program"
    }

    var isCheck: Bool { ["build", "run_program", "run_command"].contains(operation) }

    /// Some models return a structured checklist and repeat the complete
    /// plan inside each step. Show each step once, preserving the raw journal.
    var plan: String? {
        guard operation == "update_plan", let result, result.success else { return nil }
        let original = result.message
        guard original.utf8.count <= 8192 else { return String(original.prefix(2048)) + "…" }
        struct Step: Decodable {
            let step: String
            let status: String?
            func text(japanese: Bool) -> String {
                let state = switch status {
                case "completed": japanese ? "完了" : "Done"
                case "in_progress": japanese ? "進行中" : "In progress"
                case "pending": japanese ? "未着手" : "Pending"
                case let value: value ?? ""
                }
                return state.isEmpty ? step : "\(step) (\(state))"
            }
        }
        let bytes = Data(original.utf8)
        let decoder = JSONDecoder()
        let lines: [String]
        if let steps = try? decoder.decode([Step].self, from: bytes) { lines = steps.map { $0.text(japanese: japanese) } }
        else if let list = try? decoder.decode([String].self, from: bytes) { lines = list }
        else { return original }
        guard !lines.isEmpty, lines.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            return original
        }
        return lines.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")
    }

    var title: String {
        // A temporary build call can run an interpreter or a test directly.
        if temporary, operation == "build", start?.arguments?["command"] != nil {
            return text("Run command", "コマンドの実行")
        }
        return AgentEvent.toolTitle(operation, japanese: japanese)
    }

    var detail: String {
        if operation.hasPrefix("web_") { return result?.message ?? "" }
        if ["guidance", "guidance_notice", "load_skill", "read_skill_resource", "run_skill_script"].contains(operation) {
            return result?.message.components(separatedBy: "\n").first ?? start?.arguments?["skill"] ?? ""
        }
        if operation == "move_file", let old = start?.arguments?["path"], let path { return old + " → " + path }
        if let question = start?.arguments?["question"] { return question }
        if let stream = start?.arguments?["stream"] { return stream }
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
                command += input.isEmpty ? text(" · No input", " · 入力なし") : " · " + example + (input.count > 60 ? "…" : "")
            }
            if !command.isEmpty { return command }
            if operation == "build" { return "Swift" }
        }
        if operation == "list_files", let result, result.success {
            let count = result.message.split(separator: "\n").count
            return text("\(count) entries", "\(count)件")
        }
        return ""
    }

    var authorization: String? {
        switch result?.permission {
        case "approved-once": text("Allowed once", "今回のみ許可")
        case "automatic": text("Allowed automatically", "自動で許可")
        case "unavailable": text("Approval unavailable", "許可できません")
        case "denied": text("Denied", "拒否")
        case "cancelled": text("Approval canceled", "許可をキャンセル")
        default: nil
        }
    }

    var canGroupRead: Bool {
        guard let result, result.success, !interrupted, result.comparison == nil,
              result.permission == nil || result.permission == "automatic" else { return false }
        return ["list_files", "read_file", "search_files", "read_log", "read_run_file", "read_skill_resource"].contains(operation)
    }

    var outcome: String {
        if interrupted { return text("Interrupted", "中断") }
        guard let result else { return executing ? text("Running", "実行中") : text("Proposed", "提案") }
        if result.operation == "skipped" { return text("Canceled", "キャンセル") }
        if result.operation == "denied" { return authorization ?? text("Denied", "拒否") }
        if isCheck, let exit = result.message.split(separator: "\n").first(where: { $0.hasPrefix("exit ") }) {
            if result.comparison != nil { return String(exit) + text(" · Line endings affect output", " · 改行で出力が変化") }
            if exit.hasSuffix(" (output mismatch)") {
                return String(exit.dropLast(" (output mismatch)".count)) + text(" · Output mismatch", " · 出力が不一致")
            }
            if result.success, let args = start?.arguments,
               args["expected_stdout"] != nil || args["expected_stderr"] != nil {
                return String(exit) + text(" · Output matched", " · 出力が一致")
            }
            return String(exit)
        }
        return result.success ? text("Done", "完了") : text("Incomplete", "未完了")
    }
}

struct ProjectRecord: Sendable {
    var request = ""
    var sessionID: UUID?
    var history: ProjectHistory {
        ProjectHistory(request: request, events: activities.flatMap { [$0.start, $0.result].compactMap { $0 } })
    }
    var activities = [Activity]()
    var notice: String?
    var savedInstructions = ""
    var language: String?
    var temporaryPhase = false
    var canResume: Bool { !request.isEmpty }
    var completed: Bool { activities.last?.result?.operation == "complete" }
    var canContinue: Bool {
        guard canResume, !completed else { return false }
        guard let last = activities.last?.result?.operation else { return true }
        if activities.last?.result?.arguments?["dialogue"] == "true" { return false }
        return !["reply", "stopped", "denied", "skipped"].contains(last)
    }
    var changes: [Activity] { activities.filter { $0.patch != nil } }
    var checks: [Activity] { activities.filter { $0.isCheck && !$0.temporary } }
    struct FileChange: Identifiable {
        let id: String
        let latest: Activity
        var earlier = [Activity]()
    }

    var files: [FileChange] {
        var groups = [FileChange]()
        var indices = [String: Int]()
        for item in changes.reversed() {
            let path = item.path ?? item.patch ?? "Diff"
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
        if ["objective", "reply", "complete"].contains(event.operation), let value = event.arguments?["language"] {
            language = value
        }
        if event.operation == "objective" { temporaryPhase = event.arguments?["persistent"] == "false" }
        if event.operation == "progress" {
            if let id = event.callID, let index = activities.lastIndex(where: {
                $0.start?.callID == id && $0.result == nil && !$0.interrupted
            }) { activities[index].executing = true }
            return
        }
        if event.operation == "start" {
            activities.append(Activity(start: event, japanese: language == "ja", temporary: temporaryPhase))
        } else if let id = event.callID, let index = activities.lastIndex(where: {
            $0.result == nil && $0.start?.callID == id && !$0.interrupted
        }) {
            activities[index].result = event
        } else {
            activities.append(Activity(result: event, japanese: language == "ja", temporary: temporaryPhase))
        }
    }

    mutating func finish() {
        for i in activities.indices where activities[i].result == nil { activities[i].interrupted = true }
    }

    static func load(_ directory: URL, sessionID: UUID? = nil) throws -> ProjectRecord {
        let files = SessionFiles(directory: directory, sessionID: sessionID)
        guard (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw EngineError("Project folder missing. Choose another folder.")
        }
        guard files.exists else { return ProjectRecord(sessionID: sessionID) }
        if sessionID == nil, !files.contains("request.txt"), try ProjectSessions.primaryIsEmpty(in: directory) {
            return ProjectRecord()
        }
        guard let request = try? files.read("request.txt", limit: 1 << 20),
              !request.truncated, !request.text.isEmpty else {
            throw EngineError("Could not load the saved request. Check .qwen-agent or choose another folder.")
        }
        var record = ProjectRecord(request: request.text, sessionID: sessionID, language: TurnContext(request.text).language)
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
            if incomplete { record.notice = "Showing part of the history. The full record is in the project folder." }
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
                record.savedInstructions = text + (saved.truncated ? "\n… (first 1 MiB only)" : "")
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
    var sessionID: UUID? = nil
    var state: URL { ProjectSessions.directory(directory, sessionID) }
    var validDirectory: Bool {
        var cursor = directory
        for part in ProjectSessions.path(sessionID).split(separator: "/") {
            cursor.appendPathComponent(String(part))
            guard let resource = try? cursor.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey]),
                  resource.isSymbolicLink == false, resource.isDirectory == true else { return false }
        }
        return true
    }
    var exists: Bool {
        FileManager.default.fileExists(atPath: state.path) ||
            (try? FileManager.default.destinationOfSymbolicLink(atPath: state.path)) != nil
    }

    func contains(_ name: String) -> Bool {
        FileManager.default.fileExists(atPath: state.appendingPathComponent(name).path)
    }

    func source(_ name: String) throws -> URL {
        let failure = EngineError("Original file missing from the project folder.")
        var file = directory
        guard (try? WorkspacePaths.validate(name)) != nil else { throw failure }
        for part in WorkspacePaths.components(name) {
            file.appendPathComponent(part)
            guard (try? file.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false else { throw failure }
        }
        let info = try file.resourceValues(forKeys: [.isRegularFileKey, .linkCountKey])
        guard info.isRegularFile == true, info.linkCount == 1 else { throw failure }
        return file
    }

    func url(_ name: String, folder: Bool = false) throws -> URL {
        let error = EngineError("Record missing or invalid file type.")
        guard WorkspacePaths.valid(name), validDirectory else { throw error }
        let file = state.appendingPathComponent(name)
        let info = try file.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .isDirectoryKey])
        guard info.isSymbolicLink == false, (folder ? info.isDirectory : info.isRegularFile) == true else { throw error }
        return file
    }

    func read(_ name: String, limit: Int, tail: Bool = false) throws -> (text: String, truncated: Bool) {
        _ = try url(name)
        guard let root = realpath(directory.path, nil) else { throw EngineError("Project folder missing.") }
        defer { free(root) }
        let path = String(cString: root) + "/" + ProjectSessions.path(sessionID) + "/" + name
        let descriptor = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW_ANY)
        guard descriptor >= 0 else { throw EngineError("Could not open the run log.") }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1 else {
            throw EngineError("Only regular log files can be opened.")
        }
        let size = try handle.seekToEnd()
        let truncated = size > limit
        try handle.seek(toOffset: tail && truncated ? size - UInt64(limit) : 0)
        let data = try handle.read(upToCount: limit) ?? Data()
        return (String(decoding: data, as: UTF8.self), truncated)
    }
}
