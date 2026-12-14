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
            var text: String {
                let state = switch status {
                case "completed": "Done"
                case "in_progress": "In progress"
                case "pending": "Pending"
                case let value: value ?? ""
                }
                return state.isEmpty ? step : "\(step) (\(state))"
            }
        }
        let bytes = Data(original.utf8)
        let decoder = JSONDecoder()
        let lines: [String]
        if let steps = try? decoder.decode([Step].self, from: bytes) { lines = steps.map(\.text) }
        else if let list = try? decoder.decode([String].self, from: bytes) { lines = list }
        else { return original }
        guard !lines.isEmpty, lines.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            return original
        }
        return lines.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")
    }

    var title: String {
        switch operation {
        case "connector_list": "Check connector"
        case "connector_read": "Read from connector"
        case "web_search": "Web search"
        case "web_fetch": "Fetch page"
        case "web_read": "Read page"
        case "guidance": "Instructions"
        case "guidance_notice": "Review instructions and skills"
        case "guidance_retry": "Check folder instructions"
        case "load_skill": "Select skill"
        case "read_skill_resource": "Skill resources"
        case "copy_skill_asset": "Copy asset"
        case "run_skill_script": "Skill script"
        case "list_files": "List files"
        case "read_file": "Read file"
        case "create_fixture": "Create test data"
        case "read_run_file": "Read from build copy"
        case "search_files": "Search"
        case "write_file": "Write file"
        case "edit_file": "Edit file"
        case "delete_file": "Delete"
        case "move_file": "Move file"
        case "show_changes": "Review changes"
        case "git_status": "Git status"
        case "git_diff": "Git diff"
        case "read_log": "Read log"
        case "ask_user": "Question"
        case "update_plan": "Plan"
        case "denied": "Permission denied"
        case "build": "Build"
        case "run_program": "Run"
        case "run_command": "Command"
        case "context": "Context limit reached"
        case "verification": "Continue verification"
        case "tool_error": "Action failed"
        default: operation
        }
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
                command += input.isEmpty ? " · No input" : " · " + example + (input.count > 60 ? "…" : "")
            }
            if !command.isEmpty { return command }
            if operation == "build" { return "Swift" }
        }
        if operation == "list_files", let result, result.success {
            return "\(result.message.split(separator: "\n").count) entries"
        }
        return ""
    }

    var authorization: String? {
        switch result?.permission {
        case "approved-once": "Allowed once"
        case "automatic": "Allowed automatically"
        case "unavailable": "Approval unavailable"
        case "denied": "Denied"
        case "cancelled": "Approval canceled"
        default: nil
        }
    }

    var outcome: String {
        if interrupted { return "Interrupted" }
        guard let result else { return "Running" }
        if result.operation == "skipped" { return "Canceled" }
        if result.operation == "denied" { return authorization ?? "Denied" }
        if isCheck, let exit = result.message.split(separator: "\n").first(where: { $0.hasPrefix("exit ") }) {
            if result.comparison != nil { return String(exit) + " · Line endings affect output" }
            if exit.hasSuffix(" (output mismatch)") {
                return String(exit.dropLast(" (output mismatch)".count)) + " · Output mismatch"
            }
            if result.success, let args = start?.arguments,
               args["expected_stdout"] != nil || args["expected_stderr"] != nil {
                return String(exit) + " · Output matched"
            }
            return String(exit)
        }
        return result.success ? "Done" : "Incomplete"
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
            throw EngineError("Project folder missing. Choose another folder.")
        }
        guard files.exists else { return ProjectRecord() }
        guard let request = try? files.read("request.txt", limit: 1 << 20),
              !request.truncated, !request.text.isEmpty else {
            throw EngineError("Could not load the saved request. Check .qwen-agent or choose another folder.")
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
    var state: URL { directory.appendingPathComponent(".qwen-agent", isDirectory: true) }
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
        guard WorkspacePaths.valid(name),
              (try? state.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false else { throw error }
        let file = state.appendingPathComponent(name)
        let info = try file.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .isDirectoryKey])
        guard info.isSymbolicLink == false, (folder ? info.isDirectory : info.isRegularFile) == true else { throw error }
        return file
    }

    func read(_ name: String, limit: Int, tail: Bool = false) throws -> (text: String, truncated: Bool) {
        _ = try url(name)
        guard let root = realpath(directory.path, nil) else { throw EngineError("Project folder missing.") }
        defer { free(root) }
        let path = String(cString: root) + "/.qwen-agent/" + name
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
