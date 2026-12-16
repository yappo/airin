import CryptoKit
import Foundation
import QwenEngine

/// Text-only follow-ups must not reopen the working tree for writing. Keep a
/// small supplement for an existing journal in this user's Application Support.
/// The format cannot represent a tool call, its arguments, an approval or a link.
struct ProjectDialogue: Sendable {
    private enum Kind: String, Codable { case instruction, reply, stopped }
    private struct Line: Codable {
        let kind: Kind
        let date: TimeInterval
        let text: String
        let language: String?

        var event: AgentEvent {
            var value = AgentEvent(operation: kind.rawValue, message: text, success: true)
            value.timestamp = date
            value.arguments = ["dialogue": "true"]
            if let language { value.arguments?["language"] = language }
            return value
        }
    }

    private let file: URL
    private var lines: [Line] = []
    private static let limit = 512 << 10

    init(folder: URL, project: URL, sessionID: UUID?, firstRequest: String) {
        let key = project.standardizedFileURL.path + "\0" + ProjectSessions.path(sessionID) + "\0" + firstRequest
        let hash = SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
        file = folder.appendingPathComponent(hash + ".json")
    }

    private func validateFolder() throws {
        let properties = try file.deletingLastPathComponent().resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard properties.isDirectory == true, properties.isSymbolicLink != true else {
            throw EngineError("Invalid local conversation directory.")
        }
    }

    mutating func restore(in record: inout ProjectRecord) throws {
        guard FileManager.default.fileExists(atPath: file.deletingLastPathComponent().path) else { return }
        try validateFolder()
        guard FileManager.default.fileExists(atPath: file.path) else { return }
        let properties = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .linkCountKey])
        guard properties.isRegularFile == true, properties.isSymbolicLink != true, properties.linkCount == 1,
              let size = properties.fileSize, size <= Self.limit else { throw EngineError("Invalid local conversation.") }
        lines = try JSONDecoder().decode([Line].self, from: Data(contentsOf: file))
        // Never reorder a journal or break a matching start/result pair.
        var activities = [Activity]()
        var local = lines[...]
        for activity in record.activities {
            let date = (activity.start ?? activity.result)?.timestamp ?? 0
            while let line = local.first, line.date < date {
                activities.append(Activity(result: line.event, japanese: line.language == "ja"))
                local = local.dropFirst()
            }
            activities.append(activity)
        }
        activities += local.map { Activity(result: $0.event, japanese: $0.language == "ja") }
        record.activities = activities
    }

    mutating func store(_ events: [AgentEvent]) throws {
        for event in events {
            guard let kind = Kind(rawValue: event.operation), let date = event.timestamp,
                  event.webSources == nil, event.arguments?["web"] != "true", !event.message.isEmpty,
                  event.message.utf8.count < Self.limit / 2 else { continue }
            if lines.last?.date == date && lines.last?.kind == kind { continue }
            lines.append(Line(kind: kind, date: date, text: event.message, language: event.arguments?["language"]))
        }
        guard !lines.isEmpty else { return }
        let manager = FileManager.default
        let folder = file.deletingLastPathComponent()
        try manager.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try validateFolder()
        var data = try JSONEncoder().encode(lines)
        while data.count > Self.limit && !lines.isEmpty {
            lines.removeFirst(max(1, lines.count / 4))
            data = try JSONEncoder().encode(lines)
        }
        try data.write(to: file, options: .atomic)
    }
}
