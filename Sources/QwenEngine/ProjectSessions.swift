import Foundation

/// The optional UUID names a conversation, never a different working tree.
/// The original conversation keeps its original path and lock.
package enum ProjectSessions {
    package static func path(_ id: UUID?) -> String {
        id.map { ".qwen-agent/sessions/" + $0.uuidString } ?? ".qwen-agent"
    }

    package static func directory(_ root: URL, _ id: UUID?) -> URL {
        root.appendingPathComponent(path(id), isDirectory: true)
    }

    package static func additional(in root: URL) throws -> [UUID] {
        let directory = try WorkspacePaths.projectDirectory(root)
        let files = try WorkspaceFiles(directory)
        guard try files.entryType(".qwen-agent/sessions") == S_IFDIR else { return [] }
        let sessions = try WorkspaceFiles(directory.appendingPathComponent(".qwen-agent/sessions"))
        return try sessions.entries(limit: 10_000).compactMap { name in
            guard let id = UUID(uuidString: name), id.uuidString == name,
                  try sessions.entryType(name) == S_IFDIR else { return nil }
            return id
        }
    }

    // An additional conversation can be the first one to commit changes. The
    // reserved primary location is still available in this specific container.
    private static func containerOnly(_ root: WorkspaceFiles) throws -> Bool {
        guard try root.entryType("sessions") == S_IFDIR else { return false }
        let metadata: Set<String> = ["sessions", "session.lock", ".gitignore"]
        return try root.entries(limit: 10_000).allSatisfy(metadata.contains)
    }

    package static func primaryIsEmpty(in project: URL) throws -> Bool {
        let directory = try WorkspacePaths.projectDirectory(project)
        return try containerOnly(WorkspaceFiles(self.directory(directory, nil)))
    }

    static func open(parent: WorkspaceFiles, id: UUID?, resume: Bool) throws -> (WorkspaceFiles, WorkspaceSessionLock) {
        let exists = try parent.exists(".qwen-agent")
        if !exists {
            guard !resume else { throw EngineError("No existing session to resume") }
            try parent.mkdir(".qwen-agent", parents: false, mode: 0o700)
        }
        let root = try WorkspaceFiles(directory(parent.url, nil))
        if id == nil && exists && !resume {
            guard try containerOnly(root) else { throw EngineError("Use resume to continue the existing session") }
        }
        let lock = try WorkspaceSessionLock(root.file("session.lock", flags: O_RDWR | O_CREAT).0)
        let journal: WorkspaceFiles
        if let id {
            if !resume {
                if try !root.exists("sessions") { try root.mkdir("sessions", parents: false, mode: 0o700) }
                let folder = try WorkspaceFiles(root.url.appendingPathComponent("sessions"))
                try folder.mkdir(id.uuidString, parents: false, mode: 0o700)
            }
            journal = try WorkspaceFiles(directory(parent.url, id))
        } else {
            if exists && !resume {
                guard try containerOnly(root) else { throw EngineError("Use resume to continue the existing session") }
            }
            journal = root
        }
        if resume {
            guard try journal.exists("request.txt") else { throw EngineError("No existing session to resume") }
            for name in ["request.txt", "instructions.txt", "events.jsonl", "program"] where try journal.exists(name) {
                let (existing, _) = try journal.file(name)
                try existing.close()
            }
        }
        if try !root.exists(".gitignore") { try root.write(".gitignore", data: Data("*\n".utf8)) }
        return (journal, lock)
    }
}
