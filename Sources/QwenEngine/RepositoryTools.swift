import Foundation

/// A read-only view of a local Git checkout. Use only its index, branch
/// pointer and objects. In particular do not load its config, hooks, filters,
/// worktree redirects, credential helpers, pager or external diff programs.
struct RepositoryQuery {
    let executable: URL
    let metadata: WorkspaceFiles
    let objects: WorkspaceFiles
    let path: String?
    let staged: Bool
    let arguments: [String]

    init(root: URL, path: String?, staged: String?) throws {
        guard staged == nil || staged == "true" || staged == "false" else {
            throw EngineError("staged must be true or false")
        }
        self.path = path
        self.staged = staged == "true"
        if let path { try WorkspacePaths.validate(path) }
        do {
            metadata = try WorkspaceFiles(root.appendingPathComponent(".git"))
            objects = try WorkspaceFiles(metadata.url.appendingPathComponent("objects"))
        } catch { throw EngineError("Select a checkout with a local .git directory. Linked worktrees are not supported.") }
        guard let git = ["/Applications/Xcode.app/Contents/Developer/usr/bin/git", "/Library/Developer/CommandLineTools/usr/bin/git"]
            .first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else { throw EngineError("Xcode Git is unavailable") }
        executable = URL(fileURLWithPath: git)
        var args = ["--no-pager", "--no-optional-locks", "--literal-pathspecs",
                    "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                    "-c", "safe.bareRepository=explicit", "-c", "log.showSignature=false",
                    "-c", "core.quotePath=false"]
        if let path {
            args += ["diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=all", "--no-color", "--unified=0"]
            if self.staged { args.append("--cached") }
            args += ["--", path]
        } else {
            args += ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--ignore-submodules=all"]
        }
        arguments = args
    }

    func prepare(in directory: URL) throws {
        try objects.checkIdentity()
        let copy = try WorkspaceFiles(directory)
        try copy.mkdir(".git/refs/heads", parents: true)
        let head = try metadata.text("HEAD", limit: 4096)
        let ref = head.trimmingCharacters(in: .whitespacesAndNewlines)
        if ref.hasPrefix("ref: refs/heads/") {
            let name = String(ref.dropFirst(5))
            try WorkspacePaths.validate(name)
            if try metadata.exists(name) {
                try copy.write(".git/" + name, data: metadata.read(name, limit: 4096))
            }
        } else if ref.count != 40 || !ref.allSatisfy(\.isHexDigit) {
            throw EngineError("Unsupported Git HEAD")
        }
        try copy.write(".git/HEAD", data: Data(head.utf8))
        for name in ["index", "packed-refs"] where try metadata.exists(name) {
            try copy.write(".git/" + name, data: metadata.read(name, limit: 64 << 20))
        }
    }

    func output(_ bytes: Data, original: WorkspaceFiles) throws -> String {
        if path != nil {
            guard !bytes.contains(0), let patch = String(data: bytes, encoding: .utf8) else {
                throw EngineError("Expected a UTF-8 diff")
            }
            let comparison = staged
                ? "Staged changes: HEAD (empty tree before the first commit) → Git index."
                : "Unstaged changes: Git index (staged snapshot) → working tree."
            if patch.isEmpty { return comparison + "\nNo tracked differences for this path." }
            return comparison + "\n" + Self.changedLines(bytes) + patch
        }
        var entries = [String]()
        for row in bytes.split(separator: 0) {
            guard row.count > 3, let name = String(data: row.dropFirst(3), encoding: .utf8),
                  (try? WorkspacePaths.validate(name)) != nil else { continue }
            // A tracked link or special file is absent from the snapshot.
            // Do not misreport that deliberate omission as a user deletion.
            if row.dropFirst().first == 68, (try? original.exists(name)) != false { continue }
            entries.append(String(decoding: row.prefix(3), as: UTF8.self) + name)
            if entries.count == 200 { entries.append("… (first 200 visible entries)"); break }
        }
        return entries.isEmpty ? "No changes in visible files." :
            "Git status: first column = staged, second column = unstaged. ?? = untracked.\n" + entries.joined(separator: "\n")
    }

    /// With zero context a hunk covers only changed lines. The old and new
    /// sides can start at different positions, or one side can be empty.
    private static func changedLines(_ patch: Data) -> String {
        func range(_ field: Substring, sign: Character) -> String? {
            guard field.first == sign else { return nil }
            let parts = field.dropFirst().split(separator: ",", omittingEmptySubsequences: false)
            guard (1...2).contains(parts.count), let start = Int32(parts[0]), start >= 0,
                  let count = Int32(parts.count == 2 ? parts[1] : "1"), count >= 0 else { return nil }
            if count == 0 { return "none" }
            return count == 1 ? String(start) : "\(start)–\(Int64(start) + Int64(count) - 1)"
        }
        var summary = [String]()
        var start = patch.startIndex
        for end in patch.indices where patch[end] == 10 {
            let line = patch[start..<end]
            start = end + 1
            guard line.starts(with: "@@ -".utf8) else { continue }
            if summary.count == 20 { summary.append("…"); break }
            let header = String(decoding: line.prefix(100), as: UTF8.self).split(separator: " ", maxSplits: 3)
            guard header.count == 4, let old = range(header[1], sign: "-"), let new = range(header[2], sign: "+") else { continue }
            summary.append("old (-) \(old) → new (+) \(new)")
        }
        return summary.isEmpty ? "" : "Changed lines (1-based): " + summary.joined(separator: ", ") + "\n"
    }
}
