import Foundation

/// Temporary input for run_program. Never part of the user's sources,
/// the published build, or the set of modified workspace files.
struct TestFixture {
    enum Kind {
        case file(String)
        case directory
        case link(String)
    }

    let path: String
    let kind: Kind

    init(_ arguments: [String: String]) throws {
        guard let path = arguments["path"] else { throw EngineError("A test path is required") }
        try WorkspacePaths.validate(path)
        self.path = path
        let contents = arguments["content"] ?? ""
        let target = arguments["target"]
        switch arguments["kind"] ?? "file" {
        case "file" where target == nil:
            guard contents.utf8.count <= 1 << 20, !contents.utf8.contains(0) else {
                throw EngineError("A test file must be UTF-8 text of at most 1 MiB")
            }
            kind = .file(contents)
        case "directory" where target == nil && contents.isEmpty:
            kind = .directory
        case "symlink" where contents.isEmpty:
            kind = .link(try WorkspacePaths.linkTarget(target ?? "", at: path))
        default:
            throw EngineError("Use file with optional content, directory, or symlink with a relative target.")
        }
    }

    var description: String {
        switch kind {
        case let .file(text): "File: \(path)\n\n" + text
        case .directory: "Folder: " + path
        case let .link(target): "Link: \(path) → \(target)"
        }
    }
}
