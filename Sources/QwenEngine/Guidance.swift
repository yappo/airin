import CryptoKit
import Darwin
import Foundation
import TOMLDecoder

public enum GuidanceMode: String, CaseIterable, Sendable {
    case workspace, codex, off

    public var title: String {
        switch self {
        case .workspace: "Project Folder"
        case .codex: "Share with Codex"
        case .off: "Off"
        }
    }
}

/// Only the caller chooses the profile and explicit selections. Neither a
/// project configuration nor a reopened journal can enable a wider profile.
public struct GuidanceOptions: Sendable {
    public var mode: GuidanceMode
    public var skills: [String]
    public var expectedRevisions: [String: String]

    public init(mode: GuidanceMode = .workspace, skills: [String] = [], expectedRevisions: [String: String] = [:]) {
        self.mode = mode
        self.skills = skills
        self.expectedRevisions = expectedRevisions
    }
}

public struct GuidanceOverview: Sendable {
    public struct Source: Identifiable, Sendable {
        public let id: String
        public let bytes: Int
        public let revision: String
    }
    public let instructions: [Source]
    public let skills: [SkillInfo]
    public let warnings: [String]

    public func resolveSkill(_ identifier: String) throws -> SkillInfo {
        try SkillCatalog.resolve(identifier, in: skills, info: { $0 })
    }

    public static func discover(in directory: URL, mode: GuidanceMode = .workspace) throws -> Self {
        try GuidanceResolver(directory: directory, mode: mode).overview
    }
}

struct GuidanceLocations {
    let home: URL
    let codex: URL
    let admin: URL

    // macOS publishes these system locations through /private. Normalize
    // only the known prefixes, never resolve a symlink inside a skill root.
    static func localPath(_ path: String) -> String {
        let name = path.hasSuffix("/") && path != "/" ? String(path.dropLast()) : path
        if ["/tmp", "/var", "/etc"].contains(where: { name == $0 || name.hasPrefix($0 + "/") }) {
            return "/private" + name
        }
        return name
    }

    static func current(codexHome: String? = ProcessInfo.processInfo.environment["CODEX_HOME"]) -> Self {
        let home = FileManager.default.homeDirectoryForCurrentUser
        // An explicit relative home is relative to the caller, never an
        // instruction to silently read the default personal profile.
        let codex = codexHome.flatMap { path -> URL? in
            guard !path.isEmpty else { return nil }
            let absolute = URL(fileURLWithPath: path, isDirectory: true).absoluteURL.path
            return URL(fileURLWithPath: localPath(absolute), isDirectory: true)
        }
        return Self(home: home, codex: codex ?? home.appendingPathComponent(".codex"),
                    admin: URL(fileURLWithPath: "/private/etc/codex/skills", isDirectory: true))
    }
}

struct GuidanceConfig: Decodable {
    struct Project: Decodable {
        enum Trust: String, Decodable { case trusted, untrusted }
        let trust_level: Trust?
    }

    struct Skills: Decodable {
        struct Rule: Decodable {
            let path: String?
            let name: String?
            let enabled: Bool
        }
        let config: [Rule]?
        let max_context_tokens: Int?
    }

    var projects: [String: Project]?
    var project_root_markers: [String]?
    var project_doc_fallback_filenames: [String]?
    var project_doc_max_bytes: Int?
    var skills: Skills?

    static func read(from folder: WorkspaceFiles?) throws -> Self {
        guard let folder, try folder.exists("config.toml") else { return Self() }
        // The file can also contain credentials. Never echo a TOML error or
        // silently fall back to permissive defaults if its policy is invalid.
        do {
            let config = try TOMLDecoder().decode(Self.self, from: folder.text("config.toml", limit: 4 << 20))
            guard (config.project_doc_max_bytes ?? 0) >= 0,
                  (config.skills?.max_context_tokens ?? 1) > 0,
                  config.skills?.config?.allSatisfy({ rule in
                      (rule.name == nil) != (rule.path == nil) && (rule.path?.hasPrefix("/") ?? true)
                  }) != false else { throw EngineError("Invalid guidance options") }
            return config
        } catch {
            throw EngineError("Cannot read Codex config.toml. Check your settings or switch to Project Folder.")
        }
    }

    var filenames: [String] {
        ["AGENTS.override.md", "AGENTS.md"] + (project_doc_fallback_filenames ?? []).filter {
            WorkspacePaths.valid($0) && !WorkspacePaths.excluded($0)
        }
    }

    func protects(_ name: String) -> Bool {
        let fallback = Set((project_doc_fallback_filenames ?? []).map { $0.lowercased() })
        return WorkspacePaths.components(name).contains { fallback.contains($0.lowercased()) }
    }

    var byteLimit: Int { project_doc_max_bytes ?? (32 << 10) }
    var markers: [String] { (project_root_markers ?? [".git"]).filter(WorkspacePaths.valid) }

    func enabled(_ skill: SkillInfo, path: String) -> Bool {
        skills?.config?.last(where: { $0.name == skill.name || $0.path.map(GuidanceLocations.localPath) == path })?.enabled ?? true
    }
}

func guidanceDigest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

struct GuidanceDocument {
    let source: GuidanceOverview.Source
    let text: String

    var prompt: String { "Instructions for \(source.id):\n" + text }

    static func read(in files: WorkspaceFiles, label: String, names: [String], global: Bool = false,
                     remaining: inout Int, warnings: inout [String]) throws -> Self? {
        for name in names {
            guard let type = try files.entryType(name) else { continue }
            let id = label + "/" + name
            if type == S_IFDIR { continue }
            guard type == S_IFREG else {
                warnings.append("Skipped \(id) because it is a link or special file.")
                return nil
            }
            let (input, info) = try files.file(name)
            defer { try? input.close() }
            let total = Int(info.st_size)
            guard remaining > 0 else {
                warnings.append("Size limit reached. Omitted \(total) bytes from \(id).")
                return nil
            }
            // Even a hand-edited config cannot request an unbounded allocation.
            guard min(total, remaining) <= 1 << 20 else { throw EngineError("\(id) exceeds 1 MiB.") }
            let count = min(total, remaining)
            let data = try input.read(upToCount: count) ?? Data()
            guard data.count == count, !data.contains(0) else { throw EngineError("Could not read \(id).") }
            var text = String(data: data, encoding: .utf8)
            if text == nil && count < total {
                for trim in 1...min(3, count) {
                    if let prefix = String(data: data.dropLast(trim), encoding: .utf8) {
                        text = prefix
                        break
                    }
                }
            }
            guard let text else { throw EngineError("Save \(id) as UTF-8.") }
            let bytes = text.utf8.count
            if count < total {
                warnings.append("Used \(bytes) of \(total) bytes from \(id).")
                remaining = 0
            }
            if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                if global { continue }
                return nil
            }
            if count == total { remaining -= bytes }
            return Self(source: .init(id: id, bytes: bytes, revision: guidanceDigest(Data(text.utf8))), text: text)
        }
        return nil
    }
}

/// Resolves a snapshot without loading model weights, creating a session or
/// changing the set of files available to normal project tools.
struct GuidanceResolver {
    let root: WorkspaceFiles
    var directory: URL { root.url }
    let mode: GuidanceMode
    private(set) var config = GuidanceConfig()
    private(set) var documents: [GuidanceDocument] = []
    private(set) var catalog = SkillCatalog()
    private(set) var warnings: [String] = []
    private(set) var remaining = 0
    private(set) var projectAllowed = false

    // Do not discover a second copy of a managed skill through list_files,
    // search_files, or compiler inputs (including Swift scripts).
    func managesSkillPath(_ path: String) -> Bool {
        guard mode != .off, path.utf8.first == 46 else { return false }
        let parts = WorkspacePaths.components(path)
        return parts.count >= 2 && parts[0].lowercased() == ".agents" && parts[1].lowercased() == "skills"
    }

    func checkProjectPath(_ path: String) throws {
        if managesSkillPath(path) {
            throw EngineError("Use the skill tools for selected skills. To edit skill definitions, open the project with guidance off.")
        }
    }

    var overview: GuidanceOverview {
        GuidanceOverview(instructions: documents.map(\.source), skills: catalog.entries.map(\.info), warnings: warnings)
    }

    init(directory: URL, mode: GuidanceMode, locations: GuidanceLocations = .current()) throws {
        root = try WorkspaceFiles(WorkspacePaths.projectDirectory(directory))
        self.mode = mode
        guard mode != .off else { return }
        var chain = [root]
        var roots = [SkillRoot]()
        if mode == .codex {
            let global = try Self.optionalDirectory(locations.codex)
            config = try GuidanceConfig.read(from: global)
            let ignored = (config.project_doc_fallback_filenames ?? []).count + 2 - config.filenames.count
                        + (config.project_root_markers ?? [".git"]).count - config.markers.count
            if ignored > 0 {
                warnings.append("Ignored settings with invalid or private filenames: \(ignored).")
            }
            if let global {
                var size = 1 << 20
                if let file = try GuidanceDocument.read(in: global, label: "CODEX_HOME",
                    names: ["AGENTS.override.md", "AGENTS.md"], global: true, remaining: &size, warnings: &warnings) {
                    documents.append(file)
                }
            }
            chain = try Self.projectChain(from: root, markers: config.markers)
        }
        let untrusted = Set((config.projects ?? [:]).compactMap { name, project in
            project.trust_level == .untrusted ? GuidanceLocations.localPath(name) : nil
        })
        projectAllowed = !chain.contains { untrusted.contains($0.url.path) }
        if projectAllowed {
            remaining = config.byteLimit
            for (depth, files) in chain.enumerated().reversed() {
                let label = depth == 0 ? "." : String(String(repeating: "../", count: depth).dropLast())
                if config.byteLimit > 0, let file = try GuidanceDocument.read(in: files, label: label,
                    names: config.filenames, remaining: &remaining, warnings: &warnings) {
                    documents.append(file)
                }
            }
            for (depth, files) in chain.enumerated() {
                let base = String(repeating: "../", count: depth)
                roots.append(SkillRoot(key: depth == 0 ? "workspace" : "parent\(depth)",
                    label: base + ".agents/skills", url: files.url.appendingPathComponent(".agents/skills")))
            }
        } else {
            warnings.append("Codex marks this project as untrusted. Its instructions and skills are disabled.")
        }
        if mode == .codex {
            roots += [
                SkillRoot(key: "user", label: "~/.agents/skills", url: locations.home.appendingPathComponent(".agents/skills")),
                SkillRoot(key: "codex", label: "CODEX_HOME/skills", url: locations.codex.appendingPathComponent("skills")),
                SkillRoot(key: "admin", label: "/etc/codex/skills", url: locations.admin)
            ]
        }
        try catalog.discover(roots: roots, config: config, warnings: &warnings)
    }

    static func optionalDirectory(_ url: URL) throws -> WorkspaceFiles? {
        // lstat is for absence only. WorkspaceFiles opens every component with
        // O_NOFOLLOW_ANY and verifies the selected directory on further reads.
        var info = stat()
        if lstat(url.path, &info) != 0 && errno == ENOENT { return nil }
        return try WorkspaceFiles(url)
    }

    private static func projectChain(from workspace: WorkspaceFiles, markers: [String]) throws -> [WorkspaceFiles] {
        guard !markers.isEmpty else { return [workspace] }
        var chain = [workspace]
        var files = workspace
        while true {
            for marker in markers {
                if let type = try files.entryType(marker), type == S_IFDIR || type == S_IFREG { return chain }
            }
            let parent = files.url.deletingLastPathComponent()
            if parent.path == "/" || parent.path == files.url.path { return [workspace] }
            files = try WorkspaceFiles(parent)
            chain.append(files)
        }
    }
}
