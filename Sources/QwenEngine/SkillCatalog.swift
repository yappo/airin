import Darwin
import Foundation
import Yams

/// Only this metadata crosses over to the picker. Real paths and document
/// bodies stay on the engine side of the session boundary.
public struct SkillInfo: Identifiable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let description: String
    public let source: String
    public let displayName: String?
    public let shortDescription: String?
    public let defaultPrompt: String?
    public let dependencies: [String]
    public let implicit: Bool
    public let revision: String
}

struct SkillRoot {
    let key: String
    let label: String
    let url: URL
}

struct SkillEntry {
    let info: SkillInfo
    let directory: URL

    struct Contents {
        let markdown: String
        let metadata: String?
        let revision: String

        init(_ files: WorkspaceFiles) throws {
            let text = try files.text("SKILL.md")
            let options = try files.exists("agents/openai.yaml") ? files.text("agents/openai.yaml", limit: 64 << 10) : nil
            markdown = text
            metadata = options
            revision = guidanceDigest(Data((text + "\0" + (options ?? "")).utf8))
        }
    }

    func open() throws -> (WorkspaceFiles, String) {
        let files = try WorkspaceFiles(directory)
        let current = try Contents(files)
        guard current.revision == info.revision else {
            throw EngineError("\(info.source) changed since the list loaded. Select it again.")
        }
        return (files, current.markdown)
    }
}

private struct SkillManifest: Decodable {
    let name: String?
    let description: String

    static func parse(_ text: String) throws -> Self {
        let normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
        let content = normalized.dropFirst(normalized.hasPrefix("\u{feff}") ? 1 : 0)
        var lines = content.split(separator: "\n", omittingEmptySubsequences: false)[...]
        guard lines.popFirst()?.trimmingCharacters(in: .whitespaces) == "---",
              let close = lines.firstIndex(where: { $0.hasPrefix("---") && $0.dropFirst(3).allSatisfy(\.isWhitespace) }) else {
            throw EngineError("Start SKILL.md with a YAML header between --- lines.")
        }
        return try SkillYAML.decode(Self.self, text: lines[..<close].joined(separator: "\n"))
    }
}

private struct SkillMetadata: Decodable {
    struct Interface: Decodable {
        let display_name: String?
        let short_description: String?
        let default_prompt: String?
    }
    struct Policy: Decodable {
        let allow_implicit_invocation: Bool?
    }
    struct Dependencies: Decodable {
        struct Tool: Decodable {
            let type: String
            let value: String
        }
        let tools: [Tool]?
    }
    let interface: Interface?
    let policy: Policy?
    let dependencies: Dependencies?
}

private enum SkillYAML {
    static func decode<T: Decodable>(_ type: T.Type, text: String) throws -> T {
        // Metadata has a shallow, bounded schema. Reject duplicate keys, in
        // particular two conflicting invocation policies, before decoding.
        guard text.utf8.count <= 64 << 10,
              text.utf8.split(separator: 10).allSatisfy({ line in
                  // Bound deeply indented block collections before Yams
                  // constructs the recursive node tree.
                  line.prefix(256).prefix { $0 == 32 || $0 == 45 || $0 == 9 }.count < 256
              }),
              text.utf8.lazy.filter({ $0 == 91 || $0 == 123 }).prefix(256).count < 256,
              let root = try Yams.compose(yaml: text) else { throw EngineError("Invalid skill metadata") }
        var remaining = 8192
        func validate(_ node: Node, depth: Int, inPolicy: Bool = false) throws {
            // Yams can expand aliases to nodes before decoding them.
            remaining -= 1
            guard depth < 32 && remaining >= 0 else { throw EngineError("Oversized skill metadata") }
            switch node {
            case .mapping(let pairs):
                var keys = Set<String>()
                for (key, value) in pairs {
                    guard let field = key.string, keys.insert(field).inserted else { throw EngineError("Duplicate skill key") }
                    if type == SkillMetadata.self {
                        // Decodable ignores unknown keys. A misspelling in
                        // policy or a misplaced opt-out must not become opt-in.
                        if inPolicy {
                            guard field == "allow_implicit_invocation",
                                  value.tag.rawValue == Tag.Name.bool.rawValue,
                                  ["true", "false"].contains(value.string?.lowercased() ?? "") else {
                                throw EngineError("Invalid skill invocation policy")
                            }
                        } else {
                            let key = field.lowercased()
                            guard key != "allow_implicit_invocation", !key.hasPrefix("policy."),
                                  key != "policy" || (field == "policy" && depth == 0 && value.mapping != nil) else {
                                throw EngineError("Misplaced skill policy")
                            }
                        }
                    }
                    try validate(value, depth: depth + 1, inPolicy: field == "policy")
                }
            case .sequence(let items):
                for item in items { try validate(item, depth: depth + 1) }
            case .scalar: break
            case .alias: throw EngineError("Unsupported YAML alias")
            }
        }
        try validate(root, depth: 0)
        return try YAMLDecoder().decode(T.self, from: root)
    }
}

struct SkillCatalog {
    private(set) var entries: [SkillEntry] = []

    mutating func discover(roots: [SkillRoot], config: GuidanceConfig, warnings: inout [String]) throws {
        var seen = Set<String>()
        var visited = 0
        for root in roots where seen.insert(root.url.standardizedFileURL.path).inserted {
            do {
                guard let folder = try GuidanceResolver.optionalDirectory(root.url) else { continue }
                try scan(folder, prefix: "", root: root, config: config, visited: &visited, warnings: &warnings)
            } catch is CancellationError { throw CancellationError() }
            catch {
                warnings.append("Cannot access \(root.label). Check links, permissions and file count.")
            }
        }
    }

    private mutating func scan(_ folder: WorkspaceFiles, prefix: String, root: SkillRoot, config: GuidanceConfig,
                               visited: inout Int, warnings: inout [String]) throws {
        for name in try folder.entries(limit: 4096) where !name.hasPrefix(".") {
            try Task.checkCancellation()
            visited += 1
            guard visited <= 4096 else { throw EngineError("Too many skill folders") }
            let relative = prefix + name
            let source = root.label + "/" + relative + "/SKILL.md"
            do {
                let type = try folder.entryType(name)
                if type == S_IFLNK { warnings.append("Skipped link: \(root.label)/\(relative).") }
                guard type == S_IFDIR else { continue }
                let url = folder.url.appendingPathComponent(name, isDirectory: true)
                let sub = try WorkspaceFiles(url)
                guard try sub.exists("SKILL.md") else {
                    if relative.utf8.filter({ $0 == 47 }).count < 5 {
                        try scan(sub, prefix: relative + "/", root: root, config: config, visited: &visited, warnings: &warnings)
                    }
                    continue
                }
                let contents = try SkillEntry.Contents(sub)
                let fields: SkillManifest
                do { fields = try SkillManifest.parse(contents.markdown) }
                catch {
                    warnings.append("Start \(source) with a YAML header containing name and description.")
                    continue
                }
                let metadata: SkillMetadata?
                do { metadata = try contents.metadata.map { try SkillYAML.decode(SkillMetadata.self, text: $0) } }
                catch {
                    warnings.append("Skipped skill due to invalid format or policy in \(root.label)/\(relative)/agents/openai.yaml.")
                    continue
                }
                let declaredName = fields.name?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let skillName = declaredName.isEmpty ? name : declaredName
                let description = fields.description.split(whereSeparator: \.isWhitespace).joined(separator: " ")
                guard Self.validName(skillName), !description.isEmpty, description.count <= 1024 else {
                    warnings.append("Check name and description in \(source).")
                    continue
                }
                if declaredName.isEmpty { warnings.append("Used the folder name for \(source).") }
                let ui = metadata?.interface
                let dependencies = metadata?.dependencies?.tools?.map { $0.type + "/" + $0.value } ?? []
                let info = SkillInfo(id: root.key + ":" + relative, name: skillName,
                    description: description, source: source, displayName: ui?.display_name,
                    shortDescription: ui?.short_description, defaultPrompt: ui?.default_prompt,
                    dependencies: dependencies, implicit: metadata?.policy?.allow_implicit_invocation ?? true,
                    revision: contents.revision)
                guard config.enabled(info, path: url.appendingPathComponent("SKILL.md").path) else {
                    warnings.append("\(source) is disabled in settings.")
                    continue
                }
                entries.append(SkillEntry(info: info, directory: url))
            } catch is CancellationError { throw CancellationError() }
            catch {
                warnings.append("Cannot use \(source). Check SKILL.md, agents/openai.yaml, links and read permissions.")
            }
        }
    }

    private static func validName(_ name: String) -> Bool {
        (1...64).contains(name.utf8.count) && !name.hasPrefix("-") && !name.hasSuffix("-") &&
        !name.contains("--") && name.utf8.allSatisfy { (97...122).contains($0) || (48...57).contains($0) || $0 == 45 }
    }

    func resolve(_ identifier: String) throws -> SkillEntry {
        try Self.resolve(identifier, in: entries, info: { $0.info })
    }

    static func resolve<T>(_ identifier: String, in items: [T], info: (T) -> SkillInfo) throws -> T {
        if let skill = items.first(where: { info($0).id == identifier }) { return skill }
        let matches = items.filter { info($0).name == identifier }
        guard let first = matches.first else { throw EngineError("Skill \(identifier) is unavailable.") }
        guard matches.count == 1 else {
            throw EngineError("Multiple skills match \(identifier). Select one from the list or pass one of these IDs to --skill:\n" + matches.map { info($0).id }.joined(separator: "\n"))
        }
        return first
    }

    /// Dollar mentions are only recognized in newly typed user text.
    /// Ignore shell variables, escaped dollars, and fenced or inline code.
    func mentions(in text: String) -> [String] {
        guard !entries.isEmpty, text.contains("$") else { return [] }
        let names = Set(entries.map(\.info.name))
        var result = [String]()
        SkillText.forEachProseSegment(in: text) { segment in
            for match in segment.matches(of: /(?:^|[^A-Za-z0-9_$\\])\$([a-z0-9][a-z0-9-]{0,63})(?![A-Za-z0-9_-])/) {
                let key = String(match.1)
                if names.contains(key) { result.append(key) }
            }
        }
        return result
    }
}

/// The editor and the request parser must agree about quoted code. In
/// particular, a shorter fence inside a Markdown example does not end it.
package enum SkillText {
    package static func endsInProse(_ text: String) -> Bool {
        var visible = false
        forEachProseSegment(in: text) { segment in
            if segment.endIndex == text.endIndex { visible = true }
        }
        return visible
    }

    static func forEachProseSegment(in text: String, _ visit: (Substring) -> Void) {
        var fence: Substring?
        var inline = 0
        for line in text.split(whereSeparator: \.isNewline) {
            let trimmed = line.drop(while: \.isWhitespace)
            if let delimiter = fence {
                if trimmed.hasPrefix(delimiter),
                   trimmed.drop(while: { $0 == delimiter.first }).allSatisfy(\.isWhitespace) { fence = nil }
                continue
            }
            if inline == 0, trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                fence = trimmed.prefix { $0 == trimmed.first }
                continue
            }
            var rest = line
            while let tick = rest.firstIndex(of: "`") {
                if inline == 0 { visit(rest[..<tick]) }
                let delimiter = rest[tick...].prefix { $0 == "`" }
                if inline == 0 { inline = delimiter.count }
                else if inline == delimiter.count { inline = 0 }
                rest = rest[delimiter.endIndex...]
            }
            if inline == 0 { visit(rest) }
        }
    }
}
