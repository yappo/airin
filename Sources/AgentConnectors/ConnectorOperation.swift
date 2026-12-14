import CryptoKit
import Foundation
import JSONSchema
import MCP

private func json<T: Encodable>(_ value: T) throws -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    return try encoder.encode(value)
}

/// Public discovery data stays separate from the per-request read permission.
/// The host only offers operations selected by a person from a trusted server.
package struct ConnectorOperation: Sendable, Identifiable {
    package var id: String { name }
    package let name: String
    package let summary: String
    package let schema: String
    package let fingerprint: String
    package let readOnlyHint: Bool?
    package let unavailableReason: String?
    let tool: Tool

    init(_ tool: Tool) throws {
        self.tool = tool
        name = tool.name
        summary = tool.description ?? tool.title ?? ""
        readOnlyHint = tool.annotations.readOnlyHint
        let data = try json(tool)
        guard data.count <= 512 << 10 else { throw ConnectorError.tooLarge }
        fingerprint = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        schema = String(decoding: try json(tool.inputSchema), as: UTF8.self)
        if !Self.validName(name) || !tool.isVisibleToModel {
            unavailableReason = "Unavailable to the model"
        } else if tool.annotations.readOnlyHint == false || tool.annotations.destructiveHint == true {
            unavailableReason = "Tools that modify or delete data are unsupported"
        } else if tool.execution?.taskSupport == .required {
            unavailableReason = "Requires background execution"
        } else if schema.utf8.count > 32 << 10 || tool.inputSchema.objectValue?["type"] != "object"
                    || !Self.supported(tool.inputSchema) || !Self.supported(tool.outputSchema) {
            unavailableReason = "Unsupported data format"
        } else {
            unavailableReason = nil
        }
    }

    static func validName(_ s: String) -> Bool {
        (1...128).contains(s.utf8.count) && s.allSatisfy {
            $0.isASCII && ($0.isLetter || $0.isNumber || "_.-".contains($0))
        }
    }

    // Bound expansion before passing schemas to the validator. Only local,
    // acyclic references to this document's own $defs are supported. Do not
    // change base URIs, fetch schemas, or run regexes supplied by the server.
    private static func supported(_ schema: Value?) -> Bool {
        guard let schema else { return true }
        guard let root = schema.objectValue else { return false }
        let definitions = root["$defs"]?.objectValue ?? [:]
        var budget = 16_384
        func check(_ value: Value, depth: Int) -> Bool {
            budget -= 1
            guard budget >= 0, depth <= 40 else { return false }
            switch value {
            case let .object(fields):
                if let dialect = fields["$schema"], dialect != "https://json-schema.org/draft/2020-12/schema" { return false }
                if fields["$dynamicRef"] != nil || fields["$id"] != nil || fields["pattern"]?.stringValue != nil
                    || fields["patternProperties"] != nil { return false }
                if let ref = fields["$ref"] {
                    let prefix = "#/$defs/"
                    guard let pointer = ref.stringValue, pointer.hasPrefix(prefix) else { return false }
                    let key = String(pointer.dropFirst(prefix.count))
                    guard validName(key), let target = definitions[key], check(target, depth: depth + 1) else { return false }
                }
                return fields.values.allSatisfy { check($0, depth: depth + 1) }
            case let .array(items): return items.allSatisfy { check($0, depth: depth + 1) }
            default: return true
            }
        }
        return check(schema, depth: 0)
    }

    package func prepare(_ input: String) throws -> PreparedRead {
        guard unavailableReason == nil else { throw ConnectorError.schema }
        guard input.utf8.count <= 16 << 10, let data = input.data(using: .utf8),
              let parsed = try? JSONValue.parse(data),
              try Self.memberCount(parsed) == Self.countSeparators(data),
              let args = try? JSONDecoder().decode([String: Value].self, from: data),
              let encoded = try? json(args), let canonical = try? JSONValue.parse(encoded), parsed == canonical
        else { throw ConnectorError.input }
        guard try validator(for: schema).validate(canonical).isValid else { throw ConnectorError.input }
        if let output = tool.outputSchema {
            _ = try validator(for: String(decoding: json(output), as: UTF8.self))
        }
        // A model must never smuggle extra top-level fields into a permissive
        // schema just because additionalProperties was left unspecified.
        let properties = tool.inputSchema.objectValue?["properties"]?.objectValue ?? [:]
        guard args.keys.allSatisfy({ properties[$0] != nil }) else { throw ConnectorError.input }
        return PreparedRead(operation: self, arguments: args, display: String(decoding: encoded, as: UTF8.self))
    }

    // The parser accepts repeated keys (last wins). A valid JSON document has
    // one colon outside strings per member, including nested objects. Compare
    // with the decoded tree before any approval or conversion to MCP.Value.
    private static func countSeparators(_ data: Data) -> Int {
        var count = 0, quoted = false, escaped = false
        for byte in data {
            if escaped { escaped = false }
            else if byte == 92 && quoted { escaped = true }
            else if byte == 34 { quoted.toggle() }
            else if byte == 58 && !quoted { count += 1 }
        }
        return count
    }

    private static func memberCount(_ value: JSONValue, depth: Int = 0) throws -> Int {
        guard depth <= 32 else { throw ConnectorError.input }
        switch value {
        case let .object(map): return try map.values.reduce(map.count) { $0 + (try memberCount($1, depth: depth + 1)) }
        case let .array(items): return try items.reduce(0) { $0 + (try memberCount($1, depth: depth + 1)) }
        default: return 0
        }
    }

    private func validator(for document: String) throws -> Schema {
        guard let validator = try? Schema(instance: document),
              (try? validator.validateAgainstMetaSchema().isValid) == true else { throw ConnectorError.schema }
        return validator
    }

    // Validate the original output first. Never pass opaque continuation
    // tokens to the model. Pagination belongs to the connection, not the LLM.
    private func render(_ value: JSONValue, partial: inout Bool) throws -> String {
        func clean(_ value: JSONValue, depth: Int) throws -> JSONValue {
            guard depth <= 40 else { throw ConnectorError.tooLarge }
            switch value {
            case var .object(fields):
                for key in ["nextPageToken", "nextCursor", "next_page_token", "next_cursor", "@odata.nextLink"] {
                    if let cursor = fields.removeValue(forKey: key), cursor != .null && cursor != "" { partial = true }
                }
                if fields["has_more"] == true || fields["hasMore"] == true || fields["hasNextPage"] == true
                    || fields["truncated"] == true { partial = true }
                return .object(try fields.mapValues { try clean($0, depth: depth + 1) })
            case let .array(items): return .array(try items.map { try clean($0, depth: depth + 1) })
            default: return value
            }
        }
        return try clean(value, depth: 0).serialized()
    }

    // Only the server's explicit links can be displayed as references. Never
    // follow them here or put signed queries, local paths or credentials in a citation.
    private func references(_ result: CallTool.Result) -> [String] {
        var urls = [String]()
        func add(_ string: String) {
            guard urls.count < 3, !urls.contains(string), string.utf8.count <= 1024, string.safeLabel,
                  let parts = URLComponents(string: string, encodingInvalidCharacters: false),
                  parts.scheme == "https", parts.host?.isEmpty == false, parts.user == nil, parts.password == nil,
                  parts.fragment == nil, parts.query == nil, parts.url?.absoluteString == string else { return }
            urls.append(string)
        }
        if let item = result.structuredContent?.objectValue {
            for key in ["html_url", "htmlLink", "webViewLink", "permalink", "web_url"] {
                if let url = item[key]?.stringValue { add(url) }
            }
        }
        for block in result.content {
            switch block {
            case let .resourceLink(resource): add(resource.uri)
            case let .resource(resource, _, _) where result.structuredContent == nil:
                if case .text = resource.body { add(resource.uri) }
            default: break
            }
        }
        return urls
    }

    func evidence(_ result: CallTool.Result) throws -> ConnectorEvidence {
        guard !result.isError else { throw ConnectorError("Could not read from the server. Check filters and permissions.") }
        guard result.inputRequirement == nil else { throw ConnectorError("The server requires additional confirmation.") }
        var text: String
        var partial = false
        if let value = result.structuredContent {
            let data = try json(value)
            guard data.count <= 512 << 10 else { throw ConnectorError.tooLarge }
            let parsed = try JSONValue.parse(data)
            if let output = tool.outputSchema {
                let schema = try validator(for: String(decoding: json(output), as: UTF8.self))
                guard schema.validate(parsed).isValid else { throw ConnectorError.result }
            }
            partial = result.content.contains {
                switch $0 {
                case .text, .resourceLink: false
                default: true
                }
            }
            text = try render(parsed, partial: &partial)
        } else {
            guard tool.outputSchema == nil else { throw ConnectorError.result }
            text = try result.content.compactMap { item -> String? in
                let string: String
                switch item {
                case .text(let value, _, _): string = value
                case .resource(let resource, _, _):
                    guard case .text(let value) = resource.body else { partial = true; return nil }
                    string = value
                case .resourceLink: return nil
                default:
                    partial = true
                    return nil
                }
                let first = string.first(where: { !$0.isWhitespace })
                if first == "{" || first == "[", let value = try? JSONValue.parse(string) {
                    return try render(value, partial: &partial)
                }
                return string
            }.joined(separator: "\n")
        }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ConnectorError("The server returned no text to support an answer.")
        }
        if text.utf8.count > 64 << 10 {
            text = String(decoding: text.utf8.prefix(64 << 10), as: UTF8.self)
            partial = true
        }
        return ConnectorEvidence(text: text, partial: partial, time: Date(), links: references(result))
    }
}

package struct PreparedRead: Sendable {
    package let operation: ConnectorOperation
    let arguments: [String: Value]
    package let display: String
}

package struct ConnectorEvidence: Sendable {
    package let text: String
    package let partial: Bool
    package let time: Date
    package var links: [String] = []
}
