import AgentConnectors
import Foundation

/// Only these two host-defined functions can be parsed in connected chat.
/// Names, descriptions and JSON schemas from the peer are *data*, never part
/// of the common tool prefix or the executable function namespace.
struct ConnectorCatalog {
    static let read = AgentTools.Definition(name: "connector_read", description: "Read one source using the exact ref and a JSON input object matching its schema.",
                                           parameters: [("ref", "Reference from the catalog."), ("input", "One JSON object.")])
    static let search = AgentTools.Definition(name: "connector_search", description: "Find more available read operations locally.",
                                             parameters: [("query", "Keywords or operation name.")])
    static let readSchema = #"{"type": "function", "function": {"name": "connector_read", "description": "Read one source. Use the exact ref and the arguments defined by its schema.", "parameters": {"type": "object", "properties": {"ref": {"type": "string"}, "input": {"type": "object", "description": "A JSON object, not a quoted string. Use {} for no arguments."}}, "required": ["ref", "input"]}}}"#

    let operations: [ConnectorOperation]
    private let prefix = "r" + String(Int.random(in: 100...999)) + "_"
    private(set) var offered = [String: ConnectorOperation]()
    var hasMore: Bool { operations.count > offered.count }

    init(_ operations: [ConnectorOperation]) { self.operations = operations }

    mutating func page(query: String, budget: Int, tokenizer: QwenTokenizer) throws -> String {
        // macOS word boundaries also split Japanese phrases without requiring
        // a maintained, service-specific dictionary of aliases.
        let normalized = String(query.prefix(2048)).lowercased()
        var keywords = Set<String>()
        normalized.enumerateSubstrings(in: normalized.startIndex..., options: .byWords) { word, _, _, stop in
            guard let word, word.count > 1 || word.first?.isNumber == true else { return }
            keywords.insert(word)
            stop = keywords.count >= 24
        }
        let ranked = operations.enumerated().compactMap { index, operation -> (Int, Int)? in
            if offered[prefix + String(index)] != nil { return nil }
            let name = operation.name.lowercased()
            let info = String(operation.summary.prefix(512)).lowercased()
            let score = keywords.reduce(0) { $0 + (name.contains($1) ? 5 : info.contains($1) ? 1 : 0) }
            return (index, score)
        }.sorted { $0.1 == $1.1 ? $0.0 < $1.0 : $0.1 > $1.1 }
        var result = "", remaining = budget, count = 0
        for (index, _) in ranked {
            if remaining < 32 || count == 8 { break }
            let ref = prefix + String(index), tool = operations[index]
            let description = try JSONEncoder().encode(String(tool.summary.prefix(480)))
            let line = "ref=\(ref) name=\(tool.name) description=\(String(decoding: description, as: UTF8.self)) inputSchema=\(tool.schema)\n"
            guard line.utf8.count <= budget * 16 else { continue }
            let length = tokenizer.encode(line).count
            guard length <= remaining else { continue }
            result += line
            remaining -= length
            offered[ref] = tool
            count += 1
        }
        guard !result.isEmpty else { throw EngineError("Tool definitions exceed the context limit. Select fewer tools or increase the context length.") }
        return result
    }

    enum Proposal {
        case search(String)
        case read(PreparedRead)
    }

    func parse(_ tokens: [Int], tokenizer: QwenTokenizer) throws -> Proposal {
        let open = try tokenizer.special("<tool_call>"), close = try tokenizer.special("</tool_call>")
        guard let start = tokens.firstIndex(of: open), let end = tokens.firstIndex(of: close), start < end,
              !tokens[(start + 1)...].contains(open), !tokens[(end + 1)...].contains(close),
              tokenizer.decode(Array(tokens[..<start])).allSatisfy(\.isWhitespace),
              tokenizer.decode(Array(tokens[(end + 1)...])).allSatisfy(\.isWhitespace) else {
            throw ConnectorError.input
        }
        let body = tokenizer.decode(Array(tokens[(start + 1)..<end]))
        let call = try AgentTools.parse(body, definitions: hasMore ? [Self.read, Self.search] : [Self.read],
                                        rawParameters: ["input"])
        if call.name == Self.search.name, let query = call.arguments["query"], !query.isEmpty, query.utf8.count <= 512 {
            return .search(query)
        }
        guard let ref = call.arguments["ref"], let op = offered[ref],
              let input = call.arguments["input"] else { throw ConnectorError.input }
        return .read(try op.prepare(input))
    }
}
