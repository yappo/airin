import Foundation

public final class QwenTokenizer {
    private let ranks: [Data:Int]
    private let tokens: [Data]
    private let specials: [String:Int]
    private let regex: NSRegularExpression

    public init(directory: URL) throws {
        let vocabulary = try Data(contentsOf: directory.appendingPathComponent("tiktoken.model"))
        var ranks = [Data:Int](), tokens = [Data](repeating: Data(), count: 248320)
        ranks.reserveCapacity(248044)
        for line in vocabulary.split(separator: 10) {
            let fields = (line.last == 13 ? line.dropLast() : line[...]).split(separator: 32)
            guard fields.count == 2, let token = Data(base64Encoded: Data(fields[0])),
                  let rank = Int(String(decoding: fields[1], as: UTF8.self)), (0..<248044).contains(rank),
                  !token.isEmpty, tokens[rank].isEmpty else { throw EngineError("Invalid Qwen BPE vocabulary") }
            tokens[rank] = token
            ranks[token] = rank
        }
        guard ranks.count == 248044 else { throw EngineError("Incomplete Qwen vocabulary") }
        let config = try Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json"))
        struct Config: Decodable { struct Entry: Decodable { let content: String }; let added_tokens_decoder: [String:Entry] }
        let entries = try JSONDecoder().decode(Config.self, from: config).added_tokens_decoder
        var special: [String:Int] = [:]
        for i in 248044..<tokens.count {
            let spelling = entries[String(i)]?.content ?? "<|reserved_token_\(i)|>"
            special[spelling] = i; tokens[i] = Data(spelling.utf8)
        }
        self.ranks = ranks; self.tokens = tokens; self.specials = special
        regex = try NSRegularExpression(pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }
    public func decode(_ ids: [Int]) -> String {
        var bytes = Data()
        for id in ids where tokens.indices.contains(id) { bytes.append(tokens[id]) }
        return String(decoding: bytes, as: UTF8.self)
    }
    public func special(_ name: String) throws -> Int {
        guard let id = specials[name] else { throw EngineError("Unknown Qwen control token \(name)") }
        return id
    }
    public func encode(_ text: String) -> [Int] {
        var ids = [Int]()
        let ns = text as NSString
        for match in regex.matches(in:text,range:NSRange(location:0,length:ns.length)) {
            let piece = Data(ns.substring(with:match.range).utf8)
            if let id = ranks[piece] { ids.append(id); continue }
            var parts = piece.map { Data([$0]) }
            while parts.count > 1 {
                var best = Int.max, bestIndex = 0
                for i in 0..<(parts.count-1) {
                    if let id = ranks[parts[i] + parts[i+1]], id < best { best = id; bestIndex = i }
                }
                if best == Int.max { break }
                let right = parts.remove(at: bestIndex+1)
                parts[bestIndex].append(right)
            }
            ids.append(contentsOf: parts.map { ranks[$0]! })
        }
        return ids
    }

    func frame(role: String, content: String) throws -> [Int] {
        let start = try special("<|im_start|>"), end = try special("<|im_end|>")
        return [start] + encode(role+"\n") + encode(content) + (role == "tool" ? encode("\n") : []) + [end] + encode("\n")
    }
    func assistantPrefix(effort: String) throws -> [Int] {
        var ids = try [special("<|im_start|>")] + encode("assistant\n") + [special("<think>")]
        if effort == "off" { ids.append(try special("</think>")) }
        return ids
    }
    public func chatPrompt(_ request: String, system: String = "", effort: String = "high") throws -> [Int] {
        guard ["off","low","high","xhigh"].contains(effort) else { throw EngineError("Invalid reasoning effort") }
        var ids = try frame(role:"system",content:"Reasoning effort is set to \(effort).")
        if !system.isEmpty { ids += try frame(role:"system",content:system) }
        ids += try frame(role:"user",content:request)
        ids += try assistantPrefix(effort:effort)
        return ids
    }
}

