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
    // A BPE token can end inside a UTF-8 scalar. Defer that chunk until
    // the next token rather than emitting a transient replacement character.
    func completeText(_ ids: ArraySlice<Int>) -> String? {
        var bytes = Data()
        for id in ids { bytes.append(tokens[id]) }
        return String(data: bytes, encoding: .utf8)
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
            if piece.count > 256 {
                encodeLongPiece(piece, into: &ids)
                continue
            }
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

    // Long unbroken words in AGENTS.md or a skill can be tens of thousands
    // of bytes. Re-scanning every pair after every merge is quadratic. Keep
    // the same lowest-rank, leftmost tie break with a heap of adjacent pairs.
    private func encodeLongPiece(_ bytes: Data, into ids: inout [Int]) {
        struct Pair: Comparable {
            let rank, left, right, end: Int
            static func < (a: Self, b: Self) -> Bool {
                a.rank == b.rank ? a.left < b.left : a.rank < b.rank
            }
        }
        let count = bytes.count
        var previous = Array(-1..<(count - 1))
        var next = Array(1...count)
        var heap: [Pair] = []
        heap.reserveCapacity(count)
        func enqueue(_ i: Int) {
            guard i >= 0, next[i] < count else { return }
            let j = next[i], end = next[j]
            guard let rank = ranks[bytes[i..<end]] else { return }
            heap.append(Pair(rank: rank, left: i, right: j, end: end))
            var child = heap.count - 1
            while child > 0 {
                let parent = (child - 1) / 2
                guard heap[child] < heap[parent] else { break }
                heap.swapAt(child, parent)
                child = parent
            }
        }
        for i in 0..<count { enqueue(i) }
        while let pair = heap.first {
            heap.swapAt(0, heap.count - 1)
            heap.removeLast()
            var parent = 0
            while 2 * parent + 1 < heap.count {
                var child = 2 * parent + 1
                if child + 1 < heap.count && heap[child + 1] < heap[child] { child += 1 }
                guard heap[child] < heap[parent] else { break }
                heap.swapAt(parent, child)
                parent = child
            }
            // A merge invalidates neighboring entries already in the queue.
            let i = pair.left, j = pair.right
            guard next[i] == j && next[j] == pair.end else { continue }
            next[i] = pair.end
            next[j] = -1
            if pair.end < count { previous[pair.end] = i }
            enqueue(previous[i])
            enqueue(i)
        }
        var start = 0
        while start < count {
            ids.append(ranks[bytes[start..<next[start]]]!)
            start = next[start]
        }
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
    func chatSystem(_ system: String, effort: String) throws -> [Int] {
        guard ["off","low","high","xhigh"].contains(effort) else { throw EngineError("Invalid reasoning effort") }
        var ids = try frame(role:"system",content:"Reasoning effort is set to \(effort).")
        if !system.isEmpty { ids += try frame(role:"system",content:system) }
        return ids
    }
    public func chatPrompt(_ request: String, system: String = "", effort: String = "high") throws -> [Int] {
        var ids = try chatSystem(system, effort: effort)
        ids += try frame(role:"user",content:request)
        ids += try assistantPrefix(effort:effort)
        return ids
    }
}


extension QwenTokenizer {
    // Label measured output after the turn, outside the decode timer. A round spanning
    // different roles is reported separately instead of allocating its time by guesswork.
    func measurementKinds(_ ids: [Int], thinking: Bool) -> [String] {
        var role = thinking ? "reasoning" : "answer"
        var kinds = [String](repeating:role,count:ids.count)
        var start: Int?
        func classifyTool(_ range: Range<Int>) {
            var body = Data(), offsets = [0]
            for i in range { body.append(tokens[ids[i]]); offsets.append(body.count) }
            let opens = ["content","new_text"].map { Data(("<parameter=" + $0 + ">").utf8) }
            let close = Data("</parameter>".utf8)
            for tag in opens {
                var cursor = 0
                while cursor < body.count, let open = body.range(of:tag,in:cursor..<body.count),
                      let end = body.range(of:close,in:open.upperBound..<body.count) {
                    var lo = open.upperBound
                    if lo < end.lowerBound && body[lo] == 13 { lo += 1 }
                    if lo < end.lowerBound && body[lo] == 10 { lo += 1 }
                    for j in 0..<range.count where offsets[j] >= lo && offsets[j+1] <= end.lowerBound {
                        kinds[range.lowerBound+j] = "source"
                    }
                    cursor = end.upperBound
                }
            }
        }
        for (i,id) in ids.enumerated() {
            if id == specials["</think>"] { kinds[i] = "boundary"; role = "answer"; continue }
            if id == specials["<tool_call>"] { role = "tool"; start = i+1 }
            kinds[i] = role
            if id == specials["</tool_call>"], let begin = start {
                classifyTool(begin..<i)
                start = nil
                role = "answer"
            }
        }
        if let start { classifyTool(start..<ids.count) }
        return kinds
    }
}
