import Foundation

/// The same product token is sent as User-Agent by CWebTransport. Merge
/// repeated groups; a specific group supersedes the catch-all group.
struct WebRobots {
    private var rules: [(allow: Bool, pattern: String)] = []

    init(_ text: String) {
        var agent = false, any = false, seenRule = false, specific = false
        for line in text.split(whereSeparator: \.isNewline) {
            let fields = line.prefix { $0 != "#" }.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            guard fields.count == 2 else { continue }
            let key = fields[0].trimmingCharacters(in: .whitespaces.union(.init(charactersIn: "\u{FEFF}"))).lowercased()
            let value = fields[1].trimmingCharacters(in: .whitespaces)
            if key == "user-agent" {
                if seenRule { agent = false; any = false; seenRule = false }
                if value.lowercased() == "localcodingagent" {
                    if !specific { rules.removeAll(); specific = true }
                    agent = true
                }
                if value == "*" { any = true }
            } else if key == "allow" || key == "disallow" {
                seenRule = true
                if (specific ? agent : any), !value.isEmpty {
                    rules.append((key == "allow", Self.normalize(value)))
                }
            }
        }
    }

    func allows(_ url: URL) -> Bool {
        let path = Self.normalize(url.path(percentEncoded: true) + (url.query(percentEncoded: true).map { "?" + $0 } ?? ""))
        var length = -1, allowed = true
        for (allow, pattern) in rules where pattern.utf8.count >= length {
            if Self.matches(pattern, path) && (pattern.utf8.count > length || allow) {
                length = pattern.utf8.count
                allowed = allow
            }
        }
        return allowed
    }

    // RFC 9309: compare octets, decode unreserved characters only. An
    // escaped slash or star must remain different from the actual delimiter.
    private static func normalize(_ value: String) -> String {
        let bytes = Array(value.utf8)
        var out = [UInt8](), i = 0
        while i < bytes.count {
            let byte = bytes[i]
            if byte == 37, i + 2 < bytes.count,
               let b = UInt8(String(decoding: bytes[(i + 1)...(i + 2)], as: UTF8.self), radix: 16) {
                if (65...90).contains(b) || (97...122).contains(b) || (48...57).contains(b) || [45,46,95,126].contains(b) {
                    out.append(b)
                } else { out += String(format: "%%%02X", b).utf8 }
                i += 3
            } else {
                if byte >= 127 || byte <= 32 { out += String(format: "%%%02X", byte).utf8 }
                else { out.append(byte) }
                i += 1
            }
        }
        return String(decoding: out, as: UTF8.self)
    }

    private static func matches(_ rule: String, _ path: String) -> Bool {
        let end = rule.hasSuffix("$")
        let pattern = rule.dropLast(end ? 1 : 0)
        let pieces = pattern.split(separator: "*", omittingEmptySubsequences: false)
        guard let first = pieces.first, path.hasPrefix(first) else { return false }
        if pieces.count == 1 { return !end || path.utf8.count == first.utf8.count }
        var rest = path.dropFirst(first.count)
        if end, let final = pieces.last {
            guard rest.hasSuffix(final) else { return false }
            rest = rest.dropLast(final.count)
        }
        for part in pieces.dropFirst().dropLast(end ? 1 : 0) where !part.isEmpty {
            guard let range = rest.range(of: part, options: .literal) else { return false }
            rest = rest[range.upperBound...]
        }
        return true
    }
}
