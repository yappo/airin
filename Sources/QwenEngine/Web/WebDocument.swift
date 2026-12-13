import CryptoKit
import Foundation
import NaturalLanguage
import SwiftSoup

struct WebTable {
    let start: Int
    var title: String
    var columns = ""
}

struct WebParagraph {
    let text: String
    let heading: String
    let anchor: String?
    let table: WebTable?
}

struct WebDocument {
    let url: URL
    let original: URL
    let title: String
    let format: String
    let digest: String
    let received: Date
    let paragraphs: [WebParagraph]

    /// Prefer an explicit fragment or an exact local text match. Otherwise rank
    /// sections by the actual words in the question, including Japanese words.
    func best(_ focus: String, fragment: String? = nil, after: Int = 0, question: String = "") -> Int? {
        guard paragraphs.indices.contains(after) else { return nil }
        let section: Int? = fragment.flatMap { id in
            id.isEmpty ? nil : paragraphs[after...].firstIndex { $0.anchor == id }
        }
        func folded(_ value: String) -> String {
            value.precomposedStringWithCompatibilityMapping.lowercased()
        }
        func terms(_ text: String) -> Set<String> {
            let tokenizer = NLTokenizer(unit: .word)
            tokenizer.string = text
            var words = Set<String>()
            tokenizer.enumerateTokens(in: text.startIndex..<text.endIndex) { range, _ in
                let word = String(text[range])
                if word.count > 1 { words.insert(word) }
                return words.count < 16
            }
            return words
        }
        let phrase = folded(String(focus.prefix(512)).trimmingCharacters(in: .whitespacesAndNewlines))
        guard !phrase.isEmpty else { return section ?? after }
        let words = terms(phrase)
        // The model's local focus may omit the year, edition or location.
        // Only use those details as a tie-breaker between matching rows.
        lazy var details: Set<String> = question.isEmpty || question == focus
            ? [] : terms(folded(question)).subtracting(words)
        var score = 0, bestTie = 0, best: Int?
        for index in (section ?? after)..<paragraphs.count {
            let p = paragraphs[index]
            if section != nil {
                if p.anchor != fragment { break }
                if p.table == nil { continue }
            }
            let content = folded(p.text)
            let anchor = p.anchor?.lowercased() ?? ""
            var points = content.contains(phrase) ? 100 : 0
            var tie = 0, namedRow = false
            if anchor == phrase || anchor.hasSuffix("." + phrase) { points += 180 }
            if p.heading.lowercased() == phrase { points += 12 }
            for word in words where content.contains(word) {
                points += min(12, word.count)
            }
            if let table = p.table, content.contains("|") {
                // The same row label may occur in several editions. Score the
                // row and the enclosing caption together, preserving the row
                // as the passage to read instead of matching a distant heading.
                if let cell = content.split(separator: "|", maxSplits: 1).first {
                    let label = cell.trimmingCharacters(in: .whitespaces)
                    namedRow = label.count >= 2 && phrase.contains(label)
                    if namedRow { points += min(32, label.count * 3) }
                }
                if points > 0 {
                    let title = folded(table.title)
                    for word in words where title.contains(word) && !content.contains(word) {
                        points += min(16, word.count * 2)
                    }
                    for word in details where title.contains(word) { tie += min(12, word.count) }
                }
            }
            // An explicit URL fragment always opens its own section. Within
            // that section only a named table row can take precedence.
            if section != nil && !namedRow { continue }
            if points > score || (points == score && tie > bestTie) {
                score = points; bestTie = tie; best = index
            }
        }
        return best ?? section
    }
}

struct WebText {
    private(set) var title = ""
    private(set) var paragraphs = [WebParagraph]()
    private(set) var alternate: String?
    private var heading = ""
    private var anchor: String?
    private var tables = [WebTable]()

    init(_ data: Data, mime: String, contentType: String) throws {
        let source = try Self.decode(data, header: contentType)
        guard !source.utf8.contains(0) else { throw WebFailure.unsupported }
        switch mime {
        case "text/html", "application/xhtml+xml":
            do { try html(source) }
            catch let failure as WebFailure { throw failure }
            catch { throw WebFailure.empty }
        case "text/plain", "text/markdown", "text/x-markdown", "application/json":
            let markdown = mime.contains("markdown")
            var code = false
            for line in source.split(whereSeparator: \.isNewline) {
                if markdown, line.hasPrefix("\u{60}\u{60}\u{60}") { code.toggle(); continue }
                if markdown, !code, line.hasPrefix("#") {
                    heading = WebPolicy.display(String(line.drop(while: { $0 == "#" })), length: 160)
                    if title.isEmpty { title = heading }
                }
                try append(String(line), preformatted: code)
            }
        default: throw WebFailure.unsupported
        }
    }

    private static func decode(_ data: Data, header: String) throws -> String {
        if let utf8 = String(data: data, encoding: .utf8) { return utf8 }
        let prefix = header + " " + String(decoding: data.prefix(2048), as: UTF8.self)
        if let charset = prefix.lowercased().firstMatch(of: /charset\s*=\s*["']?([a-z0-9_-]+)/) {
            let encoding = CFStringConvertIANACharSetNameToEncoding(String(charset.1) as CFString)
            if encoding != kCFStringEncodingInvalidId,
               let text = String(data: data, encoding: .init(rawValue: CFStringConvertEncodingToNSStringEncoding(encoding))) {
                return text
            }
        }
        throw WebFailure.encoding
    }

    private mutating func append(_ text: String, preformatted: Bool = false) throws {
        let trimmed = preformatted ? text.trimmingCharacters(in: .newlines)
            : text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        // Chunk long minified lines before tokenization, without splitting a scalar.
        var rest = trimmed.unicodeScalars[...]
        while !rest.isEmpty {
            guard paragraphs.count < 20_000 else { throw WebFailure.size }
            let part = rest.prefix(600)
            rest = rest[part.endIndex...]
            let safe = String(String.UnicodeScalarView(part.filter {
                !$0.properties.isBidiControl && ($0.properties.generalCategory != .control || $0 == "\n" || $0 == "\t")
            }))
            if !safe.isEmpty { paragraphs.append(.init(text: safe, heading: heading, anchor: anchor, table: tables.last)) }
        }
    }

    private mutating func html(_ source: String) throws {
        guard source.utf8.lazy.filter({ $0 == 60 }).prefix(100_001).count < 100_001 else { throw WebFailure.size }
        let doc = try SwiftSoup.parse(source)
        title = WebPolicy.display(try doc.title(), length: 180)
        for link in try doc.select("link[rel][href]") {
            if try link.attr("type").lowercased() == "text/markdown",
               try link.attr("rel").lowercased().split(separator: " ").contains("alternate") {
                alternate = try link.attr("href")
                break
            }
        }
        guard let body = doc.body() else { return }
        let main = try body.select("main, [role=main]").first() ?? body
        let skipped: Set<String> = ["script","style","noscript","template","nav","footer","form","svg","iframe",
                                    "canvas","dialog","select","textarea","button","object","aside"]
        let blocks: Set<String> = ["br","hr","p","div","li","ul","ol","dd","dt","tr","table","caption","blockquote","figure",
                                   "article","section","pre","main","h1","h2","h3","h4","h5","h6"]
        var line = ""
        var stack: [(Node, Bool, Bool)] = [(main, false, false)]
        while let (node, closing, code) = stack.popLast() {
            if let text = node as? TextNode { line += text.getWholeText(); continue }
            guard let element = node as? Element else { continue }
            let tag = element.tagName()
            if !closing {
                if skipped.contains(tag) || element.hasAttr("hidden") { continue }
                let style = try element.attr("style").lowercased().filter { !$0.isWhitespace }
                if try element.attr("aria-hidden").lowercased() == "true" || style.contains("display:none") ||
                    style.contains("visibility:hidden") { continue }
            }
            let block = blocks.contains(tag) && (!code || tag == "pre" || tag == "br")
            if block && !line.isEmpty {
                try append(line, preformatted: code)
                line = ""
            }
            if closing {
                if tag == "th" || tag == "td" { line += " | " }
                if tag == "table" { _ = tables.popLast() }
                if let last = tables.indices.last, paragraphs.count > tables[last].start,
                   let row = paragraphs.last {
                    if tag == "caption" {
                        tables[last].title = String(row.text.prefix(160))
                        paragraphs[paragraphs.count - 1] = WebParagraph(
                            text: row.text, heading: row.heading, anchor: row.anchor, table: tables[last])
                    } else if tag == "tr", tables[last].columns.isEmpty,
                              element.children().allSatisfy({ $0.tagName() == "th" }) {
                        tables[last].columns = String(row.text.prefix(160))
                    }
                }
                continue
            }
            if tag == "table" {
                var label = heading
                if let prior = try element.previousElementSibling(),
                   ["p","strong","b"].contains(prior.tagName()), let text = paragraphs.last?.text,
                   text.count <= 160, text == WebPolicy.display(try prior.text(), length: 240) {
                    label = text
                }
                tables.append(.init(start: paragraphs.count, title: label))
            }
            let isHeading = ["h1","h2","h3","h4","h5","h6"].contains(tag)
            let id = element.id()
            if isHeading {
                heading = WebPolicy.display(try element.text(), length: 160)
                if title.isEmpty { title = heading }
                anchor = nil
            }
            if (isHeading || tag == "dt" || tag == "section" || tag == "tr" || tag == "p"),
               !id.isEmpty && id.utf8.count <= 160 && !id.contains(where: \.isWhitespace) { anchor = id }
            let pre = code || tag == "pre"
            stack.append((node, true, pre))
            for child in node.getChildNodes().reversed() { stack.append((child, false, pre)) }
        }
        if !line.isEmpty { try append(line) }
    }
}

final class WebReader {
    let connection: WebConnection
    private var robots = [String: WebRobots]()

    init(connection: WebConnection) { self.connection = connection }

    private func rules(_ url: URL) throws -> WebRobots {
        guard let host = url.host else { throw WebFailure.invalidURL }
        if let value = robots[host] { return value }
        var target = try WebPolicy.page("https://" + host + "/robots.txt")
        for _ in 0...3 {
            let response = try connection.send(target, .robots)
            let rules: WebRobots
            switch response.status {
            case 301, 302, 303, 307, 308:
                guard let next = response.headers["location"] else { throw WebFailure.robots }
                target = try WebPolicy.relative(next, to: target)
                continue
            case 404, 410: rules = WebRobots("")
            case 200...299:
                guard let text = String(data: response.body, encoding: .utf8) else { throw WebFailure.robots }
                rules = WebRobots(text)
            default: throw WebFailure.robots
            }
            if response.headers["cache-control"]?.lowercased().contains("no-store") != true {
                robots[host] = rules
            }
            return rules
        }
        throw WebFailure.robots
    }

    func fetch(_ original: URL) throws -> WebDocument {
        var url = try WebPolicy.page(original.absoluteString)
        var visited = Set<URL>(), alternate = false, transfers = 0
        while visited.insert(WebPolicy.target(url)).inserted {
            guard try rules(url).allows(url) else { throw WebFailure.robots }
            let response = try connection.send(url, .page)
            if [301,302,303,307,308].contains(response.status) {
                guard transfers < 3, let next = response.headers["location"] else { throw WebFailure.redirect }
                url = try WebPolicy.relative(next, to: url)
                transfers += 1
                continue
            }
            try response.requireSuccess()
            let text = try WebText(response.body, mime: response.mime, contentType: response.headers["content-type"] ?? "")
            try connection.stop.checkBeforeAction()
            if !alternate, let link = text.alternate, text.paragraphs.reduce(0, { $0 + $1.text.utf8.count }) < 400 {
                url = try WebPolicy.relative(link, to: url)
                alternate = true
                continue
            }
            guard !text.paragraphs.isEmpty else { throw WebFailure.empty }
            return WebDocument(url: url, original: original, title: text.title.isEmpty ? (url.host ?? "") : text.title,
                               format: response.mime, digest: SHA256.hash(data: response.body).map { String(format: "%02x", $0) }.joined(),
                               received: Date(), paragraphs: text.paragraphs)
        }
        throw WebFailure.redirect
    }
}
