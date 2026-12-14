import SwiftUI

/// Parse finished messages once. Keep source blocks verbatim for selection and copy.
struct MessageBody: View {
    enum Block: Equatable {
        case prose(String)
        case heading(String)
        case code(String, language: String)
        case table([[String]])
    }

    let blocks: [Block]
    let webLinks: [String:URL]?
    init(text: String, webLinks: [String:URL]? = nil) {
        self.webLinks = webLinks
        var blocks = [Block]()
        var language: String?
        var pending = [String]()
        func flush() {
            let text = pending.joined(separator: "\n")
            if let language { blocks.append(.code(text, language: language)) }
            else if let rows = Self.table(pending) { blocks.append(.table(rows)) }
            else if !text.isEmpty { blocks.append(.prose(text)) }
            pending.removeAll()
        }
        for line in text.components(separatedBy: "\n") {
            if line.hasPrefix("```") {
                flush()
                language = language == nil ? String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces) : nil
            } else if language != nil {
                pending.append(line)
            } else if line.isEmpty {
                flush()
            } else if line.hasPrefix("#"), line.drop(while: { $0 == "#" }).first == " " {
                flush()
                blocks.append(.heading(String(line.drop(while: { $0 == "#" }).dropFirst())))
            } else if line.hasPrefix("|") {
                if pending.last?.hasPrefix("|") == false { flush() }
                pending.append(line)
            } else {
                if pending.last?.hasPrefix("|") == true { flush() }
                pending.append(line.hasPrefix("- ") ? "•  " + line.dropFirst(2) : line)
            }
        }
        flush()
        self.blocks = blocks
    }

    private static func table(_ lines: [String]) -> [[String]]? {
        guard (2...300).contains(lines.count), lines[0].hasPrefix("|") else { return nil }
        var rows = [[String]]()
        for line in lines {
            var row = [String]()
            var cell = ""
            for character in line.dropFirst() {
                if character == "|", cell.last != "\\" {
                    row.append(cell.trimmingCharacters(in: .whitespaces))
                    cell = ""
                } else {
                    cell.append(character)
                }
            }
            if !cell.trimmingCharacters(in: .whitespaces).isEmpty { row.append(cell) }
            guard (1...16).contains(row.count), rows.first == nil || row.count == rows[0].count else { return nil }
            rows.append(row)
        }
        guard rows[1].allSatisfy({ $0.wholeMatch(of: /:?-{3,}:?/) != nil }) else { return nil }
        rows.remove(at: 1)
        return rows
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(blocks.indices, id: \.self) { i in
                switch blocks[i] {
                case let .heading(text):
                    prose(text).font(.system(size: 16, weight: .semibold))
                case let .prose(text):
                    prose(text).lineSpacing(5)
                case let .table(rows):
                    ScrollView(.horizontal) {
                        Grid(alignment: .topLeading, horizontalSpacing: 0, verticalSpacing: 0) {
                            ForEach(rows.indices, id: \.self) { i in
                                GridRow {
                                    ForEach(rows[i].indices, id: \.self) { j in
                                        prose(rows[i][j])
                                            .fontWeight(i == 0 ? .semibold : .regular)
                                            .frame(maxWidth: 320, alignment: .leading)
                                            .padding(.horizontal, 12).padding(.vertical, 7)
                                    }
                                }
                                .background(Color.primary.opacity(i == 0 ? 0.075 : i.isMultiple(of: 2) ? 0.035 : 0))
                            }
                        }.clipShape(RoundedRectangle(cornerRadius: 9))
                            .overlay(RoundedRectangle(cornerRadius: 9).stroke(.quaternary))
                    }.defaultScrollAnchor(.leading)
                case let .code(code, language):
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text(language.isEmpty ? "Code" : language).font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            CopyButton(text: code)
                        }
                        ScrollView(.horizontal) {
                            Text(verbatim: code).font(.system(.body, design: .monospaced)).textSelection(.enabled)
                        }
                    }.padding(12).background(.quinary, in: RoundedRectangle(cornerRadius: 11))
                }
            }
        }
    }

    func formatted(_ text: String) -> AttributedString {
        var value = (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(text)
        // For a Web answer only the pages actually read can become links.
        // The model can cite an ID but cannot choose its destination.
        for run in value.runs {
            guard let url = run.link else { continue }
            if !["http", "https"].contains(url.scheme?.lowercased() ?? "") ||
                webLinks?.values.contains(url) == false { value[run.range].link = nil }
        }
        if let webLinks {
            for (id, url) in webLinks {
                var start = value.startIndex
                while start < value.endIndex, let range = value[start...].range(of: "[\(id)]") {
                    value[range].link = url
                    start = range.upperBound
                }
            }
        }
        return value
    }

    private func prose(_ text: String) -> some View {
        Text(formatted(text)).textSelection(.enabled)
    }
}
