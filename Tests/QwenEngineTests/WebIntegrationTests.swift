import Foundation
import Testing
@testable import QwenEngine

private let live = ProcessInfo.processInfo.environment["AGENT_WEB_LIVE"] == "1"

// Explicit opt-in only. Never depend on rankings or call external services in
// the normal test suite. Use fixed public examples, never local project data.
@Test(.enabled(if: live), arguments: SearchProvider.allCases)
func anonymousWebSearch(_ provider: SearchProvider) throws {
    let web = WebConnection(stop: StopToken())
    let hits = try provider.search("Python pathlib Path.rglob 再帰検索 公式ドキュメント", domain: nil, using: web)
    #expect(!hits.isEmpty)
    #expect(hits.count <= 3)
    #expect(hits.allSatisfy { $0.url.scheme == "https" })
    #expect(web.requests == 4)
    print(provider.rawValue, web.elapsed, hits.compactMap { $0.url.host })
}

@Test(.enabled(if: live), arguments: [
    ["https://docs.python.org/ja/3/library/pathlib.html", "Path.rglob"],
    ["https://developer.apple.com/documentation/foundation/urlsessionconfiguration", "ephemeral"],
    ["https://www.kahaku.go.jp/riyou/nyukan-annai/", "入館"],
    ["https://www8.cao.go.jp/chosei/shukujitsu/gaiyou.html", "春分の日"]
])
func readPublicPage(_ item: [String]) throws {
    let web = WebConnection(stop: StopToken())
    let doc = try WebReader(connection: web).fetch(WebPolicy.page(item[0]))
    let match = try #require(doc.best(item[1]))
    #expect(doc.paragraphs[match].text.lowercased().contains(item[1].lowercased()))
    if doc.url.host == "www8.cao.go.jp" {
        let question = "2027年の春分の日と翌日について、このページにある日付と休日かどうかを短く教えてください。"
        let row = try #require(doc.best(question))
        #expect(doc.best("春分の日", question: question) == row)
        #expect(doc.best("春分の日", fragment: doc.paragraphs[row].anchor, question: question) == row)
        #expect(doc.paragraphs[row].table?.title.contains("2027年") == true)
        #expect(doc.paragraphs[row].text.contains("3月21日"))
        #expect(doc.paragraphs.dropFirst(row + 1).first?.text.contains("3月22日") == true)
    }
    print(doc.url, doc.title, doc.paragraphs.count, match, doc.paragraphs[match].text.prefix(100), web.requests)
}
