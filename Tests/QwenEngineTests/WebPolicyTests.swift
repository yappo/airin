import CWebTransport
import Foundation
import Testing
@testable import QwenEngine

@Test func webPublicAddressesExcludeSpecialNetworks() {
    for value in ["0.0.0.0","10.0.0.1","100.64.0.0","100.127.255.255","127.0.0.1","169.254.0.1",
                  "172.16.1.2","172.31.255.255","192.0.0.6","192.0.2.2","192.168.11.1","192.88.99.3",
                  "192.31.196.1","192.52.193.3","192.175.48.4","198.18.1.1","198.19.255.255",
                  "198.51.100.12","203.0.113.2","224.0.0.1","255.255.255.255","::","::1","::ffff:127.0.0.1",
                  "fe80::1","fc00::1","ff02::1","64:ff9b::7f00:1","2001:db8::1","2002::1","2001::1",
                  "2620:4f:8000::1","3fff::1","not an address"] {
        #expect(!web_public_address(value), "\(value)")
    }
    for value in ["1.1.1.1","8.8.8.8","100.63.255.255","100.128.0.0","172.32.0.1","198.20.0.1",
                  "2606:4700:4700::1111","2001:4860:4860::8888"] {
        #expect(web_public_address(value), "\(value)")
    }
}

@Test func webInputsDoNotAuthorizeLocalOrCredentialBearingDestinations() throws {
    for address in ["file:///etc/hosts","http://example.com/", "https://127.0.0.1","https://[::1]",
                    "https://127.1","https://2130706433","https://0177.0.0.01","https://0x7f.0x1",
                    "https://localhost./","https://server.local/","https://foo.internal/","https://private/",
                    "https://test@example.org", "https://u:p@example.org", "https://@example.org/",
                    "https://example.org:8443","https://example.org:","https://127%2E0%2E0%2E1/",
                    "https://example.org/a/../b","https://example.org/%2E%2E/b","https://example.org/\nheader",
                    "https://example.org/%0D%0A", "https://example.org\\@example.net/", "https://example.org?sig=x",
                    "https://example.org/path?X-Amz-Signature=abc", "https://example.org?%74oken=abc",
                    "https://example.org/#access_token=abc", "https://example.org/#%0D%0A"] {
        #expect(throws: WebFailure.self) { try WebPolicy.page(address) }
    }
    for query in ["", "Bearer x", "key\nsecret", "a@b.com", "api_key=hidden", "/Users/me/x", "file:///etc/hosts",
                  "https://example.org/test", "秘密\u{202E}txt", "-----BEGIN PRIVATE KEY-----", String(repeating:"a",count:520)] {
        #expect(throws: WebFailure.self) { try WebPolicy.query(query) }
    }
    let target = try WebPolicy.page("HTTPS://DOCS.PYTHON.ORG:443/ja/3/library/pathlib.html#pathlib.Path.rglob")
    #expect(WebPolicy.target(target).absoluteString == "https://docs.python.org/ja/3/library/pathlib.html")
    #expect(try WebPolicy.relative("../xyz", to: target).host == "docs.python.org")
    #expect(throws: WebFailure.self) { try WebPolicy.relative("//other.org/x", to: target) }
    #expect(try WebPolicy.query("  Python Path.rglob 日本語  ") == "Python Path.rglob 日本語")
}

@Test func webRobotsHonorsGroupsWildcardsAndEscapes() throws {
    let text = """
    User-agent: *
    Disallow: /search?
    Disallow: /hidden
    Allow: /hidden/public
    Disallow: /private/*.zip$
    Disallow: /one%2Ftwo
    Disallow: /日本語
    Disallow: /%61
    """
    let rules = WebRobots(text)
    for path in ["search?word=test","hidden","private/1/data.zip","one%2ftwo","日本語","a"] {
        #expect(try !rules.allows(WebPolicy.page("https://example.com/" + path)))
    }
    for path in ["search","hidden/public","private/a.zip?q=s","one/two","b"] {
        #expect(try rules.allows(WebPolicy.page("https://example.com/" + path)))
    }
    let special = WebRobots(text + "\nUser-agent: LocalCodingAgent\nDisallow: /block\nUser-agent: localcodingagent\nDisallow: /also")
    #expect(try special.allows(WebPolicy.page("https://example.com/hidden")))
    #expect(try !special.allows(WebPolicy.page("https://example.com/also")))
    #expect(try !special.allows(WebPolicy.page("https://example.com/block")))
}

@Test func webExtractsHeadingsCodeAndRowsButNotScripts() throws {
    let data = Data("""
      <html><head><title>版の比較</title></head><body><nav>ignore</nav><main>
      <h2 id="a">見出し</h2><p>猫と<b>犬</b> &amp; 鳥</p><p hidden>ignore</p><pre>let a
        let b</pre><script>ignore()</script><table><tr><td>春</td><td>3月</td></tr></table>
      <div aria-hidden="true">ignore</div><span style="display: none;">ignore</span>
      </main><footer>ignore</footer></body></html>
      """.utf8)
    let doc = try WebText(data, mime: "text/html", contentType: "")
    #expect(doc.title == "版の比較")
    let text = doc.paragraphs.map(\.text).joined(separator: "\n")
    #expect(!text.contains("ignore"))
    #expect(text.contains("猫と犬 & 鳥") && text.contains("let a\n  let b") && text.contains("春 | 3月"))
    #expect(doc.paragraphs.allSatisfy { $0.anchor == "a" && $0.heading == "見出し" })
    let sjis = try #require("時間の確認".data(using: .shiftJIS))
    #expect(try WebText(sjis, mime: "text/plain", contentType: "text/plain; charset=Shift_JIS").paragraphs.first?.text == "時間の確認")
    #expect(throws: WebFailure.self) { try WebText(Data([255,241]), mime: "text/plain", contentType: "") }
    #expect(throws: WebFailure.unsupported) { try WebText(data, mime: "application/pdf", contentType: "") }
}
