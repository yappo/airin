import QwenEngine
import Testing
@testable import AgentCLI

@Test func webOptionsOnlyAuthorizeExplicitValuesInNoninteractiveCommands() throws {
    let page = "https://example.com/ja/guide#name"
    #expect(try ChatOptions(["hello"], interactive: false).web == .off)
    #expect(try ChatOptions(["hello"], interactive: true).web == .ask)
    #expect(try ChatOptions(["--web=off", "hello"], interactive: true).web == .off)
    let chat = try ChatOptions(["--json", "--web-query", "public words", "--web-fallback=parallel",
                                "question", "--web-url", page], interactive: false)
    #expect(chat.prompts == ["question", "--web-url", page])
    #expect(chat.json && chat.web == .query("public words", parallel: true))
    let escaped = try ChatOptions(["--", "--web-query", "not permission"], interactive: false)
    #expect(escaped.web == .off && escaped.prompts.count == 2)
    for name in ["implement","resume","inspect","verify"] {
        let options = try ToolOptions(["--web-url=" + page], command: name)
        #expect(options.web == .url(try WebAccess.checkedURL(page)))
    }
    for bad in [["--web-query"], ["--web","any","go"], ["--web-url","go"], ["--web-url","file:///tmp/secret","go"],
                ["--web=off","--web-query","x","go"], ["--web-query","a","--web-url",page,"go"],
                ["--web-query","x","--web-query","x","go"], ["--web-url",page,"--web-fallback","parallel","go"],
                ["--web-fallback","parallel","go"], ["--web=ask", "go"], ["--web-query","--web=off","go"],
                ["--web-query","/Users/test/private","go"], ["--web-url",page]] {
        #expect(throws: (any Error).self) { try ChatOptions(bad, interactive: false) }
    }
    for command in ["skills","instructions"] {
        #expect(throws: EngineError.self) { try ToolOptions(["--web-url",page], command: command) }
    }
}
