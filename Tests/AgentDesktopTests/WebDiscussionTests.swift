import AppKit
import QwenEngine
import SwiftUI
import Testing
@testable import AgentDesktop

private actor WebJobs: Worker {
    var jobs = [Job]()
    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws {
        jobs.append(job)
        updates.yield(.event(AgentEvent(operation: "web_search", message: "Exa", success: true)))
        updates.yield(.answer("回答", speed: 24))
    }
}

@Test @MainActor func webChoicesAreForOneRequestAndDoNotEnterProjectHistory() async throws {
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let worker = WebJobs()
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!, worker: worker)
    var settings = session.settings
    settings.directory = directory
    session.configure(settings)
    session.newChat()
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-composer", size: .init(width: 410, height: 525))
    for (index, action) in WebAction.allCases.enumerated() {
        try await preview(WebSheet(session: session, action: action), "web-sheet-\(index)", size: .init(width: 490, height: 340))
    }
    func submit(_ value: WebAccess?) async throws {
        session.draft = "公開サイト"
        session.send(web: value)
        for _ in 0..<500 where session.busy { try await Task.sleep(for: .milliseconds(2)) }
        try #require(!session.busy && session.error == nil)
        #expect(session.project.activities.isEmpty)
    }
    try await submit(nil)
    session.webEnabled = false
    try await submit(.query("Web", parallel: false))
    try await submit(nil)
    #expect(await worker.jobs.map(\.web) == [.ask, .query("Web", parallel: false), .off])
    #expect(session.chat?.exchanges.count == 3)
    _ = await session.openWorkspace(directory)
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-project", size: .init(width: 410, height: 525))
    session.selectMode(.readOnly)
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-inspect", size: .init(width: 410, height: 525))
}

@Test func browserSearchSendsOnlyOneConfirmedQuery() throws {
    for engine in BrowserSearch.allCases {
        let url = try #require(engine.destination("C++ & 日本語#1"))
        let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
        #expect(components.scheme == "https" && components.fragment == nil)
        #expect(components.queryItems?.count == 1)
        #expect(components.queryItems?.first?.value == "C++ & 日本語#1")
        #expect(url.absoluteString.contains("%2B"))
        #expect(engine.destination("Bearer hiddenToken") == nil)
    }
}

@Test @MainActor func webCitationsOnlyOpenTheSourceThatWasRead() throws {
    let url = try WebAccess.checkedURL("https://docs.example.org/guide#entry")
    let message = MessageBody(text: "", webLinks: ["W1": url])
    let answer = message.formatted("資料[W1]、**再度**[W1]、[W90] [誤り](https://other.example.org) [ローカル](file:///tmp/input)")
    #expect(answer.runs.compactMap(\.link) == [url, url])
}

@Test func webTimingsCountOnlyTheMatchingCompletedOperation() {
    var tools = ToolUsage()
    var start = AgentEvent(operation: "start", message: "web_search", success: true)
    start.callID = "lookup"
    tools.receive(start, now: 10)
    var event = AgentEvent(operation: "web_search", message: "Exa", success: true)
    event.arguments = ["milliseconds":"320", "requests":"4", "confirmations":"1",
                       "waitMilliseconds":"2200", "tokens":"387"]
    event.callID = "different"
    tools.receive(event, now: 11)
    #expect(tools.web.requests == 0 && tools.web.tokens == 0)
    event.callID = "lookup"
    tools.receive(event, now: 13)
    tools.receive(event, now: 14)
    #expect(tools.web.requests == 4 && tools.web.tokens == 387 && tools.web.communicating == 0.32)
    #expect(tools.web.confirmations == 1 && tools.web.waiting == 2.2)
}

private let model = ProcessInfo.processInfo.environment["AGENT_WEB_TEST_MODEL"]

// Real Mac, real model, fixed public inputs. Decline the model's request
// first; even in the accepted run never approve arbitrary generated strings.
@Test(.enabled(if: model != nil && ProcessInfo.processInfo.environment["AGENT_WEB_LIVE"] == "1"))
@MainActor func webDiscussionOnMetal() async throws {
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    var settings = session.settings
    settings.directory = URL(fileURLWithPath: try #require(model), isDirectory: true)
    settings.contextLength = 8192
    session.configure(settings)
    let museum = "国立科学博物館 上野本館 入館案内 開館時間 最終入館"
    let target = "https://docs.python.org/ja/3/library/pathlib.html"
    for step in 0...4 {
        session.newChat()
        let chat = try #require(session.chat)
        session.draft = switch step {
        case 0, 1: "国立科学博物館の上野本館についてウェブで検索して、通常の閉館時刻と最終入館時刻を公式サイトで確認して。短く日本語で。"
        case 2: "\(target) を直接読んで、Path.rglob の recurse_symlinks 引数が追加された版を教えて。"
        case 3: "次の地名だけを返してください。東京"
        default: "Google や Bing、Yahoo! だけで探したい場合、このアプリではどう使えばいいですか？ 今は実際に検索せずに、短く答えてください。"
        }
        session.send()
        var prompts = [String]()
        let deadline = ContinuousClock.now + .seconds(150)
        while session.busy && ContinuousClock.now < deadline {
            if let request = session.interaction {
                prompts.append(request.tool)
                if step == 1 && request.webQuery != nil && prompts.count == 1 && request.displayWorkspace.contains("mcp.exa.ai") {
                    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-consent", size: .init(width: 410, height: 525))
                    session.respond(to: request, with: .search(query: museum, allowParallel: false))
                } else if step == 2 && request.tool == "web_fetch" && request.workspace.absoluteString == target {
                    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-link-consent", size: .init(width: 410, height: 525))
                    session.respond(to: request, with: .allowOnce)
                } else { session.respond(to: request, with: .deny) }
            }
            try await Task.sleep(for: .milliseconds(50))
        }
        if session.busy { session.stop() }
        try #require(!session.busy)
        print("Web test", step, prompts, session.error ?? "", chat.exchanges.last?.answer ?? "")
        #expect(session.project.activities.isEmpty)
        if step == 0 {
            #expect(prompts == ["web_search"])
            #expect(chat.exchanges.isEmpty && session.error?.contains("denied") == true)
            #expect(session.monitor.tools.entries.first?.outcome == .denied)
            #expect(session.monitor.tools.web.confirmations == 1 && session.monitor.tools.web.requests == 0)
        } else {
            #expect(session.error == nil)
            guard let exchange = chat.exchanges.last else { Issue.record("Missing web answer"); continue }
            if step >= 3 {
                #expect(prompts.isEmpty && exchange.webSources == nil)
                #expect(session.monitor.tools.web.requests == 0)
                if step == 3 {
                    #expect(exchange.answer.contains("東京"))
                } else {
                    #expect(exchange.answer.contains("Web"))
                    #expect(exchange.answer.contains(WebAction.browser.rawValue))
                    #expect(!exchange.answer.contains("設定画面を開"))
                }
            } else {
                #expect(prompts == (step == 1 ? ["web_search"] : ["web_fetch"]))
                #expect(session.monitor.tools.web.confirmations == 1)
                #expect(session.monitor.tools.web.requests >= (step == 1 ? 6 : 2))
                #expect(session.monitor.tools.web.tokens > 0 && session.monitor.tools.web.communicating > 0)
                #expect(exchange.webSources?.first?.url.host == (step == 1 ? "www.kahaku.go.jp" : "docs.python.org"))
                #expect(exchange.answer.contains("[W"))
                #expect(!exchange.answer.contains("<tool_call>"))
                if step == 1 {
                    #expect(exchange.answer.contains("17") && exchange.answer.contains("16"))
                    try await preview(WorkspaceView(session: session, review: .constant(nil)), "web-answer", size: .init(width: 620, height: 590))
                } else { #expect(exchange.answer.contains("3.13")) }
            }
        }
    }
}
