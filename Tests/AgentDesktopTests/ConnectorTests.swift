import AgentConnectors
import AppKit
import QwenEngine
import SwiftUI
import Testing
@testable import AgentDesktop

@MainActor
private func connectedSession(in directory: URL, worker: any Worker = ModelWorker()) throws -> Session {
    let defaults = UserDefaults(suiteName: UUID().uuidString)!
    let store = ConnectorStore(directory: directory)
    let session = Session(defaults: defaults, worker: worker, connectorStore: store)
    var settings = session.settings
    settings.directory = directory
    session.configure(settings)
    session.newChat()
    return session
}

private func calendar(_ account: String) throws -> ConnectorProfile {
    try ConnectorProfile(name: "予定表", account: account,
        endpoint: ConnectorEndpoint(kind: .http, address: "https://example.invalid/mcp", bearer: true),
        grants: ["list_events": String(repeating: "a", count: 64)])
}

private actor RecordingWorker: Worker {
    var jobs = [Job]()
    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws {
        jobs.append(job)
        if job.connector != nil {
            var start = AgentEvent(operation: "start", message: "connector_read", success: true)
            var end = AgentEvent(operation: "connector_read", message: "", success: true)
            start.callID = "1"
            end.callID = "1"
            updates.yield(.event(start))
            updates.yield(.event(end))
        }
        updates.yield(.answer("回答 " + job.request, speed: 42))
    }
}

@Test @MainActor func connectorHistoryCannotCrossAccountsOrCredentialChanges() async throws {
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let worker = RecordingWorker()
    let session = try connectedSession(in: directory, worker: worker)
    let work = try calendar("仕事"), home = try calendar("個人")
    for item in [work, home] { try session.connectorStore.save(item) }
    session.refreshConnectors()
    let discussion = try #require(session.chat)
    func ask(_ message: String) async throws {
        session.draft = message
        try #require(session.canSend)
        session.send()
        for _ in 0..<500 where session.busy { try await Task.sleep(for: .milliseconds(2)) }
        try #require(!session.busy && session.error == nil)
        #expect(session.project.activities.isEmpty)
    }
    try await ask("ローカル")
    session.selectConnector(work)
    session.draft = "質問"
    #expect(!session.canSend)
    session.connectorToken = "token-one"
    try await ask("仕事の資料")
    try await ask("次の予定")
    #expect(session.monitor.tools.count == 1)
    #expect(session.monitor.connector != nil)
    session.connectorToken = "token-two"
    try await ask("別の認証情報")
    session.selectConnector(home)
    #expect(session.connectorToken.isEmpty)
    session.connectorToken = "token-three"
    try await ask("個人の予定")
    session.newChat()
    #expect(session.connectorToken.isEmpty)
    session.selectChat(discussion)
    #expect(discussion.history.isEmpty)
    #expect(discussion.connector == home)
    try session.connectorStore.remove(home)
    session.refreshConnectors()
    #expect(discussion.connector == nil)
    try await ask("未接続に戻る")
    #expect(session.monitor.connector == nil)
    #expect(discussion.exchanges.count == 6)
    let jobs = await worker.jobs
    #expect(jobs.map { $0.connector?.profile } == [nil, work, work, work, home, nil])
    let histories = jobs.map { job -> [String] in
        guard case let .chat(_, history) = job.kind else { return ["unexpected project"] }
        return history.map(\.request)
    }
    #expect(histories == [[], [], ["仕事の資料"], [], [], []])
}

@MainActor
func preview(_ content: some View, _ name: String, size: CGSize) async throws {
    _ = NSApplication.shared
    let host = NSHostingController(rootView: content)
    let fitting = host.sizeThatFits(in: size)
    #expect(fitting.width <= size.width && fitting.height <= size.height)
    guard let output = ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] else { return }
    let directory = URL(fileURLWithPath: output, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    // SwiftUI's List creates rows lazily when it has an AppKit window.
    let window = NSWindow(contentRect: NSRect(origin: .init(x: -2000, y: -2000), size: size),
                          styleMask: .titled, backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.contentViewController = host
    window.setContentSize(size)
    window.orderFront(nil)
    defer { window.close() }
    try await Task.sleep(for: .milliseconds(180))
    host.view.layoutSubtreeIfNeeded()
    let image = try #require(host.view.bitmapImageRepForCachingDisplay(in: host.view.bounds))
    host.view.cacheDisplay(in: host.view.bounds, to: image)
    try #require(image.representation(using: .png, properties: [:]))
        .write(to: directory.appendingPathComponent(name + ".png"))
}

@Test @MainActor func connectorControlsFitInTheSmallestWorkspace() async throws {
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let session = try connectedSession(in: directory)
    let profile = try calendar("テスト用")
    try session.connectorStore.save(profile)
    session.refreshConnectors()
    session.selectConnector(profile)
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "connected", size: .init(width: 410, height: 525))
    try await preview(ConnectorSettings(session: session).background(.background), "connections", size: .init(width: 590, height: 532))
    try await preview(ConnectorEditor(session: session, previous: nil, cancel: {}, finish: {}).padding(22).background(.background),
                "setup", size: .init(width: 590, height: 532))
}

/// Opt in on a Mac with the local weights. Exercise the same worker, permission
/// responses, history, transcript, and monitor as the app, using only fake data.
@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_CONNECTOR_TEST_MODEL"] != nil))
@MainActor func connectedDiscussionOnMetal() async throws {
    let model = try #require(ProcessInfo.processInfo.environment["AGENT_CONNECTOR_TEST_MODEL"])
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let trace = directory.appendingPathComponent("calls.txt")
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures/mcp_calendar.py")
    let endpoint = ConnectorEndpoint(kind: .stdio, address: "/usr/bin/python3",
                                     arguments: ["-B", fixture.path, "--record", trace.path])
    let tools = try await ConnectorSession.inspect(endpoint)
    let profile = try ConnectorProfile(name: "テスト予定表", account: "個人", endpoint: endpoint,
                                       reviewed: tools, reads: ["list_events"])
    let session = try connectedSession(in: directory)
    var settings = session.settings
    settings.directory = URL(fileURLWithPath: model, isDirectory: true)
    session.configure(settings)
    try session.connectorStore.save(profile)
    session.refreshConnectors()
    session.selectConnector(profile)
    let discussion = try #require(session.chat)
    let tomorrow = try #require(Calendar.current.date(byAdding: .day, value: 1, to: Date()))
        .formatted(Date.ISO8601FormatStyle(timeZone: .current).year().month().day())
    for allow in [false, true] {
        session.draft = "明日の最初の予定は何時からですか？内容も教えてください。"
        try #require(session.canSend)
        let started = ProcessInfo.processInfo.systemUptime
        session.send()
        let end = ContinuousClock.now + .seconds(180)
        var prompts = [String]()
        while session.busy, ContinuousClock.now < end {
            if let prompt = session.interaction {
                prompts.append(prompt.tool)
                #expect(prompt.japanese && !prompt.purpose.isEmpty)
                #expect(prompt.title.contains("ますか"))

                let launch = prompt.tool == "MCP · Launch" && prompt.details.contains(fixture.path)
                let read = prompt.tool == "MCP · Read" && prompt.details.contains("list_events")
                    && prompt.details.contains(tomorrow) && prompt.displayWorkspace == profile.label
                if read && allow {
                    try await preview(WorkspaceView(session: session, review: .constant(nil)), "consent", size: .init(width: 410, height: 525))
                }
                session.respond(to: prompt, with: launch || (read && allow) ? .allowOnce : .deny)
            }
            try await Task.sleep(for: .milliseconds(30))
        }
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        if session.busy { session.stop() }
        try #require(!session.busy)
        print("Connection", prompts, session.error ?? "OK")
        #expect(prompts == ["MCP · Launch", "MCP · Read"])
        let calls = try String(contentsOf: trace, encoding: .utf8)
        #expect(calls.components(separatedBy: "tools/call").count - 1 == (allow ? 1 : 0))
        #expect(session.project.activities.isEmpty)
        #expect(session.monitor.tools.count == 2)
        #expect(session.monitor.tools.current == nil)
        #expect(session.monitor.connector?.confirmations == 2)
        #expect(session.monitor.connector?.stage == .idle)
        #expect(session.monitor.connector?.waiting ?? 0 > 0)
        if !allow {
            #expect(discussion.exchanges.isEmpty)
            #expect(session.monitor.latest.cachedInputTokens == 0)
            #expect(session.monitor.tools.entries.first?.outcome == .denied)
            #expect(session.error?.contains("送信せず") == true)
            continue
        }
        try #require(session.error == nil)
        #expect(calls.contains(tomorrow))
        #expect(session.monitor.status == .finished)
        #expect(session.monitor.tools.successes == 2)
        #expect(session.monitor.connector?.resultBytes ?? 0 > 0)
        #expect(session.monitor.connector?.communicating ?? 0 > 0)
        let inference = session.monitor.latest
        #expect(inference.toolTokens > 0 && inference.context.toolResults > 0 && inference.answerTokens > 0)
        #expect(inference.context.used == inference.inputTokens + inference.cachedInputTokens + inference.generatedTokens)
        #expect(inference.context.reused == inference.cachedInputTokens)
        if settings.generation == .verified && settings.contextLength > 2048 {
            #expect(inference.cachedInputTokens > 0)
        } else {
            #expect(inference.cachedInputTokens == 0)
        }
        #expect(session.monitor.tools.entries.map(\.id) == ["connector_read", "connector_list"])
        #expect(session.monitor.tools.entries.allSatisfy { !$0.title.contains("テスト予定表") })
        let answer = try #require(discussion.exchanges.first?.answer)
        #expect(answer.contains("9時25分") || answer.contains("9:25"))
        #expect(answer.contains("図書館"))
        #expect(discussion.exchanges.first?.source?.display.contains("Source: テスト予定表 (個人) / list_events") == true)
        // Only the opt-in local fixture prints timings. It runs after the denied
        // request, so report the warm turn separately from a cold app launch.
        let timing: [String: Any] = [
            "elapsedSeconds": elapsed, "inputTokens": inference.inputTokens,
            "cachedInputTokens": inference.cachedInputTokens,
            "prefillSeconds": inference.prefillSeconds, "decodeSeconds": inference.decodeSeconds,
            "confirmedTokens": inference.generatedTokens, "answerTokens": inference.answerTokens,
            "toolTokens": inference.toolTokens, "reasoningTokens": inference.reasoningTokens,
            "toolInputTokens": inference.context.toolResults,
            "confirmationWaitSeconds": session.monitor.connector?.waiting ?? 0,
            "communicationSeconds": session.monitor.connector?.communicating ?? 0,
        ]
        let data = try JSONSerialization.data(withJSONObject: timing, options: .sortedKeys)
        print("Calendar fixture", String(decoding: data, as: UTF8.self))
        try await preview(WorkspaceView(session: session, review: .constant(nil)), "answer", size: .init(width: 410, height: 525))
    }
}
