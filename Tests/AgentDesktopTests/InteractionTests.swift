import AppKit
import SwiftUI
import Testing
@testable import AgentDesktop
@testable import QwenEngine

private actor InteractionWorker: Worker {
    var jobs = [Job]()
    var replies = [AgentInteraction.Response]()

    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) throws {
        jobs.append(job)
        guard case let .project(directory, resume) = job.kind else { return }
        if resume, !job.request.isEmpty {
            updates.yield(.event(AgentEvent(operation: "instruction", message: job.request, success: true)))
        }
        if !job.toolMode.isTemporary {
            let confirm = AgentInteraction(kind: .permission, workspace: directory, tool: "write_file",
                                           title: "Edit this file?", details: "test.py\n-old\n+new")
            updates.yield(.interaction(confirm))
            let response = try confirm.wait(stop: stop)
            replies.append(response)
            if response != .allowOnce { return }

            let question = AgentInteraction(kind: .question, workspace: directory, tool: "ask_user",
                                            title: "Question about your request", details: "結果に使う単位を教えてください。")
            updates.yield(.interaction(question))
            replies.append(try question.wait(stop: stop))
        }
        updates.yield(.event(AgentEvent(operation: "complete", message: "結果", success: true)))
    }
}

@MainActor private func waitUntil(_ condition: () -> Bool) async throws {
    for _ in 0..<400 where !condition() { try await Task.sleep(for: .milliseconds(5)) }
    try #require(condition())
}

@MainActor private func makeSession(_ worker: InteractionWorker) -> Session {
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!, worker: worker)
    var settings = session.settings
    settings.directory = FileManager.default.temporaryDirectory
    session.configure(settings)
    return session
}

@Test @MainActor func livePermissionAndQuestionHaveDistinctOneUseResponses() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let worker = InteractionWorker()
    let session = makeSession(worker)
    await session.openWorkspace(root)
    session.selectMode(.confirm)
    session.draft = "テスト"
    session.send()
    try await waitUntil { session.interaction?.kind == .permission }
    let first = try #require(session.interaction)
    #expect(first.tool == "write_file")
    session.selectMode(.workspace)
    #expect(session.toolMode == .confirm)
    session.respond(to: first, with: .answer("yes"))
    #expect(session.interaction === first)
    session.respond(to: first, with: .allowOnce)
    try await waitUntil { session.interaction?.kind == .question }
    let second = try #require(session.interaction)
    session.respond(to: first, with: .deny)
    #expect(session.interaction === second)
    session.respond(to: second, with: .answer("秒"))
    try await waitUntil { !session.busy }
    #expect(await worker.replies == [.allowOnce, .answer("秒")])
    #expect(session.project.completed)
    #expect(session.interaction == nil)
}

@Test @MainActor func stoppingAnApprovalCannotAuthorizeTheNextRun() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let worker = InteractionWorker()
    let session = makeSession(worker)
    await session.openWorkspace(root)
    session.selectMode(.workspace)
    session.draft = "テスト"
    session.send()
    try await waitUntil { session.interaction != nil }
    let request = try #require(session.interaction)
    session.stop()
    try await waitUntil { !session.busy }
    #expect(session.interaction == nil)
    #expect(!request.respond(.allowOnce))
    #expect(session.toolMode == .standard)
    #expect(session.draft == "テスト")
    #expect(await worker.replies.isEmpty)
    session.send()
    try await waitUntil { session.interaction != nil }
    session.respond(to: request, with: .allowOnce)
    let current = try #require(session.interaction)
    #expect(current !== request)
    session.respond(to: current, with: .deny)
    try await waitUntil { !session.busy }
    #expect(await worker.replies == [.deny])
}

@Test @MainActor func readOnlyJobNeverResumesOrReplacesAnExistingProject() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let state = root.appendingPathComponent(".qwen-agent")
    try FileManager.default.createDirectory(at: state, withIntermediateDirectories: false)
    try Data("以前の依頼".utf8).write(to: state.appendingPathComponent("request.txt"))
    let worker = InteractionWorker()
    let session = makeSession(worker)
    await session.launch(["App", "--workspace", root.path, "--permissions", "read-only"], environment: [:])
    #expect(session.inspecting)
    #expect(!session.canSend)
    session.draft = "調査してください"
    session.send()
    try await waitUntil { !session.busy }
    #expect(session.project.request == "調査してください")
    #expect(session.project.completed)
    let job = try #require(await worker.jobs.first)
    guard case .project(_, false) = job.kind else { Issue.record("読み取り専用で実装を再開しました"); return }
    #expect(job.toolMode == .readOnly)
    session.selectMode(.verify)
    #expect(!session.canSend)
    #expect(session.verifying && session.temporary && !session.inspecting)
    #expect(session.project.request.isEmpty)
    #expect(session.sendTitle == "Verify")
    session.draft = "テストを実行してください"
    session.send()
    try await waitUntil { !session.busy }
    let second = try #require(await worker.jobs.last)
    guard case .project(_, false) = second.kind else { Issue.record("検証のみで実装を再開しました"); return }
    #expect(second.toolMode == .verify)
    #expect(session.project.completed && !session.canSend)
    #expect(session.project.request == "テストを実行してください")
    session.selectMode(.standard)
    #expect(session.project.request == "以前の依頼")
    #expect(!session.project.completed)
    #expect(session.sendTitle == "Resume")
}

@Test @MainActor func invalidLaunchPermissionsNeverFallBackToWritableAccess() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let base = ["App", "--workspace", root.path, "--request", "調べてください"]
    for args in [base + ["--permission", "read-only"], base + ["--permissions", "unknown"],
                 base + ["--permissions=read-only", "--permissions", "workspace"], base + ["--permissions"],
                 ["App", "--workspace", root.path, "--request", "--permissions=read-only"]] {
        let worker = InteractionWorker()
        let session = makeSession(worker)
        await session.launch(args, environment: [:])
        #expect(session.error != nil && session.workspace == nil && !session.busy)
        #expect(await worker.jobs.isEmpty)
    }
    let worker = InteractionWorker()
    let session = makeSession(worker)
    await session.launch(base + ["--permissions=read-only"], environment: [:])
    try await waitUntil { !session.busy }
    #expect(await worker.jobs.first?.toolMode == .readOnly)
}

@Test func outputMismatchesRemainVisibleEvenWithAZeroExit() {
    var start = AgentEvent(operation: "start", message: "run_program", success: true)
    start.arguments = ["expected_stdout":"1\n"]
    let failure = AgentEvent(operation: "run_program", message: "exit 0 (output mismatch)\n2\n", success: false)
    let passed = AgentEvent(operation: "run_program", message: "exit 0\n1\n", success: true)
    #expect(Activity(start: start, result: failure).outcome == "exit 0 · Output mismatch")
    #expect(Activity(start: start, result: passed).outcome == "exit 0 · Output matched")
    #expect(Activity(result: passed).outcome == "exit 0")
}

@Test func plansDisplayEachStructuredStepOnceAndKeepOriginalDetails() {
    func activity(_ text: String) -> Activity {
        Activity(result: AgentEvent(operation: "update_plan", message: text, success: true))
    }
    let original = """
    [{"step":"調べる","status":"completed","plan":["調べる","検証する"]},
     {"step":"検証する","status":"in_progress","plan":["調べる","検証する"]}]
    """
    #expect(activity(original).plan == "1. 調べる (Done)\n2. 検証する (In progress)")
    #expect(activity(original).result?.message == original)
    #expect(activity(#"["調べる","検証する"]"#).plan == "1. 調べる\n2. 検証する")
    #expect(activity("入力を確認してから実行します。").plan == "入力を確認してから実行します。")
}

@Test func historyDisplaysDecisionsAndDistinguishesMovedAndDeletedFiles() throws {
    let json = """
    {"operation":"start","message":"move_file before","arguments":{"path":"before","destination":"after"},"callID":"a","success":true}
    {"operation":"move_file","message":"Moved before to after","artifact":"1.patch","permission":"approved-once","callID":"a","success":true}
    {"operation":"start","message":"delete_file after","arguments":{"path":"after"},"callID":"b","success":true}
    {"operation":"denied","message":"declined","permission":"denied","callID":"b","success":false}
    {"operation":"start","message":"delete_file after","arguments":{"path":"after"},"callID":"c","success":true}
    {"operation":"delete_file","message":"Deleted after","artifact":"2.patch","backup":"file.deleted","permission":"approved-once","callID":"c","success":true}
    """
    var record = ProjectRecord()
    for line in json.split(separator: "\n") { record.append(try JSONDecoder().decode(AgentEvent.self, from: Data(line.utf8))) }
    #expect(record.activities.map(\.title) == ["Move file", "Delete", "Delete"])
    #expect(record.activities[0].detail == "before → after")
    #expect(record.activities[1].outcome == "Denied")
    #expect(record.files.count == 1)
    #expect(record.changes.count == 2)
    #expect(record.files.first?.latest.result?.backup == "file.deleted")
}

@Test @MainActor func permissionViewsFitAtMinimumSize() async throws {
    _ = NSApplication.shared
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let session = makeSession(InteractionWorker())
    await session.openWorkspace(root)
    let size = CGSize(width: 410, height: 525)
    func preview<Content: View>(_ content: Content, name: String) throws {
        guard let output = ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] else { return }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let view = NSHostingView(rootView: content.background(.background))
        view.frame = CGRect(origin: .zero, size: size)
        view.layoutSubtreeIfNeeded()
        let image = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: image)
        let png = try #require(image.representation(using: .png, properties: [:]))
        try png.write(to: directory.appendingPathComponent(name + ".png"))
    }
    for mode in ToolMode.allCases {
        session.selectMode(mode)
        let controller = NSHostingController(rootView: WorkspaceView(session: session, review: .constant(nil)))
        let measured = controller.sizeThatFits(in: size)
        try preview(controller.rootView, name: mode.rawValue)
        #expect(measured.width <= size.width && measured.height <= size.height, "\(mode) \(measured)")
    }
    let warning = VerificationNotice(text: "Output varied when only line endings changed. Outputs without verified expectations: 1." +
        "\n" + #"Standard output (No trailing newline → CRLF) "3\n" → "5\n""#)
    try preview(warning.padding(16), name: "verification")
    let evidence = VerificationNotice(text: "Program runs on this copy: 7. Output and exit code matched in 4 of 7 runs with expected output." +
        "\nStandard input: LF: 3, CRLF: 0, CR: 0, No trailing newline: 3, No input: 1",
        warning: false, runDetails: [#"1. ["./main"]"# + "\n" + #"Standard input: "日本語\n""#])
    try preview(evidence.padding(16), name: "run-record")
    for asking in [true, false] {
        let prompt = AgentInteraction(kind: asking ? .question : .permission,
                                      workspace: URL(fileURLWithPath: "/Users/developer/Projects/時計"),
                                      tool: asking ? "ask_user" : "edit_file",
                                      title: asking ? "Question about your request" : "Edit this file?",
                                      details: asking ? "タイマーの残り時間は、秒と分のどちらで表示しますか？" :
                                        "Sources/Timer.swift\n\n--- a/Sources/Timer.swift\n+++ b/Sources/Timer.swift\n@@ -8,1 +8,1 @@\n-print(time)\n+print(time / 60)")
        let content = InteractionView(request: prompt, respond: { _ in }, stop: {})
        let controller = NSHostingController(rootView: content)
        let measured = controller.sizeThatFits(in: size)
        #expect(measured.width <= size.width && measured.height <= size.height)
        try preview(content, name: asking ? "question" : "permission")
    }
}
