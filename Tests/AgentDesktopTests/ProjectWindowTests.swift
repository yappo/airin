import AppKit
@testable import QwenEngine
import SwiftUI
import Testing
@testable import AgentDesktop

/// Render the desktop hierarchy, including navigation, an actual AppKit
/// editor and both of its surrounding sidebars, in a test-owned window.
@MainActor
private final class TestProjectWindow {
    let window: NSWindow
    let host: NSHostingView<SessionView>

    init(_ session: Session, width: CGFloat = 960, height: CGFloat = 640) {
        _ = NSApplication.shared
        host = NSHostingView(rootView: SessionView(session: session))
        window = NSWindow(contentRect: NSRect(x: -2600, y: -2600, width: width, height: height),
                          styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.orderFront(nil)
    }

    private func editor(in view: NSView) -> DraftTextView? {
        if let field = view as? DraftTextView { return field }
        for child in view.subviews {
            if let field = editor(in: child) { return field }
        }
        return nil
    }

    func settle() async throws {
        try await Task.sleep(for: .milliseconds(180))
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
    }

    func editor() async throws -> DraftTextView {
        try await settle()
        return try #require(editor(in: host))
    }

    func preview(_ name: String) async throws {
        guard let output = ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] else { return }
        try await settle()
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let image = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: image)
        try #require(image.representation(using: .png, properties: [:]))
            .write(to: directory.appendingPathComponent(name + ".png"))
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] != nil))
@MainActor func draftCompositionStaysWithItsSessionInTheFullWindow() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let project = root.appendingPathComponent("Airin Demo", isDirectory: true)
    try FileManager.default.createDirectory(at: project, withIntermediateDirectories: false)
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    var settings = session.settings
    settings.directory = root
    session.configure(settings)
    await session.openWorkspace(project)
    let home = session.selection
    home.saved.request = "読み取り専用でコードの品質を確認して"
    home.saved.language = "ja"
    home.saved.append(AgentEvent(operation: "objective", message: "関連するコードを読み、根拠とともに結果を報告します。ファイルの変更やプログラムの実行は行いません。", success: true))
    home.saved.append(AgentEvent(operation: "read_file", message: "def average(numbers):", success: true))
    home.saved.append(AgentEvent(operation: "complete", message: "空のリストを渡した場合にゼロ除算が発生します。",
                                    success: true, arguments: ["mode": "read-only", "language": "ja"]))
    let view = TestProjectWindow(session, width: 820, height: 565)
    defer { view.window.close() }
    let editor = try await view.editor()
    try #require(view.window.makeFirstResponder(editor))
    editor.insertText("質問", replacementRange: editor.selectedRange())
    editor.setMarkedText("です", selectedRange: NSRange(location: 2, length: 0), replacementRange: editor.selectedRange())
    #expect(!editor.showsPlaceholder && !session.canSend)
    await session.newSession(in: project)
    let other = try await view.editor()
    #expect(other !== editor && other.string.isEmpty)
    #expect(other.showsPlaceholder && !session.selection.inputComposing)
    other.insertText("別の会話の下書き", replacementRange: other.selectedRange())
    #expect(session.canSend && session.selection.draft == "別の会話の下書き")
    let otherPage = session.selection
    await session.openWorkspace(project)
    let restored = try await view.editor()
    #expect(restored.string == "質問です" && home.draft == "質問です")
    #expect(!home.inputComposing && home === session.selection)
    #expect(otherPage.draft == "別の会話の下書き")
    try await view.preview("sessions")
    view.window.appearance = NSAppearance(named: .accessibilityHighContrastDarkAqua)
    try await view.preview("sessions-contrast")
    #expect(try FileManager.default.contentsOfDirectory(atPath: project.path).isEmpty)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_DESKTOP_MODEL"] != nil))
@MainActor func projectReviewAndObjectionFromTheDesktopEditorOnMetal() async throws {
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let project = root.appendingPathComponent("Sample", isDirectory: true)
    try FileManager.default.createDirectory(at: project, withIntermediateDirectories: false)
    let code = "def square(n):\n    return n * n\n"
    let file = project.appendingPathComponent("square.py")
    try Data(code.utf8).write(to: file)
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    defer { session.stopActive() }
    var settings = session.settings
    settings.directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_DESKTOP_MODEL"]))
    settings.contextLength = 8192
    session.configure(settings)
    session.webEnabled = false
    await session.openWorkspace(project)
    let page = session.selection
    let view = TestProjectWindow(session)
    defer { view.window.close() }
    var rates = Set<String>()
    func waitForCompletion() async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(240))
        while session.busy && ContinuousClock.now < deadline {
            if let prompt = page.interaction {
                Issue.record("Unexpected permission: \(prompt.tool)")
                session.stopActive()
            }
            if page.progress.contains("tok/s") {
                let phase = session.monitor.latest.phase == .prefill ? "reading" : "generating"
                if session.elsewhere {
                    #expect(!session.progress.contains("tok/s"))
                } else if rates.insert(phase).inserted {
                    print("Composer", phase, session.progress)
                    try await view.preview("desktop-\(phase)-speed")
                }
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        try #require(!session.busy && page.error == nil)
    }
    let editor = try await view.editor()
    editor.insertText("square.py の関数を評価して。整数の二乗を返せるか一文で報告して。", replacementRange: editor.selectedRange())
    #expect(session.canSend && session.toolMode == .standard)
    session.send()
    try #require(session.running)
    await session.newSession(in: project)
    let other = try await view.editor()
    other.insertText("この下書きは送信しない", replacementRange: other.selectedRange())
    #expect(!session.canSend && session.elsewhere)
    try await view.preview("background-work")
    try await waitForCompletion()
    #expect(session.draft == "この下書きは送信しない" && session.project.activities.isEmpty)
    #expect(page.unread && page.saved.completed)
    await session.openWorkspace(project)
    let old = session.project.activities
    #expect(old.contains { $0.operation == "read_file" })
    #expect(!old.contains { ["build", "run_program", "run_command", "write_file", "delete_file", "edit_file"].contains($0.operation) })
    print("Desktop review:", old.last?.result?.message ?? "")
    let draft = try await view.editor()
    draft.insertText("評価をしろって言ったけど評価の意味わかる？", replacementRange: draft.selectedRange())
    session.send()
    try await waitForCompletion()
    #expect(rates == ["reading", "generating"])
    let latest = session.project.activities.dropFirst(old.count)
    #expect(latest.map(\.operation) == ["instruction", "reply"])
    let reply = try #require(latest.last?.result?.message)
    print("Desktop answer:", reply)
    #expect(reply.contains("評価") && !reply.contains("実際に動かして確認すること」という意味"))
    #expect(!reply.contains("examining") && !reply.contains("之前"))
    #expect(try FileManager.default.contentsOfDirectory(atPath: project.path) == ["square.py"])
    #expect(try String(contentsOf: file, encoding: .utf8) == code)
    try await view.preview("desktop-review")
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] != nil))
@MainActor func approvalLeavesTheConversationScrollableAndHasNoReturnShortcut() async throws {
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    session.newChat()
    let chat = try #require(session.chat)
    chat.exchanges = (1...16).map {
        ChatExchange(request: "京都の観光についての質問 \($0)", answer: "移動時間を考慮して、近くの場所をまとめて回りましょう。")
    }
    chat.question = "京都で今から見学できる場所を調べて"
    let owner = session.selection
    owner.language = "ja"
    let permission = AgentInteraction(kind: .permission, workspace: FileManager.default.temporaryDirectory,
        tool: "web_search", title: "Exaでウェブを検索しますか？",
        details: "検索結果から最大4ページを読みます。送信前に個人情報や機密情報を取り除いてください。",
        destination: "Exa · mcp.exa.ai", webQuery: "京都 夜間 拝観", allowBackupChoice: true,
        context: TurnContext(chat.question), purpose: "今から立ち寄れる場所を絞るため、営業時間と最終入場時刻を調べます。")
    owner.present(permission)
    let view = TestProjectWindow(session, width: 820, height: 565)
    defer { view.window.close() }
    func scrollViews(_ node: NSView) -> [NSScrollView] {
        [node as? NSScrollView].compactMap { $0 } + node.subviews.flatMap(scrollViews)
    }
    func transcript() throws -> NSScrollView {
        try #require(scrollViews(view.host).first { ($0.documentView?.frame.height ?? 0) > 1200 })
    }
    try await view.preview("mounted-approval")
    let scroller = try transcript()
    let initial = scroller.contentView.bounds.minY
    #expect(initial > 1000)
    scroller.contentView.scroll(to: CGPoint(x: 0, y: 140))
    scroller.reflectScrolledClipView(scroller.contentView)
    try await view.settle()
    owner.interactionDraft = "京都 夜間 拝観 最終入場"
    owner.allowBackup = true
    try await view.preview("scroll-approval")
    let savedOffset = owner.scrollOffset
    let offset = try #require(savedOffset)
    #expect(abs(offset - 140) < 5)
    for flags: NSEvent.ModifierFlags in [[], .command] {
        let key = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags,
            timestamp: 0, windowNumber: view.window.windowNumber, context: nil, characters: "\r",
            charactersIgnoringModifiers: "\r", isARepeat: false, keyCode: 36))
        _ = view.window.performKeyEquivalent(with: key)
        #expect(owner.interaction === permission)
    }
    session.newChat()
    try await view.settle()
    session.selectChat(chat)
    try await view.settle()
    #expect(owner.interaction === permission && owner.allowBackup && owner.interactionDraft == "京都 夜間 拝観 最終入場")
    try await view.preview("restored-approval")
    let restored = try transcript().contentView.bounds.minY
    #expect(abs(restored - offset) < 5)
    // These local channels have no worker or transport. A second destination
    // needs its own decision and its own scroll view for inspecting the data.
    let choice = AgentInteraction.Response.search(query: owner.interactionDraft, allowParallel: true)
    session.respond(to: permission, with: choice)
    try #require(owner.interaction == nil)
    #expect(!owner.allowBackup && owner.interactionDraft.isEmpty)
    #expect(try permission.wait(stop: StopToken()) == choice)
    let page = AgentInteraction(kind: .permission, workspace: FileManager.default.temporaryDirectory,
        tool: "web_fetch", title: "移動先のページを読みますか？",
        details: "https://example.org/kyoto/\n" + String(repeating: "転送先の情報を確認してください。\n", count: 30),
        destination: "example.org", context: TurnContext(chat.question),
        purpose: "最終入場時刻を確認するために、移動先のページを読みます。")
    owner.present(page)
    session.respond(to: permission, with: .allowOnce)
    try await view.settle()
    #expect(owner.interaction === page)
    let second = try transcript()
    #expect(abs(second.contentView.bounds.minY - offset) < 5)
    let details = try #require(scrollViews(view.host).first {
        $0 !== second && ($0.documentView?.frame.height ?? 0) > 400
    })
    details.contentView.scroll(to: CGPoint(x: 0, y: 90))
    details.reflectScrolledClipView(details.contentView)
    try await view.settle()
    #expect(details.contentView.bounds.minY > 50)
    #expect(abs(second.contentView.bounds.minY - offset) < 5)
    session.respond(to: page, with: .deny)
    try #require(owner.interaction == nil)
    #expect(try page.wait(stop: StopToken()) == .deny)
}
