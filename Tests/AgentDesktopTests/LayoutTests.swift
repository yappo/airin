import AppKit
import QwenEngine
import SwiftUI
import Testing
@testable import AgentDesktop

@Test @MainActor func workspaceFitsBesideBothSidebars() {
    _ = NSApplication.shared
    let defaults = UserDefaults(suiteName: UUID().uuidString)!
    let session = Session(defaults: defaults)
    let minimum = CGSize(width: 410, height: 525)
    for mode in [false, true] {
        if mode { session.newChat() }
        for draft in ["", String(repeating: "複数行の依頼を確認します。\n", count: 20)] {
            session.draft = draft
            let controller = NSHostingController(rootView: WorkspaceView(session: session, review: .constant(nil)))
            let size = controller.sizeThatFits(in: minimum)
            #expect(size.width <= minimum.width)
            #expect(size.height <= minimum.height)
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] != nil))
@MainActor func exportWorkspacePreviews() throws {
    _ = NSApplication.shared
    let output = try #require(ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"])
    let directory = URL(fileURLWithPath: output, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    for chat in [false, true] {
        if chat { session.newChat() }
        let size = CGSize(width: 410, height: 525)
        let view = NSHostingView(rootView: WorkspaceView(session: session, review: .constant(nil))
            .environment(\.colorScheme, chat ? .dark : .light))
        view.frame = CGRect(origin: .zero, size: size)
        view.layoutSubtreeIfNeeded()
        let image = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: image)
        let png = try #require(image.representation(using: .png, properties: [:]))
        try png.write(to: directory.appendingPathComponent(chat ? "chat.png" : "project.png"))
    }
}

@Test @MainActor func guidanceControlsFitNarrowProjectAndShowSelection() async throws {
    _ = NSApplication.shared
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let skill = dir.appendingPathComponent(".agents/skills/review-test")
    try FileManager.default.createDirectory(at: skill, withIntermediateDirectories: true)
    try Data("---\nname: review-test\ndescription: テスト結果を検査する\n---\n本文".utf8)
        .write(to: skill.appendingPathComponent("SKILL.md"))
    try Data("日本語で表示".utf8).write(to: dir.appendingPathComponent("AGENTS.md"))
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    await session.openWorkspace(dir)
    session.selectSkill(try #require(session.overview?.skills.first))
    session.draft = "このプロジェクトを調べてください。"
    for mode in [ToolMode.standard, .readOnly, .verify] {
        session.selectMode(mode)
        let minimum = CGSize(width: 410, height: 525)
        let host = NSHostingController(rootView: WorkspaceView(session: session, review: .constant(nil)))
        let size = host.sizeThatFits(in: minimum)
        #expect(size.width <= minimum.width && size.height <= minimum.height)
    }
    if let output = ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] {
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let images = [
            ("guidance", AnyView(WorkspaceView(session: session, review: .constant(nil))), CGSize(width: 410, height: 525)),
            ("skills", AnyView(GuidancePanel(session: session) {}.background(.background)), CGSize(width: 380, height: 490))
        ]
        for (name, content, size) in images {
            let host = NSHostingView(rootView: content)
            host.frame = CGRect(origin: .zero, size: size)
            host.layoutSubtreeIfNeeded()
            let image = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: image)
            try #require(image.representation(using: .png, properties: [:])).write(to: directory.appendingPathComponent(name + ".png"))
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] != nil))
@MainActor func skillSelectionWithAppKitKeyboard() async throws {
    let application = NSApplication.shared
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    for name in ["alpha", "bravo"] {
        let folder = dir.appendingPathComponent(".agents/skills/" + name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("---\nname: \(name)\ndescription: テスト\n---\n手順".utf8)
            .write(to: folder.appendingPathComponent("SKILL.md"))
    }
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    await session.openWorkspace(dir)
    let host = NSHostingView(rootView: WorkspaceView(session: session, review: .constant(nil)))
    let window = NSWindow(contentRect: NSRect(x: -2000, y: -2000, width: 620, height: 680),
                          styleMask: .titled, backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.contentView = host
    window.orderFront(nil)
    defer { window.close() }
    func waitForLayout(_ ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(8))
        repeat {
            host.layoutSubtreeIfNeeded()
            window.displayIfNeeded()
            if ready() { return }
            try await Task.sleep(for: .milliseconds(20))
        } while ContinuousClock.now < deadline
        try #require(ready(), "The test window did not finish laying out the editor")
    }
    func findEditor(_ view: NSView) -> NSTextView? {
        if let text = view as? NSTextView, text.isEditable { return text }
        for child in view.subviews { if let found = findEditor(child) { return found } }
        return nil
    }
    try await waitForLayout { findEditor(host) != nil }
    let editor = try #require(findEditor(host) as? DraftTextView)
    #expect(window.makeFirstResponder(editor))
    func key(_ code: UInt16, _ chars: String) throws {
        let event = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
            characters: chars, charactersIgnoringModifiers: chars, isARepeat: false, keyCode: code))
        application.sendEvent(event)
    }
    #expect(editor.showsPlaceholder)
    editor.setMarkedText("あ", selectedRange: NSRange(location: 1, length: 0), replacementRange: editor.selectedRange())
    try await waitForLayout { editor.hasMarkedText() }
    #expect(session.draft.isEmpty && !editor.showsPlaceholder)
    editor.setMarkedText("亜", selectedRange: NSRange(location: 0, length: 1), replacementRange: editor.markedRange())
    #expect(!editor.showsPlaceholder && session.draft.isEmpty)
    let preview = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
    host.cacheDisplay(in: host.bounds, to: preview)
    let previews = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"]))
    try FileManager.default.createDirectory(at: previews, withIntermediateDirectories: true)
    try #require(preview.representation(using: .png, properties: [:])).write(to: previews.appendingPathComponent("ime.png"))
    editor.insertText("亜", replacementRange: editor.markedRange())
    try await waitForLayout { !editor.hasMarkedText() && session.draft == "亜" }
    #expect(!editor.showsPlaceholder)
    editor.selectAll(nil)
    editor.deleteBackward(nil)
    try await waitForLayout { session.draft.isEmpty && editor.showsPlaceholder }
    editor.setMarkedText("あ", selectedRange: NSRange(location: 1, length: 0), replacementRange: editor.selectedRange())
    editor.insertText("", replacementRange: editor.markedRange())
    #expect(editor.showsPlaceholder && session.draft.isEmpty)
    editor.insertText("確認 $", replacementRange: NSRange(location: 0, length: 0))
    // The first arrow key can arrive before SwiftUI has redrawn the editor.
    #expect(session.draft == "確認 $")
    try key(125, "\u{f701}")
    await Task.yield()
    try await waitForLayout { !session.scanning }
    let output = try #require(ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"])
    let image = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
    host.cacheDisplay(in: host.bounds, to: image)
    let path = URL(fileURLWithPath: output, isDirectory: true)
    try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
    try #require(image.representation(using: .png, properties: [:])).write(to: path.appendingPathComponent("suggestions.png"))
    try key(36, "\r")
    try await waitForLayout { editor.string == "確認 " }
    #expect(session.selectedSkills.map(\.name) == ["bravo"])
    #expect(session.draft == "確認 ")
    #expect(!session.running)
    editor.insertText("\n/skills", replacementRange: editor.selectedRange())
    try key(48, "\t")
    try await waitForLayout { editor.string == "確認 \n" }
    #expect(session.selectedSkills.map(\.name) == ["bravo", "alpha"])
    #expect(session.draft == "確認 \n")
    editor.insertText("$a", replacementRange: editor.selectedRange())
    try key(53, "\u{1b}")
    await Task.yield()
    #expect(session.draft.hasSuffix("$a"))
    for skill in session.selectedSkills { session.removeSkill(skill) }
    // Simulate the marked text that an input method presents on Return.
    editor.insertText("\n$", replacementRange: editor.selectedRange())
    try await waitForLayout { editor.string.hasSuffix("\n$") }
    editor.setMarkedText("あ", selectedRange: NSRange(location: 1, length: 0), replacementRange: editor.selectedRange())
    try #require(editor.hasMarkedText())
    #expect(session.selection.inputComposing && !session.canSend)
    try key(36, "\r")
    await Task.yield()
    #expect(session.selectedSkills.isEmpty)
    #expect(!session.running)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"] != nil))
@MainActor func guidanceButtonOpensAnUnclippedNativePopover() async throws {
    let app = NSApplication.shared
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    await session.openWorkspace(root)
    @Bindable var state = session.selection
    let host = NSHostingView(rootView: GuidanceBar(session: session, showing: $state.showReview))
    let window = NSWindow(contentRect: NSRect(x: -2000, y: -2000, width: 350, height: 30),
                          styleMask: .titled, backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.contentView = host
    window.orderFront(nil)
    defer { window.close() }
    try await Task.sleep(for: .milliseconds(80))
    host.layoutSubtreeIfNeeded()
    let before = Set(app.windows.map(ObjectIdentifier.init))
    state.showReview = true
    host.layoutSubtreeIfNeeded()
    for _ in 0..<50 {
        if app.windows.contains(where: { !before.contains(ObjectIdentifier($0)) && $0.isVisible && $0.frame.width > 340 }) { break }
        try await Task.sleep(for: .milliseconds(20))
    }
    try await Task.sleep(for: .milliseconds(220))
    let popover = try #require(app.windows.first { !before.contains(ObjectIdentifier($0)) && $0.isVisible && $0.frame.width > 340 })
    let view = try #require(popover.contentView)
    view.layoutSubtreeIfNeeded()
    let image = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
    view.cacheDisplay(in: view.bounds, to: image)
    // The native popover draws its material in another window layer. Use
    // the system background behind the captured content for this preview.
    if let context = NSGraphicsContext(bitmapImageRep: image) {
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        popover.effectiveAppearance.performAsCurrentDrawingAppearance {
            NSColor.windowBackgroundColor.setFill()
            view.bounds.fill(using: .destinationOver)
        }
        context.flushGraphics()
        NSGraphicsContext.restoreGraphicsState()
    }
    let previews = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AGENT_LAYOUT_PREVIEWS"]))
    try FileManager.default.createDirectory(at: previews, withIntermediateDirectories: true)
    try #require(image.representation(using: .png, properties: [:])).write(to: previews.appendingPathComponent("popover.png"))
    let field = try #require(popover.firstResponder as? NSTextView)
    let bounds = field.convert(field.bounds, to: view)
    #expect(bounds.minX >= 10 && bounds.maxX <= view.bounds.width - 10)
    #expect(bounds.width >= 250 && bounds.height > 0)
    state.showReview = false
}
