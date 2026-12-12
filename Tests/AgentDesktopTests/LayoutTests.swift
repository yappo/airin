import AppKit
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
