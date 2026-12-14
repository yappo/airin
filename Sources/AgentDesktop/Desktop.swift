import AppKit
import SwiftUI

@MainActor
private final class ApplicationDelegate: NSObject, NSApplicationDelegate {
    let session = Session()

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Command-line jobs must also start when macOS has not restored
        // a visible window. Launch once for the entire process.
        Task { await session.launch(CommandLine.arguments) }
    }
}

@main
struct AirinApp: App {
    @NSApplicationDelegateAdaptor(ApplicationDelegate.self) private var delegate
    private var session: Session { delegate.session }

    var body: some Scene {
        Window("Airin", id: "main") {
            SessionView(session: session)
                .onDisappear { if session.running { session.stop() } }
        }
        .defaultSize(width: 1080, height: 740)
        .commands {
            CommandGroup(replacing: .newItem) {
                Group {
                    Button("New Project", action: session.newProject).keyboardShortcut("n")
                    Button("New Chat", action: session.newChat).keyboardShortcut("n", modifiers: [.command, .shift])
                    Button("Open Folder…", action: session.chooseWorkspace).keyboardShortcut("o")
                }.disabled(session.busy)
            }
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") { session.showSettings = true }.keyboardShortcut(",")
            }
            SidebarCommands()
        }

        Window("Inference Monitor", id: "inference-monitor") {
            InferenceMonitorView(session: session)
        }
        .keyboardShortcut("m", modifiers: [.command, .shift])
        .defaultSize(width: 820, height: 716)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)
    }
}

struct SessionView: View {
    @Bindable var session: Session
    @State private var review: ReviewSelection?
    @State private var deleteChat: Discussion?
    @State private var columns = NavigationSplitViewVisibility.all

    var body: some View {
        NavigationSplitView(columnVisibility: $columns) {
            Sidebar(session: session, deleteChat: $deleteChat)
                .navigationSplitViewColumnWidth(min: 200, ideal: 235, max: 345)
        } detail: {
            WorkspaceView(session: session, review: $review)
                .navigationTitle(session.chat?.title ?? session.workspace?.lastPathComponent ?? "New Project")
                .navigationSubtitle(subtitle)
                .toolbar {
                    if session.chat != nil {
                        Button("New Chat", systemImage: "square.and.pencil", action: session.newChat)
                            .disabled(session.busy).help("Start a new chat (⇧⌘N)")
                    } else if let directory = session.workspace {
                        Button("Open in Finder", systemImage: "folder") { NSWorkspace.shared.open(directory) }
                            .help("Open the project folder in Finder")
                        if !session.temporary {
                            Button {
                                session.showReview.toggle()
                            } label: {
                                Label("Changes & Runs", systemImage: "sidebar.right")
                                    .labelStyle(.titleAndIcon)
                            }
                            .keyboardShortcut("i", modifiers: [.command, .option])
                            .help("Toggle Changes & Runs (⌥⌘I)")
                        }
                    }
                }
                .inspector(isPresented: $session.showReview) {
                    if session.chat == nil, !session.temporary, let directory = session.workspace {
                        ReviewPanel(directory: directory, project: session.project, selection: $review)
                            .inspectorColumnWidth(min: 245, ideal: 300, max: 430)
                    }
                }
        }
        .frame(minWidth: 760, minHeight: 525)
        .sheet(isPresented: $session.showSettings) { ModelSettingsView(session: session) }
        .sheet(isPresented: $session.showConnectors) { ConnectorSettings(session: session) }
        .sheet(item: $review) { selection in ReviewView(selection: selection) }
        .alert("Delete this chat?", isPresented: Binding(get: { deleteChat != nil }, set: {
            if !$0 { deleteChat = nil }
        }), presenting: deleteChat) { discussion in
            Button("Delete", role: .destructive) { session.removeChat(discussion) }
            Button("Cancel", role: .cancel) {}
        } message: { discussion in
            Text("The messages and draft in “\(discussion.title)” will be lost permanently.")
        }
    }

    private var subtitle: String {
        if session.chat?.connector != nil { return "Chat · Connector enabled" }
        if session.chat != nil { return "Chat · In this window only" }
        if session.inspecting { return "Read Only · Results are not saved" }
        if session.verifying { return "Verify Only · Results are not saved" }
        guard let directory = session.workspace else { return "Airin" }
        return (directory.deletingLastPathComponent().path as NSString).abbreviatingWithTildeInPath
    }
}

private struct Sidebar: View {
    let session: Session
    @Binding var deleteChat: Discussion?

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 3) {
                row("New Project", icon: "square.and.pencil", active: session.chat == nil && session.workspace == nil,
                    action: session.newProject).help("New Project (⌘N)")
                row("New Chat", icon: "bubble.left.and.bubble.right", active: false, action: session.newChat)
                    .help("New Chat (⇧⌘N)")
            }
            .disabled(session.busy)
            .padding(.horizontal, 10).padding(.top, 10)
            ScrollView {
                VStack(alignment: .leading, spacing: 3) {
                    heading("Project Folders")
                    row("Open Folder…", icon: "folder.badge.plus", active: false, action: session.chooseWorkspace)
                        .help("Open a project folder (⌘O)")
                    ForEach(session.recent, id: \.self) { directory in
                        let active = session.chat == nil && session.workspace == directory
                        row(directory.lastPathComponent, icon: "folder", active: active,
                            subtitle: duplicateName(directory) ? directory.deletingLastPathComponent().path : nil) {
                            Task { await session.openWorkspace(directory) }
                        }
                        .help(directory.path)
                        .contextMenu {
                            Button("Open in Finder") { NSWorkspace.shared.open(directory) }
                            Button("Remove from List") { session.forget(directory) }
                        }
                    }
                    if !session.discussions.isEmpty {
                        heading("Chats")
                        ForEach(session.discussions) { discussion in
                            row(discussion.title, icon: "bubble.left", active: session.chat === discussion) {
                                session.selectChat(discussion)
                            }
                            .help(discussion.title)
                            .contextMenu {
                                Button("Delete Chat…", role: .destructive) { deleteChat = discussion }
                            }
                        }
                    }
                }.padding(.horizontal, 10).padding(.bottom, 12)
            }
            .contentMargins(.top, 0, for: .scrollContent)
            .disabled(session.busy)
            Divider().padding(.horizontal, 12)
            Button {
                session.showSettings = true
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: "cpu").font(.title3).foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(modelName).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                        Text("Local  ·  \(session.settings.contextLength / 1024)K")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    Image(systemName: "gearshape").foregroundStyle(.secondary)
                }.padding(10).contentShape(Rectangle())
            }
            .buttonStyle(.plain).padding(7)
            .accessibilityLabel("Model settings: \(modelName)")
            .help("Model and generation settings (⌘,)")
        }
    }

    private var modelName: String {
        session.settings.directory == nil ? "Set Up Model…" : "Qwen4-35B-A3B"
    }

    private func duplicateName(_ url: URL) -> Bool {
        session.recent.contains { $0 != url && $0.lastPathComponent == url.lastPathComponent }
    }

    private func heading(_ title: String) -> some View {
        Text(title).font(.callout.weight(.semibold)).foregroundStyle(.secondary)
            .padding(.leading, 10).padding(.top, 20).padding(.bottom, 4)
    }

    private func row(_ title: String, icon: String, active: Bool, subtitle: String? = nil,
                     action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon).frame(width: 18).foregroundStyle(active ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: title).lineLimit(1).fontWeight(active ? .semibold : .regular)
                    if let subtitle {
                        Text(verbatim: subtitle).lineLimit(1).truncationMode(.head).font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10).frame(minHeight: 34)
            .contentShape(Rectangle())
        }
        .buttonStyle(SidebarStyle(selected: active))
        .accessibilityAddTraits(active ? .isSelected : [])
    }
}

private struct SidebarStyle: ButtonStyle {
    let selected: Bool
    @State private var hovered = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background {
                RoundedRectangle(cornerRadius: 9)
                    .fill(selected ? Color.accentColor.opacity(0.13) : Color.primary.opacity(hovered ? 0.055 : 0))
            }
            .opacity(configuration.isPressed ? 0.62 : 1)
            .onHover { hovered = $0 }
    }
}
