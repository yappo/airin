import SwiftUI
import QwenEngine

struct WorkspaceView: View {
    @Bindable var session: Session
    @Binding var review: ReviewSelection?
    @FocusState private var focused: Bool
    @State private var targeted = false

    var body: some View {
        VStack(spacing: 0) {
            if let request = session.interaction {
                InteractionView(request: request, respond: { session.respond(to: request, with: $0) }, stop: session.stop)
                    .id(request.id)
            } else if session.loading {
                ProgressView("Loading project…").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                if session.empty {
                    Spacer(minLength: 10)
                    VStack(spacing: 14) {
                        AgentMark(chatting: session.chat != nil).frame(width: 76, height: 76)
                        Text(heading)
                            .multilineTextAlignment(.center)
                            .font(.system(size: 27, weight: .semibold))
                        Text(introduction)
                            .font(.body).foregroundStyle(.secondary).multilineTextAlignment(.center)
                            .lineLimit(session.chat?.connector == nil ? nil : 3)
                    }.padding(.horizontal, 22).padding(.bottom, 26)
                } else {
                    Transcript(session: session, review: $review).id(session.page)
                }
                VStack(spacing: 10) {
                    if let error = session.error {
                        banner(error, error: true) { session.error = nil }
                    }
                    if let notice = session.notice {
                        banner(notice, error: false) { session.notice = nil }
                    }
                    if session.settings.directory == nil {
                        Button("Set Up Model…", systemImage: "cpu") { session.showSettings = true }
                    }
                    Composer(session: session, focused: $focused).id(session.page)
                    if session.empty && session.chat?.connector == nil {
                        suggestions
                    }
                }
                .frame(maxWidth: session.empty ? 650 : 780)
                .padding(.horizontal, 24).padding(.bottom, session.empty ? 0 : 20)
                if session.empty { Spacer(minLength: 18) }
            }
        }
        .frame(minWidth: 410, maxWidth: .infinity, maxHeight: .infinity)
        .background(.background)
        .overlay {
            if targeted {
                RoundedRectangle(cornerRadius: 18).strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .padding(10).allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard session.chat == nil, !session.busy, urls.count == 1, let url = urls.first, url.isFileURL else { return false }
            guard (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
                session.error = "Drop a project folder here."
                return false
            }
            Task { await session.openWorkspace(url, carryDraft: session.workspace == nil) }
            return true
        } isTargeted: { targeted = $0 && !session.busy && session.chat == nil }
        .onChange(of: session.running) { focused = true }
    }

    private var heading: String {
        if session.chat != nil { return "What would you like to discuss?" }
        if session.inspecting { return "What would you like to explore?" }
        if session.verifying { return "What would you like to check?" }
        return "What would you like to build?"
    }

    private var introduction: String {
        if let connector = session.chat?.connector {
            return "Ask about " + connector.label + ". Review the request before Airin reads any data."
        }
        if session.chat != nil {
            return session.webEnabled ? "Airin answers on your Mac and asks before using the web." : "Airin answers on your Mac without accessing project files."
        }
        if session.workspace == nil { return "Choose a project folder or drop one here." }
        if session.inspecting { return "Airin will cite the files it reads. Findings are not saved." }
        return session.toolMode.explanation
    }

    private func banner(_ message: String, error: Bool, close: @escaping () -> Void) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: error ? "exclamationmark.triangle.fill" : "info.circle")
                .foregroundStyle(error ? Color.orange : .secondary)
            ViewThatFits(in: .vertical) {
                Text(verbatim: message).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                ScrollView { Text(verbatim: message).textSelection(.enabled) }
            }.frame(maxHeight: 70, alignment: .topLeading).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            Button("Close", systemImage: "xmark", action: close).labelStyle(.iconOnly).buttonStyle(.plain)
        }
        .padding(10)
        .background((error ? Color.orange : .secondary).opacity(0.09), in: RoundedRectangle(cornerRadius: 10))
    }

    private var suggestions: some View {
        ViewThatFits(in: .horizontal) {
            suggestionButtons.fixedSize()
            suggestionButtons.labelStyle(.titleOnly).controlSize(.small)
        }
        .buttonStyle(.bordered)
        .frame(height: 32)
        .opacity(session.hasText ? 0 : 1).disabled(session.hasText).accessibilityHidden(session.hasText)
    }

    private var suggestionButtons: some View {
        HStack(spacing: 10) {
            if session.chat != nil {
                suggestion("Plan my day", icon: "calendar", text: "Put these events in order and point out overlaps and free time.\n\n")
                suggestion("Summarize notes", icon: "doc.text", text: "Summarize these notes under Decisions and Next steps.\n\n")
                suggestion("Draft a reply", icon: "envelope", text: "Write a brief, polite reply to this email.\n\n")
            } else if session.inspecting {
                suggestion("Explore project", icon: "folder", text: "Explain how this project is organized and show me the entry point.")
                suggestion("Find tests", icon: "magnifyingglass", text: "Where are the tests and what cases do they cover?")
            } else if session.verifying {
                suggestion("Run tests", icon: "checkmark.rectangle", text: "Run the existing tests. Summarize the results and explain any failures.")
                suggestion("Check build", icon: "hammer", text: "Build the project and point me to the source of any warnings or errors.")
            } else {
                suggestion("Build a CLI", icon: "terminal", text: "Build a command-line tool that counts lines and characters from standard input. Test empty input and Japanese text.")
                suggestion("Analyze CSV", icon: "tablecells", text: "Read a CSV with date, category and amount columns. Total the amounts by category and check the results with sample data.")
                suggestion("Write tests", icon: "checkmark.rectangle", text: "Review the code in this folder. Add and run tests for typical inputs and edge cases.")
            }
        }
    }

    private func suggestion(_ title: String, icon: String, text: String) -> some View {
        Button(title, systemImage: icon) {
            session.draft = text
            focused = true
        }.help(text)
    }
}

struct AgentMark: View {
    let chatting: Bool

    var body: some View {
        Group {
            if let icon = Bundle.main.image(forResource: "Airin") {
                Image(nsImage: icon).resizable()
            } else {
                Image(systemName: chatting ? "bubble.left.fill" : "chevron.left.forwardslash.chevron.right")
                    .resizable().scaledToFit().foregroundStyle(.tint)
            }
        }.accessibilityHidden(true)
    }
}

private struct Composer: View {
    @Bindable var session: Session
    var focused: FocusState<Bool>.Binding

    private var placeholder: String {
        if session.chat != nil { return session.empty ? "Ask a question…" : "Ask a follow-up…" }
        if session.running { return "Add instructions while Airin works…" }
        if session.inspecting { return "Ask about the files in this folder…" }
        if session.verifying { return "Describe the tests or behavior to check…" }
        if session.project.completed { return "What should change next?" }
        if session.project.canResume { return "Add instructions or resume as is…" }
        return "Describe what to build and how to test it…"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let start = session.started {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(session.stopping ? "Stopping…" : session.progress)
                        .lineLimit(2).help(session.progress)
                    Spacer()
                    Text(start, style: .timer).fixedSize()
                }.font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                if !session.pending.isEmpty {
                    Text("Queued instructions: \(session.pending.count)").font(.callout)
                }
                Divider()
            }
            if session.chat == nil, session.workspace != nil {
                GuidanceBar(session: session)
            } else if session.chat?.connector?.endpoint.bearer == true && !session.running {
                SecureField("Bearer token (not saved)", text: $session.connectorToken)
                    .textFieldStyle(.roundedBorder)
                    .help("Cleared when you switch chats or connectors.")
            }
            Text(verbatim: session.draft + " ")
                .lineLimit(3...7)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 5)
                .hidden()
                .frame(maxWidth: .infinity, minHeight: 60, alignment: .topLeading)
                .overlay(alignment: .topLeading) {
                    TextEditor(text: $session.draft)
                        .scrollContentBackground(.hidden)
                        .overlay(alignment: .topLeading) {
                            if session.draft.isEmpty {
                                Text(placeholder).foregroundStyle(.secondary).opacity(0.78)
                                    .padding(.leading, 5).allowsHitTesting(false).accessibilityHidden(true)
                            }
                        }
                        .focused(focused)
                        .task {
                            // The old editor clears its first responder as the selection changes.
                            await Task.yield()
                            if !Task.isCancelled { focused.wrappedValue = true }
                        }
                        .accessibilityLabel(session.chat != nil ? "Message" : session.running ? "Additional instructions" : "Request")
                        .accessibilityHint("Return for a new line, Command-Return to send")
                }
                .font(.system(size: 15))
            HStack(spacing: 8) {
                if session.chat == nil {
                    if let workspace = session.workspace {
                        Button(action: session.chooseWorkspace) {
                            ViewThatFits(in: .horizontal) {
                                Label(workspace.lastPathComponent, systemImage: "folder")
                                    .lineLimit(1).truncationMode(.middle)
                                    .frame(idealWidth: 100, alignment: .leading)
                                Image(systemName: "folder")
                            }
                        }
                        .accessibilityLabel("Project folder: \(workspace.lastPathComponent)")
                        .disabled(session.busy).buttonStyle(.borderless).help(workspace.path)
                        Menu {
                            ForEach(ToolMode.allCases, id: \.self) { mode in
                                Button {
                                    session.selectMode(mode)
                                } label: {
                                    if session.toolMode == mode { Label(mode.title, systemImage: "checkmark") }
                                    else { Text(mode.title) }
                                }.help(mode.explanation)
                            }
                        } label: {
                            Label(session.toolMode.title, systemImage: "lock.shield")
                                .lineLimit(1).fixedSize()
                        }
                        .menuStyle(.borderlessButton).fixedSize()
                        .controlSize(.regular).disabled(session.busy)
                        .accessibilityLabel("Permissions: \(session.toolMode.title)").help(session.toolMode.explanation)
                    } else {
                        Button("Choose Folder…", systemImage: "folder", action: session.chooseWorkspace)
                            .buttonStyle(.borderedProminent).help("Choose a project folder (⌘O)")
                    }
                } else {
                    ConnectorMenu(session: session)
                }
                if !session.running && session.chat?.connector == nil && (session.chat != nil || session.workspace != nil) {
                    WebMenu(session: session)
                }
                Spacer(minLength: 2)
                if session.running {
                    Button("Stop", systemImage: "stop.fill", action: session.stop)
                        .keyboardShortcut(".", modifiers: .command)
                        .disabled(session.stopping).help("Stop task (⌘.)")
                }
                if session.chat == nil ? session.workspace != nil : !session.running {
                    if !session.running && session.workspace == nil {
                        Text("⌘↩").font(.callout).foregroundStyle(.secondary).accessibilityHidden(true)
                    }
                    Button {
                        guard (NSApp.keyWindow?.firstResponder as? NSTextView)?.hasMarkedText() != true else { return }
                        session.send()
                    } label: {
                        Label(session.sendTitle, systemImage: "arrow.up").fixedSize()
                    }
                    .keyboardShortcut(.return, modifiers: .command)
                    .buttonStyle(.borderedProminent)
                    .disabled(!session.canSend)
                    .help(session.sendTitle + " (⌘Return)")
                }
            }
            .controlSize(.large).padding(.leading, 5)
        }
        .padding(14)
        .background(.background, in: RoundedRectangle(cornerRadius: 19, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 19, style: .continuous)
                .stroke(focused.wrappedValue ? Color.accentColor.opacity(0.55) : Color.secondary.opacity(0.3),
                        lineWidth: focused.wrappedValue ? 1.5 : 1)
        }
        .shadow(color: .black.opacity(0.065), radius: 10, y: 3)
        .modifier(SkillSuggestions(session: session))
    }
}
