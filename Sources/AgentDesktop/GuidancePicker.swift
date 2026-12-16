import AppKit
import QwenEngine
import SwiftUI

private extension SkillInfo {
    var title: String {
        if let displayName, !displayName.isEmpty { return displayName + "  $" + name }
        return "$" + name
    }

    func matches(_ query: String) -> Bool {
        query.isEmpty || [title, source, description, shortDescription ?? ""].contains {
            $0.localizedCaseInsensitiveContains(query)
        }
    }
}

/// Keep the profile and explicit choices visible even when two different
/// folders provide a skill with the same name.
struct GuidanceBar: View {
    @Bindable var session: Session
    @Binding var showing: Bool

    var body: some View {
        HStack(spacing: 8) {
            Button {
                showing = true
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: session.discoveryError == nil ? "book.closed" : "exclamationmark.triangle")
                    Text("Instructions & Skills")
                    if session.guidanceMode != .workspace { Text(session.guidanceMode.title).foregroundStyle(.secondary) }
                    Image(systemName: "chevron.down").font(.caption2)
                }
            }
            .fixedSize().buttonStyle(.bordered).controlSize(.small)
            .help("Review instructions and choose skills. You can also type $ or /skills.")
            .popover(isPresented: $showing, arrowEdge: .top) {
                GuidancePanel(session: session) { showing = false }
            }
            if session.selectedSkills.isEmpty {
                if session.scanning { ProgressView().controlSize(.mini) }
                else if session.running && (!session.appliedSources.isEmpty || !session.activeSkills.isEmpty) {
                    Text("Active: \(session.appliedSources.count) instructions · \(session.activeSkills.count) skills")
                        .foregroundStyle(.secondary).lineLimit(1)
                } else if let overview = session.overview, !overview.skills.isEmpty || !overview.instructions.isEmpty {
                    Text("Instructions: \(overview.instructions.count) · Skills: \(overview.skills.count)")
                        .foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer(minLength: 0)
            } else {
                if !session.hasText, let example = session.selectedSkills.last?.defaultPrompt, !example.isEmpty {
                    Button("Use Example") { session.draft = example }
                        .buttonStyle(.borderless).fixedSize().help(example)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(session.selectedSkills) { skill in
                            let current = session.overview?.skills.first { $0.id == skill.id }
                            let changed = !session.scanning && current?.revision != skill.revision
                            Button {
                                session.removeSkill(skill)
                            } label: {
                                HStack(spacing: 5) {
                                    if changed { Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange) }
                                    Text(verbatim: "$" + skill.name)
                                    if session.overview?.skills.filter({ $0.name == skill.name }).count ?? 0 > 1 {
                                        Text(verbatim: skill.id).foregroundStyle(.secondary)
                                    }
                                    Image(systemName: "xmark").font(.caption2)
                                }
                                .padding(.horizontal, 8).padding(.vertical, 4)
                                .background(Color.accentColor.opacity(0.11), in: Capsule())
                            }
                            .buttonStyle(.plain)
                            .help((changed ? "Changed or deleted. Select again.\n" : "") + skill.source + "\nDeselect")
                            .accessibilityLabel("Deselect " + skill.name)
                        }
                    }
                }
            }
        }
        .font(.callout)
        .frame(height: 24)
        .padding(.horizontal, 5)
    }
}

struct GuidancePanel: View {
    @Bindable var session: Session
    var dismiss: () -> Void
    @State private var filter = ""
    @State private var showWarnings = false
    @FocusState private var searching: Bool

    private var matches: [SkillInfo] { (session.overview?.skills ?? []).filter { $0.matches(filter) } }

    private func choose(_ skill: SkillInfo) {
        session.selectSkill(skill)
        dismiss()
    }

    private var sourcesPicker: some View {
        Picker("Sources", selection: Binding(get: { session.guidanceMode }, set: { mode in
            Task { await session.selectGuidance(mode) }
        })) {
            ForEach(GuidanceMode.allCases, id: \.self) { Text($0.title).tag($0) }
        }.labelsHidden()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Instructions & Skills").font(.headline)
                Spacer()
                if session.scanning { ProgressView().controlSize(.small) }
                Button("Reload", systemImage: "arrow.clockwise") { Task { await session.refreshGuidance() } }
                    .buttonStyle(.borderless).labelStyle(.iconOnly).disabled(session.scanning)
            }
            ViewThatFits(in: .horizontal) {
                sourcesPicker.pickerStyle(.segmented).fixedSize(horizontal: true, vertical: false)
                sourcesPicker.pickerStyle(.menu).frame(maxWidth: .infinity, alignment: .leading)
            }.disabled(session.busy)
            Text(explanation).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let message = session.discoveryError {
                Text(verbatim: message).foregroundStyle(.orange).textSelection(.enabled)
            } else if let overview = session.overview, session.guidanceMode != .off {
                Divider()
                Text(session.running ? "Active Instructions & Skills" : "Instructions").font(.headline)
                let sources = session.running ? session.appliedSources : overview.instructions.map(\.id)
                let active = session.running ? session.activeSkills : []
                ScrollView {
                    VStack(alignment: .leading, spacing: 5) {
                        if sources.isEmpty && active.isEmpty { Text("No instructions apply.").foregroundStyle(.secondary) }
                        ForEach(sources, id: \.self) { source in
                            HStack {
                                Text(verbatim: source).lineLimit(1).truncationMode(.middle).help(source)
                                Spacer()
                                if !session.running, let info = overview.instructions.first(where: { $0.id == source }) {
                                    Text("\(info.bytes) B").monospacedDigit().foregroundStyle(.secondary)
                                }
                            }
                        }
                        ForEach(active, id: \.self) { id in
                            Label(id, systemImage: "checkmark.circle").lineLimit(1).truncationMode(.middle).help(id)
                        }
                        if !overview.warnings.isEmpty {
                            DisclosureGroup("Loading and truncation notices: \(overview.warnings.count)", isExpanded: $showWarnings) {
                                ForEach(Array(overview.warnings.enumerated()), id: \.offset) { _, warning in
                                    Text(verbatim: warning).font(.caption).textSelection(.enabled).padding(.vertical, 2)
                                }
                            }
                        }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: showWarnings ? 95 : min(95, CGFloat(max(1, sources.count + active.count)) * 22
                    + (overview.warnings.isEmpty ? 0 : 25)))
                TextField("Search skills by name or description", text: $filter)
                    .textFieldStyle(.roundedBorder).focused($searching)
                    .onSubmit { if matches.count == 1, let first = matches.first { choose(first) } }
                if matches.isEmpty {
                    Text(overview.skills.isEmpty ? "No skills available." : "No matching skills.")
                        .foregroundStyle(.secondary)
                } else {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 4) {
                            ForEach(matches) { skill in
                                Button {
                                    choose(skill)
                                } label: {
                                    SkillRow(skill: skill, detailed: true)
                                        .background(session.selectedSkills.contains(skill) ? Color.accentColor.opacity(0.1) : .clear,
                                                    in: RoundedRectangle(cornerRadius: 8))
                                }.buttonStyle(.plain)
                            }
                        }
                    }.frame(height: min(190, CGFloat(matches.count) * 92))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .frame(width: 380, alignment: .leading)
        .task {
            await session.refreshGuidance()
            searching = true
        }
    }

    private var explanation: String {
        switch session.guidanceMode {
        case .workspace: "Use AGENTS.md and .agents/skills in the selected folder."
        case .codex: "Also include instructions and skills from parent folders, your account and system administrators. File access stays the same."
        case .off: "Skip automatic loading of instructions and skills for this folder."
        }
    }
}

private struct SkillRow: View {
    let skill: SkillInfo
    var detailed = false
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(verbatim: skill.title).fontWeight(.medium).lineLimit(1)
                Spacer(minLength: 0)
                if !skill.implicit { Text("By request only").font(.caption).foregroundStyle(.secondary) }
            }
            if detailed {
                Text(verbatim: skill.shortDescription ?? skill.description).lineLimit(2)
                if !skill.dependencies.isEmpty {
                    Text(verbatim: "Required external tools: " + skill.dependencies.joined(separator: ", ")).font(.caption)
                }
            }
            Text(verbatim: skill.source).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
        }
        .padding(.horizontal, 8).padding(.vertical, 5)
        .contentShape(Rectangle()).help(skill.description + "\n" + skill.source)
    }
}

struct SkillCompletion: Equatable {
    let token: String
    let query: String
    init?(_ text: String) {
        if text.split(separator: "\n", omittingEmptySubsequences: false).last?.trimmingCharacters(in: .whitespaces) == "/skills",
           text.hasSuffix("/skills") {
            token = "/skills"
            query = ""
        } else {
            guard let match = text.firstMatch(of: /(?:^|[^A-Za-z0-9_$\\`])(\$[a-z0-9-]{0,64})\z/) else { return nil }
            token = String(match.1)
            query = String(token.dropFirst())
        }
        guard SkillText.endsInProse(text) else { return nil }
    }
}

struct SkillSuggestions: ViewModifier {
    @Bindable var session: Session
    @State private var completion: SkillCompletion?
    @State private var lastDraft: String?
    @State private var index = 0

    private var matches: [SkillInfo] {
        guard let completion else { return [] }
        return (session.overview?.skills ?? []).filter { $0.name.hasPrefix(completion.query) }
    }

    private func choose(_ skill: SkillInfo) {
        guard let completion, session.draft.hasSuffix(completion.token) else { return }
        self.completion = nil
        session.draft.removeLast(completion.token.count)
        session.selectSkill(skill)
    }

    private func update(_ text: String) {
        guard lastDraft != text else { return }
        lastDraft = text
        index = 0
        completion = SkillCompletion(text)
    }

    private func handleKey(_ code: UInt16, _ text: String) -> Bool {
        guard session.guidanceMode != .off, text == session.draft else { return false }
        // AppKit can deliver the next key before SwiftUI draws the overlay.
        // Consult the live draft and keep that selection through the redraw.
        update(text)
        let skills = matches
        guard !skills.isEmpty else { return false }
        switch code {
        case 125: index = (index + 1) % skills.count
        case 126: index = (index + skills.count - 1) % skills.count
        case 36, 48, 76: choose(skills[min(index, skills.count - 1)])
        case 53: completion = nil
        default: return false
        }
        return true
    }

    func body(content: Content) -> some View {
        content
            .background(CompletionKeys(handle: handleKey))
            .onChange(of: session.draft) { _, text in
                if session.guidanceMode != .off { update(text) }
            }
            .onChange(of: session.guidanceMode) { completion = nil; lastDraft = nil }
            .onChange(of: session.workspace) { completion = nil; lastDraft = nil }
            .task(id: completion != nil) {
                if completion != nil { await session.refreshGuidance() }
            }
            .overlay(alignment: .topLeading) {
                let skills = matches
                if !skills.isEmpty {
                    let height = CGFloat(min(3, skills.count)) * 49
                    ScrollViewReader { reader in
                        ScrollView {
                            LazyVStack(spacing: 2) {
                                ForEach(Array(skills.enumerated()), id: \.element.id) { offset, skill in
                                    Button { choose(skill) } label: {
                                        SkillRow(skill: skill)
                                            .background(offset == index ? Color.accentColor.opacity(0.16) : .clear,
                                                        in: RoundedRectangle(cornerRadius: 6))
                                    }.buttonStyle(.plain).id(offset)
                                }
                            }
                        }
                        .onChange(of: index) { reader.scrollTo(index) }
                        .frame(height: height)
                    }
                    .padding(5)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .shadow(color: .black.opacity(0.14), radius: 6, y: 2)
                    .offset(y: -height - 15)
                }
            }
    }
}

/// NSTextView consumes Return and arrow keys before SwiftUI's key commands.
/// Intercept only unmodified keys in this window, at the end of this draft,
/// when the input method has no marked (uncommitted) text.
private struct CompletionKeys: NSViewRepresentable {
    let handle: (UInt16, String) -> Bool
    final class Anchor: NSView {
        var monitor: Any?
        var handle: ((UInt16, String) -> Bool)?
    }

    func makeNSView(context: Context) -> Anchor {
        let view = Anchor()
        view.monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak view] event in
            guard [125, 126, 36, 48, 76, 53].contains(event.keyCode),
                  let view, let window = view.window, event.window === window,
                  let editor = window.firstResponder as? NSTextView, !editor.isFieldEditor, !editor.hasMarkedText(),
                  editor.selectedRange() == NSRange(location: editor.string.utf16.count, length: 0),
                  event.modifierFlags.intersection([.command, .control, .option, .shift]).isEmpty,
                  view.handle?(event.keyCode, editor.string) == true else { return event }
            return nil
        }
        return view
    }

    func updateNSView(_ view: Anchor, context: Context) { view.handle = handle }
    static func dismantleNSView(_ view: Anchor, coordinator: ()) {
        if let monitor = view.monitor { NSEvent.removeMonitor(monitor) }
        view.monitor = nil
        view.handle = nil
    }
}
