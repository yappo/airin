import AppKit
import SwiftUI
import QwenEngine

struct Transcript: View {
    let session: Session
    @Binding var review: ReviewSelection?
    @State private var follow = true
    @State private var position = ScrollPosition()
    @State private var restoring = true

    private struct Viewport: Equatable {
        let height: CGFloat
        let top: CGFloat
        let bottom: CGFloat
        let entries: Int
        var atEnd: Bool { bottom >= height - 35 }
    }

    var body: some View {
        let owner = session.selection
        ScrollViewReader { proxy in
            let count = session.chat?.exchanges.count ?? session.project.activities.count
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if let chat = session.chat {
                        ForEach(chat.exchanges.indices, id: \.self) { i in
                            let exchange = chat.exchanges[i]
                            Question(text: exchange.request)
                            Response(text: exchange.answer, chat: true, source: exchange.source, webSources: exchange.webSources,
                                     speed: i == chat.exchanges.count - 1 ? chat.lastSpeed : nil, language: exchange.language)
                        }
                        if !chat.question.isEmpty {
                            Question(text: chat.question)
                            if !chat.partial.isEmpty {
                                Response(text: chat.partial, chat: true, streaming: session.running, interrupted: !session.running, language: owner.language)
                            }
                        }
                    } else if let directory = session.workspace {
                        Question(text: session.project.request)
                        if !session.project.savedInstructions.isEmpty {
                            DisclosureGroup("Saved Instructions") {
                                Text(verbatim: session.project.savedInstructions).textSelection(.enabled)
                            }
                        }
                        if let notice = session.project.notice {
                            Text(notice).foregroundStyle(.secondary)
                        }
                        ProjectTimeline(project: session.project, directory: directory, mode: session.toolMode,
                                        owner: session.selection, selection: $review)
                        if !owner.partialReply.isEmpty {
                            Response(text: owner.partialReply, chat: true, streaming: session.running, interrupted: !session.running, language: owner.language)
                        }
                        ForEach(Array(session.pending.enumerated()), id: \.offset) { _, prompt in
                            Question(text: prompt)
                        }
                    }
                    if let request = session.interaction, !request.purpose.isEmpty,
                       request.purpose != session.selection.currentExplanation {
                        Text(verbatim: request.purpose)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    Color.clear.frame(height: 1).id("latest")
                }
                .frame(maxWidth: 780, alignment: .leading)
                .padding(.top, 24).padding(.horizontal, 24)
                .frame(maxWidth: .infinity)
            }
            .scrollPosition($position)
            .onScrollGeometryChange(for: Viewport.self) { geometry in
                Viewport(height: geometry.contentSize.height, top: geometry.visibleRect.minY, bottom: geometry.visibleRect.maxY, entries: count)
            } action: { old, new in
                // Follow a new reply even if it fills the viewport in one update.
                // Leave the reader in place when they scroll or unfold past work.
                guard new.height > 0, new.bottom > new.top else { return }
                if restoring {
                    // Use the first measured viewport. A later asynchronous jump
                    // could undo a scroll the user has already made.
                    restoring = false
                    if let y = owner.scrollOffset {
                        follow = false
                        position.scrollTo(y: y)
                    } else if !new.atEnd {
                        proxy.scrollTo("latest", anchor: .bottom)
                    }
                    return
                }
                if new.atEnd { follow = true }
                else if follow && (old.entries != new.entries || (session.running && old.height != new.height)) {
                    proxy.scrollTo("latest", anchor: .bottom)
                } else { follow = false }
                owner.scrollOffset = follow ? nil : new.top
            }
            .onChange(of: session.interaction?.id) {
                if follow { proxy.scrollTo("latest", anchor: .bottom) }
            }
            .onChange(of: session.started) {
                if session.running { follow = true; proxy.scrollTo("latest", anchor: .bottom) }
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                if !follow {
                    Button(owner.text("Jump to Latest", "最新の発言に移動"), systemImage: "arrow.down") {
                        follow = true
                        owner.scrollOffset = nil
                        position.scrollTo(edge: .bottom)
                    }
                    .buttonStyle(.bordered)
                    .padding(.vertical, 5).frame(maxWidth: .infinity)
                    .background(.bar)
                }
            }
        }
    }
}

private struct ProjectTimeline: View {
    let project: ProjectRecord
    let directory: URL
    let mode: ToolMode
    let owner: SessionPage
    @Binding var selection: ReviewSelection?

    private struct Section: Identifiable {
        let id: UUID
        var tools = [Activity]()
        var message: AgentEvent?
    }

    // Keep every instruction and response visible. Only group the tool calls
    // between them so reviewing a completed project doesn't require paging
    // through the entire journal.
    private var sections: [Section] {
        var items = [Section]()
        for item in project.activities {
            let isMessage = ["instruction", "complete", "comment", "objective", "reply", "stopped"].contains(item.result?.operation ?? "")
            let split = !isMessage && items.last?.tools.last.map { $0.canGroupRead != item.canGroupRead } == true
            if items.isEmpty || items.last?.message != nil || split { items.append(Section(id: item.id)) }
            let index = items.count - 1
            if isMessage { items[index].message = item.result }
            else { items[index].tools.append(item) }
        }
        return items
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            ForEach(sections) { section in
                if section.tools.count > 4 && section.tools.allSatisfy(\.canGroupRead) {
                    DisclosureGroup(section.tools.first?.japanese == true ? "読み取り  \(section.tools.count)件" : "Read Operations  \(section.tools.count)", isExpanded: owner.expansion(section.id, group: true)) {
                        rows(section.tools)
                    }.padding(.vertical, 5)
                } else {
                    rows(section.tools)
                }
                if let message = section.message {
                    if message.operation == "instruction" {
                        Question(text: message.message).padding(.vertical, 12)
                    } else if ["comment", "objective", "stopped"].contains(message.operation) {
                        Text(verbatim: message.message).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 7)
                    } else {
                        Response(text: message.message.isEmpty ? "Review complete." : message.message,
                                 chat: message.operation == "reply", mode: message.arguments?["mode"].flatMap(ToolMode.init(rawValue:)) ?? mode,
                                 evidence: message, language: message.arguments?["language"] ?? project.language)
                            .padding(.vertical, 14)
                    }
                }
            }
        }
    }

    private func rows(_ items: [Activity]) -> some View {
        ForEach(items) { item in
            ToolRow(activity: item, directory: mode.isTemporary || item.temporary ? nil : directory, owner: owner, selection: $selection, expanded: owner.expansion(item.id))
        }
    }
}

private struct ToolRow: View {
    let activity: Activity
    // Temporary jobs never look up logs or artifacts in a saved session.
    let directory: URL?
    let owner: SessionPage
    @Binding var selection: ReviewSelection?
    @Binding var expanded: Bool
    @State private var showFullResult = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Button {
                    expanded.toggle()
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: expanded ? "chevron.down" : "chevron.right")
                            .font(.caption.bold()).frame(width: 12).foregroundStyle(.tertiary)
                        OutcomeIcon(activity: activity)
                        Text(activity.title).font(.callout.weight(.medium)).fixedSize()
                        Text(verbatim: activity.detail)
                            .font(.system(.callout, design: .monospaced)).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer(minLength: 0)
                        if activity.isCheck || activity.result == nil || activity.result?.operation == "denied" {
                            Text(verbatim: activity.outcome).font(.caption.monospaced()).foregroundStyle(.secondary)
                        }
                    }
                    .frame(minHeight: 27)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(expanded ? activity.text("Hide Details", "詳細を閉じる") : activity.text("Show action and result", "操作と結果を表示"))
                .accessibilityValue(expanded ? activity.text("Expanded", "展開済み") : activity.text("Collapsed", "折りたたみ済み"))
                if let directory, activity.patch != nil || activity.result?.logs?.isEmpty == false || activity.product != nil {
                    Button(activity.patch != nil ? activity.text("Diff", "差分") : activity.text("Output", "出力")) {
                        selection = ReviewSelection(directory: directory, activity: activity, sessionID: owner.sessionID)
                    }.buttonStyle(.link).font(.callout).fixedSize()
                }
            }
            if let plan = activity.plan, !expanded {
                Text(verbatim: plan).font(.callout).textSelection(.enabled).lineSpacing(3).padding(.leading, 42)
            }
            if expanded {
                VStack(alignment: .leading, spacing: 9) {
                    if let authorization = activity.authorization {
                        Label(authorization, systemImage: "lock.shield").font(.callout)
                    }
                    if let intent = activity.start {
                        Text(verbatim: intent.message).foregroundStyle(.secondary)
                    }
                    if let result = activity.result {
                        Text(verbatim: result.message.isEmpty ? activity.text("(No output)", "（出力なし）") : showFullResult ? result.message : String(result.message.prefix(8000)))
                        if let comparison = result.comparison { Text(verbatim: comparison) }
                        if result.message.count > 8000 {
                            if let directory {
                                Button("Show More") { selection = ReviewSelection(directory: directory, activity: activity, sessionID: owner.sessionID) }
                            } else {
                                Button(showFullResult ? "Show Less" : "Show More") { showFullResult.toggle() }
                            }
                        }
                    } else { Text(activity.outcome) }
                }
                .textSelection(.enabled)
                .font(.system(.callout, design: .monospaced))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12).background(.quinary, in: RoundedRectangle(cornerRadius: 9))
                .padding(.leading, 20)
            }
        }
    }
}

struct OutcomeIcon: View {
    let activity: Activity

    var body: some View {
        Group {
            if activity.interrupted || activity.result?.operation == "skipped" {
                Image(systemName: "pause.circle").foregroundStyle(.secondary)
            } else if let result = activity.result {
                Image(systemName: result.success ? "checkmark.circle" : "exclamationmark.triangle")
                    .foregroundStyle(result.success ? Color.green : .orange)
            } else if !activity.executing {
                Image(systemName: "circle.dashed").foregroundStyle(.secondary)
            } else {
                ProgressView().controlSize(.mini)
            }
        }.frame(width: 16).accessibilityLabel(activity.outcome)
    }
}

private struct Question: View {
    let text: String
    @State private var expanded = false
    @State private var truncated = false

    var body: some View {
        HStack {
            Spacer(minLength: 32)
            VStack(alignment: .leading, spacing: 8) {
                Text(verbatim: text).textSelection(.enabled).font(.system(size: 14)).lineSpacing(4)
                    .lineLimit(expanded ? nil : 8)
                    .background {
                        if !expanded {
                            GeometryReader { displayed in
                                let height = displayed.size.height
                                Text(verbatim: text).font(.system(size: 14)).lineSpacing(4)
                                    .fixedSize(horizontal: false, vertical: true).hidden()
                                    .onGeometryChange(for: Bool.self) { $0.size.height > height + 1 } action: {
                                        truncated = $0
                                    }
                            }
                        }
                    }
                if expanded || truncated {
                    Button(expanded ? "Show Less" : "Show full request") { expanded.toggle() }.buttonStyle(.link)
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 12)
            .background(Color.accentColor.opacity(0.095), in: RoundedRectangle(cornerRadius: 16))
            .contextMenu { Button("Copy Request") { copyText(text) } }
        }
    }
}

struct VerificationNotice: View {
    let text: String
    var warning = true
    var runDetails: [String]? = nil
    var japanese = false
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(japanese ? "検証記録" : "Verification Log", systemImage: warning ? "exclamationmark.triangle" : "info.circle")
                .font(.callout.weight(.semibold))
            Text(verbatim: text).font(.callout).lineSpacing(3).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            if let runDetails, !runDetails.isEmpty {
                DisclosureGroup(japanese ? "コマンドと入出力（直近\(runDetails.count)件）" : "Commands and I/O (last \(runDetails.count))", isExpanded: $expanded) {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(runDetails.indices, id: \.self) { index in
                            Divider()
                            Text(verbatim: runDetails[index])
                                .font(.system(.callout, design: .monospaced))
                                .fixedSize(horizontal: false, vertical: true)
                                .textSelection(.enabled)
                        }
                    }
                }
                .font(.callout.weight(.medium))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background((warning ? Color.orange : Color.accentColor).opacity(0.12), in: RoundedRectangle(cornerRadius: 9))
    }
}

private struct Response: View {
    let text: String
    let chat: Bool
    var mode = ToolMode.standard
    var evidence: AgentEvent?
    var source: ConnectorSource?
    var webSources: [WebSource]?
    var speed: Double?
    var streaming = false
    var interrupted = false
    var language: String?
    private var japanese: Bool { language == "ja" }
    private var title: String {
        if chat { return "Airin" }
        if mode == .readOnly { return japanese ? "調査結果" : "Findings" }
        if mode == .verify { return japanese ? "検証結果" : "Verification Results" }
        return japanese ? "作業結果" : "Project Results"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack(spacing: 8) {
                AgentMark(chatting: chat).frame(width: 24, height: 24)
                Text(title).font(.headline)
                if interrupted { Text(japanese ? "回答を中断しました" : "Answer interrupted").foregroundStyle(.secondary) }
                if let speed {
                    Text(String(format: "%.1f tok/s", speed)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer()
                CopyButton(text: evidence?.reportedText ?? (text + (source.map { "\n\n" + $0.display(japanese: japanese) } ?? "") + WebSource.appendix(webSources, japanese: japanese)))
            }
            if streaming {
                Text(verbatim: text).textSelection(.enabled).lineSpacing(4)
            } else {
                MessageBody(text: text, webLinks: (webSources ?? evidence?.webSources).map {
                    Dictionary(uniqueKeysWithValues: $0.map { ($0.id, $0.url) })
                })
            }
            if let source {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: source.partial ? "exclamationmark.circle" : "link")
                        .foregroundStyle(source.partial ? Color.orange : Color.secondary)
                    Text(verbatim: source.display(japanese: japanese)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
                .font(.callout).foregroundStyle(.secondary)
                .padding(9).frame(maxWidth: .infinity, alignment: .leading)
                .background(.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 9))
            }
            if let note = evidence?.verificationNote {
                VerificationNotice(text: note, warning: evidence?.comparison != nil, runDetails: evidence?.runDetails, japanese: japanese)
            }
            if let pages = webSources ?? evidence?.webSources {
                WebReferences(pages: pages, japanese: japanese)
            }
        }.font(.system(size: 14)).frame(maxWidth: .infinity, alignment: .leading)
    }
}

func copyText(_ text: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(text, forType: .string)
}

struct CopyButton: View {
    let text: String
    @State private var copied = false

    var body: some View {
        Button {
            copyText(text)
            copied = true
        } label: {
            Image(systemName: copied ? "checkmark" : "doc.on.doc").frame(width: 20, height: 20)
        }
        .labelStyle(.iconOnly).buttonStyle(.borderless).foregroundStyle(.secondary)
        .help(copied ? "Copied" : "Copy")
        .accessibilityLabel(copied ? "Copied" : "Copy")
        .onChange(of: text) { copied = false }
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(1.6))
            copied = false
        }
    }
}

extension SessionPage {
    func expansion(_ id: UUID, group: Bool = false) -> Binding<Bool> {
        Binding(get: { group ? self.expandedGroups.contains(id) : self.expanded.contains(id) }, set: { value in
            if group {
                if value { self.expandedGroups.insert(id) } else { self.expandedGroups.remove(id) }
            } else {
                if value { self.expanded.insert(id) } else { self.expanded.remove(id) }
            }
        })
    }
}
