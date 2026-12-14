import QwenEngine
import SwiftUI

struct WebMenu: View {
    @Bindable var session: Session
    @State private var sheet: WebAction?

    var body: some View {
        Menu {
            Picker("Web Access", selection: $session.webEnabled) {
                Text("Ask Before Using").tag(true)
                Text("Off").tag(false)
            }.pickerStyle(.inline)
            Divider()
            Button("Enter Search Query…", systemImage: "magnifyingglass") { sheet = .search }
            Button("Read URL…", systemImage: "link") { sheet = .read }
            Button(BrowserSearch.menuTitle, systemImage: "safari") { sheet = .browser }
        } label: {
            Label(session.webEnabled ? "Web" : "Web Off", systemImage: session.webEnabled ? "globe" : "globe.badge.chevron.backward")
                .lineLimit(1).fixedSize()
        }
        .menuStyle(.borderlessButton).controlSize(.regular).fixedSize().disabled(session.busy)
        .help(session.webEnabled ? "Review the destination and content before using the web" : "Web is off. Specify a query or URL for this request only.")
        .sheet(item: $sheet) { WebSheet(session: session, action: $0) }
    }
}

enum WebAction: String, Identifiable, CaseIterable {
    case search = "Enter Search Query", read = "Read URL", browser = "Search in Browser"
    var id: String { rawValue }
}

struct WebSheet: View {
    let session: Session
    let action: WebAction
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var open
    @State private var value = ""
    @State private var parallel = false
    @State private var browser = BrowserSearch.google
    @FocusState private var focused: Bool

    private var text: String { value.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var url: URL? { try? WebAccess.checkedURL(text) }
    private var query: String? { try? WebAccess.checkedQuery(text) }
    private var missingRequest: Bool { session.chat == nil && !session.hasText && action != .browser }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(action.rawValue).font(.title2.bold())
            if action == .browser {
                Picker("Search provider", selection: $browser) {
                    ForEach(BrowserSearch.allCases, id: \.self) { Text($0.rawValue) }
                }.pickerStyle(.segmented)
            }
            TextField(action == .read ? "https://…" : "Public search query", text: $value, axis: .vertical)
                .lineLimit(1...4).textFieldStyle(.roundedBorder).focused($focused)
                .autocorrectionDisabled()
            switch action {
            case .search:
                Text(session.toolMode == .confirm ?
                     "Send the query to Exa. Review each page before opening it." :
                     "Send the query to Exa and read up to four public pages. Chat and code are excluded.")
                BackupChoice(query: text, enabled: $parallel)
            case .read:
                Text("Read public text directly from this site, including same-site redirects and Markdown versions.")
                if let url {
                    ViewThatFits(in: .vertical) {
                        address(url)
                        ScrollView { address(url) }
                    }.frame(maxHeight: 112)
                }
            case .browser:
                Text("Open a search in your browser. Airin will not import the results. Paste a URL in chat to read a page.")
            }
            if !text.isEmpty && (action == .read ? url == nil : query == nil) {
                Text(action == .read ? "Enter a public HTTPS URL without credentials." : "Use a short query without secrets or long strings.")
                    .foregroundStyle(.orange)
            } else if missingRequest {
                Text("Enter a project request first, then reopen this menu.").foregroundStyle(.orange)
            } else if action != .browser && session.hasText {
                Text("Use these results for your current request.").foregroundStyle(.secondary)
            }
            HStack {
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                Button(action == .browser ? BrowserSearch.openTitle : action == .read ? "Read and Send" : "Search and Send") {
                    if action == .browser, let destination = browser.destination(text) {
                        open(destination)
                    } else if action == .read, let url {
                        if !session.hasText { session.draft = "Summarize the page at this URL." }
                        session.send(web: .url(url))
                    } else if action == .search, let query {
                        if !session.hasText { session.draft = "Research “\(query)”." }
                        session.send(web: .query(query, parallel: parallel))
                    }
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled((action == .read ? url == nil : query == nil) || missingRequest ||
                          (action != .browser && session.settings.directory == nil))
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(24).frame(width: 490)
        .background(.background)
        .onAppear { focused = true }
    }

    private func address(_ url: URL) -> some View {
        Text(verbatim: url.absoluteString).textSelection(.enabled).font(.callout.monospaced())
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct BackupChoice: View {
    let query: String
    @Binding var enabled: Bool

    var body: some View {
        Toggle("Allow Parallel to retry the query on rate limits or temporary errors", isOn: $enabled)
        if enabled {
            Text(verbatim: "Additional objective: " + WebAccess.backupPurpose(query))
                .font(.callout).foregroundStyle(.secondary).lineLimit(4).help(WebAccess.backupPurpose(query))
        }
    }
}

struct WebReferences: View {
    let pages: [WebSource]

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Sources").font(.callout.bold()).foregroundStyle(.secondary)
            ForEach(WebSource.groups(pages)) { group in
                let source = group.page
                HStack(alignment: .firstTextBaseline, spacing: 7) {
                    Text(verbatim: group.label).monospacedDigit().foregroundStyle(.secondary)
                        .frame(width: group.label.count <= 5 ? 32 : 72, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                    VStack(alignment: .leading, spacing: 3) {
                        Link(destination: source.url) {
                            Text(verbatim: source.title).lineLimit(2).multilineTextAlignment(.leading)
                        }.help(source.url.absoluteString)
                        Text(verbatim: (source.url.host ?? "") + " · Retrieved " + source.received.formatted(date: .numeric, time: .shortened))
                            .foregroundStyle(.secondary)
                        if source.url.host == source.original.host && source.url.path != source.original.path {
                            Link("Original Page", destination: source.original).help(source.original.absoluteString)
                        }
                    }
                    Spacer(minLength: 0)
                    CopyButton(text: source.url.absoluteString)
                }
            }
        }.font(.callout).padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(.quinary, in: RoundedRectangle(cornerRadius: 10))
    }
}
