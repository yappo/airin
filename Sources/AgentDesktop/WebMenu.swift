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
            Label(session.webEnabled ? "Web · Ask" : "Web Off", systemImage: session.webEnabled ? "globe" : "globe.badge.chevron.backward")
                .lineLimit(1).fixedSize()
        }
        .composerMenu().fixedSize().disabled(session.busy)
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
    private var japanese: Bool {
        TurnContext(session.draft, previous: session.selection.language).japanese
    }
    private func label(_ english: String, _ japaneseText: String) -> String { japanese ? japaneseText : english }
    private var title: String {
        switch action {
        case .search: label(action.rawValue, "検索語を入力")
        case .read: label(action.rawValue, "URLを読み込む")
        case .browser: label(action.rawValue, "ブラウザで検索")
        }
    }
    private var submitTitle: String {
        switch action {
        case .search: label("Search and Send", "送信して検索")
        case .read: label("Read and Send", "読み込んで送信")
        case .browser: label(BrowserSearch.openTitle, "ブラウザで開く")
        }
    }
    private var missingRequest: Bool { session.chat == nil && !session.hasText && action != .browser }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(title).font(.title2.bold())
            if action == .browser {
                Picker(label("Search provider", "検索サービス"), selection: $browser) {
                    ForEach(BrowserSearch.allCases, id: \.self) { Text($0.rawValue) }
                }.pickerStyle(.segmented)
            }
            TextField(action == .read ? "https://…" : label("Public search query", "公開情報を検索するキーワード"), text: $value, axis: .vertical)
                .lineLimit(1...4).textFieldStyle(.roundedBorder).focused($focused)
                .autocorrectionDisabled()
            switch action {
            case .search:
                Text(session.toolMode == .confirm ?
                     label("Send the query to Exa. Review each page before opening it.", "検索語をExa（mcp.exa.ai）に送ります。ページを開く前に毎回確認します。") :
                     label("Send the query to Exa and read up to four public pages. Chat and code are excluded.", "検索語だけをExa（mcp.exa.ai）に送り、最大4ページを読みます。チャットの履歴やコードは送りません。"))
                BackupChoice(query: text, enabled: $parallel, japanese: japanese)
            case .read:
                Text(label("Read public text directly from this site, including same-site redirects and Markdown versions.", "このサイトの公開ページを直接読みます。同じサイト内の転送先やMarkdown版も対象です。"))
                if let url {
                    ViewThatFits(in: .vertical) {
                        address(url)
                        ScrollView { address(url) }
                    }.frame(maxHeight: 112)
                }
            case .browser:
                Text(label("Open a search in your browser. Airin will not import the results. Paste a URL in chat to read a page.", "ブラウザで検索します。検索結果はAirinに取り込みません。ページを読むにはチャットにURLを貼り付けてください。"))
            }
            if !text.isEmpty && (action == .read ? url == nil : query == nil) {
                Text(action == .read ? label("Enter a public HTTPS URL without credentials.", "認証情報を含まない公開HTTPS URLを入力してください。") : label("Use a short query without secrets or long strings.", "機密情報を含まない短い検索語を入力してください。"))
                    .foregroundStyle(.orange)
            } else if missingRequest {
                Text(label("Enter a project request first, then reopen this menu.", "プロジェクトへの依頼を入力してから、もう一度このメニューを開いてください。")).foregroundStyle(.orange)
            } else if action != .browser && session.hasText {
                Text(label("Use these results for your current request.", "この結果を入力中の依頼に使います。")).foregroundStyle(.secondary)
            }
            HStack {
                Button(label("Cancel", "キャンセル")) { dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                Button(submitTitle) {
                    if action == .browser, let destination = browser.destination(text) {
                        open(destination)
                    } else if action == .read, let url {
                        if !session.hasText {
                            session.draft = TurnContext("", previous: session.selection.language)
                                .text("Summarize the page at this URL.", "このページを要約してください。")
                        }
                        session.send(web: .url(url))
                    } else if action == .search, let query {
                        if !session.hasText {
                            session.draft = TurnContext(query, previous: session.selection.language)
                                .text("Research “\(query)”.", "「\(query)」について調べてください。")
                        }
                        session.send(web: .query(query, parallel: parallel))
                    }
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled((action == .read ? url == nil : query == nil) || missingRequest ||
                          (action != .browser && (session.settings.directory == nil || session.elsewhere)))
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
    var japanese = false

    var body: some View {
        Toggle(japanese ? "利用制限や一時的なエラーの際はParallelにも送信して再試行" : "Allow Parallel to retry the query on rate limits or temporary errors", isOn: $enabled)
        if enabled {
            Text(verbatim: (japanese ? "追加で送信する目的文　" : "Additional objective: ") + WebAccess.backupPurpose(query))
                .font(.callout).foregroundStyle(.secondary).lineLimit(4).help(WebAccess.backupPurpose(query))
        }
    }
}

struct WebReferences: View {
    let pages: [WebSource]
    var japanese = false

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(japanese ? "出典" : "Sources").font(.callout.bold()).foregroundStyle(.secondary)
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
                        Text(verbatim: (source.url.host ?? "") + (japanese ? " · 取得日時 " : " · Retrieved ") + source.received.formatted(date: .numeric, time: .shortened))
                            .foregroundStyle(.secondary)
                        if source.url.host == source.original.host && source.url.path != source.original.path {
                            Link(japanese ? "元のページ" : "Original Page", destination: source.original).help(source.original.absoluteString)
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
