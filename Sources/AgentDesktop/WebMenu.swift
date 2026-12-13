import QwenEngine
import SwiftUI

struct WebMenu: View {
    @Bindable var session: Session
    @State private var sheet: WebAction?

    var body: some View {
        Menu {
            Picker("Web の利用", selection: $session.webEnabled) {
                Text("使う前に確認").tag(true)
                Text("オフ").tag(false)
            }.pickerStyle(.inline)
            Divider()
            Button("検索語を指定…", systemImage: "magnifyingglass") { sheet = .search }
            Button("URL を指定して読む…", systemImage: "link") { sheet = .read }
            Button(BrowserSearch.menuTitle, systemImage: "safari") { sheet = .browser }
        } label: {
            Label(session.webEnabled ? "Web" : "Web オフ", systemImage: session.webEnabled ? "globe" : "globe.badge.chevron.backward")
                .lineLimit(1).fixedSize()
        }
        .menuStyle(.borderlessButton).controlSize(.regular).fixedSize().disabled(session.busy)
        .help(session.webEnabled ? "Web を使う前に送信先と内容を確認します" : "Web はオフです。この依頼だけ検索語や URL を指定できます")
        .sheet(item: $sheet) { WebSheet(session: session, action: $0) }
    }
}

enum WebAction: String, Identifiable, CaseIterable {
    case search = "検索語を指定", read = "URL を指定して読む", browser = "ブラウザで検索"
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
                Picker("検索先", selection: $browser) {
                    ForEach(BrowserSearch.allCases, id: \.self) { Text($0.rawValue) }
                }.pickerStyle(.segmented)
            }
            TextField(action == .read ? "https://…" : "公開できる検索語", text: $value, axis: .vertical)
                .lineLimit(1...4).textFieldStyle(.roundedBorder).focused($focused)
                .autocorrectionDisabled()
            switch action {
            case .search:
                Text(session.toolMode == .confirm ?
                     "検索語を Exa に送ります。各ページを読む前に確認します。" :
                     "検索語を Exa に送り、結果から公開ページを最大4件読みます。相談やコードは添付しません。")
                BackupChoice(query: text, enabled: $parallel)
            case .read:
                Text("指定サイトに直接接続し、公開されている本文を読みます。同じサイト内の転送と Markdown 版も対象です。")
                if let url {
                    ViewThatFits(in: .vertical) {
                        address(url)
                        ScrollView { address(url) }
                    }.frame(maxHeight: 112)
                }
            case .browser:
                Text("普段のブラウザで検索します。検索結果はアプリに取り込みません。読みたい記事の URL を相談に貼り付けられます。")
            }
            if !text.isEmpty && (action == .read ? url == nil : query == nil) {
                Text(action == .read ? "認証情報を含まない公開 HTTPS アドレスを指定してください。" : "秘密情報や長い文字列を含まない検索語にしてください。")
                    .foregroundStyle(.orange)
            } else if missingRequest {
                Text("作業の依頼文を入力欄に書いてから、もう一度開いてください。").foregroundStyle(.orange)
            } else if action != .browser && session.hasText {
                Text("入力中の依頼に、この調査の結果を使います。").foregroundStyle(.secondary)
            }
            HStack {
                Button("キャンセル") { dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                Button(action == .browser ? BrowserSearch.openTitle : action == .read ? "読んで依頼を送る" : "検索して依頼を送る") {
                    if action == .browser, let destination = browser.destination(text) {
                        open(destination)
                    } else if action == .read, let url {
                        if !session.hasText { session.draft = "指定したページを読んで、要点を教えてください。" }
                        session.send(web: .url(url))
                    } else if action == .search, let query {
                        if !session.hasText { session.draft = "「\(query)」について調べてください。" }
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
        Toggle("上限や一時障害のときだけ Parallel にも同じ語を送る", isOn: $enabled)
        if enabled {
            Text(verbatim: "併せて送る目的文　" + WebAccess.backupPurpose(query))
                .font(.callout).foregroundStyle(.secondary).lineLimit(4).help(WebAccess.backupPurpose(query))
        }
    }
}

struct WebReferences: View {
    let pages: [WebSource]

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("確認したページ").font(.callout.bold()).foregroundStyle(.secondary)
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
                        Text(verbatim: (source.url.host ?? "") + " · " + source.received.formatted(date: .numeric, time: .shortened) + " 取得")
                            .foregroundStyle(.secondary)
                        if source.url.host == source.original.host && source.url.path != source.original.path {
                            Link("元のページ", destination: source.original).help(source.original.absoluteString)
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
