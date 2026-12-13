import AgentConnectors
import AppKit
import QwenEngine
import SwiftUI

struct ConnectorMenu: View {
    let session: Session

    var body: some View {
        let current = session.chat?.connector
        Menu {
            Button { session.selectConnector(nil) } label: {
                Label("この Mac だけ", systemImage: current == nil ? "checkmark" : "lock")
            }
            if !session.connectors.isEmpty {
                Divider()
                ForEach(session.connectors) { profile in
                    Button { session.selectConnector(profile) } label: {
                        Label(profile.label, systemImage: current == profile ? "checkmark" : "link")
                    }
                }
            }
            Divider()
            Button("コネクターを管理…", systemImage: "slider.horizontal.3") {
                session.refreshConnectors()
                session.showConnectors = true
            }
        } label: {
            Label(current?.label ?? "この Mac だけ", systemImage: current == nil ? "lock" : "link")
                .lineLimit(1).truncationMode(.middle)
        }
        .menuStyle(.borderlessButton).controlSize(.regular).disabled(session.busy)
        .frame(maxWidth: 230, alignment: .leading)
        .help(current.map { "\($0.label)　\($0.endpoint.display)" } ?? "接続先を選ぶか、MCP コネクターを追加します")
        .accessibilityLabel("相談の接続先　" + (current?.label ?? "この Mac だけ"))
    }
}

struct ConnectorSettings: View {
    let session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var editing = false
    @State private var previous: ConnectorProfile?
    @State private var removal: ConnectorProfile?
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if editing {
                ConnectorEditor(session: session, previous: previous, cancel: { editing = false }, finish: { dismiss() })
            } else {
                HStack {
                    Text("コネクター").font(.title2.bold())
                    Spacer()
                    Button("追加…", systemImage: "plus") { edit(nil) }.buttonStyle(.borderedProminent)
                }
                Text("相談で使う接続先を選びます。読み取りのたびに送信先と引数を確認できます。")
                    .foregroundStyle(.secondary)
                if session.connectors.isEmpty {
                    ContentUnavailableView {
                        Label("接続先がありません", systemImage: "link")
                    } description: {
                        Text("信頼できる MCP サーバーを追加し、読み取りに使う操作を選んでください。")
                    }
                } else {
                    List(session.connectors) { item in
                        HStack(spacing: 10) {
                            Image(systemName: item.endpoint.kind == .http ? "network" : "terminal")
                                .font(.title2).foregroundStyle(.tint).frame(width: 38)
                            VStack(alignment: .leading, spacing: 5) {
                                Text(verbatim: item.label).font(.headline)
                                Text(verbatim: item.endpoint.display).font(.callout).foregroundStyle(.secondary)
                                    .lineLimit(1).truncationMode(.middle).help(item.endpoint.display)
                                Text("読み取り \(item.grants.count) 件").font(.caption)
                                    .help(item.grants.keys.sorted().joined(separator: "\n"))
                            }
                            Spacer()
                            Button(session.chat?.connector == item ? "使用中" : "選ぶ") {
                                session.selectConnector(item)
                                dismiss()
                            }.disabled(session.chat?.connector == item)
                            Menu {
                                Button("設定を見直す…") { edit(item) }
                                Button("登録を削除…", role: .destructive) { removal = item }
                            } label: {
                                Label("接続の設定", systemImage: "ellipsis.circle")
                            }.labelStyle(.iconOnly).menuStyle(.borderlessButton).fixedSize()
                        }.padding(.vertical, 6)
                    }.listStyle(.inset(alternatesRowBackgrounds: true)).buttonStyle(.bordered)
                }
                if let error { Text(error).foregroundStyle(.red) }
                HStack {
                    Button("この Mac だけに戻す") {
                        session.selectConnector(nil)
                        dismiss()
                    }.disabled(session.chat?.connector == nil)
                    Spacer()
                    Button("閉じる") { dismiss() }.keyboardShortcut(.cancelAction)
                }
            }
        }
        .padding(22).frame(width: 590, height: 532)
        .alert("この接続の登録を削除しますか？", isPresented: Binding(get: { removal != nil },
                  set: { if !$0 { removal = nil } }), presenting: removal) { profile in
            Button("削除", role: .destructive) {
                do { try session.connectorStore.remove(profile); session.refreshConnectors() }
                catch { self.error = error.localizedDescription }
            }
            Button("キャンセル", role: .cancel) {}
        } message: { profile in
            Text("\(profile.label) を相談から切断します。サービス側の認可や過去の回答は残ります。")
        }
    }

    private func edit(_ item: ConnectorProfile?) {
        error = nil
        previous = item
        editing = true
    }
}

struct ConnectorEditor: View {
    let session: Session
    let previous: ConnectorProfile?
    let cancel: () -> Void
    let finish: () -> Void
    @State private var name = ""
    @State private var account = ""
    @State private var kind = ConnectorEndpoint.Kind.http
    @State private var address = ""
    @State private var arguments = ""
    @State private var bearer = false
    @State private var token = ""
    @State private var listing: [ConnectorOperation]?
    @State private var selection = Set<String>()
    @State private var query = ""
    @State private var error: String?
    @State private var task: Task<Void, Never>?
    @State private var confirmLaunch = false

    private var endpoint: ConnectorEndpoint {
        ConnectorEndpoint(kind: kind, address: address,
                          arguments: kind == .stdio && !arguments.isEmpty ? arguments.components(separatedBy: "\n") : [],
                          bearer: kind == .http && bearer)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(listing == nil ? "MCP サーバーの設定" : "読み取り操作を選択").font(.title2.bold())
            if let listing { operations(listing) } else { form.disabled(task != nil) }
            if let error { Text(error).foregroundStyle(.red).textSelection(.enabled).fixedSize(horizontal: false, vertical: true) }
            HStack {
                if task != nil {
                    ProgressView().controlSize(.small)
                    Text("一覧を取得中…").foregroundStyle(.secondary)
                    Spacer()
                    Button("停止") { task?.cancel() }.keyboardShortcut(.cancelAction)
                } else {
                    Button("キャンセル", action: cancel).keyboardShortcut(.cancelAction)
                    Spacer()
                    if listing == nil {
                        Button(kind == .stdio ? "起動内容を確認…" : "接続して一覧を取得") {
                            if kind == .stdio { confirmLaunch = true } else { inspect() }
                        }.buttonStyle(.borderedProminent).disabled(name.isEmpty || address.isEmpty || (endpoint.bearer && token.isEmpty))
                    } else {
                        Button("戻る") { listing = nil; selection = []; query = ""; error = nil }
                        Button("保存して相談で使う", action: save).buttonStyle(.borderedProminent).disabled(selection.isEmpty)
                    }
                }
            }
        }
        .onAppear {
            guard let previous else { return }
            name = previous.name
            account = previous.account
            kind = previous.endpoint.kind
            address = previous.endpoint.address
            arguments = previous.endpoint.arguments.joined(separator: "\n")
            bearer = previous.endpoint.bearer
        }
        .onDisappear { task?.cancel() }
        .interactiveDismissDisabled(task != nil)
        .alert("プログラムを起動しますか？", isPresented: $confirmLaunch) {
            Button("キャンセル", role: .cancel) {}
            Button("起動して一覧を取得") { inspect() }
        } message: {
            Text("このプログラムはあなたの権限で動作し、ファイルの読み書きや外部への通信ができます。信頼できる場合のみ起動してください。\n\n" + AgentInteraction.display(endpoint.display))
        }
    }

    private var form: some View {
        Form {
            Section {
                TextField("接続名", text: $name, prompt: Text("例　予定表"))
                TextField("アカウントの目印", text: $account, prompt: Text("例　仕事用（任意）"))
            }
            Section {
                Picker("接続方法", selection: Binding(get: { kind }, set: {
                    if kind != $0 { kind = $0; address = ""; arguments = ""; bearer = false; token = "" }
                })) {
                    Text("HTTP").tag(ConnectorEndpoint.Kind.http)
                    Text("標準入出力").tag(ConnectorEndpoint.Kind.stdio)
                }.pickerStyle(.segmented)
                if kind == .http {
                    TextField("URL", text: $address, prompt: Text("https://example.org/mcp"))
                        .onChange(of: address) { token = "" }
                    Toggle("Bearer トークンを使う", isOn: $bearer)
                        .onChange(of: bearer) { token = "" }
                    if bearer { SecureField("トークン", text: $token, prompt: Text("メモリ内でのみ使用")) }
                } else {
                    TextField("実行ファイル", text: $address, prompt: Text("絶対パス"))
                    TextField("引数", text: $arguments, prompt: Text("1行に1個、引用符不要"), axis: .vertical).lineLimit(2...5)
                }
            } footer: {
                Text(kind == .http
                     ? "HTTPS またはこの Mac のループバックに接続します。URL に秘密情報を含めないでください。トークンは保存しません。"
                     : "起動したプログラムから操作一覧を取得します。パスと引数は保存されます。秘密情報を入れないでください。")
            }
        }.formStyle(.grouped).scrollContentBackground(.hidden)
    }

    private func operations(_ tools: [ConnectorOperation]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: endpoint.display).font(.callout.monospaced()).lineLimit(2)
                .truncationMode(.middle).help(endpoint.display)
            Text("サーバーの説明は自己申告です。読み取り専用と確認できた操作だけを選んでください。")
                .foregroundStyle(.secondary)
            TextField("名前や説明で絞り込む", text: $query).textFieldStyle(.roundedBorder)
            List(tools.filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query)
                    || $0.summary.localizedCaseInsensitiveContains(query) }) { item in
                HStack(alignment: .top) {
                    Toggle(item.name, isOn: Binding(get: { selection.contains(item.name) }, set: { value in
                        if value { selection.insert(item.name) } else { selection.remove(item.name) }
                    })).labelsHidden().disabled(item.unavailableReason != nil)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: item.name).font(.headline.monospaced()).textSelection(.enabled)
                        Text(verbatim: AgentInteraction.display(String(item.summary.prefix(500)))).font(.callout)
                        if let message = item.unavailableReason {
                            Text(message).foregroundStyle(.secondary).font(.caption)
                        } else if item.readOnlyHint != true {
                            Text("読み取り専用の申告がありません").foregroundStyle(.orange).font(.caption)
                        }
                        DisclosureGroup("引数の定義") {
                            Text(verbatim: AgentInteraction.display(item.schema)).font(.caption.monospaced()).textSelection(.enabled)
                        }
                    }
                }.padding(.vertical, 5)
            }.listStyle(.inset(alternatesRowBackgrounds: true))
            Text("\(tools.count) 件中 \(selection.count) 件を選択").foregroundStyle(.secondary)
        }
    }

    private func inspect() {
        do { try ConnectorProfile.validateLabel(name: name, account: account) }
        catch { self.error = error.localizedDescription; return }
        let target = endpoint, secret = endpoint.bearer ? token : nil
        error = nil
        task = Task {
            defer { task = nil }
            do {
                let tools = try await ConnectorSession.inspect(target, token: secret)
                try Task.checkCancellation()
                guard !tools.isEmpty else { throw ConnectorError("利用できる操作がありません。") }
                listing = tools
            } catch is CancellationError { self.error = "接続を停止しました。" }
            catch { self.error = error.localizedDescription }
        }
    }

    private func save() {
        guard let listing else { return }
        do {
            let profile = try ConnectorProfile(name: name, account: account, endpoint: endpoint, reviewed: listing, reads: selection)
            try session.connectorStore.save(profile, replacing: previous)
            session.refreshConnectors()
            session.selectConnector(profile, token: token)
            finish()
        } catch { self.error = error.localizedDescription }
    }
}
