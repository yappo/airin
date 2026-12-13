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
                ProgressView("作業記録を読み込み中…").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                if session.empty {
                    Spacer(minLength: 10)
                    VStack(spacing: 14) {
                        AgentMark(chatting: session.chat != nil).frame(width: 54, height: 54)
                        Text(heading)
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
                        Button("ローカルモデルを選ぶ…", systemImage: "cpu") { session.showSettings = true }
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
                session.error = "実装するフォルダをドロップしてください。"
                return false
            }
            Task { await session.openWorkspace(url, carryDraft: session.workspace == nil) }
            return true
        } isTargeted: { targeted = $0 && !session.busy && session.chat == nil }
        .onChange(of: session.running) { focused = true }
    }

    private var heading: String {
        if session.chat != nil { return "何を相談しますか？" }
        if session.inspecting { return "何を調べますか？" }
        if session.verifying { return "何を検証しますか？" }
        return "何を作りますか？"
    }

    private var introduction: String {
        if let connector = session.chat?.connector {
            return "「" + connector.label + "」で調べたいことを入力してください。読み取る前に送信内容を確認できます。"
        }
        if session.chat != nil {
            return session.webEnabled ? "このMacで回答します。Web を使うときは送信前に確認します。" : "このMacで回答します。作業フォルダの読み書きは行いません。"
        }
        if session.workspace == nil { return "作業フォルダを選ぶか、ここにドロップしてください。" }
        if session.inspecting { return "ファイルを読み、根拠となる箇所を示します。調査結果は保存されません。" }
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
            Button("閉じる", systemImage: "xmark", action: close).labelStyle(.iconOnly).buttonStyle(.plain)
        }
        .padding(10)
        .background((error ? Color.orange : .secondary).opacity(0.09), in: RoundedRectangle(cornerRadius: 10))
    }

    private var suggestions: some View {
        HStack(spacing: 10) {
            if session.chat != nil {
                suggestion("予定を整理", icon: "calendar", text: "次の予定を時系列に整理し、重複や空き時間を教えてください。\n\n")
                suggestion("メモを要約", icon: "doc.text", text: "次のメモを、決定事項と次にやることに分けて要約してください。\n\n")
                suggestion("返信の下書き", icon: "envelope", text: "次のメールに対する、簡潔で丁寧な返信の下書きを作ってください。\n\n")
            } else if session.inspecting {
                suggestion("構成を調べる", icon: "folder", text: "このプロジェクトの構成と、処理の起点になるファイルを教えてください。")
                suggestion("テストを探す", icon: "magnifyingglass", text: "テストがどこにあり、どのようなケースを確認しているか調べてください。")
            } else if session.verifying {
                suggestion("テストを実行", icon: "checkmark.rectangle", text: "既存のテストを実行して、結果と、失敗した場合はその原因を教えてください。")
                suggestion("ビルドを確認", icon: "hammer", text: "ビルドを実行し、警告やエラーがあれば該当箇所と一緒に教えてください。")
            } else {
                suggestion("CLIを作る", icon: "terminal", text: "標準入力から文章を読み、行数と文字数を表示するCLIを作ってください。空の入力と日本語でも動作を確認してください。")
                suggestion("CSVを集計", icon: "tablecells", text: "日付、カテゴリ、金額の列があるCSVを読み、カテゴリ別の合計を出すツールを作ってください。サンプルデータで検証してください。")
                suggestion("テストを書く", icon: "checkmark.rectangle", text: "このフォルダのコードを調べ、正常な入力と境界値を検証するテストを追加して、実行してください。")
            }
        }
        .buttonStyle(.bordered).controlSize(.regular)
        .frame(height: 32)
        .opacity(session.hasText ? 0 : 1).disabled(session.hasText).accessibilityHidden(session.hasText)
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
        GeometryReader { size in
            ZStack {
                RoundedRectangle(cornerRadius: size.size.width * 0.28, style: .continuous)
                    .fill(LinearGradient(colors: [Color(red: 0.21, green: 0.62, blue: 0.98),
                                                   Color(red: 0.23, green: 0.29, blue: 0.85)],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
                    .shadow(color: .indigo.opacity(0.13), radius: 6, y: 3)
                Image(systemName: chatting ? "ellipsis.bubble" : "chevron.left.forwardslash.chevron.right")
                    .font(.system(size: size.size.width * 0.49, weight: .semibold))
                    .foregroundStyle(.white)
            }
        }.accessibilityHidden(true)
    }
}

private struct Composer: View {
    @Bindable var session: Session
    var focused: FocusState<Bool>.Binding

    private var placeholder: String {
        if session.chat != nil { return session.empty ? "相談したいことを入力…" : "続けて質問する…" }
        if session.running { return "作業中に追加の指示を送れます…" }
        if session.inspecting { return "ファイルについて調べたいことを入力…" }
        if session.verifying { return "実行したいテストや確認したい動作を入力…" }
        if session.project.completed { return "次に変更したいことを入力…" }
        if session.project.canResume { return "追加の指示を入力するか、そのまま再開…" }
        return "作りたいものや、確認してほしい動作を入力…"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let start = session.started {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(session.stopping ? "停止中…" : session.progress)
                        .lineLimit(2).help(session.progress)
                    Spacer()
                    Text(start, style: .timer).fixedSize()
                }.font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                if !session.pending.isEmpty {
                    Text("指示の反映待ち　\(session.pending.count)件").font(.callout)
                }
                Divider()
            }
            if session.chat == nil, session.workspace != nil {
                GuidanceBar(session: session)
            } else if session.chat?.connector?.endpoint.bearer == true && !session.running {
                SecureField("Bearer トークン（保存しません）", text: $session.connectorToken)
                    .textFieldStyle(.roundedBorder)
                    .help("接続先や相談を切り替えると消去します。")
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
                        .accessibilityLabel(session.chat != nil ? "相談する内容" : session.running ? "追加の指示" : "依頼する内容")
                        .accessibilityHint("Returnで改行、CommandとReturnで送信")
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
                        .accessibilityLabel("作業フォルダ　\(workspace.lastPathComponent)")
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
                        .accessibilityLabel("ツール権限　\(session.toolMode.title)").help(session.toolMode.explanation)
                    } else {
                        Button("フォルダを選ぶ…", systemImage: "folder", action: session.chooseWorkspace)
                            .buttonStyle(.borderedProminent).help("作業フォルダを選ぶ（⌘O）")
                    }
                } else {
                    ConnectorMenu(session: session)
                }
                if !session.running && session.chat?.connector == nil && (session.chat != nil || session.workspace != nil) {
                    WebMenu(session: session)
                }
                Spacer(minLength: 2)
                if session.running {
                    Button("停止", systemImage: "stop.fill", action: session.stop)
                        .keyboardShortcut(".", modifiers: .command)
                        .disabled(session.stopping).help("作業を停止（⌘.）")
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
                    .help(session.sendTitle + "（⌘Return）")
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
