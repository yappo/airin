import QwenEngine
import SwiftUI

/// This view only appears for a live host request. Replaying a journal can
/// display the previous decision but cannot present an approval button.
struct InteractionView: View {
    let request: AgentInteraction
    let respond: (AgentInteraction.Response) -> Void
    let stop: () -> Void
    var owner: SessionPage?
    @State private var localAnswer = ""
    @State private var localBackup = false
    @State private var readyID: UUID?

    private func allow(_ response: AgentInteraction.Response) {
        guard readyID == request.id, owner == nil || owner?.interaction === request else { return }
        if let event = NSApp.currentEvent, [.leftMouseDown, .leftMouseUp].contains(event.type), event.clickCount > 1 { return }
        readyID = nil
        respond(response)
    }

    private var answer: Binding<String> {
        Binding(get: { owner?.interactionDraft ?? localAnswer }, set: { value in
            if let owner {
                guard owner.interaction === request else { return }
                owner.interactionDraft = value
            } else { localAnswer = value }
        })
    }

    private var backup: Binding<Bool> {
        Binding(get: { owner?.allowBackup ?? localBackup }, set: { value in
            if let owner {
                guard owner.interaction === request else { return }
                owner.allowBackup = value
            } else { localBackup = value }
        })
    }
    @FocusState private var focused: Bool

    private var asking: Bool { request.kind == .question }
    private func label(_ en: String, _ ja: String) -> String { request.japanese ? ja : en }

    private var allowTitle: String {
        switch request.tool {
        case "web_fetch": label("Open Page", "ページを読む")
        case "web_search": label("Search", "送信して検索")
        case "delete_file": label("Delete File", "ファイルを削除")
        case "move_file": label("Move File", "移動する")
        case "write_file", "edit_file": label("Apply Once", "今回だけ反映")
        case "build", "run_program", "run_command", "run_skill_script": label("Run Once", "今回だけ実行")
        case "MCP · Launch": label("Start Once", "今回だけ起動")
        case "MCP · Read": label("Send Once", "今回だけ送信")
        default: label("Allow Once", "今回だけ許可")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Label(request.title, systemImage: asking ? "questionmark.bubble" : "lock.shield")
                    .font(.headline).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button(label("Stop", "停止"), systemImage: "stop.fill", action: stop)
                    .keyboardShortcut(".", modifiers: .command)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 7) {
                    if owner == nil && !request.purpose.isEmpty {
                        Text(verbatim: request.purpose).fixedSize(horizontal: false, vertical: true)
                    }
                    Text(verbatim: request.displayWorkspace).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                    Text(verbatim: request.details)
                        .font(asking || request.tool.hasPrefix("web_") ? .body : .system(.callout, design: .monospaced))
                        .lineSpacing(2).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                    if request.webQuery != nil {
                        TextField(label("Search query for Exa", "Exaに送る検索語"), text: answer, axis: .vertical)
                            .lineLimit(1...4).textFieldStyle(.roundedBorder).autocorrectionDisabled()
                        if request.allowBackupChoice {
                            BackupChoice(query: answer.wrappedValue, enabled: backup, japanese: request.japanese)
                        }
                        if (try? WebAccess.checkedQuery(answer.wrappedValue)) != answer.wrappedValue {
                            Text(label("Use a short query without secrets or leading or trailing spaces.",
                                       "検索語を短くし、機密情報や両端の空白を除いてください。")).foregroundStyle(.orange)
                        }
                    } else if asking {
                        TextField(label("Enter an answer…", "回答を入力…"), text: answer, axis: .vertical)
                            .lineLimit(2...4).textFieldStyle(.roundedBorder).focused($focused)
                        Text(label("Leave out passwords and private keys.", "パスワードや秘密鍵は入力しないでください。"))
                            .foregroundStyle(.secondary).font(.callout)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(4)
            }
            .scrollBounceBehavior(.basedOnSize)
            if !asking {
                Text(label("This approval applies once. Denying stops before this action and keeps earlier changes.",
                           "許可は今回限りです。拒否するとこの操作の前で停止し、すでに行った変更は残ります。"))
                    .foregroundStyle(.secondary).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Button(asking ? label("Skip", "スキップ") : label("Deny and Stop", "拒否して停止")) { respond(.deny) }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if request.webQuery != nil {
                    Button(allowTitle) { allow(.search(query: answer.wrappedValue, allowParallel: backup.wrappedValue)) }
                        .buttonStyle(.borderedProminent).disabled(readyID != request.id)
                        .disabled((try? WebAccess.checkedQuery(answer.wrappedValue)) != answer.wrappedValue)
                } else if asking {
                    Button(label("Send Answer", "回答を送信")) { allow(.answer(answer.wrappedValue)) }
                        .buttonStyle(.borderedProminent).disabled(readyID != request.id)
                        .disabled(answer.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || answer.wrappedValue.utf8.count > 8192)
                } else {
                    Button(allowTitle, role: request.tool == "delete_file" ? .destructive : nil) { allow(.allowOnce) }
                        .buttonStyle(.borderedProminent).disabled(readyID != request.id)
                }
            }.controlSize(.large)
        }
        .padding(14)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
        .overlay { RoundedRectangle(cornerRadius: 18).stroke(.separator).allowsHitTesting(false) }
        .task(id: request.id) {
            readyID = nil
            // Present the declaration and checked details before accepting
            // activation of the matching button, even for adjacent requests.
            await Task.yield()
            guard !Task.isCancelled else { return }
            readyID = request.id
        }
        .onAppear {
            localAnswer = request.webQuery ?? ""
            focused = asking
        }
    }
}
