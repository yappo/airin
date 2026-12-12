import QwenEngine
import SwiftUI

/// This view only appears for a live host request. Replaying a journal can
/// display the previous decision but cannot present an approval button.
struct InteractionView: View {
    let request: AgentInteraction
    let respond: (AgentInteraction.Response) -> Void
    let stop: () -> Void
    @State private var answer = ""
    @FocusState private var focused: Bool

    private var asking: Bool { request.kind == .question }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label(asking ? "回答待ち" : "操作の確認", systemImage: asking ? "questionmark.bubble" : "lock.shield")
                    .foregroundStyle(Color.accentColor)
                Spacer()
                Button("停止", systemImage: "stop.fill", action: stop)
                    .keyboardShortcut(".", modifiers: .command)
            }
            Text(verbatim: request.title).font(.title2.bold())
            VStack(alignment: .leading, spacing: 5) {
                Text(verbatim: request.tool).font(.callout.monospaced())
                Text(verbatim: request.displayWorkspace).foregroundStyle(.secondary)
                    .lineLimit(2).truncationMode(.middle).help(request.displayWorkspace).textSelection(.enabled)
            }
            ScrollView {
                Text(verbatim: request.details).font(asking ? .body : .system(.body, design: .monospaced))
                    .lineSpacing(3).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .topLeading)
                    .padding(14)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(.quinary, in: RoundedRectangle(cornerRadius: 10))
            if asking {
                TextField("回答を入力…", text: $answer, axis: .vertical)
                    .lineLimit(2...4).textFieldStyle(.roundedBorder).focused($focused)
                Text("回答は依頼の補足として使います。パスワードや秘密鍵は入力しないでください。")
                    .foregroundStyle(.secondary).font(.callout)
            } else {
                Text("許可はこの操作にだけ適用されます。拒否すると実行前に停止し、それまでの変更は残ります。")
                    .foregroundStyle(.secondary).font(.callout)
            }
            HStack {
                Button(asking ? "スキップ" : "拒否して停止") { respond(.deny) }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if asking {
                    Button("回答を送る") { respond(.answer(answer)) }
                        .buttonStyle(.borderedProminent)
                        .disabled(answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || answer.utf8.count > 8192)
                } else {
                    // A Return meant for the composer must never approve a new request.
                    Button("今回だけ許可") { respond(.allowOnce) }.buttonStyle(.borderedProminent)
                }
            }.controlSize(.large)
        }
        .frame(maxWidth: 760)
        .padding(24)
        .onAppear { focused = asking }
    }
}
