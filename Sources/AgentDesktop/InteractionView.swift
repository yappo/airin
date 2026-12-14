import QwenEngine
import SwiftUI

/// This view only appears for a live host request. Replaying a journal can
/// display the previous decision but cannot present an approval button.
struct InteractionView: View {
    let request: AgentInteraction
    let respond: (AgentInteraction.Response) -> Void
    let stop: () -> Void
    @State private var answer = ""
    @State private var backup = false
    @FocusState private var focused: Bool

    private var asking: Bool { request.kind == .question }
    private var web: Bool { request.tool == "web_search" || request.tool == "web_fetch" }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label(web ? "Web Access" : asking ? "Question" : "Confirm Action",
                      systemImage: web ? "globe" : asking ? "questionmark.bubble" : "lock.shield")
                    .foregroundStyle(Color.accentColor)
                Spacer()
                Button("Stop", systemImage: "stop.fill", action: stop)
                    .keyboardShortcut(".", modifiers: .command)
            }
            Text(verbatim: request.title).font(.title2.bold())
            VStack(alignment: .leading, spacing: 5) {
                if !web { Text(verbatim: request.tool).font(.callout.monospaced()) }
                Text(verbatim: request.displayWorkspace).foregroundStyle(.secondary)
                    .lineLimit(2).truncationMode(.middle).help(request.displayWorkspace).textSelection(.enabled)
            }
            ViewThatFits(in: .vertical) {
                if web { details.fixedSize(horizontal: false, vertical: true) }
                ScrollView {
                    details
                }
                    .frame(maxWidth: .infinity, alignment: .topLeading)
                    .background(.quinary, in: RoundedRectangle(cornerRadius: 10))
            }
            if request.webQuery != nil {
                TextField("Search query for Exa", text: $answer, axis: .vertical)
                    .lineLimit(1...4).textFieldStyle(.roundedBorder).autocorrectionDisabled()
                if request.allowBackupChoice {
                    BackupChoice(query: answer, enabled: $backup)
                }
                if (try? WebAccess.checkedQuery(answer)) != answer {
                    Text("Use a short query without secrets or leading or trailing spaces.").foregroundStyle(.orange)
                }
            } else if asking {
                TextField("Enter an answer…", text: $answer, axis: .vertical)
                    .lineLimit(2...4).textFieldStyle(.roundedBorder).focused($focused)
                Text("Your answer supplements the request. Leave out passwords and private keys.")
                    .foregroundStyle(.secondary).font(.callout)
            } else {
                Text("Approval applies once. Denying stops the task before this action and keeps earlier changes.")
                    .foregroundStyle(.secondary).font(.callout)
            }
            HStack {
                Button(asking ? "Skip" : "Deny and Stop") { respond(.deny) }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if request.webQuery != nil {
                    Button("Search") { respond(.search(query: answer, allowParallel: backup)) }
                        .buttonStyle(.borderedProminent)
                        .disabled((try? WebAccess.checkedQuery(answer)) != answer)
                } else if asking {
                    Button("Send Answer") { respond(.answer(answer)) }
                        .buttonStyle(.borderedProminent)
                        .disabled(answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || answer.utf8.count > 8192)
                } else {
                    // A Return meant for the composer must never approve a new request.
                    Button("Allow Once") { respond(.allowOnce) }.buttonStyle(.borderedProminent)
                }
            }.controlSize(.large)
        }
        .frame(maxWidth: web ? 540 : 760)
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onAppear {
            answer = request.webQuery ?? ""
            focused = asking
        }
    }

    private var details: some View {
        Text(verbatim: request.details).font(asking || web ? .body : .system(.body, design: .monospaced))
            .lineSpacing(3).textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .padding(web ? 0 : 14)
    }
}
