import AppKit
import QwenEngine
import SwiftUI

struct ModelSettingsView: View {
    let session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var settings: ModelSettings
    @State private var error: String?

    init(session: Session) {
        self.session = session
        _settings = State(initialValue: session.settings)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("モデル設定").font(.title2.bold()).padding([.top, .horizontal], 22)
            Form {
                Section("ローカルモデル") {
                    LabeledContent("モデル") {
                        Text(settings.directory?.lastPathComponent ?? "未選択").lineLimit(1).truncationMode(.middle)
                            .help(settings.directory?.path ?? "")
                        Button("選択…", action: choose)
                    }
                    if let bundled = ModelSettings.bundled, settings.directory != bundled {
                        Button("同梱モデルに戻す") { settings.directory = bundled; error = nil }
                    }
                    if let error { Text(error).foregroundStyle(.red).font(.callout) }
                }
                Section {
                    Picker("文脈長", selection: $settings.contextLength) {
                        ForEach(QwenDecoder.contextChoices(for: settings.weightMode), id: \.self) { size in
                            Text("\(size / 1024)K トークン").tag(size)
                        }
                    }
                    Picker("専門家の重み", selection: $settings.weightMode) {
                        Text("すべてGPUに割り当てる").tag(ExpertWeightMode.mapped)
                        Text("選ばれた8個を転送").tag(ExpertWeightMode.selected)
                        if settings.weightMode == .hybrid { Text("ハイブリッド").tag(ExpertWeightMode.hybrid) }
                    }.onChange(of: settings.weightMode) { settings.checkLength() }
                    if settings.weightMode == .mapped {
                        Toggle("検証付き先読み", isOn: $settings.prefersVerified)
                    }
                } header: {
                    Text("生成")
                } footer: {
                    Text(settings.contextLength == 65536
                         ? "64Kではメモリの余裕が少なくなると処理を中断します。"
                         : "文脈長は、依頼、履歴、回答を合わせた上限です。")
                }
            }.formStyle(.grouped).disabled(session.busy)
            Divider()
            HStack {
                if session.busy { Text("処理中は設定を変更できません。").foregroundStyle(.secondary) }
                Spacer()
                Button("キャンセル") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("完了") { session.configure(settings); dismiss() }
                    .keyboardShortcut(.defaultAction).disabled(session.busy || settings.directory == nil)
            }.padding(18)
        }.frame(width: 475, height: 452)
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.prompt = "モデルを選ぶ"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard ["config.json", "tiktoken.model", "tokenizer_config.json"].allSatisfy({
            FileManager.default.fileExists(atPath: url.appendingPathComponent($0).path)
        }) else {
            error = "モデルの設定と語彙ファイルがあるフォルダを選んでください。"
            return
        }
        settings.directory = url
        error = nil
    }
}
