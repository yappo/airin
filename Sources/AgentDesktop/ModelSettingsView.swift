import AppKit
import QwenEngine
import SwiftUI

@MainActor @Observable
final class ModelSetup {
    var settings: ModelSettings
    let manifest: ModelManifest?
    var downloadSize: String {
        guard let manifest else { return "" }
        return String(format: "%.1f GB", Double(manifest.totalBytes) / 1_000_000_000)
    }
    private(set) var progress: ModelManifest.Progress?
    private(set) var error: String?
    private(set) var resumeDirectory: URL?
    private(set) var task: Task<Void, Never>?
    private var request: UUID?
    var working: Bool { task != nil }

    init(settings: ModelSettings) {
        self.settings = settings
        do {
            manifest = try ModelManifest.bundled()
        } catch {
            manifest = nil
            self.error = error.localizedDescription
        }
    }

    func start(in directory: URL, download: Bool) {
        guard !working, let manifest else { return }
        let id = UUID()
        request = id
        error = nil
        progress = nil
        resumeDirectory = download ? directory : nil
        task = Task.detached(priority: .userInitiated) { [self] in
            let report: @Sendable (ModelManifest.Progress) -> Void = { value in
                Task { @MainActor in
                    if self.request == id { self.progress = value }
                }
            }
            do {
                if download {
                    try await manifest.download(into: directory, progress: report)
                } else {
                    try manifest.verify(in: directory, progress: report)
                }
                try Task.checkCancellation()
                await finish(directory: directory)
            } catch {
                await finish(error: Task.isCancelled ? nil : error.localizedDescription)
            }
        }
    }

    private func finish(directory: URL? = nil, error: String? = nil) {
        if let directory {
            settings.directory = directory
            resumeDirectory = nil
        }
        self.error = error
        request = nil
        task = nil
        progress = nil
    }
}

struct ModelSettingsView: View {
    let session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var setup: ModelSetup

    init(session: Session) {
        self.session = session
        _setup = State(initialValue: ModelSetup(settings: session.settings))
    }

    var body: some View {
        @Bindable var model = setup
        VStack(alignment: .leading, spacing: 0) {
            Text("Model Settings").font(.title2.bold()).padding([.top, .horizontal], 22)
            Form {
                Section("Local Model") {
                    modelControls
                }
                Section {
                    Picker("Context length", selection: $model.settings.contextLength) {
                        ForEach(QwenDecoder.contextChoices(for: setup.settings.weightMode), id: \.self) { size in
                            Text("\(size / 1024)K tokens").tag(size)
                        }
                    }.help("Longer contexts can fit more history and use more memory.")
                    Picker("Expert weights", selection: $model.settings.weightMode) {
                        Text("Map all to GPU").tag(ExpertWeightMode.mapped)
                        Text("Transfer 8 selected experts").tag(ExpertWeightMode.selected)
                        if setup.settings.weightMode == .hybrid { Text("Hybrid").tag(ExpertWeightMode.hybrid) }
                    }.onChange(of: setup.settings.weightMode) { setup.settings.checkLength() }
                    .help("Map all to GPU allows speculative decoding. Transferring only the selected experts can slow generation.")
                    if setup.settings.weightMode == .mapped {
                        Toggle("Speculative decoding", isOn: $model.settings.prefersVerified)
                            .help("The model checks several proposed tokens at once to speed up generation.")
                    }
                } header: {
                    Text("Generation")
                } footer: {
                    Text(setup.settings.contextLength == 65536
                         ? "At 64K, Airin stops the task if available memory runs low."
                         : "The context limit includes your request, history and answer.")
                }.disabled(setup.working)
            }.formStyle(.grouped).disabled(session.busy)
            Divider()
            HStack {
                if session.busy { Text("Settings are locked while a task is running.").foregroundStyle(.secondary) }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction).disabled(setup.working)
                Button("Done") { session.configure(setup.settings); dismiss() }
                    .keyboardShortcut(.defaultAction).disabled(session.busy || setup.working || setup.settings.directory == nil)
            }.padding(18)
        }
        .frame(width: 520, height: 510)
        .interactiveDismissDisabled(setup.working)
        .onDisappear { setup.task?.cancel() }
    }

    @ViewBuilder private var modelControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let manifest = setup.manifest {
                HStack {
                    Text(manifest.folderName).font(.headline)
                    Spacer()
                    Text("\(setup.downloadSize) on disk").foregroundStyle(.secondary)
                }
            }
            if setup.working {
                if let progress = setup.progress {
                    ProgressView(value: Double(progress.completed), total: Double(progress.total))
                    Text((progress.verifying ? "Verifying " : "Downloading ") + progress.file)
                    Text("\(size(progress.completed)) of \(size(progress.total))").foregroundStyle(.secondary)
                } else {
                    ProgressView("Checking model files…").controlSize(.small)
                }
                Button(setup.resumeDirectory == nil ? "Stop Verification" : "Pause Download") { setup.task?.cancel() }
            } else {
                if let directory = setup.settings.directory {
                    HStack {
                        Text(verbatim: (directory.path as NSString).abbreviatingWithTildeInPath)
                            .lineLimit(1).truncationMode(.middle).help(directory.path)
                        Button("Show in Finder") { NSWorkspace.shared.open(directory) }
                    }
                } else if setup.manifest != nil {
                    Text("Use an existing folder or download the model from Hugging Face.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Button("Choose Folder…") { choose(download: false) }
                        .help("Verify your existing model in place without copying or downloading it.")
                    if let directory = setup.resumeDirectory {
                        Button("Resume Download") { setup.start(in: directory, download: true) }.help(directory.path)
                    }
                    Button("Download…") { choose(download: true) }
                        .help("Download \(setup.downloadSize) from Hugging Face to a folder you choose.")
                }.disabled(setup.manifest == nil)
                if let error = setup.error {
                    Text(verbatim: error).foregroundStyle(.red).font(.callout)
                        .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                }
            }
        }.padding(.vertical, 4)
    }

    private func size(_ bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    private func choose(download: Bool) {
        guard let name = setup.manifest?.folderName else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = download
        panel.prompt = download ? "Download" : "Choose Model"
        panel.message = download
            ? "Download \(name) from Hugging Face (\(setup.downloadSize) on disk). Choose the same location to resume."
            : "Select the \(name) folder containing config.json and all seven weight files."
        guard panel.runModal() == .OK, var url = panel.url else { return }
        if download && url.lastPathComponent != name { url.appendPathComponent(name, isDirectory: true) }
        setup.start(in: url, download: download)
    }
}
