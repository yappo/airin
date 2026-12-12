import AppKit
import Observation
import QwenEngine

@MainActor @Observable
final class Discussion: Identifiable {
    let id = UUID()
    var exchanges = [ChatExchange]()
    var draft = ""
    var question = ""
    var partial = ""
    var lastSpeed: Double?

    var title: String {
        let first = exchanges.first?.request ?? (question.isEmpty ? draft : question)
        let line = first.split(whereSeparator: \.isNewline).first ?? ""
        return line.isEmpty ? "新しい相談" : String(line.prefix(55))
    }
}

@MainActor @Observable
final class Session {
    private let defaults: UserDefaults
    private let worker: any Worker
    private var launchHandled = false
    private var quitAfterRun = false
    private var token: StopToken?
    private var drafts = [URL: String]()
    private var newDraft = ""
    private(set) var settings: ModelSettings
    private(set) var workspace: URL?
    private(set) var recent: [URL]
    private(set) var project = ProjectRecord()
    private(set) var chat: Discussion?
    private(set) var discussions = [Discussion]()
    private(set) var loading = false
    private(set) var started: Date?
    private(set) var stopping = false
    private(set) var progress = ""
    private(set) var pending = [String]()
    private(set) var page = UUID()
    var error: String?
    var notice: String?
    var showSettings = false
    var showReview = false

    init(defaults: UserDefaults = .standard, worker: any Worker = ModelWorker()) {
        self.worker = worker
        self.defaults = defaults
        settings = ModelSettings(defaults: defaults)
        recent = (defaults.stringArray(forKey: "recentWorkspaces") ?? []).map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
    }

    var running: Bool { started != nil }
    var busy: Bool { running || loading }
    var draft: String {
        get {
            if let chat { return chat.draft }
            guard let workspace else { return newDraft }
            return drafts[workspace] ?? ""
        }
        set {
            if let chat { chat.draft = newValue }
            else if let workspace { drafts[workspace] = newValue.isEmpty ? nil : newValue }
            else { newDraft = newValue }
        }
    }

    var hasText: Bool { !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var empty: Bool {
        if let chat { return chat.exchanges.isEmpty && chat.question.isEmpty }
        return project.request.isEmpty && !running
    }
    var canSend: Bool {
        guard !loading, !stopping, settings.directory != nil else { return false }
        if running { return chat == nil && hasText }
        if chat != nil { return hasText }
        return workspace != nil && (hasText || (project.canResume && !project.completed))
    }
    var sendTitle: String {
        if chat != nil { return "送信" }
        if running { return "指示を送る" }
        if project.canResume { return hasText || project.completed ? "追加で依頼" : "再開" }
        return "実装を開始"
    }

    func configure(_ value: ModelSettings) {
        guard !busy else { return }
        settings = value
        settings.checkLength()
        settings.save(to: defaults)
    }

    private func changePage() {
        showReview = false
        error = nil
        notice = nil
        progress = ""
        page = UUID()
    }

    func newProject() {
        guard !busy else { return }
        changePage()
        chat = nil
        workspace = nil
        project = ProjectRecord()
    }

    func newChat() {
        guard !busy else { return }
        let discussion = discussions.first(where: { $0.exchanges.isEmpty && $0.question.isEmpty && $0.draft.isEmpty }) ?? Discussion()
        if !discussions.contains(where: { $0 === discussion }) { discussions.insert(discussion, at: 0) }
        selectChat(discussion)
    }

    func selectChat(_ discussion: Discussion) {
        guard !busy else { return }
        changePage()
        chat = discussion
    }

    func removeChat(_ discussion: Discussion) {
        guard !busy else { return }
        discussions.removeAll { $0 === discussion }
        if chat === discussion {
            if let next = discussions.first { selectChat(next) }
            else { newChat() }
        }
    }

    func forget(_ directory: URL) {
        recent.removeAll { $0 == directory }
        defaults.set(recent.map(\.path), forKey: "recentWorkspaces")
    }

    func chooseWorkspace() {
        guard !busy else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = "ここで作業する"
        panel.message = "実装するフォルダを選んでください。前の依頼がある場合は、その履歴を開きます。"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await openWorkspace(url, carryDraft: chat == nil && workspace == nil) }
    }

    @discardableResult
    func openWorkspace(_ url: URL, carryDraft: Bool = false) async -> Bool {
        guard !busy else { return false }
        let directory = url.standardizedFileURL
        loading = true
        defer { loading = false }
        do {
            let record = try await Task.detached(priority: .userInitiated) {
                try ProjectRecord.load(directory)
            }.value
            changePage()
            if carryDraft && workspace == nil && chat == nil && !newDraft.isEmpty {
                if drafts[directory] == nil {
                    drafts[directory] = newDraft
                    newDraft = ""
                } else {
                    notice = "このフォルダの下書きを表示しています。元の下書きは「新しい実装」に残っています。"
                }
            }
            chat = nil
            workspace = directory
            project = record
            if !quitAfterRun {
                recent.removeAll { $0 == directory }
                recent.insert(directory, at: 0)
                recent = Array(recent.prefix(12))
                defaults.set(recent.map(\.path), forKey: "recentWorkspaces")
            }
            return true
        } catch {
            report(error.localizedDescription)
            return false
        }
    }

    func launch(_ arguments: [String], environment: [String: String] = ProcessInfo.processInfo.environment) async {
        guard !launchHandled else { return }
        launchHandled = true
        quitAfterRun = arguments.contains("--quit-after-run")
        do {
            try settings.apply(environment)
            func value(_ flag: String) throws -> String? {
                guard let index = arguments.firstIndex(of: flag) else { return nil }
                guard arguments.indices.contains(index + 1) else { throw EngineError("\(flag) の値を指定してください。") }
                return arguments[index + 1]
            }
            if let prompt = try value("--chat") {
                newChat()
                draft = prompt
            } else if let path = try value("--workspace") {
                guard await openWorkspace(URL(fileURLWithPath: path, isDirectory: true)) else { return }
                guard let prompt = try value("--request") else {
                    if quitAfterRun { report("--request に依頼を指定してください。") }
                    return
                }
                draft = prompt
            } else {
                if quitAfterRun { report("--workspace と --request、または --chat が必要です。") }
                return
            }
            if canSend { send() }
            else { report(settings.directory == nil ? "設定からモデルを選んでください。" : "依頼を入力してください。") }
        } catch { report(error.localizedDescription) }
    }

    private func report(_ message: String) {
        error = message
        FileHandle.standardError.write(Data((message + "\n").utf8))
        if quitAfterRun { exit(EXIT_FAILURE) }
    }

    func stop() {
        guard let token, !stopping else { return }
        stopping = true
        token.cancel()
    }

    func send() {
        guard canSend else { return }
        let prompt = hasText ? draft : ""
        if let token {
            pending.append(prompt)
            token.addInstruction(prompt)
            draft = ""
            return
        }
        let kind: Job.Kind
        if let chat {
            kind = .chat(chat.id, history: chat.exchanges)
            chat.question = prompt
            chat.partial = ""
            chat.lastSpeed = nil
        } else if let workspace {
            kind = .project(workspace, resume: project.canResume)
            if !project.canResume { project.request = prompt }
            else if !prompt.isEmpty { pending.append(prompt) }
        } else { return }
        let job = Job(kind: kind, settings: settings, request: prompt)
        let stop = StopToken()
        token = stop
        started = Date()
        error = nil
        notice = nil
        progress = "モデルを準備中"
        draft = ""
        Task { await run(job, stop: stop) }
    }

    private func run(_ job: Job, stop: StopToken) async {
        let (stream, updates) = AsyncStream<Update>.makeStream()
        let task = Task {
            defer { updates.finish() }
            try await worker.run(job, stop: stop, updates: updates)
        }
        for await update in stream {
            switch update {
            case let .fragment(text):
                chat?.partial += text
                if !progress.hasPrefix("応答を生成中") { progress = "回答を生成中" }
            case let .answer(answer, speed):
                chat?.exchanges.append(ChatExchange(request: job.request, answer: answer))
                chat?.question = ""
                chat?.partial = ""
                chat?.lastSpeed = speed
                if quitAfterRun { print(answer) }
            case let .event(event):
                if event.operation == "progress" { progress = event.message; continue }
                if event.operation == "instruction", pending.first == event.message { pending.removeFirst() }
                project.append(event)
                progress = event.operation == "start" ? (project.activities.last?.title ?? "操作") + "中" : "次の操作を準備中"
            }
        }
        do {
            try await task.value
        } catch {
            if let chat {
                pending.insert(job.request, at: 0)
                if chat.partial.isEmpty { chat.question = "" }
            } else if case let .project(directory, resume) = job.kind, !resume,
                      (try? SessionFiles(directory: directory).url("request.txt")) == nil {
                pending.insert(job.request, at: 0)
                project.request = ""
            }
            if error is CancellationError {
                notice = "停止しました。"
                if quitAfterRun { exit(EXIT_FAILURE) }
            } else {
                report(error.localizedDescription)
            }
        }
        project.finish()
        if !pending.isEmpty {
            draft = (pending + [draft]).filter { !$0.isEmpty }.joined(separator: "\n\n")
            pending.removeAll()
            notice = (notice ?? "") + "未処理の依頼を入力欄に戻しました。"
        }
        started = nil
        token = nil
        stopping = false
        if quitAfterRun { NSApplication.shared.terminate(nil) }
    }
}
