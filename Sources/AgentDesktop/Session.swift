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
    let monitor = RunMonitor()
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
    private var savedProject = ProjectRecord()
    private var temporaryProject = ProjectRecord()
    private(set) var toolMode: ToolMode = .standard
    private(set) var interaction: AgentInteraction?
    var inspecting: Bool { toolMode == .readOnly && chat == nil }
    var verifying: Bool { toolMode == .verify && chat == nil }
    var temporary: Bool { toolMode.isTemporary && chat == nil }
    private(set) var project: ProjectRecord {
        get { temporary ? temporaryProject : savedProject }
        set { if temporary { temporaryProject = newValue } else { savedProject = newValue } }
    }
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
        if temporary { return workspace != nil && hasText }
        return workspace != nil && (hasText || (project.canResume && !project.completed))
    }
    var sendTitle: String {
        if chat != nil { return "送信" }
        if running { return "指示を送る" }
        if inspecting { return "調査を開始" }
        if verifying { return "検証を開始" }
        if project.canResume { return hasText || project.completed ? "追加で依頼" : "再開" }
        return "実装を開始"
    }

    func configure(_ value: ModelSettings) {
        guard !busy else { return }
        settings = value
        settings.checkLength()
        settings.save(to: defaults)
    }

    func selectMode(_ mode: ToolMode) {
        guard !busy, chat == nil else { return }
        if mode != toolMode && (mode.isTemporary || temporary) {
            temporaryProject = ProjectRecord()
            showReview = false
            page = UUID()
        }
        toolMode = mode
        error = nil
        notice = nil
    }

    func respond(to request: AgentInteraction, with response: AgentInteraction.Response) {
        guard request === interaction, request.respond(response) else { return }
        interaction = nil
        progress = "操作を確認中"
    }

    private func changePage() {
        toolMode = .standard
        temporaryProject = ProjectRecord()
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
        do {
            try settings.apply(environment)
            var options = [String: String]()
            var iterator = arguments.dropFirst().makeIterator()
            while let flag = iterator.next() {
                if flag == "--quit-after-run" { quitAfterRun = true; continue }
                // Finder and AppKit supply single-dash arguments. Do not
                // silently start a writable job for a misspelled long option.
                if flag.hasPrefix("--permissions=") {
                    guard options["--permissions"] == nil else {
                        throw EngineError("--permissions は1回だけ指定してください。")
                    }
                    options["--permissions"] = String(flag.dropFirst("--permissions=".count))
                    continue
                }
                guard ["--workspace", "--request", "--chat", "--permissions"].contains(flag) else {
                    if flag.hasPrefix("--") { throw EngineError("認識できない起動オプションです。\(flag)") }
                    continue
                }
                guard options[flag] == nil, let value = iterator.next(), !ToolMode.isOptionToken(value) else {
                    throw EngineError("\(flag) の値を1つだけ指定してください。")
                }
                options[flag] = value
            }
            guard let selected = ToolMode(rawValue: options["--permissions"] ?? "standard") else {
                throw EngineError("--permissions には standard、confirm、workspace、read-only、verify のいずれかを指定してください。")
            }
            if let prompt = options["--chat"] {
                newChat()
                draft = prompt
            } else if let path = options["--workspace"] {
                guard await openWorkspace(URL(fileURLWithPath: path, isDirectory: true)) else { return }
                selectMode(selected)
                guard let prompt = options["--request"] else {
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
        } catch {
            if arguments.dropFirst().contains("--quit-after-run") { quitAfterRun = true }
            report(error.localizedDescription)
        }
    }

    private func report(_ message: String) {
        error = message
        FileHandle.standardError.write(Data((AgentInteraction.display(message) + "\n").utf8))
        if quitAfterRun { exit(EXIT_FAILURE) }
    }

    func stop() {
        guard let token, !stopping else { return }
        stopping = true
        token.cancel()
        interaction = nil
    }

    func send() {
        guard canSend else { return }
        let prompt = hasText ? draft : ""
        if let token {
            pending.append(prompt)
            token.addInstruction(prompt)
            interaction = nil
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
            if temporary { temporaryProject = ProjectRecord() }
            kind = .project(workspace, resume: !temporary && project.canResume)
            if !project.canResume { project.request = prompt }
            else if !prompt.isEmpty { pending.append(prompt) }
        } else { return }
        let job = Job(kind: kind, settings: settings, request: prompt, toolMode: toolMode, interactive: !quitAfterRun)
        monitor.begin(job)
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
            case let .inference(value):
                monitor.receive(value)
            case let .interaction(request):
                guard !stopping, pending.isEmpty else { request.respond(.deny); continue }
                interaction = request
                progress = request.kind == .permission ? "操作の許可を待っています" : "回答を待っています"
            case let .fragment(text):
                chat?.partial += text
                if !progress.hasPrefix("応答を生成中") { progress = "回答を生成中" }
            case let .answer(answer, speed):
                chat?.exchanges.append(ChatExchange(request: job.request, answer: answer))
                chat?.question = ""
                chat?.partial = ""
                chat?.lastSpeed = speed
                if quitAfterRun { print(AgentInteraction.display(answer)) }
            case let .event(event):
                if event.operation == "progress" { progress = event.message; continue }
                monitor.receive(event)
                if quitAfterRun && event.operation == "complete" { print(AgentInteraction.display(event.reportedText)) }
                if event.operation == "instruction", pending.first == event.message { pending.removeFirst() }
                project.append(event)
                progress = event.operation == "start" ? (project.activities.last?.title ?? "操作") + "中" : "次の操作を準備中"
            }
        }
        do {
            try await task.value
            monitor.finish(.finished)
        } catch {
            monitor.finish(error is CancellationError ? .stopped : .failed)
            if let chat {
                pending.insert(job.request, at: 0)
                if chat.partial.isEmpty { chat.question = "" }
            } else if temporary {
                pending.insert(job.request, at: 0)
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
        interaction = nil
        project.finish()
        if toolMode == .workspace { toolMode = .standard }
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
