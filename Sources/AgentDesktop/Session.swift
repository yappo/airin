import AppKit
import AgentConnectors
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
    private(set) var connector: ConnectorProfile?
    private var historyStart = 0
    var history: [ChatExchange] { Array(exchanges.dropFirst(historyStart)) }

    func resetHistory() {
        historyStart = exchanges.count
    }

    func select(_ value: ConnectorProfile?) {
        guard connector != value else { return }
        resetHistory()
        connector = value
    }

    var title: String {
        let first = exchanges.first?.request ?? (question.isEmpty ? draft : question)
        let line = first.split(whereSeparator: \.isNewline).first ?? ""
        guard !line.isEmpty else { return "New Chat" }
        return line.count > 55 ? String(line.prefix(54)) + "…" : String(line)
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
    private var guidanceModes = [URL: GuidanceMode]()
    private var skillDrafts = [URL: [SkillInfo]]()
    private struct QueuedInstruction {
        let text: String
        let skills: [SkillInfo]
    }
    private var queue = [QueuedInstruction]()
    private var refreshID = UUID()
    private(set) var overview: GuidanceOverview?
    private(set) var discoveryError: String?
    private(set) var scanning = false
    private(set) var appliedSources = [String]()
    private(set) var activeSkills = [String]()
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
    var pending: [String] { queue.map(\.text) }
    private(set) var page = UUID()
    var error: String?
    var notice: String?
    var showSettings = false
    var showConnectors = false
    var webEnabled: Bool {
        didSet { defaults.set(webEnabled, forKey: "askBeforeWeb") }
    }
    let connectorStore: ConnectorStore
    private(set) var connectors = [ConnectorProfile]()
    var connectorToken = "" {
        didSet {
            guard connectorToken != oldValue, let chat, chat.connector?.endpoint.bearer == true,
                  !chat.history.isEmpty else { return }
            chat.resetHistory()
            notice = "Credentials changed. Earlier messages will be excluded from the next request."
        }
    }
    var showReview = false

    init(defaults: UserDefaults = .standard, worker: any Worker = ModelWorker(),
         connectorStore: ConnectorStore = ConnectorStore()) {
        self.connectorStore = connectorStore
        webEnabled = defaults.object(forKey: "askBeforeWeb") as? Bool ?? true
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

    var guidanceMode: GuidanceMode {
        guard chat == nil, let workspace else { return .off }
        return guidanceModes[workspace] ?? .workspace
    }

    private(set) var selectedSkills: [SkillInfo] {
        get {
            guard chat == nil, let workspace else { return [] }
            return skillDrafts[workspace] ?? []
        }
        set {
            guard chat == nil, let workspace else { return }
            skillDrafts[workspace] = newValue.isEmpty ? nil : newValue
        }
    }

    func selectGuidance(_ mode: GuidanceMode) async {
        guard !busy, chat == nil, let workspace, mode != guidanceMode else { return }
        guidanceModes[workspace] = mode
        selectedSkills = []
        overview = nil
        await refreshGuidance()
    }

    func refreshGuidance() async {
        guard let workspace, chat == nil else { return }
        let mode = guidanceMode
        let id = UUID()
        refreshID = id
        scanning = true
        defer { if id == refreshID { scanning = false } }
        let scan = Task.detached(priority: .userInitiated) {
            try GuidanceOverview.discover(in: workspace, mode: mode)
        }
        do {
            let result = try await withTaskCancellationHandler {
                try await scan.value
            } onCancel: { scan.cancel() }
            guard id == refreshID && !Task.isCancelled else { return }
            overview = result
            discoveryError = nil
        } catch {
            guard id == refreshID && !Task.isCancelled else { return }
            overview = nil
            discoveryError = error.localizedDescription
        }
    }

    func selectSkill(_ skill: SkillInfo) {
        guard guidanceMode != .off, overview?.skills.contains(skill) == true else { return }
        // Preserve first-selection order, including when a refreshed entry
        // replaces an older revision or --skill repeats a qualified name.
        if let index = selectedSkills.firstIndex(where: { $0.id == skill.id }) {
            selectedSkills[index] = skill
        } else {
            selectedSkills.append(skill)
        }
    }

    func removeSkill(_ skill: SkillInfo) {
        selectedSkills.removeAll { $0.id == skill.id }
    }

    var hasText: Bool { !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    var empty: Bool {
        if let chat { return chat.exchanges.isEmpty && chat.question.isEmpty }
        return project.request.isEmpty && !running
    }
    var canSend: Bool {
        guard !loading, !stopping, settings.directory != nil else { return false }
        if running { return chat == nil && hasText }
        if let chat { return hasText && (chat.connector?.endpoint.bearer != true || !connectorToken.isEmpty) }
        if temporary { return workspace != nil && hasText }
        return workspace != nil && (hasText || (project.canResume && !project.completed))
    }
    var sendTitle: String {
        if chat != nil { return "Send" }
        if running { return "Send Instructions" }
        if inspecting { return "Inspect" }
        if verifying { return "Verify" }
        if project.canResume { return hasText || project.completed ? "Send Follow-Up" : "Resume" }
        return "Start"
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
        progress = "Reviewing action"
    }

    private func changePage() {
        connectorToken = ""
        refreshID = UUID()
        scanning = false
        overview = nil
        discoveryError = nil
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
        let discussion = discussions.first(where: { $0.connector == nil && $0.exchanges.isEmpty && $0.question.isEmpty && $0.draft.isEmpty }) ?? Discussion()
        if !discussions.contains(where: { $0 === discussion }) { discussions.insert(discussion, at: 0) }
        selectChat(discussion)
    }

    func selectChat(_ discussion: Discussion) {
        guard !busy else { return }
        changePage()
        chat = discussion
        refreshConnectors()
    }

    func refreshConnectors() {
        guard !busy else { return }
        do { connectors = try connectorStore.load() }
        catch { connectors = []; self.error = error.localizedDescription }
        for discussion in discussions {
            if let selected = discussion.connector, !connectors.contains(selected) {
                discussion.select(nil)
                if discussion === chat {
                    connectorToken = ""
                    notice = "Connector settings changed. Select the connector again if needed."
                }
            }
        }
    }

    func selectConnector(_ profile: ConnectorProfile?, token: String = "") {
        guard !busy, let chat, chat.connector != profile else { return }
        if let profile, !connectors.contains(profile) { return }
        chat.select(profile)
        connectorToken = profile?.endpoint.bearer == true ? token : ""
        error = nil
        notice = chat.exchanges.isEmpty ? nil : "Connector changed. Earlier messages will be excluded from the next request."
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
        if workspace != directory {
            guidanceModes[directory] = nil
            skillDrafts[directory] = nil
        }
        defaults.set(recent.map(\.path), forKey: "recentWorkspaces")
    }

    func chooseWorkspace() {
        guard !busy else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = "Use This Folder"
        panel.message = "Choose a project folder. Airin opens any saved history for this folder."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await openWorkspace(url, carryDraft: chat == nil && workspace == nil) }
    }

    @discardableResult
    func openWorkspace(_ url: URL, carryDraft: Bool = false, guidance: GuidanceMode? = nil) async -> Bool {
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
                    notice = "Showing the draft for this folder. Your original draft is still in New Project."
                }
            }
            chat = nil
            workspace = directory
            project = record
            if let guidance { guidanceModes[directory] = guidance }
            await refreshGuidance()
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
            var skills = [String]()
            var iterator = arguments.dropFirst().makeIterator()
            while let flag = iterator.next() {
                if flag == "--quit-after-run" { quitAfterRun = true; continue }
                // Finder and AppKit supply single-dash arguments. Do not
                // silently start a writable job for a misspelled long option.
                let pair = flag.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                let key = String(pair[0])
                guard ["--workspace", "--request", "--chat", "--permissions", "--guidance", "--skill", "--model"].contains(key)
                    || WebAccess.flags.contains(key) else {
                    if flag.hasPrefix("--") { throw EngineError("Unknown launch option: \(flag)") }
                    continue
                }
                guard options[key] == nil, let value = pair.count == 2 ? String(pair[1]) : iterator.next(),
                      !ToolMode.isOptionToken(value), !value.isEmpty || key == "--request" else {
                    throw EngineError("Specify exactly one value for \(key).")
                }
                if key == "--skill" { skills.append(value) }
                else { options[key] = value }
            }
            if let path = options["--model"] {
                let directory = URL(fileURLWithPath: path, isDirectory: true)
                try ModelManifest.bundled().checkForInference(in: directory)
                settings.directory = directory
            }
            guard let selected = ToolMode(rawValue: options["--permissions"] ?? "standard") else {
                throw EngineError("Use standard, confirm, workspace, read-only or verify for --permissions.")
            }
            guard let mode = GuidanceMode(rawValue: options["--guidance"] ?? "workspace"),
                  mode != .off || skills.isEmpty else {
                throw EngineError("Use workspace, codex or off for --guidance. Omit --skill when guidance is off.")
            }
            if options["--guidance"] != nil || !skills.isEmpty {
                guard options["--workspace"] != nil, options["--chat"] == nil else {
                    throw EngineError("Choose a folder to use instructions and skills.")
                }
            }
            let web = try WebAccess.parse(options, interactive: !quitAfterRun && (webEnabled || options["--web"] == "ask"))
            if let prompt = options["--chat"] {
                newChat()
                draft = prompt
            } else if let path = options["--workspace"] {
                guard await openWorkspace(URL(fileURLWithPath: path, isDirectory: true), guidance: mode) else { return }
                selectMode(selected)
                if let discoveryError { throw EngineError(discoveryError) }
                for name in skills {
                    guard let overview else { throw EngineError("Could not load the skill list.") }
                    selectSkill(try overview.resolveSkill(name))
                }
                guard let prompt = options["--request"] else {
                    if quitAfterRun { report("Provide a request with --request.") }
                    return
                }
                draft = prompt
            } else {
                if quitAfterRun { report("Provide --workspace and --request together, or use --chat.") }
                else if settings.directory == nil { showSettings = true }
                return
            }
            if canSend { send(web: web) }
            else { report(settings.directory == nil ? "Choose a model in Settings." : "Enter a request.") }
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

    func send(web: WebAccess? = nil) {
        guard canSend else { return }
        guard web == nil || (token == nil && chat?.connector == nil) else { return }
        let prompt = hasText ? draft : ""
        let selections = selectedSkills
        let guidance = GuidanceOptions(mode: guidanceMode, skills: selections.map(\.id),
            expectedRevisions: Dictionary(uniqueKeysWithValues: selections.map { ($0.id, $0.revision) }))
        selectedSkills = []
        if let token {
            queue.append(.init(text: prompt, skills: selections))
            token.addInstruction(prompt, skills: guidance.skills, expectedRevisions: guidance.expectedRevisions)
            interaction = nil
            draft = ""
            return
        }
        let kind: Job.Kind
        if let chat {
            kind = .chat(chat.id, history: chat.history)
            chat.question = prompt
            chat.partial = ""
            chat.lastSpeed = nil
        } else if let workspace {
            if temporary { temporaryProject = ProjectRecord() }
            kind = .project(workspace, resume: !temporary && project.canResume)
            if !project.canResume { project.request = prompt }
            else if !prompt.isEmpty { queue.append(.init(text: prompt, skills: selections)) }
        } else { return }
        let connection = chat?.connector.map { ConnectorRequest(profile: $0, store: connectorStore,
                                                                token: $0.endpoint.bearer ? connectorToken : nil) }
        let job = Job(kind: kind, settings: settings, request: prompt, toolMode: toolMode, interactive: !quitAfterRun,
                      guidance: guidance, connector: connection,
                      web: connection == nil ? (web ?? (webEnabled && !quitAfterRun ? .ask : .off)) : .off)
        appliedSources.removeAll()
        activeSkills.removeAll()
        monitor.begin(job)
        let stop = StopToken()
        token = stop
        started = Date()
        error = nil
        notice = nil
        progress = "Loading model"
        draft = ""
        Task { await run(job, stop: stop, selections: selections) }
    }

    private func run(_ job: Job, stop: StopToken, selections: [SkillInfo]) async {
        let (stream, updates) = AsyncStream<Update>.makeStream()
        let task = Task {
            defer { updates.finish() }
            try await worker.run(job, stop: stop, updates: updates)
        }
        for await update in stream {
            switch update {
            case let .inference(value):
                monitor.receive(value)
            case let .connector(timing):
                monitor.receive(timing)
            case let .interaction(request):
                guard !stopping, pending.isEmpty else { request.respond(.deny); continue }
                interaction = request
                progress = request.kind == .permission ? "Waiting for approval" : "Waiting for your answer"
            case let .fragment(text):
                chat?.partial += text
                if !progress.hasPrefix("Generating") { progress = "Writing answer" }
            case let .answer(answer, speed, source, web):
                var exchange = ChatExchange(request: job.request, answer: answer)
                exchange.source = source
                exchange.webSources = web
                chat?.exchanges.append(exchange)
                chat?.question = ""
                chat?.partial = ""
                chat?.lastSpeed = speed
                if quitAfterRun { print(AgentInteraction.display(answer + WebSource.appendix(web))) }
            case let .event(event):
                if event.operation == "progress" { progress = event.message; continue }
                monitor.receive(event)
                if job.connector != nil {
                    progress = event.operation == "start" && event.message == "connector_list"
                        ? "Checking connector tools" : "Preparing answer"
                    continue
                }
                if chat != nil {
                    if event.operation == "start" { chat?.partial = "" }
                    progress = event.operation == "start" ? "Checking the web" : "Preparing answer"
                    continue
                }
                if event.success, let source = event.arguments?["source"], event.operation == "guidance" {
                    appliedSources.append(source)
                }
                if event.success, let skill = event.arguments?["skill"], event.operation == "load_skill" {
                    activeSkills.append(skill)
                }
                if quitAfterRun && event.operation == "complete" { print(AgentInteraction.display(event.reportedText)) }
                if event.operation == "instruction", queue.first?.text == event.message { queue.removeFirst() }
                project.append(event)
                progress = event.operation == "start" ? (project.activities.last?.title ?? "Action") + "…" : "Preparing next action"
            }
        }
        do {
            try await task.value
            monitor.finish(.finished)
        } catch {
            monitor.finish(error is CancellationError ? .stopped : .failed)
            if let chat {
                queue.insert(.init(text: job.request, skills: selections), at: 0)
                if chat.partial.isEmpty { chat.question = "" }
            } else if temporary {
                queue.insert(.init(text: job.request, skills: selections), at: 0)
            } else if case let .project(directory, resume) = job.kind, !resume,
                      (try? SessionFiles(directory: directory).url("request.txt")) == nil {
                queue.insert(.init(text: job.request, skills: selections), at: 0)
                project.request = ""
            }
            for skill in selections where !selectedSkills.contains(where: { $0.id == skill.id }) {
                selectedSkills.append(skill)
            }
            if error is CancellationError {
                notice = "Stopped."
                if quitAfterRun { exit(EXIT_FAILURE) }
            } else {
                report(error.localizedDescription)
            }
        }
        interaction = nil
        if chat == nil { project.finish() }
        if toolMode == .workspace { toolMode = .standard }
        for skill in queue.flatMap(\.skills) where !selectedSkills.contains(where: { $0.id == skill.id }) {
            selectedSkills.append(skill)
        }
        if !queue.isEmpty {
            draft = (pending + [draft]).filter { !$0.isEmpty }.joined(separator: "\n\n")
            queue.removeAll()
            notice = [notice, "Unprocessed requests were returned to the editor."].compactMap { $0 }.joined(separator: " ")
        }
        started = nil
        token = nil
        stopping = false
        if quitAfterRun { NSApplication.shared.terminate(nil) }
    }
}
