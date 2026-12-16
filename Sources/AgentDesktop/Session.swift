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
    private let dialogueFolder: URL?
    private let worker: any Worker
    private var launchHandled = false
    private var quitAfterRun = false
    private var token: StopToken?
    private let emptyProject: SessionPage
    private(set) var selection: SessionPage
    private(set) var active: SessionPage?
    private(set) var projects = [URL: [SessionPage]]()
    private var chatPages = [UUID: SessionPage]()
    private var navigationID = UUID()
    var elsewhere: Bool { active != nil && active !== selection }
    var activeTitle: String? { active?.title }
    var sessionID: UUID? { selection.sessionID }
    func page(for discussion: Discussion) -> SessionPage? { chatPages[discussion.id] }
    var appliedSources: [String] { selection.appliedSources }
    var activeSkills: [String] { selection.activeSkills }
    private var refreshID = UUID()
    private(set) var overview: GuidanceOverview?
    private(set) var discoveryError: String?
    private(set) var scanning = false
    private(set) var settings: ModelSettings
    private(set) var recent: [URL]
    private(set) var discussions = [Discussion]()
    private(set) var loading = false
    var workspace: URL? { selection.workspace }
    var toolMode: ToolMode { selection.toolMode }
    var interaction: AgentInteraction? { selection.interaction }
    var inspecting: Bool { toolMode == .readOnly && chat == nil }
    var verifying: Bool { toolMode == .verify && chat == nil }
    var temporary: Bool { toolMode.isTemporary && chat == nil }
    var project: ProjectRecord { selection.project }
    var chat: Discussion? { selection.chat }
    var started: Date? { selection.started }
    var stopping: Bool { selection.stopping }
    var progress: String { selection.progress }
    var pending: [String] { selection.pending }
    var page: UUID { selection.id }
    var error: String? {
        get { selection.error }
        set { selection.error = newValue }
    }
    var notice: String? {
        get { selection.notice }
        set { selection.notice = newValue }
    }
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
    var showReview: Bool {
        get { selection.showReview }
        set { selection.showReview = newValue }
    }

    init(defaults: UserDefaults = .standard, worker: any Worker = ModelWorker(),
         connectorStore: ConnectorStore = ConnectorStore(), dialogueFolder: URL? = nil) {
        self.dialogueFolder = dialogueFolder ?? (defaults === UserDefaults.standard
            ? URL.applicationSupportDirectory.appendingPathComponent("Airin Project Conversations", isDirectory: true) : nil)
        let empty = SessionPage()
        emptyProject = empty
        selection = empty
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
    var busy: Bool { active != nil || loading }
    var draft: String {
        get { selection.draft }
        set { selection.draft = newValue }
    }

    var guidanceMode: GuidanceMode {
        guard chat == nil, workspace != nil else { return .off }
        return selection.guidanceMode
    }

    private(set) var selectedSkills: [SkillInfo] {
        get { selection.selectedSkills }
        set { selection.selectedSkills = newValue }
    }

    func selectGuidance(_ mode: GuidanceMode) async {
        guard !busy, chat == nil, workspace != nil, mode != guidanceMode else { return }
        selection.guidanceMode = mode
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
        guard !loading, !elsewhere, !stopping, !selection.inputComposing, settings.directory != nil else { return false }
        if running { return chat == nil && hasText }
        if let chat { return hasText && (chat.connector?.endpoint.bearer != true || !connectorToken.isEmpty) }
        if temporary { return workspace != nil && hasText }
        return workspace != nil && (hasText || (selection.hasJournal && project.canContinue))
    }
    var sendTitle: String {
        if chat != nil { return "Send" }
        if running { return "Send Instructions" }
        if inspecting { return "Inspect" }
        if verifying { return "Verify" }
        if project.canResume { return hasText || !project.canContinue ? "Send Follow-Up" : "Resume" }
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
            selection.transient = ProjectRecord()
            showReview = false
        }
        selection.toolMode = mode
        error = nil
        notice = nil
    }

    func respond(to request: AgentInteraction, with response: AgentInteraction.Response) {
        guard request === interaction, request.respond(response) else { return }
        selection.clearInteraction()
        selection.progress = response == .deny && request.kind == .permission
            ? selection.text("Stopping", "停止しています") : selection.text("Reviewing action", "操作を確認しています")
    }

    private func select(_ page: SessionPage) {
        navigationID = UUID()
        loading = false
        guard selection !== page else { return }
        connectorToken = ""
        refreshID = UUID()
        scanning = false
        overview = nil
        discoveryError = nil
        selection = page
        page.unread = false
    }

    func showActive() {
        guard let active else { return }
        select(active)
        if workspace != nil { Task { await refreshGuidance() } }
    }

    func newProject() { select(emptyProject) }

    func newChat() {
        let discussion = discussions.first(where: { $0.connector == nil && $0.exchanges.isEmpty && $0.question.isEmpty && $0.draft.isEmpty }) ?? Discussion()
        if !discussions.contains(where: { $0 === discussion }) { discussions.insert(discussion, at: 0) }
        selectChat(discussion)
    }

    func selectChat(_ discussion: Discussion) {
        let page = chatPages[discussion.id] ?? SessionPage(chat: discussion)
        chatPages[discussion.id] = page
        select(page)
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
        guard active?.chat !== discussion else { return }
        chatPages[discussion.id] = nil
        discussions.removeAll { $0 === discussion }
        if chat === discussion {
            if let next = discussions.first { selectChat(next) }
            else { newChat() }
        }
    }

    func forget(_ directory: URL) {
        guard active?.workspace != directory else { return }
        recent.removeAll { $0 == directory }
        if workspace != directory {
            projects[directory] = nil
        }
        defaults.set(recent.map(\.path), forKey: "recentWorkspaces")
    }

    func chooseWorkspace() {
        guard !loading else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = "Use This Folder"
        panel.message = "Choose a project folder. Airin opens any saved history for this folder."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await openWorkspace(url, carryDraft: chat == nil && workspace == nil) }
    }

    func newSession(in directory: URL) async {
        if projects[directory] == nil, !(await openWorkspace(directory)) { return }
        let directory = directory.standardizedFileURL
        let page = SessionPage(workspace: directory, sessionID: UUID())
        page.loaded = true
        projects[directory, default: []].append(page)
        select(page)
        await refreshGuidance()
    }

    /// Load only the first line for collapsed siblings. One broken journal
    /// must not prevent the other sessions from being selected.
    func discoverSessions(in directory: URL) async {
        if projects[directory] != nil { return }
        let headers = await Task.detached(priority: .userInitiated) {
            let ids = (try? ProjectSessions.additional(in: directory)) ?? []
            return ([nil] + ids.map(Optional.some)).map { id in
                let files = SessionFiles(directory: directory, sessionID: id)
                let title = try? files.read("request.txt", limit: 1024).text
                return (id, title)
            }
        }.value
        guard projects[directory] == nil else { return }
        projects[directory] = headers.map { id, title in
            let page = SessionPage(workspace: directory, sessionID: id)
            page.titleHint = title ?? ""
            return page
        }
    }

    @discardableResult
    func openWorkspace(_ url: URL, carryDraft: Bool = false, guidance: GuidanceMode? = nil,
                       sessionID: UUID? = nil) async -> Bool {
        let directory = url.standardizedFileURL
        let navigation = UUID()
        navigationID = navigation
        loading = projects[directory]?.first(where: { $0.sessionID == sessionID })?.loaded != true
        defer { if navigationID == navigation { loading = false } }
        do {
            await discoverSessions(in: directory)
            guard navigationID == navigation else { return false }
            guard let page = projects[directory]?.first(where: { $0.sessionID == sessionID }) else {
                throw EngineError("The selected session is unavailable.")
            }
            if !page.loaded {
                let folder = dialogueFolder
                let (record, dialogue) = try await Task.detached(priority: .userInitiated) {
                    var record = try ProjectRecord.load(directory, sessionID: sessionID)
                    var dialogue: ProjectDialogue?
                    if let folder, record.canResume {
                        dialogue = ProjectDialogue(folder: folder, project: directory, sessionID: sessionID, firstRequest: record.request)
                        do { try dialogue?.restore(in: &record) }
                        catch { record.notice = "The saved project opened without its local conversation." }
                    }
                    return (record, dialogue)
                }.value
                guard navigationID == navigation else { return false }
                page.saved = record
                page.dialogue = dialogue
                page.hasJournal = record.canResume
                page.language = record.history.language
                page.loaded = true
            }
            if carryDraft && selection === emptyProject && !emptyProject.draft.isEmpty {
                if page.draft.isEmpty {
                    page.draft = emptyProject.draft
                    emptyProject.draft = ""
                } else {
                    page.notice = "Showing the draft for this folder. Your original draft is still in New Project."
                }
            }
            select(page)
            if let guidance { page.guidanceMode = guidance }
            if !quitAfterRun {
                recent.removeAll { $0 == directory }
                recent.insert(directory, at: 0)
                recent = Array(recent.prefix(12))
                defaults.set(recent.map(\.path), forKey: "recentWorkspaces")
            }
            await refreshGuidance()
            return selection === page
        } catch {
            if navigationID == navigation { report(error.localizedDescription) }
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
                guard ["--workspace", "--session", "--request", "--chat", "--permissions", "--guidance", "--skill", "--model"].contains(key)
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
            let sessionID = options["--session"].flatMap(UUID.init(uuidString:))
            if options["--session"] != nil, sessionID == nil || options["--workspace"] == nil || options["--chat"] != nil {
                throw EngineError("Provide a saved session UUID with --workspace.")
            }
            let web = try WebAccess.parse(options, interactive: !quitAfterRun && (webEnabled || options["--web"] == "ask"))
            if let prompt = options["--chat"] {
                newChat()
                draft = prompt
            } else if let path = options["--workspace"] {
                guard await openWorkspace(URL(fileURLWithPath: path, isDirectory: true), guidance: mode, sessionID: sessionID) else { return }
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
        guard running else { return }
        stopActive()
    }

    func stopActive() {
        guard let active, let token, !active.stopping else { return }
        active.stopping = true
        token.cancel()
        active.clearInteraction()
    }

    func send(web: WebAccess? = nil) {
        guard canSend else { return }
        guard web == nil || (token == nil && chat?.connector == nil) else { return }
        let owner = selection
        let prompt = hasText ? draft : ""
        owner.language = TurnContext(prompt, previous: owner.language).language
        let selections = selectedSkills
        let guidance = GuidanceOptions(mode: guidanceMode, skills: selections.map(\.id),
            expectedRevisions: Dictionary(uniqueKeysWithValues: selections.map { ($0.id, $0.revision) }))
        selectedSkills = []
        if let token {
            owner.queue.append(.init(text: prompt, skills: selections))
            token.addInstruction(prompt, skills: guidance.skills, expectedRevisions: guidance.expectedRevisions)
            owner.clearInteraction()
            draft = ""
            return
        }
        let kind: Job.Kind
        var history: ProjectHistory?
        if let chat {
            kind = .chat(chat.id, history: chat.history)
            chat.question = prompt
            chat.partial = ""
            chat.lastSpeed = nil
        } else if let workspace {
            history = project.history
            kind = .project(workspace, resume: !temporary && owner.hasJournal)
            if !project.canResume { owner.project.request = prompt }
            else if !prompt.isEmpty { owner.queue.append(.init(text: prompt, skills: selections)) }
        } else { return }
        let connection = chat?.connector.map { ConnectorRequest(profile: $0, store: connectorStore,
                                                                token: $0.endpoint.bearer ? connectorToken : nil) }
        let job = Job(kind: kind, settings: settings, request: prompt, toolMode: toolMode, interactive: !quitAfterRun,
                      sessionID: owner.sessionID, projectHistory: history, guidance: guidance, connector: connection,
                      web: connection == nil ? (web ?? (webEnabled && !quitAfterRun ? .ask : .off)) : .off)
        owner.appliedSources.removeAll()
        owner.activeSkills.removeAll()
        owner.currentExplanation = nil
        owner.partialReply = ""
        monitor.begin(job)
        let stop = StopToken()
        token = stop
        active = owner
        let id = UUID()
        owner.runID = id
        owner.started = Date()
        error = nil
        notice = nil
        owner.progress = owner.text("Loading model", "モデルを準備しています")
        draft = ""
        Task { await run(job, stop: stop, selections: selections, owner: owner, id: id) }
    }

    private func run(_ job: Job, stop: StopToken, selections: [SkillInfo], owner: SessionPage, id: UUID) async {
        let chat = owner.chat
        let (stream, updates) = AsyncStream<Update>.makeStream()
        let task = Task {
            defer { updates.finish() }
            try await worker.run(job, stop: stop, updates: updates)
        }
        var denied: String?
        var questions = [AgentEvent]()
        var answering = false
        for await update in stream {
            guard active === owner, owner.runID == id else { continue }
            switch update {
            case let .inference(value):
                monitor.receive(value)
            case let .connector(timing):
                monitor.receive(timing)
            case let .interaction(request):
                guard !owner.stopping, owner.pending.isEmpty else { request.respond(.deny); continue }
                owner.present(request)
                owner.progress = owner.status ?? ""
            case let .fragment(text):
                chat?.partial += text
                owner.progress = owner.text("Writing answer", "回答を作成しています")
            case let .answer(answer, speed, source, web):
                var exchange = ChatExchange(request: job.request, answer: answer)
                exchange.language = owner.language
                exchange.source = source
                exchange.webSources = web
                chat?.exchanges.append(exchange)
                chat?.question = ""
                chat?.partial = ""
                chat?.lastSpeed = speed
                if quitAfterRun { print(AgentInteraction.display(answer + WebSource.appendix(web, japanese: owner.language == "ja"))) }
            case let .event(event):
                monitor.receive(event)
                if event.operation == "progress" {
                    owner.updateProgress(event.message)
                    if let id = event.callID, chat == nil {
                        owner.project.append(event)
                        if let item = owner.project.activities.last, item.start?.callID == id, !item.operation.hasPrefix("web_") {
                            owner.progress = item.title + " · " + item.outcome
                        }
                    }
                    continue
                }
                if event.operation == "denied", !event.message.isEmpty { denied = event.message }
                if job.connector != nil {
                    owner.progress = event.operation == "start" && event.message == "connector_list"
                        ? owner.text("Checking connector tools", "接続先の機能を確認します") : owner.text("Preparing answer", "回答を準備しています")
                    continue
                }
                if chat != nil {
                    if event.operation == "start" { chat?.partial = "" }
                    owner.progress = event.operation == "start" ? owner.text("Checking web access", "ウェブへのアクセスを確認します") : owner.text("Preparing answer", "回答を準備しています")
                    continue
                }
                if event.success, let source = event.arguments?["source"], event.operation == "guidance" {
                    owner.appliedSources.append(source)
                }
                if event.success, let skill = event.arguments?["skill"], event.operation == "load_skill" {
                    owner.activeSkills.append(skill)
                }
                if event.operation == "instruction" { questions.append(event) }
                if event.operation == "replying" {
                    answering = true
                    owner.remember(questions)
                    questions.removeAll()
                    owner.progress = owner.text("Answering your question", "質問に回答しています")
                    continue
                }
                if event.operation == "reply_fragment" {
                    owner.partialReply += event.message
                    owner.progress = owner.text("Writing answer", "質問に回答しています")
                    continue
                }
                if event.operation == "reply" || event.operation == "stopped" {
                    owner.partialReply = ""
                    if event.arguments?["web"] != "true" && event.arguments?["recorded"] != "true" {
                        owner.remember(questions + [event])
                    }
                    questions.removeAll()
                    answering = false
                }
                if event.operation == "objective" {
                    if event.arguments?["persistent"] == "true" {
                        owner.hasJournal = true
                        if let folder = dialogueFolder, let project = owner.workspace, owner.dialogue == nil {
                            owner.dialogue = ProjectDialogue(folder: folder, project: project, sessionID: owner.sessionID,
                                                             firstRequest: questions.last?.message ?? owner.saved.request)
                        }
                    }
                    questions.removeAll()
                }
                if event.operation == "comment" || event.operation == "objective" { owner.currentExplanation = event.message }
                if quitAfterRun && ["complete","reply","stopped"].contains(event.operation) { print(AgentInteraction.display(event.reportedText)) }
                if event.operation == "instruction", owner.queue.first?.text == event.message { owner.queue.removeFirst() }
                owner.project.append(event)
                owner.progress = event.operation == "start"
                    ? owner.text("Proposed action · ", "操作の提案　") + (owner.project.activities.last?.title ?? "")
                    : owner.text("Preparing next action", "次の対応を検討しています")
            }
        }
        do {
            try await task.value
            monitor.finish(.finished)
        } catch {
            monitor.finish(error is CancellationError ? .stopped : .failed)
            if let chat {
                owner.queue.insert(.init(text: job.request, skills: selections), at: 0)
                if chat.partial.isEmpty { chat.question = "" }
            } else if job.toolMode.isTemporary && owner.project.activities.isEmpty {
                owner.queue.insert(.init(text: job.request, skills: selections), at: 0)
            } else if case let .project(directory, resume) = job.kind, !resume, owner.project.activities.isEmpty,
                      (try? SessionFiles(directory: directory, sessionID: owner.sessionID).url("request.txt")) == nil {
                owner.queue.insert(.init(text: job.request, skills: selections), at: 0)
                owner.project.request = ""
            }
            for skill in selections where !owner.selectedSkills.contains(where: { $0.id == skill.id }) {
                owner.selectedSkills.append(skill)
            }
            if chat == nil && !job.toolMode.isTemporary && owner.hasJournal && denied == nil &&
                (answering || (error is CancellationError && !owner.project.temporaryPhase)) {
                let notice = AgentEvent(operation: "stopped", message: owner.text(
                    "Stopped. No further actions will run automatically.", "処理を停止しました。続きの操作は自動では行いません。"), success: false)
                owner.project.append(notice)
                owner.remember([notice])
            }
            if error is CancellationError {
                owner.notice = owner.text("Stopped.", "停止しました。")
                if quitAfterRun { exit(EXIT_FAILURE) }
            } else {
                owner.error = denied ?? error.localizedDescription
                if quitAfterRun { report(denied ?? error.localizedDescription) }
            }
        }
        owner.clearInteraction()
        if chat == nil { owner.project.finish() }
        if owner.toolMode == .workspace { owner.toolMode = .standard }
        for skill in owner.queue.flatMap(\.skills) where !owner.selectedSkills.contains(where: { $0.id == skill.id }) {
            owner.selectedSkills.append(skill)
        }
        if !owner.queue.isEmpty {
            owner.draft = (owner.pending + [owner.draft]).filter { !$0.isEmpty }.joined(separator: "\n\n")
            owner.queue.removeAll()
            owner.notice = [owner.notice, owner.text("Unprocessed requests were returned to the editor.", "未処理の依頼を入力欄に戻しました。")].compactMap { $0 }.joined(separator: owner.language == "ja" ? "" : " ")
        }
        owner.started = nil
        owner.runID = nil
        owner.unread = selection !== owner
        active = nil
        token = nil
        owner.stopping = false
        if quitAfterRun { NSApplication.shared.terminate(nil) }
    }
}
