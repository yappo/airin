import AppKit
import SwiftUI
import QwenEngine

private actor ModelWorker {
    private var model: URL?
    private var contextLength: Int?
    private var expertWeightMode: ExpertWeightMode?
    private var engine: CodingAgent?

    func run(model directory: URL, contextLength selectedLength: Int, expertWeightMode mode: ExpertWeightMode,
             workspace: URL?, request: String, resume: Bool, generation: AgentGeneration,
             stop: StopToken, updates: AsyncStream<AgentEvent>.Continuation) throws {
        defer { updates.finish() }
        if model != directory || contextLength != selectedLength || expertWeightMode != mode || engine == nil {
            engine = nil
            engine = try CodingAgent(modelDirectory:directory,contextLength:selectedLength,expertWeightMode:mode)
            model = directory
            contextLength = selectedLength
            expertWeightMode = mode
        }
        try stop.checkCancellation()
        let process = ProcessInfo.processInfo
        let activity = process.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                             reason: "ローカルモデルで依頼を処理中")
        defer { process.endActivity(activity) }
        do {
            guard let engine else { throw EngineError("モデルの初期化に失敗しました。") }
            if let workspace {
                _ = try engine.implement(request, workspace:workspace, resume:resume, generation:generation, stop:stop) { updates.yield($0) }
            } else {
                let reply = try engine.chat(request, continuing:resume, generation:generation, stop:stop,
                    event: { updates.yield($0) },
                    partial: { updates.yield(AgentEvent(operation:"partial",message:$0,success:true)) })
                updates.yield(AgentEvent(operation:"回答",message:reply.text,success:true))
                if let speed = reply.tokensPerSecond {
                    updates.yield(AgentEvent(operation:"progress",message:String(format:"完了（%.1f tok/s）",speed),success:true))
                }
            }
        } catch {
            if selectedLength > QwenDecoder.defaultContextLength { engine = nil }
            throw error
        }
    }
}

private extension StopToken {
    func checkCancellation() throws { if isCancelled { throw CancellationError() } }
}

@MainActor
private final class Session: ObservableObject {
    @Published var workspace: URL?
    @Published var contextLength: Int
    @Published var prefersVerified: Bool {
        didSet { UserDefaults.standard.set(prefersVerified,forKey:"verifiedGeneration") }
    }
    @Published var expertWeightMode: ExpertWeightMode
    @Published var model: URL? = Bundle.main.resourceURL.flatMap {
        let bundled = $0.appendingPathComponent("Qwen4-35B-A3B-oQ4e-mtp")
        return FileManager.default.fileExists(atPath:bundled.appendingPathComponent("config.json").path) ? bundled : nil
    }
    @Published var request = ""
    @Published var chatting = false
    @Published var conversation = [AgentEvent]()
    @Published var partial = ""
    private var hasConversation = false
    private var otherRequest = ""
    @Published var originalRequest = ""
    @Published var events = [AgentEvent]()
    @Published var status = "待機中"
    @Published var running = false
    @Published var error: String?
    private let worker = ModelWorker()
    private var token: StopToken?
    private var launchGeneration: AgentGeneration?
    private var openedLaunchRequest = false
    private var quitAfterRun = false
    init() {
        let settings = UserDefaults.standard
        let mode = settings.string(forKey:"expertWeightMode").flatMap(ExpertWeightMode.init(rawValue:)) ?? .mapped
        expertWeightMode = mode
        prefersVerified = settings.object(forKey:"verifiedGeneration") as? Bool ?? true
        let stored = settings.integer(forKey:"contextTokens")
        contextLength = QwenDecoder.contextChoices(for:mode).contains(stored) ? stored : QwenDecoder.defaultContextLength
    }
    var canResume: Bool {
        if chatting { return hasConversation }
        guard let workspace else { return false }
        return FileManager.default.fileExists(atPath:workspace.appendingPathComponent(".qwen-agent/request.txt").path)
    }

    func openLaunchRequest(_ arguments: [String]) {
        guard !openedLaunchRequest else { return }
        openedLaunchRequest = true
        if let override = ProcessInfo.processInfo.environment["QWEN_EXPERT_WEIGHTS"] {
            guard let mode = ExpertWeightMode(rawValue:override) else {
                error = "QWEN_EXPERT_WEIGHTS には mapped、hybrid、selected のいずれかを指定してください。"
                return
            }
            expertWeightMode = mode
            if !QwenDecoder.contextChoices(for:mode).contains(contextLength) { contextLength = QwenDecoder.defaultContextLength }
        }
        if let override = ProcessInfo.processInfo.environment["QWEN_AGENT_DECODING"] {
            guard let value = AgentGeneration(rawValue:override), value != .verified || expertWeightMode == .mapped else {
                error = "生成方式には standard または verified を指定してください。verified は全層GPUで使用できます。"
                return
            }
            launchGeneration = value
        }
        if let override = ProcessInfo.processInfo.environment["QWEN_CONTEXT_TOKENS"] {
            do { contextLength = try QwenDecoder.selectedContextLength(override,expertWeightMode:expertWeightMode) }
            catch { self.error = error.localizedDescription; return }
        }
        if let index = arguments.firstIndex(of:"--chat"), arguments.indices.contains(index+1) {
            chatting = true
            request = arguments[index+1]
            quitAfterRun = arguments.contains("--quit-after-run")
            start()
            return
        }
        guard let index = arguments.firstIndex(of:"--workspace") else { return }
        guard arguments.indices.contains(index+1) else {
            error = "--workspace に作業フォルダを指定してください。"
            return
        }
        let directory = URL(fileURLWithPath:arguments[index+1],isDirectory:true).standardizedFileURL
        guard (try? directory.resourceValues(forKeys:[.isDirectoryKey]).isDirectory) == true else {
            error = "作業フォルダが見つかりません。"
            return
        }
        selectWorkspace(directory)
        guard let index = arguments.firstIndex(of:"--request"), arguments.indices.contains(index+1) else { return }
        request = arguments[index+1]
        quitAfterRun = arguments.contains("--quit-after-run")
        start()
    }

    func choose(model selectingModel: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.prompt = selectingModel ? "モデルを選ぶ" : "作業フォルダを選ぶ"
        if panel.runModal() == .OK, let url = panel.url {
            if selectingModel { newConversation(); model = url }
            else { selectWorkspace(url) }
        }
    }
    func chooseContextLength(_ value: Int) {
        newConversation()
        contextLength = value
        UserDefaults.standard.set(value,forKey:"contextTokens")
    }
    func chooseExpertWeightMode(_ mode: ExpertWeightMode) {
        newConversation()
        expertWeightMode = mode
        UserDefaults.standard.set(mode.rawValue,forKey:"expertWeightMode")
        if !QwenDecoder.contextChoices(for:mode).contains(contextLength) { chooseContextLength(QwenDecoder.defaultContextLength) }
    }
    private func selectWorkspace(_ directory: URL) {
        workspace = directory
        request = ""; originalRequest = ""; events.removeAll(); error = nil; status = "待機中"
        let state = directory.appendingPathComponent(".qwen-agent")
        guard (try? state.resourceValues(forKeys:[.isSymbolicLinkKey]).isSymbolicLink) == false else { return }
        let file = state.appendingPathComponent("request.txt")
        if (try? file.resourceValues(forKeys:[.isSymbolicLinkKey]).isSymbolicLink) == false {
            originalRequest = (try? String(contentsOf:file,encoding:.utf8)) ?? ""
        }
    }
    func selectChat(_ enabled: Bool) {
        guard !running, enabled != chatting else { return }
        let draft = request
        request = otherRequest
        otherRequest = draft
        chatting = enabled
        error = nil
        status = "待機中"
    }
    func newConversation() {
        hasConversation = false
        conversation.removeAll()
        partial = ""
        error = nil
        status = "待機中"
    }
    func start() {
        guard !running, let model, chatting || workspace != nil else { return }
        let directory = chatting ? nil : workspace
        let resume = canResume
        let prompt = request
        guard (!chatting && resume) || !prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        let stop = StopToken()
        if chatting {
            if !resume { newConversation() }
            conversation.append(AgentEvent(operation:"依頼",message:prompt,success:true))
        } else {
            hasConversation = false
            if !resume { originalRequest = prompt }
        }
        request = ""
        token = stop; running = true; error = nil; status = "モデルを読み込み、依頼を処理中"
        let (stream, continuation) = AsyncStream<AgentEvent>.makeStream()
        let task = Task {
            let generation = launchGeneration ?? (expertWeightMode == .mapped && prefersVerified ? .verified : .standard)
            try await worker.run(model:model,contextLength:contextLength,expertWeightMode:expertWeightMode,
                                 workspace:directory,request:prompt,resume:resume,generation:generation,stop:stop,updates:continuation)
        }
        Task {
            for await event in stream {
                if event.operation == "progress" { status = event.message; continue }
                if event.operation == "partial" { partial += event.message; status = "回答を生成中"; continue }
                if chatting {
                    conversation.append(event)
                    partial = ""
                    status = "完了"
                    if quitAfterRun { print(event.message) }
                    continue
                }
                events.append(event)
                status = event.operation == "start" ? event.message : "次の操作を生成中"
            }
            var succeeded = false
            do {
                try await task.value
                if !chatting { status = "完了" }
                succeeded = true
            } catch is CancellationError { status = "停止しました" }
            catch {
                self.error = error.localizedDescription
                FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
                status = "中断しました"
                if !canResume && request.isEmpty { request = prompt }
            }
            if chatting {
                hasConversation = succeeded
                if !succeeded && request.isEmpty { request = prompt }
            }
            running = false; token = nil
            if quitAfterRun {
                if !succeeded { exit(EXIT_FAILURE) }
                NSApplication.shared.terminate(nil)
            }
        }
    }
    func stop() { token?.cancel(); status = "停止中" }
    func steer() {
        guard running, let token, !request.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        token.addInstruction(request)
        request = ""; status = "追加の指示を反映中"
    }
}

private struct SessionView: View {
    @StateObject private var session = Session()
    @State private var selectedLog: SessionLog?

    var body: some View {
        NavigationSplitView {
            List {
                Picker("依頼の種類",selection:Binding(get:{session.chatting},set:session.selectChat)) {
                    Text("実装").tag(false)
                    Text("相談").tag(true)
                }.pickerStyle(.segmented).disabled(session.running)
                if session.chatting {
                    Section("ローカルで相談") {
                        Text("作業フォルダにアクセスせずに回答します。実装を開始すると会話の引き継ぎは終了します。")
                            .font(.caption).foregroundStyle(.secondary)
                        Button("新しい相談",systemImage:"plus",action:session.newConversation)
                            .disabled(session.running || session.conversation.isEmpty)
                    }
                } else {
                    Section("作業フォルダ") {
                        Button { session.choose(model:false) } label: {
                            Label(session.workspace?.lastPathComponent ?? "フォルダを選ぶ…", systemImage:"folder")
                        }.disabled(session.running)
                    }
                }
                Section("ローカルモデル") {
                    Button { session.choose(model:true) } label: {
                        Label(session.model?.lastPathComponent ?? "モデルを選ぶ…", systemImage:"cpu")
                    }.disabled(session.running)
                    if session.expertWeightMode == .mapped {
                        Toggle("検証付き先読み", isOn:Binding(get:{ session.prefersVerified }, set:{
                            session.newConversation()
                            session.prefersVerified = $0
                        }))
                            .disabled(session.running)
                            .help("同梱モデルが候補を先読みし、本体が確かめたトークンを出力します。")
                    }
                    Picker("文脈長", selection:Binding(get:{ session.contextLength },set:session.chooseContextLength)) {
                        ForEach(QwenDecoder.contextChoices(for:session.expertWeightMode),id:\.self) { n in Text("\(n / 1024)K トークン").tag(n) }
                    }.disabled(session.running)
                    Picker("専門家の重み", selection:Binding(get:{ session.expertWeightMode },set:session.chooseExpertWeightMode)) {
                        Text("すべてGPUに割り当てる").tag(ExpertWeightMode.mapped)
                        Text("選ばれた8個を転送").tag(ExpertWeightMode.selected)
                    }.disabled(session.running)
                }
                if !session.chatting, let directory = session.workspace {
                    Button("Finder で開く", systemImage:"arrow.up.forward.square") { NSWorkspace.shared.open(directory) }
                    if session.canResume {
                        Button("実行記録を開く", systemImage:"doc.text") { NSWorkspace.shared.open(directory.appendingPathComponent(".qwen-agent")) }
                        let program = directory.appendingPathComponent(".qwen-agent/program")
                        if FileManager.default.isExecutableFile(atPath:program.path) {
                            Button("実行ファイルを表示",systemImage:"terminal") { NSWorkspace.shared.activateFileViewerSelecting([program]) }
                        }
                    }
                }
            }.navigationSplitViewColumnWidth(min:205,ideal:250)
        } detail: {
            VStack(alignment:.leading, spacing:14) {
                if !session.chatting, !session.originalRequest.isEmpty {
                    DisclosureGroup("依頼内容") {
                        Text(session.originalRequest).textSelection(.enabled)
                            .frame(maxWidth:.infinity,alignment:.leading)
                    }
                }
                let label = session.chatting ? "相談する内容" : (session.running ? "追加の指示" : "実装する内容")
                Text(label).font(.headline)
                TextEditor(text:$session.request)
                    .font(.body).frame(minHeight:65,maxHeight:110)
                    .padding(6).background(.background, in:RoundedRectangle(cornerRadius:6))
                    .overlay(RoundedRectangle(cornerRadius:6).stroke(.quaternary))
                    .accessibilityLabel(label)
                HStack {
                    if session.running {
                        ProgressView().controlSize(.small)
                    }
                    Text(session.status).foregroundStyle(.secondary)
                    Spacer()
                    if session.running {
                        if !session.chatting {
                            Button("指示を送る",action:session.steer)
                                .disabled(session.request.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty)
                        }
                        Button("停止",action:session.stop)
                    } else {
                        Button(session.chatting ? "送信" : (session.canResume ? "再開" : "実装を開始"),action:session.start)
                            .keyboardShortcut(.return, modifiers:.command)
                            .disabled((!session.chatting && session.workspace == nil) || session.model == nil ||
                                      ((session.chatting || !session.canResume) && session.request.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty))
                    }
                }
                Divider()
                if let error = session.error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                ScrollView {
                    LazyVStack(alignment:.leading,spacing:12) {
                        ForEach(Array((session.chatting ? session.conversation : session.events).enumerated()),id:\.offset) { _, event in
                            VStack(alignment:.leading,spacing:3) {
                                Text(event.operation).font(.caption.bold()).foregroundStyle(event.success ? Color.secondary : Color.red)
                                Text(event.message).font(session.chatting ? .body : .system(.body, design:.monospaced)).textSelection(.enabled)
                                if let file = event.artifact, let dir = session.workspace {
                                    Button("変更差分を開く") { selectedLog = SessionLog(directory:dir,name:file,title:"変更差分") }
                                }
                                if let logs = event.logs, let dir = session.workspace {
                                    HStack {
                                        if let out = logs["stdout"] {
                                            Button("標準出力") { selectedLog = SessionLog(directory:dir,name:out,title:"標準出力") }
                                        }
                                        if let err = logs["stderr"] {
                                            Button("標準エラー") { selectedLog = SessionLog(directory:dir,name:err,title:"標準エラー") }
                                        }
                                    }.buttonStyle(.link)
                                }
                            }
                        }
                        if session.chatting && !session.partial.isEmpty {
                            Text(session.partial).textSelection(.enabled)
                        }
                    }.frame(maxWidth:.infinity,alignment:.leading)
                }
            }.padding(22).frame(minWidth:430,minHeight:340)
        }.task { session.openLaunchRequest(CommandLine.arguments) }
        .sheet(item:$selectedLog) { log in SessionLogView(log:log) }
    }
}

private struct SessionLog: Identifiable {
    let id: URL
    let title: String
    init(directory: URL, name: String, title: String) {
        self.id = directory.appendingPathComponent(".qwen-agent").appendingPathComponent(name)
        self.title = title
    }
}

private struct SessionLogView: View {
    let log: SessionLog
    @Environment(\.dismiss) private var dismiss
    @State private var contents = ""
    var body: some View {
        VStack(alignment:.leading) {
            HStack {
                Text(log.title).font(.headline)
                Spacer()
                Button("Finder で表示") { NSWorkspace.shared.activateFileViewerSelecting([log.id]) }
                Button("閉じる") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            Divider()
            ScrollView([.horizontal,.vertical]) {
                Text(verbatim:contents).font(.system(.body,design:.monospaced)).textSelection(.enabled)
            }.frame(maxWidth:.infinity,maxHeight:.infinity,alignment:.topLeading)
        }.padding().frame(minWidth:580,minHeight:360)
        .task {
            do {
                let handle = try FileHandle(forReadingFrom:log.id)
                defer { try? handle.close() }
                let limit = 65536
                let data = try handle.read(upToCount:limit+1) ?? Data()
                contents = data.isEmpty ? "（出力なし）" : String(decoding:data.prefix(limit),as:UTF8.self)
                if data.count > limit { contents += "\n…（先頭64 KiBを表示。全文はFinderから開けます）" }
            } catch { contents = error.localizedDescription }
        }
    }
}

@main struct LocalCodingApp: App {
    var body: some Scene { Window("Local Coding Agent", id:"main") { SessionView() }.defaultSize(width:920,height:640) }
}

