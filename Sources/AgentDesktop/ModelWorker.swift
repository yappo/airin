import Foundation
import QwenEngine

struct ModelSettings: Equatable, Sendable {
    var directory: URL?
    var contextLength: Int
    var weightMode: ExpertWeightMode
    var prefersVerified: Bool
    var generation: AgentGeneration { weightMode == .mapped && prefersVerified ? .verified : .standard }

    init(defaults: UserDefaults) {
        if let path = defaults.string(forKey: "modelDirectory"), path.hasPrefix("/"),
           FileManager.default.fileExists(atPath: (path as NSString).appendingPathComponent("config.json")) {
            directory = URL(fileURLWithPath: path, isDirectory: true)
        }
        weightMode = defaults.string(forKey: "expertWeightMode").flatMap(ExpertWeightMode.init) ?? .mapped
        prefersVerified = defaults.object(forKey: "verifiedGeneration") as? Bool ?? true
        contextLength = defaults.integer(forKey: "contextTokens")
        checkLength()
    }

    mutating func checkLength() {
        if !QwenDecoder.contextChoices(for: weightMode).contains(contextLength) {
            contextLength = QwenDecoder.defaultContextLength
        }
    }

    mutating func apply(_ environment: [String: String]) throws {
        if let override = environment["QWEN_EXPERT_WEIGHTS"] {
            guard let mode = ExpertWeightMode(rawValue: override) else {
                throw EngineError("Set QWEN_EXPERT_WEIGHTS to mapped, hybrid or selected.")
            }
            weightMode = mode
            checkLength()
        }
        if let override = environment["QWEN_AGENT_DECODING"] {
            guard let value = AgentGeneration(rawValue: override), value != .verified || weightMode == .mapped else {
                throw EngineError("Choose standard or verified generation. Verified generation requires all layers on the GPU.")
            }
            prefersVerified = value == .verified
        }
        if let override = environment["QWEN_CONTEXT_TOKENS"] {
            contextLength = try QwenDecoder.selectedContextLength(override, expertWeightMode: weightMode)
        }
    }

    func save(to defaults: UserDefaults) {
        defaults.set(directory?.path, forKey: "modelDirectory")
        defaults.set(weightMode.rawValue, forKey: "expertWeightMode")
        defaults.set(prefersVerified, forKey: "verifiedGeneration")
        defaults.set(contextLength, forKey: "contextTokens")
    }
}

struct Job: Sendable {
    enum Kind: Sendable {
        case project(URL, resume: Bool)
        case chat(UUID, history: [ChatExchange])
    }

    let kind: Kind
    let settings: ModelSettings
    let request: String
    let toolMode: ToolMode
    let interactive: Bool
    var sessionID: UUID?
    var projectHistory: ProjectHistory?
    var guidance = GuidanceOptions()
    var connector: ConnectorRequest?
    var web: WebAccess = .off
}

enum Update: Sendable {
    case inference(InferenceSnapshot)
    case connector(ConnectorTiming)
    case event(AgentEvent)
    case interaction(AgentInteraction)
    case fragment(String)
    case answer(String, speed: Double?, source: ConnectorSource? = nil, web: [WebSource]? = nil)
}

protocol Worker: Sendable {
    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws
}

actor ModelWorker: Worker {
    private var settings: ModelSettings?
    private var engine: CodingAgent?
    private var activeChat: UUID?
    private var processing = false

    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws {
        if stop.isCancelled { throw CancellationError() }
        guard !processing else { throw EngineError("The model is busy with another request.") }
        processing = true
        defer { processing = false }
        let selected = job.settings
        guard let directory = selected.directory else { throw EngineError("Choose a model.") }
        if settings?.directory != directory || settings?.contextLength != selected.contextLength ||
            settings?.weightMode != selected.weightMode || engine == nil {
            activeChat = nil
            engine = nil
            engine = try CodingAgent(modelDirectory: directory, contextLength: selected.contextLength,
                                     expertWeightMode: selected.weightMode)
        }
        if settings?.generation != selected.generation { activeChat = nil }
        settings = selected
        guard let engine else { throw EngineError("Could not initialize the model.") }
        if stop.isCancelled { throw CancellationError() }
        let process = ProcessInfo.processInfo
        let activity = process.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                             reason: "Processing locally")
        defer { process.endActivity(activity) }
        let previous = activeChat
        activeChat = nil
        engine.observeInference { updates.yield(.inference($0)) }
        defer { engine.observeInference(nil) }
        var access = job.interactive ? ToolAccess(mode: job.toolMode) { prompt in
            if case .terminated = updates.yield(.interaction(prompt)) { prompt.respond(.deny) }
        } : ToolAccess(mode: job.toolMode)
        if job.connector == nil { access.web = job.web }
        do {
            switch job.kind {
            case let .project(workspace, resume):
                _ = try engine.implement(job.request, workspace: workspace, resume: resume,
                                         generation: selected.generation, stop: stop, access: access, guidance: job.guidance,
                                         sessionID: job.sessionID, history: job.projectHistory) {
                    updates.yield(.event($0))
                }
            case let .chat(id, history):
                if let connector = job.connector {
                    let reply = try await engine.connectedChat(job.request, using: connector, history: history,
                        generation: selected.generation, stop: stop, access: access,
                        event: { updates.yield(.event($0)) }, measure: { updates.yield(.connector($0)) })
                    updates.yield(.answer(reply.text, speed: reply.tokensPerSecond, source: reply.source))
                    return
                }
                let cached = previous == id && !history.isEmpty && engine.canContinueChat(web: access.web)
                let reply = try engine.chat(job.request, continuing: cached, history: cached ? [] : history,
                                            generation: selected.generation, stop: stop, access: access,
                                            event: { updates.yield(.event($0)) },
                                            partial: { updates.yield(.fragment($0)) })
                activeChat = id
                updates.yield(.answer(reply.text, speed: reply.tokensPerSecond, web: reply.webSources))
            }
        } catch {
            if selected.contextLength > QwenDecoder.defaultContextLength { self.engine = nil }
            throw error
        }
    }
}
