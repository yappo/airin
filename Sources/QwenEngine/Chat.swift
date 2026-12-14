import Foundation

struct Conversation {
    static let system = """
    You are a local personal assistant. Answer in the user's language and follow their requested format.
    Use only the facts supplied for personal details. Do not invent circumstances or claim external actions.
    Apply corrections to the earlier information, retain everything unaffected, and check the complete result before replying.
    """
    let seed: UInt64
    var generator: SamplingGenerator
    let verified: VerifiedGeneration?
    var web: WebAccess = .off
}

public struct ChatReply: Encodable {
    public let text: String
    public let seed: UInt64
    let metrics: RunMetrics
    package var source: ConnectorSource? = nil
    package var webSources: [WebSource]?
    package var displayedText: String { text + (source.map { "\n\n" + $0.display } ?? "") + WebSource.appendix(webSources) }
    public var tokensPerSecond: Double? { metrics.decodeTokensPerSecond }
}

/// Only completed exchanges can be replayed after another task used the decoder.
public struct ChatExchange: Sendable {
    public let request: String
    public let answer: String
    package var source: ConnectorSource?
    package var webSources: [WebSource]?

    public init(request: String, answer: String) {
        self.request = request
        self.answer = answer
    }
}

extension QwenTokenizer {
    func chatInstructions(web: WebAccess) throws -> [Int] {
        guard web != .off else { return try chatSystem(Conversation.system, effort: "off") }
        let date = Date().formatted(Date.ISO8601FormatStyle(timeZone: .current).year().month().day())
        return try toolInstructions(effort: "off", schemas: web.definitions.map(\.schema),
            system: Conversation.system + "\nToday is " + date + ". " + web.instructions)
    }

    func replayChat(_ history: [ChatExchange], request: String, instructions: [Int]? = nil) throws -> [Int] {
        let first = history.first?.request ?? request
        var input = try instructions ?? chatInstructions(web: .off)
        input += try frame(role: "user", content: first) + assistantPrefix(effort: "off")
        for (index, turn) in history.enumerated() {
            input += encode(turn.answer)
            input += try [special("<|im_end|>")] + encode("\n")
            let next = index + 1 < history.count ? history[index + 1].request : request
            input += try frame(role: "user", content: next)
            input += try assistantPrefix(effort: "off")
        }
        return input
    }
}

extension CodingAgent {
    package func canContinueChat(web: WebAccess) -> Bool { conversation?.web == web }

    /// A chat owns the decoder until a new conversation or a project starts.
    /// Web tools never grant a workspace, file tools or project instructions.
    public func chat(_ request: String, continuing: Bool = false, history: [ChatExchange] = [], seed: UInt64? = nil,
                     generation: AgentGeneration? = nil, stop: StopToken = StopToken(), access: ToolAccess = ToolAccess(),
                     event: (AgentEvent) -> Void = { _ in }, partial: ((String) -> Void)? = nil) throws -> ChatReply {
        guard !request.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { throw EngineError("Empty request") }
        try stop.check()
        let end = try tokenizer.special("<|im_end|>")
        let stops: Set<Int> = try [end, tokenizer.special("<|endoftext|>")]
        var state: Conversation
        var input: [Int]
        var cacheable = [Int]()
        let web = WebSession(request: request, access: access, tokenizer: tokenizer,
                             context: decoder.contextLength, stop: stop, previous: history.last?.webSources ?? [],
                             transport: webTransport)
        if continuing {
            guard let previous = conversation, previous.web == access.web, seed == nil, history.isEmpty else {
                throw EngineError("Cannot continue this conversation. Start a new chat.")
            }
            if let generation, (generation == .verified) != (previous.verified != nil) {
                throw EngineError("Start a new chat to change the generation mode.")
            }
            input = try [end] + tokenizer.encode("\n") + tokenizer.frame(role:"user",content:request)
                + tokenizer.assistantPrefix(effort:"off")
            state = previous
        } else {
            let mode = try AgentGeneration.selected(generation,expertWeights:decoder.expertWeightMode)
            let initial = try Self.samplingSeed(seed)
            let fixed = try tokenizer.chatInstructions(web: access.web)
            input = try tokenizer.replayChat(history, request: request, instructions: fixed)
            conversation = nil
            try decoder.beginAgentRequest()
            decoder.reset()
            state = Conversation(seed:initial, generator:SamplingGenerator(state:initial),
                                 verified:mode == .verified ? try newVerifier(stops:stops) : nil, web: access.web)
            let prefix = reusablePrefix(fixed, verified: state.verified)
            // A short offline conversation may reuse its own instructions, but
            // should not evict a longer Web or connector prefix.
            if access.web != .off || (toolPrefixes[.chat]?.tokens.count ?? 0) <= prefix.count {
                cacheable = prefix
            }
        }
        input = try tokenizer.addWebNote(web?.refs, to: input, effort: "off")
        guard input.count < decoder.remainingTokens else {
            throw EngineError("Input exceeds the context limit. Shorten your request or start a new chat.")
        }
        // An interrupted or failed turn may have advanced just some of the caches.
        conversation = nil
        var metrics = RunMetrics(contextTokens:decoder.contextLength)
        if decoder.graph.measuresDecodeGPU { metrics.decodeMeasurements = [] }
        if state.verified != nil { metrics.verification = VerificationMetrics() }
        if let web, let initial = web.initial {
            let body = try web.perform(initial, explicit: true, remaining: decoder.remainingTokens - input.count, publish: event)
            input = try tokenizer.addWebNote(body, to: input, effort: "off")
        }
        for turn in 0..<12 {
            guard input.count < decoder.remainingTokens else { throw WebFailure.limit }
            guard let (answer, ended) = try generateTurn(
                input, effort:"off", stops:stops, verified:state.verified, generator:&state.generator,
                metrics:&metrics, stop:stop, event:event, prefixScope:.chat,
                toolInstructions: turn == 0 ? cacheable : [],
                partial: web == nil ? partial : web?.stream(partial)
            ) else { throw CancellationError() }
            try stop.check()
            guard ended else { throw EngineError("Reached the context limit while generating the answer. Start a new chat.") }
            var text = tokenizer.decode(answer).trimmingCharacters(in: .whitespacesAndNewlines)
            if let web {
                switch try web.next(answer, text: text, remaining: decoder.remainingTokens, event: event) {
                case .feedback(let message):
                    input = try tokenizer.webFeedback(message, effort: "off")
                    continue
                case .answer(let checked): text = checked
                }
            }
            metrics.sample(decoder)
            metrics.swapAfterBytes = systemSwapUsedBytes()
            if web?.used != true && web?.refs.isEmpty != false { conversation = state }
            return ChatReply(text: text, seed: state.seed, metrics: metrics,
                             webSources: web?.sources.isEmpty == false ? web?.sources : nil)
        }
        throw WebFailure.limit
    }
}
