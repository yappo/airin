import Foundation

struct Conversation {
    static let system = """
    You are a local personal assistant. Answer in the user's language and follow their requested format.
    Use only the facts supplied for personal details. Do not invent circumstances or claim external actions.
    Apply corrections to the earlier information, retain everything unaffected, and check the complete result before replying.
    """
    static let japanese = """
    あなたはこのMacで動くアシスタントです。利用者の最新の依頼に、その人の言語で直接答えます。
    個人の予定や事情は利用者の発言に基づきます。訂正された条件は新しい内容に置き換え、他の条件は保ちます。以前の回答で加えた推測を事実として扱いません。
    依頼された文面や結果だけを求められた場合は、そのまま使える本文だけを出力します。前置きや補足は省き、未指定の個人情報や予定は追加しません。会話の外で行動したと装わないでください。
    """
    let seed: UInt64
    var generator: SamplingGenerator
    let verified: VerifiedGeneration?
    var web: WebAccess = .off
    var language: String?
}

public struct ChatReply: Encodable {
    public let text: String
    public let seed: UInt64
    let metrics: RunMetrics
    package var source: ConnectorSource? = nil
    package var webSources: [WebSource]?
    package var language: String?
    package var displayedText: String {
        let japanese = language == "ja"
        return text + (source.map { "\n\n" + $0.display(japanese: japanese) } ?? "") + WebSource.appendix(webSources, japanese: japanese)
    }
    public var tokensPerSecond: Double? { metrics.decodeTokensPerSecond }
}

/// Only completed exchanges can be replayed after another task used the decoder.
public struct ChatExchange: Sendable {
    public let request: String
    public let answer: String
    package var source: ConnectorSource?
    package var webSources: [WebSource]?

    package var language: String?
    public init(request: String, answer: String) {
        self.request = request
        self.answer = answer
    }
}

extension QwenTokenizer {
    func chatInstructions(web: WebAccess, japanese: Bool) throws -> [Int] {
        let system = japanese ? Conversation.japanese : Conversation.system
        guard web != .off else { return try chatSystem(system, effort: "off") }
        return try toolInstructions(effort: "off", schemas: web.definitions.map(\.schema),
            system: system + "\n" + web.instructions)
    }

    func replayChat(_ history: [ChatExchange], request: String, instructions: [Int]? = nil,
                    context: TurnContext? = nil, projectRecord: String? = nil) throws -> [Int] {
        let current = context ?? TurnContext(request, previous: history.last.map { $0.language ?? TurnContext($0.request).language })
        var input = try instructions ?? chatInstructions(web: .off, japanese: current.japanese)
        for turn in history {
            input += try frame(role: "user", content: turn.request) + assistantPrefix(effort: "off")
            input += encode(turn.answer)
            input += try [special("<|im_end|>")] + encode("\n")
        }
        if let projectRecord {
            input += try projectQuestion(request, record: projectRecord, context: current)
        } else {
            input += try question(request, context: current)
        }
        input += try assistantPrefix(effort: "off")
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
        var access = access
        let previousLanguage = continuing ? conversation?.language : history.last.map { $0.language ?? TurnContext($0.request).language }
        let context = access.context ?? TurnContext(request, previous: previousLanguage)
        access.context = context
        let web = WebSession(request: access.objective ?? request, access: access, tokenizer: tokenizer,
                             context: decoder.contextLength, stop: stop, previous: history.last?.webSources ?? [],
                             transport: webTransport)
        if continuing {
            guard let previous = conversation, previous.web == access.web, seed == nil, history.isEmpty else {
                throw EngineError("Cannot continue this conversation. Start a new chat.")
            }
            if let generation, (generation == .verified) != (previous.verified != nil) {
                throw EngineError("Start a new chat to change the generation mode.")
            }
            input = try [end] + tokenizer.encode("\n") + tokenizer.question(request, context: context)
                + tokenizer.assistantPrefix(effort:"off")
            state = previous
        } else {
            let mode = try AgentGeneration.selected(generation,expertWeights:decoder.expertWeightMode)
            let initial = try Self.samplingSeed(seed)
            let fixed = try tokenizer.chatInstructions(web: access.web, japanese: context.japanese)
            input = try tokenizer.replayChat(history, request: request, instructions: fixed, context: context,
                                             projectRecord: access.projectRecord)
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
        state.language = context.language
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
            input = try tokenizer.addWebNote(body + context.refresh(), to: input, effort: "off")
        }
        let requestText = access.objective ?? request
        let checkedStream = JapaneseReplyStream(context: context, request: requestText, send: partial)
        let stream = checkedStream.map { buffer in { (text: String) in buffer.append(text) } } ?? partial
        for turn in 0..<12 {
            guard input.count < decoder.remainingTokens else { throw WebFailure.limit }
            guard let (answer, ended) = try generateTurn(
                input, effort:"off", stops:stops, verified:state.verified, generator:&state.generator,
                metrics:&metrics, stop:stop, event:event, prefixScope:.chat,
                toolInstructions: turn == 0 ? cacheable : [],
                // For project questions with no tools, a reminder must not discard
                // the answer being written. Stop still interrupts every decode step.
                interruptForUpdates: !access.routed || web != nil,
                partial: web == nil ? stream : web?.stream(stream)
            ) else { throw CancellationError() }
            try stop.check()
            guard ended else { throw EngineError("Reached the context limit while generating the answer. Start a new chat.") }
            var text = tokenizer.decode(answer).trimmingCharacters(in: .whitespacesAndNewlines)
            if let web {
                switch try web.next(answer, text: text, remaining: decoder.remainingTokens, event: event) {
                case .feedback(let message):
                    input = try tokenizer.webFeedback(message + context.refresh(), effort: "off")
                    continue
                case .answer(let checked): text = checked
                }
            }
            metrics.sample(decoder)
            metrics.swapAfterBytes = systemSwapUsedBytes()
            if web?.canContinueChat != false { conversation = state }
            text = try proofread(text, context: context, request: requestText, stop: stop)
            if web?.used != true { checkedStream?.finish(text) }
            return ChatReply(text: text, seed: state.seed, metrics: metrics,
                             webSources: web?.sources.isEmpty == false ? web?.sources : nil, language: context.language)
        }
        throw WebFailure.limit
    }
}
