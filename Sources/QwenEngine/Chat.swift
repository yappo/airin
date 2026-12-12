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
}

public struct ChatReply: Encodable {
    public let text: String
    public let seed: UInt64
    let metrics: RunMetrics
    public var tokensPerSecond: Double? { metrics.decodeTokensPerSecond }
}

extension CodingAgent {
    /// A chat owns the decoder until a new conversation or a project starts.
    /// No workspace, tool definitions, journals or project instructions are used.
    public func chat(_ request: String, continuing: Bool = false, seed: UInt64? = nil,
                     generation: AgentGeneration? = nil, stop: StopToken = StopToken(),
                     event: (AgentEvent) -> Void = { _ in }, partial: ((String) -> Void)? = nil) throws -> ChatReply {
        guard !request.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { throw EngineError("Empty request") }
        try stop.check()
        let end = try tokenizer.special("<|im_end|>")
        let stops: Set<Int> = try [end, tokenizer.special("<|endoftext|>")]
        var state: Conversation
        let input: [Int]
        if continuing {
            guard let previous = conversation, seed == nil else {
                throw EngineError("会話を引き継げません。新しい相談を始めてください。")
            }
            if let generation, (generation == .verified) != (previous.verified != nil) {
                throw EngineError("生成方式を変更するには新しい相談を始めてください。")
            }
            input = try [end] + tokenizer.encode("\n") + tokenizer.frame(role:"user",content:request)
                + tokenizer.assistantPrefix(effort:"off")
            state = previous
        } else {
            let mode = try AgentGeneration.selected(generation,expertWeights:decoder.expertWeightMode)
            let initial = try Self.samplingSeed(seed)
            input = try tokenizer.chatPrompt(request,system:Conversation.system,effort:"off")
            conversation = nil
            try decoder.beginAgentRequest()
            decoder.reset()
            state = Conversation(seed:initial, generator:SamplingGenerator(state:initial),
                                 verified:mode == .verified ? try newVerifier(stops:stops) : nil)
        }
        guard input.count < decoder.remainingTokens else {
            throw EngineError("入力が文脈長を超えています。依頼を短くするか、新しい相談を始めてください。")
        }
        // An interrupted or failed turn may have advanced just some of the caches.
        conversation = nil
        var metrics = RunMetrics(contextTokens:decoder.contextLength)
        if decoder.graph.measuresDecodeGPU { metrics.decodeMeasurements = [] }
        if state.verified != nil { metrics.verification = VerificationMetrics() }
        guard let (answer, ended) = try generateTurn(
            input, effort:"off", stops:stops, verified:state.verified, generator:&state.generator,
            metrics:&metrics, stop:stop, event:event, partial:partial
        ) else { throw CancellationError() }
        try stop.check()
        guard ended else { throw EngineError("応答の途中で文脈長に達しました。新しい相談を始めてください。") }
        metrics.sample(decoder)
        metrics.swapAfterBytes = systemSwapUsedBytes()
        conversation = state
        return ChatReply(text:tokenizer.decode(answer).trimmingCharacters(in:.whitespacesAndNewlines),
                         seed:state.seed,metrics:metrics)
    }
}
