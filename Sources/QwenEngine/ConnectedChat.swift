import AgentConnectors
import Foundation

package struct ConnectorRequest: Sendable {
    package let profile: ConnectorProfile
    private let store: ConnectorStore?
    private let token: String?

    package init(profile: ConnectorProfile, store: ConnectorStore?, token: String? = nil) {
        self.profile = profile
        self.store = store
        self.token = token
    }

    func current() throws -> Bool { try store?.load().contains(profile) ?? true }

    func session(stop: StopToken) throws -> ConnectorSession {
        guard try current() else { throw ConnectorError.changed }
        return try ConnectorSession(endpoint: profile.endpoint, token: token, stopped: { stop.isCancelled })
    }

    func confirm(read: PreparedRead?, access: ToolAccess, stop: StopToken) async throws {
        try stop.checkBeforeAction()
        guard let present = access.present else {
            throw EngineError("読み取りには確認できる画面または端末が必要です。")
        }
        let endpoint = profile.endpoint
        let url = endpoint.kind == .http ? URL(string: endpoint.address) : URL(fileURLWithPath: endpoint.address)
        guard let url, try current() else { throw ConnectorError.changed }
        let details: String
        if let read {
            let hint = read.operation.readOnlyHint == true ? "" : "\nこの操作には読み取り専用の申告がありません。内容を確認してください。"
            details = """
            接続先　\(endpoint.display)
            操作　\(read.operation.name)\(hint)
            送信する引数
            \(read.display)

            取得結果はこの Mac で回答に使います。依頼していない条件や別のサービスの情報が含まれる場合は拒否し、入力欄で依頼を修正してください。
            """
        } else {
            details = """
            実行内容
            \(endpoint.display)

            登録したプログラムがこの Mac 上であなたの権限で動作します。作業フォルダや親の環境変数は渡しませんが、ファイルの読み書きや外部への通信を制限する仕組みはありません。信頼できる場合に限り起動してください。
            """
        }
        let question = AgentInteraction(kind: .permission, workspace: url,
                                        tool: read == nil ? "MCP · 起動" : "MCP · 読み取り",
                                        title: read == nil ? "プログラムを起動して操作一覧を取得しますか？" : "この内容を送って読み取りますか？",
                                        details: details, destination: profile.label)
        present(question)
        guard try await question.approve(stop: stop) else { throw ConnectorError.denied }
        try stop.checkBeforeAction()
        guard try current() else { throw ConnectorError.changed }
    }
}

package struct ConnectorTiming: Sendable {
    package enum Stage: Sendable { case waiting, listing, reading, idle }
    package init() {}

    package var stage = Stage.idle
    package var confirmations = 0
    package var waiting = 0.0
    package var communicating = 0.0
    package var resultBytes = 0
    package var partial = false

    private var started = 0.0

    mutating func begin(_ next: Stage, measure: (Self) -> Void) {
        if next == .waiting { confirmations += 1 }
        stage = next
        started = ProcessInfo.processInfo.systemUptime
        measure(self)
    }

    mutating func end(measure: (Self) -> Void) {
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        switch stage {
        case .waiting: waiting += elapsed
        case .listing, .reading: communicating += elapsed
        case .idle: return
        }
        stage = .idle
        measure(self)
    }
}

/// The host constructs and labels the citation using the operation that
/// actually completed. Neither the LLM nor the server can choose that label.
package struct ConnectorSource: Encodable, Sendable {
    package let connector: String
    package let operation: String
    package let received: Date
    package let partial: Bool
    package let links: [String]

    package var display: String {
        let stamp = received.formatted(date: .numeric, time: .standard)
        var lines = ["出典　\(connector) / \(operation)（\(stamp) 取得）"]
        if partial { lines.append("取得できた範囲のみを示しています。続きがあるか、一部を省略しています。") }
        return (lines + links).joined(separator: "\n")
    }
}

extension CodingAgent {
    /// This mode never creates a workspace, writes a journal, streams a tool
    /// proposal as an answer or reuses a previous conversation's decoder state.
    package func connectedChat(_ request: String, using connection: ConnectorRequest, history: [ChatExchange] = [],
                               generation: AgentGeneration? = nil, stop: StopToken, access: ToolAccess,
                               event: (AgentEvent) -> Void = { _ in },
                               measure: (ConnectorTiming) -> Void = { _ in },
                               isolation: isolated (any Actor)? = #isolation) async throws -> ChatReply {
        guard access.present != nil else { throw EngineError("コネクターの利用には対話可能な端末または画面が必要です。") }
        guard !request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw EngineError("質問を入力してください。") }
        try stop.checkBeforeAction()
        conversation = nil
        var timing = ConnectorTiming()
        let session = try connection.session(stop: stop)
        let id = UUID().uuidString
        event(AgentEvent(operation: "start", message: "connector_list", success: true, callID: id))
        var active: String? = id
        do {
            if connection.profile.endpoint.kind == .stdio {
                timing.begin(.waiting, measure: measure)
                defer { timing.end(measure: measure) }
                try await connection.confirm(read: nil, access: access, stop: stop)
            }
            timing.begin(.listing, measure: measure)
            let available = try await session.available(for: connection.profile)
            timing.end(measure: measure)
            event(AgentEvent(operation: "connector_list", message: "", success: true, callID: id))
            active = nil
            try stop.checkBeforeAction()
            var plan = try ConnectorPlan(tokenizer: tokenizer, operations: available, request: request,
                                         history: history, capacity: decoder.contextLength)
            let mode = try AgentGeneration.selected(generation, expertWeights: decoder.expertWeightMode)
            let seed = try Self.samplingSeed(nil)
            var generator = SamplingGenerator(state: seed)
            try decoder.beginAgentRequest()
            decoder.reset()
            let stops: Set<Int> = try [tokenizer.special("<|im_end|>"), tokenizer.special("<|endoftext|>")]
            let verified = mode == .verified ? try newVerifier(stops: stops) : nil
            var metrics = RunMetrics(contextTokens: decoder.contextLength)
            if verified != nil { metrics.verification = VerificationMetrics() }
            if decoder.graph.measuresDecodeGPU { metrics.decodeMeasurements = [] }
            defer { conversation = nil }
            let cacheable = reusablePrefix(plan.instructions, verified: verified)
            for turn in 0..<7 {
                try stop.checkBeforeAction()
                guard plan.pending.count + 128 < decoder.remainingTokens else { throw ConnectorPlan.noRoom }
                guard let (tokens, ended) = try generateTurn(
                    plan.pending, effort: "off", stops: stops, verified: verified,
                    generator: &generator, metrics: &metrics, stop: stop, event: event, prefixScope: .chat,
                    toolInstructions: turn == 0 ? cacheable : []
                ) else { throw CancellationError() }
                guard ended else { throw ConnectorPlan.noRoom }
                try stop.checkBeforeAction()
                switch try plan.next(tokens, remaining: decoder.remainingTokens) {
                case .retry: continue
                case .read(let read):
                    let callID = UUID().uuidString
                    active = callID
                    event(AgentEvent(operation: "start", message: "connector_read", success: true, callID: callID))
                    do {
                        timing.begin(.waiting, measure: measure)
                        defer { timing.end(measure: measure) }
                        try await connection.confirm(read: read, access: access, stop: stop)
                    }
                    timing.begin(.reading, measure: measure)
                    event(AgentEvent(operation: "progress", message: "接続先から読み取り中", success: true))
                    let evidence = try await session.read(read, for: connection.profile, current: connection.current)
                    timing.resultBytes = evidence.text.utf8.count
                    timing.end(measure: measure)
                    await session.close()
                    try stop.checkBeforeAction()
                    event(AgentEvent(operation: "connector_read", message: "", success: true, callID: callID))
                    active = nil
                    try plan.include(evidence, from: connection.profile.label, operation: read.operation.name,
                                     remaining: decoder.remainingTokens)
                    timing.partial = plan.source?.partial == true
                    measure(timing)
                case .answer(let text, let source):
                    guard try connection.current() else { throw ConnectorError.changed }
                    metrics.sample(decoder)
                    metrics.swapAfterBytes = systemSwapUsedBytes()
                    return ChatReply(text: text, seed: seed, metrics: metrics, source: source)
                }
            }
            throw EngineError("読み取り条件を確定できませんでした。対象や期間を具体的に指定してください。")
        } catch {
            timing.end(measure: measure)
            await session.close()
            if let active {
                let operation = error is CancellationError ? "skipped" : (error as? ConnectorError) == .denied ? "denied" : "tool_error"
                event(AgentEvent(operation: operation, message: "", success: false, callID: active))
            }
            throw error
        }
    }
}
