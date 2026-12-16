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
            throw EngineError("Reading requires an interactive window or terminal.")
        }
        let endpoint = profile.endpoint
        let url = endpoint.kind == .http ? URL(string: endpoint.address) : URL(fileURLWithPath: endpoint.address)
        guard let url, try current() else { throw ConnectorError.changed }
        let details: String
        let purpose: String
        if let read {
            let hint = read.operation.readOnlyHint == true ? "" : access.text(
                "\nThis tool does not declare itself read-only. Review its behavior.",
                "\nこのツールが読み取り専用かは確認できません。動作を確認してください。")
            details = access.text("Destination: ", "送信先　") + endpoint.display +
                access.text("\nTool: ", "\nツール　") + read.operation.name + hint +
                access.text("\nArguments to send\n", "\n送信する引数\n") + read.display +
                access.text("\n\nAirin uses the results locally. Deny unexpected filters or data from another service.",
                            "\n\n取得結果はこのMacで処理します。意図しない絞り込みや他のサービスの情報があれば拒否してください。")
            purpose = access.text("I’ll request the information needed for this answer from \(profile.label).",
                                  "回答に必要な情報を取得するため、\(profile.label)に次の内容を送ります。")
        } else {
            details = access.text("Launch command\n", "起動コマンド\n") + endpoint.display +
                access.text("\n\nThis program runs on your Mac with your permissions. It does not inherit the project folder or parent environment. It has unrestricted file and network access. Only start programs you trust.",
                            "\n\nこのプログラムはあなたの権限で起動します。プロジェクトのフォルダや親の環境は引き継ぎません。ファイルとネットワークに制限なくアクセスできるため、信頼できる場合のみ許可してください。")
            purpose = access.text("I need to discover the tools offered by \(profile.label).",
                                  "\(profile.label)で使える機能を確認するため、このMacでプログラムを起動します。")
        }
        let question = AgentInteraction(kind: .permission, workspace: url,
                                        tool: read == nil ? "MCP · Launch" : "MCP · Read",
                                        title: read == nil ? access.text("Start the program and list its tools?", "プログラムを起動して機能を確認しますか？")
                                                           : access.text("Send this request to read data?", "この内容でデータを取得しますか？"),
                                        details: details, destination: profile.label, context: access.context, purpose: purpose)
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

    package var display: String { display(japanese: false) }
    package func display(japanese: Bool) -> String {
        let stamp = received.formatted(date: .numeric, time: .standard)
        var lines = [japanese ? "出典　\(connector) / \(operation)（取得日時 \(stamp)）" : "Source: \(connector) / \(operation) (retrieved \(stamp))"]
        if partial {
            lines.append(japanese ? "結果の一部を表示しています。未取得または省略された情報があります。"
                                  : "Results are partial. More data may be available or some content was omitted.")
        }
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
        var access = access
        access.context = TurnContext(request, previous: history.last.map { $0.language ?? TurnContext($0.request).language })
        guard access.present != nil else { throw EngineError("Connectors require an interactive terminal or window.") }
        guard !request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw EngineError("Enter a question.") }
        try stop.checkBeforeAction()
        conversation = nil
        var timing = ConnectorTiming()
        let session = try connection.session(stop: stop)
        let id = UUID().uuidString
        event(AgentEvent(operation: "start", message: "connector_list", success: true, callID: id))
        var active: String? = id
        var preparingRead = false
        do {
            if connection.profile.endpoint.kind == .stdio {
                timing.begin(.waiting, measure: measure)
                defer { timing.end(measure: measure) }
                try await connection.confirm(read: nil, access: access, stop: stop)
            }
            event(AgentEvent(operation: "progress", message: access.text("Checking connector tools", "接続先の機能を確認しています"), success: true, callID: id))
            timing.begin(.listing, measure: measure)
            let available = try await session.available(for: connection.profile)
            timing.end(measure: measure)
            event(AgentEvent(operation: "connector_list", message: "", success: true, callID: id))
            active = nil
            try stop.checkBeforeAction()
            var plan = try ConnectorPlan(tokenizer: tokenizer, operations: available, request: request,
                                         history: history, capacity: decoder.contextLength, requestContext: access.context)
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
                    preparingRead = true
                    let callID = UUID().uuidString
                    active = callID
                    event(AgentEvent(operation: "start", message: "connector_read", success: true, callID: callID))
                    do {
                        timing.begin(.waiting, measure: measure)
                        defer { timing.end(measure: measure) }
                        try await connection.confirm(read: read, access: access, stop: stop)
                    }
                    timing.begin(.reading, measure: measure)
                    event(AgentEvent(operation: "progress", message: access.text("Reading from connector", "接続先から情報を取得しています"), success: true, callID: callID))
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
                    let answer = try proofread(text, context: access.context ?? TurnContext(request), request: request, stop: stop)
                    return ChatReply(text: answer, seed: seed, metrics: metrics, source: source, language: access.context?.language)
                }
            }
            throw EngineError("Could not determine what to read. Specify a subject or date range.")
        } catch {
            timing.end(measure: measure)
            await session.close()
            if let active {
                let operation = error is CancellationError ? "skipped" : (error as? ConnectorError) == .denied ? "denied" : "tool_error"
                let notice = preparingRead
                    ? access.text("Reading was denied. The request was not sent.", "データの取得を拒否したため、引数は送信せずに停止しました。")
                    : access.text("Launch denied. The connector was not started.", "起動を拒否したため、プログラムは起動せずに停止しました。")
                event(AgentEvent(operation: operation, message: operation == "denied" ? notice : "", success: false, callID: active))
            }
            throw error
        }
    }
}
