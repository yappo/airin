import Foundation

extension CodingAgent {
    /// The conversation loop owns the user's *current* goal. A workspace belongs
    /// only to a single work phase; a reply must never open or resume one.
    public func implement(_ request: String, workspace directory: URL, effort: String = "high",
                          resume: Bool = false, seed: UInt64? = nil, generation: AgentGeneration? = nil,
                          stop: StopToken = StopToken(), access: ToolAccess = ToolAccess(),
                          guidance options: GuidanceOptions = GuidanceOptions(), sessionID: UUID? = nil,
                          history initial: ProjectHistory? = nil,
                          event: (AgentEvent) -> Void = { _ in }) throws -> String {
        guard resume || !request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw EngineError("Empty request")
        }
        try stop.check()
        var history = try initial ?? (resume ? ProjectHistory.saved(directory, sessionID: sessionID) : ProjectHistory())
        var saved = resume
        var inbox = [StopToken.Instruction(text: request, skills: options.skills,
                                           expectedRevisions: options.expectedRevisions)]
        var ceiling = access
        var active: ProjectIntent?
        var waitingReply: AgentEvent?
        var followUp = history.hasMessages
        func publish(_ value: AgentEvent) {
            history.receive(value)
            event(value)
        }
        func acknowledge(_ text: String) {
            if followUp { publish(AgentEvent(operation: "instruction", message: text, success: true)) }
            else { history.user(text) }
            followUp = true
        }

        while true {
            try stop.check()
            let updates = stop.takeUpdates()
            if !updates.isEmpty {
                // A later message invalidates pre-authorized web inputs.
                if ceiling.web != .ask { ceiling.web = .off }
                inbox += updates
            }
            guard let current = inbox.last else { throw EngineError("No pending request") }
            let continuing = current.text.isEmpty
            let latest = continuing ? history.task : current.text
            guard !latest.isEmpty else { throw EngineError("No task to resume.") }
            let selections = GuidanceOptions(mode: options.mode, skills: current.skills, expectedRevisions: current.expectedRevisions)
            var context = TurnContext(current.text, previous: history.language, now: projectClock())
            context.clock = projectClock
            event(AgentEvent(operation: "progress", message: context.text("Reading your latest request", "今回の依頼内容を確認しています"), success: true))
            var goal: ProjectIntent
            var question = latest
            var nudgesOnly = true
            do {
                goal = try classify(latest, hasSelection: !current.skills.isEmpty, stop: stop)
                if goal == .remind {
                    // Look through a burst of reminders for the unresolved question.
                    // A reminder never authorizes an earlier queued action.
                    for message in inbox.dropLast().reversed() where !message.text.isEmpty {
                        let prior = try classify(message.text, hasSelection: !message.skills.isEmpty, stop: stop)
                        if prior != .remind {
                            question = message.text
                            nudgesOnly = false
                            if prior == .stop { goal = .stop }
                            break
                        }
                    }
                    if nudgesOnly && !history.answered && !history.lastQuestion.isEmpty {
                        question = history.lastQuestion
                    }
                }
                try stop.checkBeforeAction()
            } catch is SupersededTool {
                // Keep the messages until their replacement has been interpreted.
                continue
            }
            if let reply = waitingReply {
                if goal == .remind && nudgesOnly {
                    for message in inbox where !message.text.isEmpty { acknowledge(message.text) }
                    publish(reply)
                    return reply.reportedText
                }
                publish(reply)
                waitingReply = nil
            }
            let interrupted = active
            for message in inbox.dropLast() where !message.text.isEmpty { acknowledge(message.text) }
            let background = history.background(in: context)
            if !current.text.isEmpty { acknowledge(current.text) }
            inbox.removeAll(keepingCapacity: true)
            if goal == .stop {
                let notice = context.text("Stopped. No further actions will run. Previous changes remain.",
                                          "作業を停止しました。これ以上の操作は行いません。すでに反映された変更は残ります。")
                publish(AgentEvent(operation: "stopped", message: notice, success: true))
                return notice
            }
            if goal == .status, interrupted != nil {
                publish(AgentEvent(operation: "reply", message: history.status(in: context), success: true))
                goal = .resume
            }
            let resumeTask = continuing || goal == .resume
            if goal == .resume {
                goal = interrupted ?? history.lastIntent ?? .answer
            } else if goal == .status { goal = .answer }
            let task = resumeTask && !history.task.isEmpty ? history.task : latest
            if goal == .remind { goal = .answer }
            // A user-submitted URL or query is itself an explicit request. Do
            // not attach it to a subsequent question or reuse previous consent.
            if goal == .answer && ceiling.web != .ask && ceiling.web != .off { goal = .web }
            goal = goal.limited(by: ceiling.mode)
            var policy = goal.access(under: ceiling, context: context)
            policy.objective = question
            do {
                if goal == .answer || goal == .web {
                    active = nil
                    // Answer from the transcript, not the original project prompt. In
                    // particular a refusal doesn't authorize another look at the files.
                    if goal == .answer {
                        event(AgentEvent(operation: "replying", message: "", success: true))
                        policy.projectRecord = background + history.replyEvidence(in: context)
                    }
                    let reply = try withoutActuallyEscaping(publish) { send in
                        try chat(question, seed: seed, generation: generation, stop: stop, access: policy, event: send,
                                 partial: goal == .answer ? { fragment in
                                    send(AgentEvent(operation: "reply_fragment", message: fragment, success: true))
                                 } : nil)
                    }
                    try stop.check()
                    let response = AgentEvent(operation: "reply", message: reply.text, success: true,
                        arguments: ["language": context.language, "web": String(goal == .web)], webSources: reply.webSources)
                    if stop.hasInstructions {
                        waitingReply = response
                        continue
                    }
                    publish(response)
                    return reply.displayedText
                }
                if goal == .verify {
                    policy.allowsRepeatedCheck = try requestsRepeatedCheck(task, stop: stop)
                    if !policy.allowsRepeatedCheck {
                        policy.requestedCommand = try singleCheck(task, stop: stop)
                        if policy.requestedCommand != nil { policy.web = .off }
                    }
                }
                active = goal
                let isPersistent = !policy.mode.isTemporary
                let work = ProjectWork(request: task, background: background, context: context,
                                       intent: goal, sessionID: sessionID, continuation: resumeTask)
                let result = try performProjectTask(work, workspace: directory, effort: effort,
                    resume: saved && isPersistent, seed: seed, generation: generation, stop: stop,
                    access: policy, guidance: selections) { value in
                        if value.operation == "objective", isPersistent { saved = true }
                        publish(value)
                    }
                if stop.hasInstructions {
                    active = nil
                    continue
                }
                return result
            } catch where stop.hasInstructions && !stop.isCancelled {
                // The previous workspace has unwound, including its project lock.
                // Reclassify before selecting ANY tools for the pending message.
                continue
            }
        }
    }
}

struct ProjectWork {
    let request: String
    let background: String
    let context: TurnContext
    let intent: ProjectIntent
    let sessionID: UUID?
    let continuation: Bool
}

extension QwenTokenizer {
    /// The latest utterance is always its own user turn. Keep the record out
    /// of both the current instruction and the fixed chat prefix.
    func projectQuestion(_ request: String, record: String, context: TurnContext) throws -> [Int] {
        let policy = context.text("""
        Give a direct answer to the latest question only. Use one or two sentences for a definition, reason or status. Rely on the record for previous actions.
        A proposal is not execution. Acknowledge mistakes supported by the record. If a reason is unknown, say so.
        In this app, a code evaluation alone means reading the code and reporting findings with evidence.
        It does not authorize changes or running tests. Never resume work or ask for files in this reply.
        """, """
        今の質問に直接答えてください。言葉の意味、理由、進捗の質問には一、二文で答えます。過去の作業は記録から分かる事実だけを伝え、記録にない問題点を作らないでください。
        提案と実行は区別します。誤りがあれば具体的に認め、理由の記録がなければ不明と伝えてください。
        このアプリでコードの評価だけを頼まれたときの範囲は、コードを読んで品質や問題点を根拠とともに報告することです。
        ファイルの変更やテスト実行には別途依頼が必要です。この返答で作業を再開したり、ファイルの提供を求めたりしないでください。
        """)
        return try frame(role: "tool", content: record)
            + frame(role: "system", content: context.instruction + "\n" + policy)
            + frame(role: "user", content: request)
    }
}
