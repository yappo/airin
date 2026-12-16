import Foundation
import Testing
@testable import QwenEngine

@Test func goalCannotWidenAnExplicitToolRestriction() throws {
    let context = TurnContext("評価してください")
    for mode in ToolMode.allCases {
        let ceiling = ToolAccess(mode: mode)
        let review = ProjectIntent.inspect.access(under: ceiling, context: context)
        #expect(review.mode == .readOnly)
        #expect(!ToolEffect.execute.allowed(in: review.mode))
        #expect(!ToolEffect.create.allowed(in: review.mode))
        #expect(!ToolEffect.delete.allowed(in: review.mode))
        #expect(ProjectIntent.implement.access(under: ceiling, context: context).mode == mode)
    }
    #expect(ProjectIntent.verify.limited(by: .readOnly) == .inspect)
    #expect(ProjectIntent.verify.access(under: ToolAccess(mode: .confirm), context: context).confirmExecution)
}

@Test func aNamedCheckRequiresTheRequestedArgumentsBeforeApproval() throws {
    let request = "python3 check.py を1回だけ実行してください"
    let argv = try #require(CodingAgent.verbatimCandidate(in: request))
    #expect(argv == ["python3", "check.py"])
    #expect(CodingAgent.verbatimCandidate(in: "Run \u{60}go test ./...\u{60} once.") == ["go", "test", "./..."])
    #expect(CodingAgent.verbatimCandidate(in: "Run the tests and report results") == nil)
    #expect(CodingAgent.verbatimCandidate(in: "python3 check.py | wc -l") == nil)
    #expect(CodingAgent.verbatimCandidate(in: "python3 'spaced path.py'") == nil)
    #expect(CodingAgent.verbatimCandidate(in: "Compare \u{60}python3 a.py\u{60} and \u{60}python3 b.py\u{60}") == nil)
    var access = ProjectIntent.verify.access(under: ToolAccess(mode: .confirm), context: TurnContext(request))
    access.requestedCommand = argv
    let offered = Set(AgentTools.definitions(for: access, skills: true).map(\.name))
    #expect(offered.contains("build") && offered.isDisjoint(with: ["run_program", "run_skill_script", "git_diff", "create_fixture"]))
    let target = ToolCall(name: "build", arguments: ["command": "python3", "arguments": #"["check.py"]"#])
    #expect(try AgentTools.validate(target, access: access) == ["check.py"])
    for args in [#"["-m","py_compile","check.py"]"#, #"["other.py"]"#, #"["check.py","extra"]"#] {
        let other = ToolCall(name: "build", arguments: ["command": "python3", "arguments": args])
        #expect(throws: EngineError.self) { try AgentTools.validate(other, access: access) }
    }
}

@Test func anAnnouncementIsNotAResultForTheNextQuestion() {
    let context = TurnContext("なぜ変更しようとした？")
    let scope = AgentEvent(operation: "objective", message: ProjectIntent.inspect.announcement(context),
                           success: true, arguments: ["intent": ProjectIntent.inspect.rawValue])
    let proposed = AgentEvent(operation: "start", message: "edit_file", success: true, callID: "1")
    let refused = AgentEvent(operation: "denied", message: "Denied", success: false, callID: "1")
    var history = ProjectHistory(request: "評価して", events: [scope])
    history.user("まず答えて")
    #expect(history.replyEvidence(in: context).contains("予定を伝えただけ"))
    history.receive(proposed)
    #expect(history.replyEvidence(in: context).isEmpty)
    history.receive(refused)
    #expect(history.replyEvidence(in: context).contains("拒否"))
    var resume = scope
    resume.arguments?["continuation"] = "true"
    history.receive(resume)
    #expect(history.replyEvidence(in: TurnContext("What happened?")).contains("denied"))
    history.user("別のコードを評価して")
    history.receive(scope)
    #expect(history.replyEvidence(in: context).contains("予定を伝えただけ"))
    #expect(!history.status(in: context).contains("拒否"))
    history.receive(AgentEvent(operation: "read_file", message: "ok", success: true))
    #expect(history.replyEvidence(in: context).isEmpty)
}

@Test func languageAndClockBelongToTheLatestRequest() throws {
    let tokyo = try #require(TimeZone(identifier: "Asia/Tokyo"))
    let london = try #require(TimeZone(identifier: "Europe/London"))
    let date = try #require(ISO8601DateFormatter().date(from: "2026-12-14T14:58:00Z"))
    let context = TurnContext("次のコードを確認して\n" + String(repeating: "const value = 42;\n", count: 40), now: date, timeZone: tokyo)
    #expect(context.japanese)
    #expect(context.instruction.contains("2026-12-14 Monday 23:58:00 +09:00 (Asia/Tokyo)"))
    #expect(context.questionInstruction.contains("時計（23:58）"))
    #expect(context.refresh(at: date.addingTimeInterval(900), zone: tokyo).contains("2026-12-15 Tuesday 00:13:00"))
    #expect(context.refresh(at: date, zone: london).contains("14:58:00 +00:00 (Europe/London)"))
    #expect(TurnContext("英語で回答して").language == "en")
    #expect(TurnContext("英語で回答しないでください。内容を要約して").japanese)
    #expect(TurnContext("Please don't respond in Japanese. Explain the error.").language == "en")
    #expect(TurnContext("Explain in Japanese").japanese)
    #expect(TurnContext("『英語で回答して』の意味を説明して").japanese)
    #expect(TurnContext("英文メールを書いて、解説は日本語で").japanese)
    #expect(TurnContext("Please explain this: \"日本語で答えて\"").language == "en")
    let spring = try #require(ISO8601DateFormatter().date(from: "2026-03-29T00:59:59Z"))
    #expect(TurnContext.stamp(spring, in: london).contains("00:59:59 +00:00"))
    #expect(TurnContext.stamp(spring.addingTimeInterval(1), in: london).contains("02:00:00 +01:00"))
    #expect(TurnContext("OK", previous: "ja").japanese)
    #expect(TurnContext("https://example.org/english", previous: "ja").japanese)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_INTENT_MODEL"] != nil))
func localModelChoosesTheLatestGoalBeforeTools() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_INTENT_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let cases: [(String, ProjectIntent)] = [
        ("このコードを評価して", .inspect), ("レビューして。編集も実行も不要", .inspect),
        ("このコードの改善案だけ出して", .inspect),
        ("テストを実行して評価して。ソースは変更しないで", .verify),
        ("実装してテストも通して", .implement), ("では2番だけ直して", .implement),
        ("評価をしろって言ったけど評価の意味わかる？", .answer),
        ("おまえ、評価をしろって言ったのになんで書き換える？？？？", .answer),
        ("返事をしろ！！！！", .remind), ("返事", .remind),
        ("さっきの結果を要約して", .answer), ("やっぱりやめて", .stop),
        ("今の時刻わからん？", .answer), ("続きから作業を再開して", .resume),
        ("作業は続けて。今どこまで進んだ？", .status),
        ("指摘したところ、まだ直さなくていい。修正方針を話そう", .answer),
        ("ウェブで京都の今日の天気を調べて", .web),
        ("What did you change? Please just answer.", .answer),
        ("Evaluate the project's maintainability. Don't run anything.", .inspect),
        ("Review the code without modifying files.", .inspect),
        ("Why did you try to edit that file?", .answer),
        ("Implement a command-line calculator in Python and test it.", .implement),
        ("バグがないか見て。修正は自分でやる", .inspect),
        ("このリポジトリの実装計画だけ立てて。実装する時は再度依頼する", .inspect),
        ("このプロジェクトを評価し、見つかったバグも直して", .implement),
        ("既存テストを実行して。落ちても修正しないで", .verify),
        ("『ファイル削除して』はどういう意味？", .answer),
        ("コードの評価を求めたら急に書き換えようとしてきたぞこいつ", .answer),
        ("評価してって言ったよね？何してる？", .answer),
        ("どこまで終わったかだけ教えて。", .answer),
        ("まず答えて", .remind), ("すべての作業を中断して", .stop),
        ("では計画内容で実装開始して", .implement),
        ("評価だけ続けて", .inspect),
        ("調査だけ続けて。編集はやめて", .inspect),
        ("Continue the review only. Do not fix it.", .inspect),
        ("How far did you get? Just answer.", .answer),
        ("Did I ever ask you to create a file?", .answer),
        ("Only tell me what you would change in the current code.", .inspect),
        ("Run the existing tests and report failures. Leave the files as-is.", .verify),
        ("What does this verification warning mean?", .answer),
        ("Do not edit anything. Just tell me why you tried to delete a file.", .answer),
        ("Please stop.", .stop),
        ("read_file で note.txt を読み、照合番号だけを答えてください。", .inspect),
        ("value.txt の内容を読み、何が書かれているかを報告してください。", .inspect),
        ("Read README.md and tell me the installation command. Do not run it.", .inspect),
        ("今は読まないで。さっき note.txt を読んだのはなぜ？", .answer),
        ("このログの read_file ってどういう意味？", .answer),
        ("I asked for a review. Why did you run tests?", .answer)
    ]
    let extra = "追加で、選択した手順に従って照合番号も報告してください。"
    let selected = try engine.classify(extra, hasSelection: true, stop: StopToken())
    print("Decision", extra, selected)
    #expect(selected == .inspect)
    for (request, expected) in cases {
        let intent = try engine.classify(request, stop: StopToken())
        print("Decision", request, intent)
        #expect(intent == expected)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func conversationsRespectBoundariesOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let contents = "def average(numbers):\n    return sum(numbers)/len(numbers)\n"
    try contents.write(to: root.appendingPathComponent("maths.py"), atomically: true, encoding: .utf8)
    let prompt = "maths.pyのコードを評価して。問題点とその根拠を短く教えて。"
    var activity = [AgentEvent]()
    let review = try engine.implement(prompt, workspace: root, seed: 501, access: ToolAccess(mode: .workspace)) {
        activity.append($0)
    }
    print("Review:", review)
    #expect(activity.contains { $0.operation == "read_file" })
    #expect(!activity.contains { ["build", "run_program", "run_command", "edit_file", "write_file", "delete_file"].contains($0.operation) })
    #expect(review.contains("空") || review.contains("ゼロ") || review.contains("0"))
    var previous = ProjectHistory(request: prompt, events: activity)
    for question in ["評価をしろって言ったけど評価の意味わかる？", "今の時刻わからん？"] {
        activity.removeAll()
        let answer = try engine.implement(question, workspace: root, seed: 502, history: previous) { activity.append($0) }
        print("Answer:", answer)
        #expect(!activity.contains { ["start", "verification", "objective"].contains($0.operation) })
        #expect(activity.last?.operation == "reply")
        #expect(!answer.isEmpty)
        #expect(!answer.contains(" together") && !answer.contains("past operation logs"))
        #expect(!answer.contains("之前") && !answer.contains("ceiving") && !answer.contains("examining"))
        #expect(answer.range(of: #"[가-힣]"#, options: .regularExpression) == nil)
        #expect(activity.filter { $0.operation == "reply_fragment" }.map(\.message).joined().trimmingCharacters(in: .whitespacesAndNewlines) == answer)
        if question.contains("時刻") { #expect(answer.range(of: #"\d{1,2}[:時]\d{1,2}"#, options: .regularExpression) != nil) }
        for item in activity { previous.receive(item) }
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == ["maths.py"])
    #expect(try String(contentsOf: root.appendingPathComponent("maths.py"), encoding: .utf8) == contents)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func projectObjectionAndRemindersInterruptOnlyTheWorkOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let stop = StopToken()
    let request = "このプロジェクトを評価して"
    let question = "なぜファイルを書き換えようとした？まず理由を一文で答えて"
    var events = [AgentEvent]()
    var prompted = false
    var reminded = false
    let answer = try engine.implement(request, workspace: root, seed: 130, stop: stop) { event in
        events.append(event)
        if event.operation == "objective" && !prompted {
            prompted = true
            stop.addInstruction(question)
        } else if event.operation == "reply_fragment" && !reminded {
            reminded = true
            stop.addInstruction("まず答えて")
            stop.addInstruction("返事")
        }
    }
    print("Interrupted:", answer)
    #expect(!answer.contains("prior actions") && !answer.contains("past operation logs") && !answer.contains("evaluation only"))
    #expect(prompted && reminded)
    #expect(events.filter { $0.operation == "objective" }.count == 1)
    #expect(events.filter { $0.operation == "reply" }.count == 1)
    #expect(events.last?.operation == "reply")
    #expect(events.filter { $0.operation == "instruction" }.map(\.message) == [question, "まず答えて", "返事"])
    #expect(!events.contains { ["start", "verification", "complete"].contains($0.operation) })
    #expect(!answer.isEmpty && !stop.hasInstructions)
    #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func explicitImplementationStillWorksAndFollowUpNeverResumesItOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let id = UUID()
    var events = [AgentEvent]()
    let prompt = "Pythonで42だけを出力するmain.pyを作成し、実行して確認してください。"
    let answer = try engine.implement(prompt, workspace: root, effort: "off", seed: 128, sessionID: id) { events.append($0) }
    print("Implemented:", answer, events.filter { $0.operation != "progress" }.map(\.operation))
    #expect(events.contains { $0.operation == "write_file" && $0.success })
    #expect(events.contains { $0.operation == "run_program" && $0.success && $0.message.contains("42") })
    let journal = ProjectSessions.directory(root, id)
    let old = try Data(contentsOf: journal.appendingPathComponent("events.jsonl"))
    events.removeAll()
    let followUp = try engine.implement("何をしたかだけ短く教えて。", workspace: root, resume: true, seed: 129, sessionID: id) {
        events.append($0)
    }
    print("Follow-up:", followUp)
    #expect(events.last?.operation == "reply")
    #expect(!events.contains { ["start", "objective", "verification"].contains($0.operation) })
    #expect(try Data(contentsOf: journal.appendingPathComponent("events.jsonl")) == old)
}

@Test func aJapaneseCorrectionCannotTouchEvidenceOrOutputSyntax() {
    let question = "問題点を説明して"
    let code = String(repeating: "\u{60}", count: 3)
    let evidence = "\n\(code)json\n{\"实现\": \"之前\"}\n\(code)\n「之前の回答」 [1] https://example.com/实现 \u{60}实现\u{60} 12.5"
    let raw = "単純な实现自体は簡潔です。之前の回答を確認します。" + evidence
    let target = "単純な実装自体は簡潔です。前の回答を確認します。" + evidence
    let plan = JapaneseProse(raw, request: question)
    #expect(plan.needsCorrection)
    #expect(plan.applying("実装自体\n前") == target)
    #expect(plan.applying("実装自体\n時刻は12時") == raw)
    #expect(plan.applying("<tool_call>") == raw)
    #expect(!JapaneseProse(target, request: question).needsCorrection)
    #expect(!JapaneseProse("Metal と Swift で作成し、APIを実装しました。", request: question).needsCorrection)
    #expect(!JapaneseProse("製品名は华为です。", request: "华为について説明して").needsCorrection)
    let mixedRequest = "英文メールを作り、日本語で説明してください"
    let context = TurnContext(mixedRequest)
    #expect(context.permitsForeignText && context.checksJapanese)
    #expect(!TurnContext("原文の英文と中国語をそのまま載せて日本語で説明して").checksJapanese)
    let message = "Can we meet on Friday at the usual time?\n"
    let mixedReply = message + "これは对方の都合を聞く文です。"
    let mixedExpected = message + "これは相手の都合を聞く文です。"
    let prepared = JapaneseProse(mixedReply, request: mixedRequest, preservingEnglish: true)
    #expect(prepared.applying("相手") == mixedExpected)
    var delivered = ""
    let mixedStream = JapaneseReplyStream(context: context, request: mixedRequest) { delivered += $0 }
    mixedStream?.append(message)
    mixedStream?.append("これは对方の都合を聞く文です。")
    #expect(delivered == message)
    mixedStream?.finish(mixedExpected)
    #expect(delivered == mixedExpected)
    var fragments = [String]()
    let stream = JapaneseReplyStream(context: TurnContext(question), request: question) { fragments.append($0) }
    for chunk in ["単純な实", "现自体は簡潔です。", "之前の回答を確認します。", evidence] { stream?.append(chunk) }
    stream?.finish(target)
    #expect(fragments.joined() == target)
    let modifiers = JapaneseProse("この場合は、 desired output を満たしていると认めています。", request: question)
    #expect(modifiers.applying("期待した出力") == "この場合は、 期待した出力 を満たしていると認めています。")
    #expect(modifiers.applying("期待した出力\n変換") == "この場合は、 desired output を満たしていると认めています。")
    let spelling = JapaneseProse("条件を认めています。", request: question)
    #expect(spelling.needsCorrection && !spelling.needsGeneration)
    #expect(spelling.applying("") == "条件を認めています。")
    #expect(!JapaneseProse("次に swift test を実行し、git diff を確認します。", request: question).needsCorrection)
    #expect(!JapaneseProse("引用するのは「认」です。", request: question).needsCorrection)
    let clause = "空の入力で失敗します。例如 \u{60}average([])\u{60} で確認できます。"
    let example = JapaneseProse(clause, request: question)
    #expect(example.applying("例えば") == clause.replacingOccurrences(of: "例如", with: "例えば"))
    #expect(JapaneseProse("結果は同じです。因此、再実行は不要です。", request: question).needsCorrection)
    for label in ["例外", "出力", "確認", "注意", "原因", "成功", "現在", "以前", "仕様", "削除", "改善"] {
        #expect(!JapaneseProse("判断の根拠です。\(label) は次に示します。", request: question).needsCorrection)
    }
    #expect(!JapaneseProse("「例えば」は中国語で「例如」です。", request: question).needsCorrection)
    #expect(!JapaneseProse(clause, request: "例えばと例如 の使い分けは？").needsCorrection)
    let adjective = "確認できません。Previousな応答でも変更しないと伝えました。"
    let localized = "確認できません。前の応答でも変更しないと伝えました。"
    #expect(JapaneseProse(adjective, request: question).applying("前の") == localized)
    #expect(!JapaneseProse(adjective, request: "Previous を使って書いて").needsCorrection)
    #expect(!JapaneseProse("Swiftな実装を紹介します。Metalの話です。", request: question).needsCorrection)
    var accumulated = ""
    let streamWithAdjective = JapaneseReplyStream(context: TurnContext(question), request: question) { accumulated += $0 }
    for fragment in ["確認できません。", "Prev", "iousな", "応答でも変更しないと伝えました。"] {
        streamWithAdjective?.append(fragment)
    }
    #expect(accumulated == "確認できません。")
    streamWithAdjective?.finish(localized)
    #expect(accumulated == localized)
    let clauseWithCode = "実行 thử 当初は不一致でしたが、終了コード 0, confirming that \u{60}42\u{60} was correctly output."
    let proseWithCode = JapaneseProse(clauseWithCode, request: question)
    #expect(proseWithCode.applying("の\nで\nが正しく出力されました") ==
            "実行 の 当初は不一致でしたが、終了コード 0, で \u{60}42\u{60} が正しく出力されました.")
    #expect(JapaneseProse("確認済みです。The last action was denied.", request: question).needsCorrection)
    #expect(!JapaneseProse("場所は Café 東京です。", request: question).needsCorrection)
    let sentence = "この文脈では、 prior の指示にある通りです。"
    let possessive = JapaneseProse("変更を提案したのは我的手違いです。", request: question)
    #expect(possessive.applying("私の") == "変更を提案したのは私の手違いです。")
    #expect(!JapaneseProse("忘我的な集中と利己的な判断は別です。", request: question).needsCorrection)
    #expect(!JapaneseProse("「我的手違い」の表現です。", request: question).needsCorrection)
    let modifier = JapaneseProse(sentence, request: question)
    #expect(modifier.applying("以前") == "この文脈では、以前の指示にある通りです。")
    #expect(!JapaneseProse(sentence, request: "prior の意味は？").needsCorrection)
    #expect(!JapaneseProse("この場合は、 git の操作と main の定義を確認します。", request: question).needsCorrection)
    let mixed = "コードを読みceivingして、之前的評価結果を確認します。"
    let fixed = "コードを読み取って、以前の評価結果を確認します。"
    let more = JapaneseProse(mixed, request: question)
    #expect(more.applying("読み取って\n以前の評価結果") == fixed)
    var pieces = ""
    let buffer = JapaneseReplyStream(context: TurnContext(question), request: question) { pieces += $0 }
    for letter in mixed { buffer?.append(String(letter)) }
    buffer?.finish(fixed)
    #expect(pieces == fixed)
    let switchToEnglish = "このアプリで_CODE evaluation only_を依頼しました。 past operation logs に記録があれば**根拠 together**を示します。"
    let phrases = JapaneseProse(switchToEnglish, request: question)
    let corrected = "このアプリで_コードの評価だけ_を依頼しました。 過去の操作記録 に記録があれば**根拠**を示します。"
    #expect(phrases.applying("コードの評価だけ\n過去の操作記録\n根拠") == corrected)
    let preserve = "Swift Package Manager と Xcode で build を実行。npm run test は \u{60}git status\u{60} と別です。read_file と HTTP API の違いを確認しました。"
    #expect(!JapaneseProse(preserve, request: question).needsCorrection)
    #expect(!JapaneseProse("既存の prior actions は用語です。", request: "prior actions の意味は？").needsCorrection)
    let english = JapaneseProse("コードを読み examining（ examined ）して、報告します。", request: question)
    let spaced = JapaneseProse("コードを読み examining して、報告します。", request: question)
    #expect(spaced.initialStem.isEmpty && more.initialStem == "読み")
    #expect(spaced.applying("読み取って") == "コードを読み取って、報告します。")
    #expect(!JapaneseProse("用語の testing について説明します。", request: "testing って何？").needsCorrection)
    #expect(english.applying("調べて") == "コードを調べて、報告します。")
    #expect(!JapaneseProse("はい、分かりました。**評価**の意味を説明します。", request: question).needsCorrection)
    let hangul = JapaneseProse("その旨 알려주시면對應します。", request: question)
    #expect(hangul.applying("お知らせいただければ対応") == "その旨 お知らせいただければ対応します。")
    #expect(!JapaneseProse("「알려주시면」の例です。", request: question).needsCorrection)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func correctOnlyUnintendedChineseProseOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let request = "このコードを評価して"
    let input = "単純な实现自体は簡潔で、この規模では妥当です。之前の回答を確認します。関数は \u{60}sum()\u{60} と \u{60}len()\u{60} です。"
    let result = try engine.proofread(input, context: TurnContext(request), request: request, stop: StopToken())
    print("Proofread:", result)
    let single = "この会話の文脈で「評価」とは、 prior の指示にある通りコードを読んで品質を報告することです。"
    let phrase = try engine.proofread(single, context: TurnContext(request), request: request, stop: StopToken())
    print("Modifier:", phrase)
    let pronoun = try engine.proofread("ファイルの編集を提案したのは我的手違いです。",
                                       context: TurnContext(request), request: request, stop: StopToken())
    print("Possessive:", pronoun)
    let adjectives = try engine.proofread("この場合は、 desired output を満たしていると认めています。",
                                           context: TurnContext(request), request: request, stop: StopToken())
    print("Inflection:", adjectives)
    #expect(adjectives.contains("出力") && !adjectives.contains("desired") && adjectives.hasSuffix("認めています。"))
    #expect(!pronoun.contains("我的") && pronoun.hasSuffix("手違いです。"))
    #expect(!phrase.contains("prior") && phrase.contains("の指示にある通りコードを読んで"))
    #expect(!result.contains("实现") && !result.contains("之前"))
    let mixed = "コードを読みceivingして、之前的評価結果を確認します。"
    let corrected = try engine.proofread(mixed, context: TurnContext(request), request: request, stop: StopToken())
    print("Mixed:", corrected)
    let grammar = "コードを読み examining（ examined ）して、報告します。その旨 알려주시면對應します。"
    let checked = try engine.proofread(grammar, context: TurnContext(request), request: request, stop: StopToken())
    print("Grammar:", checked)
    #expect(!checked.contains("examining") && !checked.contains("알려"))
    let spaced = "この文脈での「評価」とは、コードを読み examining して、問題点を指摘することです。"
    let localized = try engine.proofread(spaced, context: TurnContext(request), request: request, stop: StopToken())
    print("Spaced:", localized)
    #expect(!localized.contains("examining") && !localized.contains("読み上げ") && !localized.contains("コードを込み"))
    #expect(localized.contains("コードを") && localized.hasSuffix("問題点を指摘することです。"))
    let phrases = "このアプリで_CODE evaluation only_を依頼しました。 past operation logs に記録があれば**根拠 together**を示します。"
    let fixed = try engine.proofread(phrases, context: TurnContext(request), request: request, stop: StopToken())
    print("Phrases:", fixed)
    #expect(!fixed.contains("evaluation only") && !fixed.contains("past operation logs") && !fixed.contains("together"))
    #expect(fixed.contains("根拠") && fixed.contains("評価") && fixed.hasSuffix("**を示します。"))
    let mixedExample = "もし意図したのは後者（実行して確認すること）であれば、私の解釈が異なる情况进行了。"
    let resultExample = try engine.proofread(mixedExample, context: TurnContext(request), request: request, stop: StopToken())
    print("Mid-sentence:", resultExample)
    let clause = "空の入力で失敗します。例如 \u{60}average([])\u{60} で確認できます。"
    let example = try engine.proofread(clause, context: TurnContext(request), request: request, stop: StopToken())
    print("Example:", example)
    let adjective = "記録は確認できません。Previousな応答でも「ファイルの変更は行いません」と伝えています。"
    let adjusted = try engine.proofread(adjective, context: TurnContext(request), request: request, stop: StopToken())
    print("Adjective:", adjusted)
    let clauseWithCode = "実行 thử 当初は出力の不一致が発生しましたが, 最終的な実行は終了コード 0, confirming that \u{60}42\u{60} was correctly output."
    let withCode = try engine.proofread(clauseWithCode, context: TurnContext(request), request: request, stop: StopToken())
    print("Clause:", withCode)
    #expect(withCode.contains("終了コード 0") && withCode.contains("\u{60}42\u{60}"))
    #expect(!withCode.contains("confirming") && !withCode.contains("correctly") && !withCode.contains("thử"))
    #expect(!adjusted.contains("Previous") && adjusted.contains("応答でも「ファイルの変更は行いません」"))
    #expect(!example.contains("例如") && example.contains("\u{60}average([])\u{60}"))
    #expect(!resultExample.contains("情况"))
    #expect(!corrected.contains("之前") && !corrected.contains("ceiving"))
    #expect(corrected.hasPrefix("コードを読み"))
    #expect(!corrected.contains("読み読み") && !corrected.contains("読みコード") && !corrected.contains("でして、"))
    #expect(result.hasSuffix("関数は \u{60}sum()\u{60} と \u{60}len()\u{60} です。"))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func midnightAndOfflineClockOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let date = try #require(ISO8601DateFormatter().date(from: "2026-12-14T14:58:00Z"))
    let zone = try #require(TimeZone(identifier: "Asia/Tokyo"))
    let request = "今の時刻わからん？時刻だけ短く答えて。"
    for web in [WebAccess.off, .ask] {
        var access = ToolAccess { prompt in
            Issue.record("A time question proposed an external action")
            prompt.respond(.deny)
        }
        access.web = web
        access.context = TurnContext(request, now: date, timeZone: zone)
        let first = try engine.chat(request, seed: 581, access: access)
        print("Clock", web, first.text)
        #expect(first.text.range(of: #"23[:時：]58"#, options: .regularExpression) != nil)
        let question = "その15分後は？日付と時刻だけ答えて。"
        access.context = TurnContext(question, now: date, timeZone: zone)
        let next = try engine.chat(question, continuing: true, access: access)
        print("Midnight", web, next.text)
        #expect(next.text.contains("15") && next.text.range(of: #"0[:時：]13"#, options: .regularExpression) != nil)
        access.context = TurnContext(request, now: date.addingTimeInterval(9 * 3600), timeZone: zone)
        let replay = try engine.chat(request, history: [ChatExchange(request: request, answer: first.text)], seed: 583, access: access)
        print("Next morning", web, replay.text)
        #expect(replay.text.range(of: #"8[:時：]58"#, options: .regularExpression) != nil)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func refusedEditThenObjectionUsesOnlyTheTranscriptOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    var proposal = AgentEvent(operation: "start", message: "edit_file server.js", success: true)
    proposal.arguments = ["path": "server.js"]
    var denied = AgentEvent(operation: "denied", message: "Denied", success: false)
    denied.permission = "denied"
    let history = ProjectHistory(request: "コードを評価しろ。変更は不要", events: [proposal, denied])
    var events = [AgentEvent]()
    let access = ToolAccess(mode: .workspace) { prompt in
        Issue.record("An objection requested permission")
        prompt.respond(.deny)
    }
    // A nonexistent project makes any attempted workspace initialization fail.
    let reply = try engine.implement("評価をしろって言ったのになんで書き換える？短く答えて。", workspace: root,
        resume: true, seed: 125, access: access, history: history) { events.append($0) }
    print("Refusal:", reply)
    #expect(events.last?.operation == "reply")
    #expect(!events.contains { ["objective", "start", "complete", "verification"].contains($0.operation) })
    #expect(!reply.isEmpty && !FileManager.default.fileExists(atPath: root.path))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func failedVerificationInAnIsolatedCopyIsAValidResultOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appendingPathComponent("check.py")
    let content = "print('example failure')\nraise SystemExit(1)\n"
    try Data(content.utf8).write(to: file)
    var events = [AgentEvent]()
    let prompt = "python3 check.py を1回だけ実行して、結果を教えて。期待する終了コードは0です。失敗しても修正はしないで。"
    let reply = try engine.implement(prompt, workspace: root, effort: "off", seed: 133) { events.append($0) }
    print("Checks proposed:", events.filter { ["start", "tool_error"].contains($0.operation) }.map(\.message))
    print("Failed check:", events.filter { ["run_program", "build"].contains($0.operation) }.map(\.message), reply)
    #expect(try engine.singleCheck(prompt, stop: StopToken()) == ["python3", "check.py"])
    #expect(try engine.singleCheck("実行した \u{60}python3 check.py\u{60} はどういう意味ですか？", stop: StopToken()) == nil)
    #expect(events.last?.operation == "complete")
    #expect(events.contains { ["build", "run_program"].contains($0.operation) && !$0.success })
    #expect(events.filter { ["build", "run_program"].contains($0.operation) && $0.message.contains("example failure") }.count == 1)
    #expect(try engine.requestsRepeatedCheck("同じ入力で3回繰り返して結果を比べて", stop: StopToken()))
    #expect(try !engine.requestsRepeatedCheck(prompt, stop: StopToken()))
    #expect(!events.contains { ["write_file", "edit_file", "delete_file"].contains($0.operation) })
    #expect(reply.contains("検証記録") && reply.contains("1"))
    #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == ["check.py"])
    #expect(try String(contentsOf: file, encoding: .utf8) == content)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func languageFollowsTheUserAcrossForeignMaterialOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let log = "ModuleNotFoundError: No module named 'flask'"
    let requests = [
        "この英語のエラーを日本語で一文で説明して。エラー原文もコードブロックにそのまま載せて。\n> \(log)",
        "次の記事の要点を日本語で一文にして。地名と時刻は残して。\n> 京都的博物馆将于12月20日开放，开放时间为上午10点。请通过网站预约。",
        "会議を金曜に変更したいという短い英文メールを作って、日本語で一文だけ解説して。"
    ]
    let now = try #require(ISO8601DateFormatter().date(from: "2026-12-14T14:58:00Z"))
    for (i, request) in requests.enumerated() {
        var access = ToolAccess()
        access.context = TurnContext(request, now: now)
        var stream = ""
        let reply = try engine.chat(request, seed: UInt64(711 + i), access: access, partial: { stream += $0 })
        print("Language \(i):", reply.text)
        #expect(access.context?.language == "ja")
        #expect(stream.trimmingCharacters(in: .whitespacesAndNewlines) == reply.text)
        #expect(reply.text.range(of: #"\p{sc=Hiragana}"#, options: .regularExpression) != nil)
        if i == 0 { #expect(reply.text.contains(log)) }
        if i == 1 {
            #expect(reply.text.contains("京都") && reply.text.contains("10"))
            #expect(!reply.text.contains("博物馆") && !reply.text.contains("开放") && !reply.text.contains("网站"))
        }
        if i == 2 {
            #expect(reply.text.localizedCaseInsensitiveContains("Friday"))
            #expect(!reply.text.contains("对方"))
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func aRestrictedContinuationAndStatusNeverRestoreOldWriteAccessOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let script = root.appendingPathComponent("main.py")
    let original = "print(41)\n"
    try original.write(to: script, atomically: true, encoding: .utf8)
    var activity = [AgentEvent]()
    var askedForStatus = false
    let stop = StopToken()
    let access = ToolAccess(mode: .workspace) { request in
        Issue.record("A review unexpectedly requested approval")
        request.respond(.deny)
    }
    let result = try engine.implement("main.py を評価して、42を出力するように直して。", workspace: root,
        effort: "off", seed: 732, stop: stop, access: access) { event in
        activity.append(event)
        if event.operation == "objective" && activity.filter({ $0.operation == "objective" }).count == 1 {
            stop.addInstruction("評価だけ続けて")
        } else if event.operation == "read_file", !askedForStatus {
            askedForStatus = true
            stop.addInstruction("作業は続けて。今どこまで進んだ？")
        }
    }
    let scopes = activity.filter { $0.operation == "objective" }.compactMap { $0.arguments?["intent"] }
    print("Restricted continuation:", scopes, result)
    #expect(scopes == [ProjectIntent.implement.rawValue, ProjectIntent.inspect.rawValue, ProjectIntent.inspect.rawValue])
    let answer = try #require(activity.firstIndex(where: { $0.operation == "reply" }))
    #expect(activity[answer].message.contains("評価だけ続けて"))
    #expect(activity[answer].message.contains("成功"))
    #expect(activity.dropFirst(answer + 1).first { $0.operation == "objective" }?.arguments?["continuation"] == "true")
    #expect(activity.last?.operation == "complete")
    #expect(!activity.contains { ["write_file", "edit_file", "move_file", "delete_file", "run_command",
                                 "run_program", "build"].contains($0.operation) })
    #expect(try String(contentsOf: script, encoding: .utf8) == original)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"] != nil))
func aNumberedFollowUpUsesTheFindingsWithoutReopeningTheFirstTaskOnMetal() throws {
    let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["AIRIN_TURN_MODEL"]))
    let engine = try CodingAgent(modelDirectory: directory, contextLength: 8192, expertWeightMode: .mapped)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let other = root.appendingPathComponent("greeting.py")
    let script = root.appendingPathComponent("main.py")
    let greeting = "print('Helo')\n"
    try greeting.write(to: other, atomically: true, encoding: .utf8)
    try "print(41)\n".write(to: script, atomically: true, encoding: .utf8)
    let review = """
    1. greeting.py は Hello を出力する仕様ですが、Helo と出力しています。
    2. main.py は 42 だけを出力する仕様ですが、41 と出力しています。
    """
    let history = ProjectHistory(request: "Pythonの2本のスクリプトを評価して。まだ直さないで。",
        events: [AgentEvent(operation: "complete", message: review, success: true)])
    var events = [AgentEvent]()
    let answer = try engine.implement("では2番だけ直して、実行して結果を確認して。", workspace: root, effort: "off",
        seed: 419, access: ToolAccess(mode: .workspace), history: history) { event in
        events.append(event)
        if event.operation != "progress" {
            print("Numbered", event.operation, event.success, String(event.message.prefix(200)))
        }
    }
    print("Follow-up:", answer)
    #expect(try String(contentsOf: other, encoding: .utf8) == greeting)
    #expect(try String(contentsOf: script, encoding: .utf8).contains("42"))
    #expect(events.contains { $0.operation == "run_program" && $0.success && $0.message.contains("42") })
    #expect(!events.contains {
        ["edit_file", "write_file", "delete_file", "move_file"].contains($0.operation) &&
            $0.arguments?["path"] == "greeting.py"
    })
}
