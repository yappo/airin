import Foundation
import SwiftUI
import Testing
import QwenEngine
@testable import AgentDesktop

private actor TestWorker: Worker {
    var jobs = [Job]()
    var waitForStop = false
    var answerOnly = false

    func answerWithoutWorkspace() { answerOnly = true }

    func pause() { waitForStop = true }

    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws {
        jobs.append(job)
        if waitForStop {
            while !stop.isCancelled { try await Task.sleep(for: .milliseconds(1)) }
            waitForStop = false
            throw CancellationError()
        }
        switch job.kind {
        case .chat:
            updates.yield(.fragment("回答"))
            updates.yield(.answer("回答：" + job.request, speed: 42))
        case let .project(_, resume):
            if resume && !job.request.isEmpty {
                updates.yield(.event(AgentEvent(operation: "instruction", message: job.request, success: true)))
            }
            if answerOnly {
                updates.yield(.event(AgentEvent(operation: "replying", message: "", success: true)))
                updates.yield(.event(AgentEvent(operation: "reply_fragment", message: "編集", success: true)))
                var reply = AgentEvent(operation: "reply", message: "編集は実行されていません。", success: true)
                reply.arguments = ["language": "ja"]
                updates.yield(.event(reply))
            } else {
                updates.yield(.event(AgentEvent(operation: "complete", message: "検証完了", success: true)))
            }
        }
    }
}

@MainActor
private func sessionWithModel(worker: TestWorker, dialogue: URL? = nil) -> Session {
    let defaults = UserDefaults(suiteName: UUID().uuidString)!
    let session = Session(defaults: defaults, worker: worker, dialogueFolder: dialogue)
    var settings = session.settings
    settings.directory = FileManager.default.temporaryDirectory
    session.configure(settings)
    return session
}

@MainActor
private func waitForCompletion(_ session: Session) async throws {
    for _ in 0..<500 where session.busy { try await Task.sleep(for: .milliseconds(2)) }
    try #require(!session.busy)
}

@Test @MainActor func composerShowsReadingAndGenerationRates() async throws {
    let session = sessionWithModel(worker: TestWorker())
    let page = session.selection
    page.language = "ja"
    page.started = Date()
    var sample = InferenceSnapshot()
    sample.promptLength = 1284
    sample.promptPosition = 64
    sample.generatedTokens = 127
    page.updateProgress(sample)
    #expect(session.progress.contains("64 / 1284") && !session.progress.contains("tok/s"))
    sample.promptPosition = 128
    sample.inputTokens = 64
    sample.prefillSeconds = 0.5
    page.updateProgress(sample)
    #expect(session.progress == "読み込み中　128 / 1284 トークン (128.0 tok/s)")
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "reading-speed",
                      size: .init(width: 410, height: 525))
    sample.phase = .answer
    sample.generatedTokens = 128
    sample.decodeSeconds = 4
    page.updateProgress(sample)
    #expect(session.progress == "出力中　1 トークン (32.0 tok/s)")
    page.updateProgress("Generating 256 tokens (32.3 tok/s)")
    #expect(session.progress == "出力中　256 トークン (32.3 tok/s)")
    try await preview(WorkspaceView(session: session, review: .constant(nil)), "generation-speed",
                      size: .init(width: 720, height: 525))
    page.updateProgress("Reading 192 / 1284 tokens (127.6 tok/s)")
    #expect(session.progress == "読み込み中　192 / 1284 トークン (127.6 tok/s)")
    page.updateProgress("公開ページを読んでいます")
    #expect(session.progress == "公開ページを読んでいます")
    page.language = "en"
    page.updateProgress("Reading 0 / 512 tokens")
    #expect(session.progress == "Reading 0 / 512 tokens")
    page.updateProgress(sample)
    #expect(session.progress == "Generating 1 token (32.0 tok/s)")
}

@Test @MainActor func draftFollowsFolderAndDiscussion() async throws {
    let first = try testDirectory(), second = try testDirectory()
    defer {
        try? FileManager.default.removeItem(at: first)
        try? FileManager.default.removeItem(at: second)
    }
    let session = sessionWithModel(worker: TestWorker())
    session.draft = "選択前の依頼"
    #expect(!session.canSend)
    await session.openWorkspace(first, carryDraft: true)
    #expect(session.draft == "選択前の依頼")
    #expect(session.canSend)
    session.newChat()
    let original = try #require(session.chat)
    #expect(session.draft.isEmpty)
    session.draft = "相談を下書き"
    await session.openWorkspace(second)
    #expect(session.draft.isEmpty)
    session.draft = "別のフォルダ"
    await session.openWorkspace(first)
    #expect(session.draft == "選択前の依頼")
    session.selectChat(original)
    #expect(session.draft == "相談を下書き")
    session.newProject()
    #expect(session.draft.isEmpty)
    #expect(session.recent == [first, second])
}

@Test @MainActor func switchingChatsKeepsOnlyTheRightCompletedExchanges() async throws {
    let worker = TestWorker()
    let session = sessionWithModel(worker: worker)
    session.newChat()
    let first = try #require(session.chat)
    session.draft = "予約は木曜"
    session.send()
    try await waitForCompletion(session)
    #expect(first.partial.isEmpty)
    #expect(first.lastSpeed == 42)
    session.newChat()
    session.draft = "金曜"
    session.send()
    try await waitForCompletion(session)
    session.selectChat(first)
    session.draft = "何曜日？"
    session.send()
    try await waitForCompletion(session)
    let jobs = await worker.jobs
    guard case let .chat(id, history) = jobs.last?.kind else { Issue.record("相談の依頼がありません"); return }
    #expect(id == first.id)
    #expect(history.map(\.request) == ["予約は木曜"])
    #expect(history.map(\.answer) == ["回答：予約は木曜"])
    #expect(first.exchanges.count == 2)
}

@Test @MainActor func cancellingRestoresUnacknowledgedInstructionsWithoutOverwritingDraft() async throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let worker = TestWorker()
    await worker.pause()
    let session = sessionWithModel(worker: worker)
    await session.openWorkspace(dir)
    session.draft = "最初の依頼"
    session.send()
    #expect(session.running)
    session.draft = "追加指示"
    session.send()
    #expect(session.pending == ["追加指示"])
    session.newChat()
    let other = try #require(session.chat)
    session.draft = "別の下書き"
    #expect(!session.canSend && session.elsewhere && !session.running)
    session.stop()
    #expect(session.busy)
    session.showActive()
    #expect(session.chat == nil && session.running)
    session.draft = "編集中"
    session.stop()
    #expect(!session.canSend)
    try await waitForCompletion(session)
    #expect(session.draft == "最初の依頼\n\n追加指示\n\n編集中")
    #expect(session.notice == "停止しました。未処理の依頼を入力欄に戻しました。")
    #expect(other.draft == "別の下書き")
    #expect(session.pending.isEmpty)
    #expect(!session.project.canResume)
    #expect(session.error == nil)
}

@Test @MainActor func modelSettingsRememberAnAvailableFolderAndGenerationOptions() async throws {
    let suite = UUID().uuidString
    let defaults = try #require(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    let session = Session(defaults: defaults)
    var settings = session.settings
    #expect(settings.weightMode == .mapped)
    #expect(settings.contextLength == 32768)
    #expect(settings.generation == .verified)
    #expect(settings.directory == nil)
    await session.launch(["Airin"], environment: [:])
    #expect(session.showSettings)
    let setup = ModelSetup(settings: session.settings)
    #expect(setup.manifest?.totalBytes == 35_221_034_500)
    #expect(setup.downloadSize == "35.2 GB")
    try await preview(ModelSettingsView(session: session).background(.background), "model-settings",
                      size: .init(width: 520, height: 510))
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let config = directory.appendingPathComponent("config.json")
    try Data("{}".utf8).write(to: config)
    settings.directory = directory
    session.configure(settings)
    settings.contextLength = 65536
    settings.weightMode = .selected
    session.configure(settings)
    var restored = ModelSettings(defaults: defaults)
    #expect(restored.directory?.path == directory.path)
    try FileManager.default.removeItem(at: config)
    #expect(ModelSettings(defaults: defaults).directory == nil)
    #expect(restored.weightMode == .selected)
    #expect(restored.contextLength == 65536)
    #expect(restored.generation == .standard)
    try restored.apply(["QWEN_EXPERT_WEIGHTS": "hybrid"])
    #expect(restored.contextLength == 32768)
    try restored.apply(["QWEN_EXPERT_WEIGHTS": "mapped"])
    #expect(restored.generation == .verified)
}

@Test @MainActor func openSavedWorkspaceAndResumeWithOneInstruction() async throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let state = SessionFiles(directory: dir).state
    try FileManager.default.createDirectory(at: state, withIntermediateDirectories: false)
    try Data("最初の依頼".utf8).write(to: state.appendingPathComponent("request.txt"))
    let worker = TestWorker()
    let session = sessionWithModel(worker: worker)
    await session.launch(["App", "--workspace", dir.path], environment: [:])
    #expect(session.sendTitle == "Resume")
    #expect(session.canSend)
    session.draft = "もう一つ"
    session.send()
    try await waitForCompletion(session)
    #expect(session.pending.isEmpty)
    #expect(session.draft.isEmpty)
    #expect(session.project.completed)
    #expect(!session.canSend)
    #expect(session.project.activities.map(\.operation) == ["instruction", "complete"])
}

@Test @MainActor func savedProjectDialogueStaysOnThisMacAndCannotResumeOldWork() async throws {
    let dir = try testDirectory(), local = try testDirectory()
    defer {
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.removeItem(at: local)
    }
    let id = UUID()
    for sessionID in [nil, id] {
        let state = SessionFiles(directory: dir, sessionID: sessionID).state
        try FileManager.default.createDirectory(at: state, withIntermediateDirectories: true)
        try Data("同じ最初の依頼".utf8).write(to: state.appendingPathComponent("request.txt"))
    }
    let launch = ["App", "--workspace", dir.path, "--session", id.uuidString]
    let worker = TestWorker()
    await worker.answerWithoutWorkspace()
    let first = sessionWithModel(worker: worker, dialogue: local)
    await first.launch(launch, environment: [:])
    let question = "なぜ書き換えようとしたの？"
    first.draft = question
    first.send()
    try await waitForCompletion(first)
    #expect(first.project.activities.map(\.operation) == ["instruction", "reply"])
    #expect(!first.canSend && first.pending.isEmpty)
    let reopened = sessionWithModel(worker: worker, dialogue: local)
    await reopened.launch(launch, environment: [:])
    #expect(reopened.project.activities.map { $0.result?.message } == [question, "編集は実行されていません。"])
    #expect(!reopened.canSend)
    #expect(reopened.interaction == nil && reopened.selection.language == "ja")
    let other = sessionWithModel(worker: worker, dialogue: local)
    await other.launch(["App", "--workspace", dir.path], environment: [:])
    #expect(other.project.activities.isEmpty)
    #expect(other.canSend)
    let state = SessionFiles(directory: dir, sessionID: id).state
    #expect(try FileManager.default.contentsOfDirectory(atPath: state.path) == ["request.txt"])
    #expect(try FileManager.default.contentsOfDirectory(atPath: local.path).count == 1)
    #expect(await worker.jobs.count == 1)
}

@Test @MainActor func temporaryAndExternalMessagesAreNotSavedInProjectDialogue() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let page = SessionPage(workspace: dir)
    page.hasJournal = true
    page.dialogue = ProjectDialogue(folder: dir, project: dir, sessionID: nil, firstRequest: "First")
    var answer = AgentEvent(operation: "reply", message: "test", success: true)
    page.toolMode = .readOnly
    page.remember([answer])
    page.toolMode = .standard
    answer.arguments = ["web": "true"]
    page.remember([answer, AgentEvent(operation: "start", message: "private", success: true)])
    #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
}

@Test @MainActor func aRedirectedLocalConversationCannotSupplyHistoryOrReceiveReplies() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let local = dir.appendingPathComponent("conversations", isDirectory: true)
    let other = dir.appendingPathComponent("other", isDirectory: true)
    try FileManager.default.createDirectory(at: other, withIntermediateDirectories: false)
    try FileManager.default.createSymbolicLink(at: local, withDestinationURL: other)
    var dialogue = ProjectDialogue(folder: local, project: dir, sessionID: nil, firstRequest: "First")
    var record = ProjectRecord()
    #expect(throws: (any Error).self) { try dialogue.restore(in: &record) }
    var event = AgentEvent(operation: "reply", message: "test", success: true)
    event.timestamp = 1
    #expect(throws: (any Error).self) { try dialogue.store([event]) }
    #expect(try FileManager.default.contentsOfDirectory(atPath: other.path).isEmpty)
}

private func addTestSkill(to root: URL, name: String = "quality", text: String = "abc") throws {
    let folder = root.appendingPathComponent(".agents/skills/" + name)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try Data("---\nname: \(name)\ndescription: 検査します\n---\n\(text)".utf8)
        .write(to: folder.appendingPathComponent("SKILL.md"))
}

@Test @MainActor func guidanceDraftBelongsToItsFolderAndBypassesDiscussion() async throws {
    let first = try testDirectory(), second = try testDirectory()
    defer {
        try? FileManager.default.removeItem(at: first)
        try? FileManager.default.removeItem(at: second)
    }
    try addTestSkill(to: first)
    try addTestSkill(to: second, text: "別の手順")
    try Data("この指示を適用する".utf8).write(to: first.appendingPathComponent("AGENTS.md"))
    let worker = TestWorker()
    let session = sessionWithModel(worker: worker)
    await session.openWorkspace(first)
    #expect(session.guidanceMode == .workspace)
    #expect(session.overview?.instructions.map(\.id) == ["./AGENTS.md"])
    let skill = try #require(session.overview?.skills.first)
    session.draft = "動作を確認"
    session.selectSkill(skill)
    session.selectSkill(skill)
    #expect(session.selectedSkills == [skill])
    await session.newSession(in: first)
    #expect(session.selectedSkills.isEmpty && session.guidanceMode == .workspace && session.draft.isEmpty)
    await session.selectGuidance(.off)
    await session.openWorkspace(first)
    #expect(session.selectedSkills == [skill] && session.guidanceMode == .workspace && session.draft == "動作を確認")
    session.newChat()
    #expect(session.selectedSkills.isEmpty && session.overview == nil && session.guidanceMode == .off)
    session.draft = "相談"
    session.send()
    try await waitForCompletion(session)
    await session.openWorkspace(second)
    #expect(session.selectedSkills.isEmpty)
    await session.selectGuidance(.off)
    #expect(session.overview?.skills.isEmpty == true)
    await session.openWorkspace(first)
    #expect(session.selectedSkills == [skill])
    session.selectMode(.readOnly)
    session.send()
    try await waitForCompletion(session)
    let jobs = await worker.jobs
    #expect(jobs[0].guidance.skills.isEmpty && jobs[0].guidance.mode == .off)
    #expect(jobs[1].request == "動作を確認")
    #expect(jobs[1].guidance.skills == [skill.id])
    #expect(jobs[1].guidance.expectedRevisions == [skill.id: skill.revision])
    #expect(session.selectedSkills.isEmpty)
    await session.openWorkspace(second)
    #expect(session.guidanceMode == .off)
}

@Test @MainActor func pendingSkillChoicesSurviveStopAndDiscoveryChanges() async throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    try addTestSkill(to: dir)
    let worker = TestWorker()
    await worker.pause()
    let session = sessionWithModel(worker: worker)
    await session.openWorkspace(dir)
    let skill = try #require(session.overview?.skills.first)
    session.draft = "最初の依頼"
    session.send()
    session.selectSkill(skill)
    session.draft = "この方法で確認"
    session.send()
    #expect(session.selectedSkills.isEmpty)
    session.stop()
    try await waitForCompletion(session)
    #expect(session.selectedSkills == [skill])
    try addTestSkill(to: dir, text: "新しい指示")
    await session.refreshGuidance()
    let changed = try #require(session.overview?.skills.first)
    #expect(changed.revision != skill.revision)
    #expect(session.selectedSkills == [skill])
    session.selectSkill(changed)
    #expect(session.selectedSkills == [changed])
    await session.selectGuidance(.off)
    #expect(session.selectedSkills.isEmpty)
}

@Test @MainActor func launchSupportsSkillIDsAndRejectsIncompatibleOptions() async throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    try addTestSkill(to: dir)
    try addTestSkill(to: dir, name: "audit")
    let worker = TestWorker()
    let session = sessionWithModel(worker: worker)
    await session.launch(["App", "--workspace", dir.path, "--permissions=verify", "--skill=workspace:quality",
                          "--skill", "audit", "--guidance", "workspace", "--skill", "quality", "--request", "確認"], environment: [:])
    try await waitForCompletion(session)
    let jobs = await worker.jobs
    #expect(jobs.count == 1)
    #expect(jobs.first?.toolMode == .verify)
    #expect(jobs.first?.guidance.skills == ["workspace:quality", "workspace:audit"])
    for options in [["--skill", "quality", "--guidance", "off"], ["--guidance", "wrong"], ["--skill", "missing"],
                    ["--skill", "quality", "--chat", "相談"], ["--guidance=off", "--guidance=workspace"]] {
        let other = sessionWithModel(worker: worker)
        await other.launch(["App", "--workspace", dir.path, "--request", "確認"] + options, environment: [:])
        #expect(other.error != nil && !other.running)
    }
    let total = await worker.jobs.count
    #expect(total == 1)
}

@Test func completionRecognizesOnlyTheLastSkillToken() {
    #expect(SkillCompletion("手順を選ぶ $a-b")?.query == "a-b")
    #expect(SkillCompletion("この内容で$")?.query == "")
    #expect(SkillCompletion("最初の依頼\n/skills")?.token == "/skills")
    for text in ["$HOME", "\\$check", "`$check", "abc$xyz", "$abc です", "place/skills",
                 "```sh\necho $check", "shell `echo $check", "~~~\n/skills"] {
        #expect(SkillCompletion(text) == nil)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TEST_MODEL"] != nil))
@MainActor func existingHuggingFaceSnapshotWorksAcrossLaunches() async throws {
    let folder = try #require(ProcessInfo.processInfo.environment["AIRIN_TEST_MODEL"])
    let original = URL(fileURLWithPath: folder, isDirectory: true)
    let root = try testDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let snapshot = root.appendingPathComponent("model cache/snapshots/fixture", isDirectory: true)
    try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
    let links = try FileManager.default.contentsOfDirectory(at: original, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "safetensors" || ["config.json", "tokenizer_config.json",
            "tiktoken.model", "model.safetensors.index.json"].contains($0.lastPathComponent) }
    try #require(links.count == 11)
    for file in links {
        try FileManager.default.createSymbolicLink(at: snapshot.appendingPathComponent(file.lastPathComponent),
                                                    withDestinationURL: file)
    }
    let suite = UUID().uuidString
    let defaults = try #require(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    let session = Session(defaults: defaults)
    let setup = ModelSetup(settings: session.settings)
    setup.start(in: snapshot, download: false)
    await setup.task?.value
    try #require(setup.error == nil && setup.settings.directory == snapshot)
    session.configure(setup.settings)
    let reopened = Session(defaults: defaults)
    await reopened.launch(["Airin"], environment: [:])
    #expect(!reopened.showSettings)
    #expect(reopened.settings.directory == snapshot)
    let override = Session(defaults: defaults)
    await override.launch(["Airin", "--model", folder], environment: [:])
    #expect(override.settings.directory == original)
    #expect(ModelSettings(defaults: defaults).directory == snapshot)
    #expect(try FileManager.default.contentsOfDirectory(atPath: snapshot.path).count == links.count)
    for file in links {
        let link = snapshot.appendingPathComponent(file.lastPathComponent)
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == file.path)
    }
}
