import Foundation
import Testing
import QwenEngine
@testable import AgentDesktop

private actor TestWorker: Worker {
    var jobs = [Job]()
    var waitForStop = false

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
            updates.yield(.event(AgentEvent(operation: "complete", message: "検証完了", success: true)))
        }
    }
}

@MainActor
private func sessionWithModel(worker: TestWorker) -> Session {
    let defaults = UserDefaults(suiteName: UUID().uuidString)!
    let session = Session(defaults: defaults, worker: worker)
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
    #expect(session.chat == nil)
    session.draft = "編集中"
    session.stop()
    #expect(!session.canSend)
    try await waitForCompletion(session)
    #expect(session.draft == "最初の依頼\n\n追加指示\n\n編集中")
    #expect(session.pending.isEmpty)
    #expect(!session.project.canResume)
    #expect(session.error == nil)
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
    #expect(session.sendTitle == "再開")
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
