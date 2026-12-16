import Foundation
import Testing
import QwenEngine
@testable import AgentDesktop

@Test func anInterpreterCheckIsDescribedAsACommand() {
    var start = AgentEvent(operation: "start", message: "build python3", success: true)
    start.arguments = ["command": "python3"]
    let check = Activity(start: start, japanese: true, temporary: true)
    #expect(check.title == "コマンドの実行" && check.isCheck)
    #expect(Activity(start: start, japanese: true).title == "ビルド")
}

@Test func buildFolderIsNeverADiff() {
    var record = ProjectRecord()
    var start = AgentEvent(operation: "start", message: "build python3", success: true)
    start.callID = "1"
    var result = AgentEvent(operation: "build", message: "exit 0", success: true)
    result.callID = "1"
    result.artifact = "build-ABC"
    record.append(start)
    let id = record.activities.first?.id
    record.append(result)
    #expect(record.activities.count == 1)
    #expect(record.activities.first?.id == id)
    #expect(record.activities.first?.product == "build-ABC")
    #expect(record.changes.isEmpty)
    #expect(record.checks.count == 1)
}

func testDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

@Test func historySurvivesMissingResultsAndOldJournalEntries() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    #expect(try !ProjectRecord.load(dir).canResume)
    let files = SessionFiles(directory: dir)
    try FileManager.default.createDirectory(at: files.state, withIntermediateDirectories: false)
    try Data("CSVを集計".utf8).write(to: files.state.appendingPathComponent("request.txt"))
    let journal = """
    {"operation":"start","message":"edit_file main.py","arguments":{"path":"main.py"},"callID":"a","success":true}
    {"operation":"edit_file","message":"Wrote main.py","callID":"a","success":true,"artifact":"v1.patch"}
    {"operation":"instruction","message":"出力を日本語に","success":true}
    {"operation":"write_file","message":"Wrote main.py\\nRebuild changed sources","success":true,"artifact":"v2.patch"}
    {"operation":"start","message":"build","callID":"b","success":true}
    {unfinished
    """
    try Data(journal.utf8).write(to: files.state.appendingPathComponent("events.jsonl"))
    let record = try ProjectRecord.load(dir)
    #expect(record.canResume)
    #expect(record.request == "CSVを集計")
    #expect(record.activities.count == 4)
    #expect(record.activities[1].result?.message == "出力を日本語に")
    #expect(record.changes.count == 2)
    #expect(record.files.count == 1)
    #expect(record.files.first?.latest.patch == "v2.patch")
    #expect(record.files.first?.earlier.first?.patch == "v1.patch")
    #expect(record.activities.last?.interrupted == true)
    #expect(record.notice != nil)
}

@Test func logPreviewsStayWithinTheSelectedDirectory() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let files = SessionFiles(directory: dir)
    let manager = FileManager.default
    try manager.createDirectory(at: files.state, withIntermediateDirectories: false)
    let other = dir.appendingPathComponent("file.txt")
    try Data("private".utf8).write(to: other)
    try manager.createSymbolicLink(at: files.state.appendingPathComponent("output.log"), withDestinationURL: other)
    for name in ["output.log", "/file.txt", "../file.txt", ".", "..", ""] {
        #expect(throws: (any Error).self) { try files.read(name, limit: 64) }
    }
    try Data("123456".utf8).write(to: files.state.appendingPathComponent("log.txt"))
    let preview = try files.read("log.txt", limit: 3)
    #expect(preview.text == "123")
    #expect(preview.truncated)
    #expect(try files.read("log.txt", limit: 3, tail: true).text == "456")
    try manager.removeItem(at: files.state)
    try manager.createSymbolicLink(at: files.state, withDestinationURL: dir)
    #expect(throws: (any Error).self) { try files.read("file.txt", limit: 64) }
}

@Test func historyIncludesInstructionsFromEarlierReleases() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let state = SessionFiles(directory: dir).state
    try FileManager.default.createDirectory(at: state, withIntermediateDirectories: false)
    try Data("依頼".utf8).write(to: state.appendingPathComponent("request.txt"))
    try Data("\n前の追加指示".utf8).write(to: state.appendingPathComponent("instructions.txt"))
    #expect(try ProjectRecord.load(dir).savedInstructions == "前の追加指示")
    let event = AgentEvent(operation: "instruction", message: "前の追加指示", success: true)
    try JSONEncoder().encode(event).write(to: state.appendingPathComponent("events.jsonl"))
    #expect(try ProjectRecord.load(dir).savedInstructions.isEmpty)
}

@Test func sourceLinksStayWithinTheProjectAndIgnoreSessionMetadata() throws {
    let dir = try testDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let files = SessionFiles(directory: dir)
    let manager = FileManager.default
    try manager.createDirectory(at: files.state, withIntermediateDirectories: false)
    try Data().write(to: files.state.appendingPathComponent("request.txt"))
    try Data().write(to: dir.appendingPathComponent("file.swift"))
    try manager.createSymbolicLink(at: dir.appendingPathComponent("link"), withDestinationURL: dir)
    #expect(try files.source("file.swift") == dir.appendingPathComponent("file.swift"))
    for name in ["link/file.swift", "../file.swift", ".qwen-agent/request.txt", "/file.swift", ""] {
        #expect(throws: (any Error).self) { try files.source(name) }
    }
}

@Test @MainActor func formatsMarkdownTablesAndPreservesCodeAndIncompleteRows() {
    let code = "let value = \"|---|\"\nprint(value)"
    let message = MessageBody(text: "## 検証\n| 入力 | 出力 |\n|:---|---:|\n| 東京 | 2 |\n\n```swift\n\(code)\n```")
    #expect(message.blocks == [.heading("検証"), .table([["入力", "出力"], ["東京", "2"]]), .code(code, language: "swift")])
    let invalid = "| 1 | 2 |\n|---|---|\n| 不足 |"
    #expect(MessageBody(text: invalid).blocks == [.prose(invalid)])
}

@Test @MainActor func projectSessionsRestoreIndependentTitlesLogsAndDrafts() async throws {
    let dir = try testDirectory()
    let manager = FileManager.default
    defer { try? manager.removeItem(at: dir) }
    let defaults = UserDefaults(suiteName: UUID().uuidString)!
    let initial = Session(defaults: defaults)
    await initial.openWorkspace(dir)
    let primary = initial.selection
    initial.draft = "元の下書き"
    await initial.newSession(in: dir)
    let extra = try #require(initial.selection.sessionID)
    initial.draft = "別の下書き"
    #expect(!SessionFiles(directory: dir).exists)
    await initial.openWorkspace(dir)
    #expect(primary === initial.selection && initial.draft == "元の下書き")
    await initial.openWorkspace(dir, sessionID: extra)
    #expect(initial.draft == "別の下書き")
    func save(_ id: UUID?, _ title: String) throws {
        let files = SessionFiles(directory: dir, sessionID: id)
        try manager.createDirectory(at: files.state, withIntermediateDirectories: true)
        try Data(title.utf8).write(to: files.state.appendingPathComponent("request.txt"))
        try Data(title.utf8).write(to: files.state.appendingPathComponent("diff.patch"))
        var event = AgentEvent(operation: "edit_file", message: title, success: true)
        event.artifact = "diff.patch"
        try JSONEncoder().encode(event).write(to: files.state.appendingPathComponent("events.jsonl"))
    }
    try save(extra, "別の会話")
    #expect(try !ProjectRecord.load(dir).canResume)
    try save(nil, "元の会話")
    let broken = UUID()
    try manager.createDirectory(at: SessionFiles(directory: dir, sessionID: broken).state, withIntermediateDirectories: true)
    let restored = Session(defaults: defaults)
    await restored.openWorkspace(dir, sessionID: extra)
    #expect(restored.projects[dir]?.count == 3)
    #expect(restored.selection.title == "別の会話")
    #expect(restored.project.sessionID == extra && restored.project.changes.first?.result?.message == "別の会話")
    #expect(!(await restored.openWorkspace(dir, sessionID: broken)))
    #expect(restored.project.sessionID == extra)
    await restored.openWorkspace(dir)
    #expect(restored.project.sessionID == nil && restored.selection.title == "元の会話")
    #expect(restored.project.changes.first?.result?.message == "元の会話")
    #expect(try SessionFiles(directory: dir, sessionID: extra).read("diff.patch", limit: 256).text == "別の会話")
    restored.forget(dir)
    #expect(try ProjectRecord.load(dir, sessionID: extra).request == "別の会話")
}
