import CryptoKit
import Darwin
import Foundation

public final class StopToken: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    struct Instruction {
        let text: String
        let skills: [String]
        let expectedRevisions: [String: String]
    }
    private var instructions = [Instruction]()
    public init() {}
    public func cancel() { lock.withLock { stopped = true } }
    public var isCancelled: Bool { lock.withLock { stopped } }
    public func addInstruction(_ text: String, skills: [String] = [], expectedRevisions: [String: String] = [:]) {
        guard !text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        lock.withLock { instructions.append(Instruction(text: text, skills: skills, expectedRevisions: expectedRevisions)) }
    }
    var hasInstructions: Bool { lock.withLock { !instructions.isEmpty } }
    func takeInstructions() -> [String] { takeUpdates().map(\.text) }
    func takeUpdates() -> [Instruction] {
        lock.withLock { let pending = instructions; instructions.removeAll(); return pending }
    }
    func check() throws { if isCancelled { throw CancellationError() } }
}

struct ToolCall: Hashable {
    let name: String
    let arguments: [String: String]
    var summary: String {
        if let path = arguments["path"] { return name + " " + path + (arguments["destination"].map { " → " + $0 } ?? "") }
        if let question = arguments["question"] { return name + " " + question }
        if name == "run_program" || name == "run_command" || (name == "build" && arguments["command"] != nil) {
            return name + (arguments["command"].map { " " + $0 } ?? "") + " " + (arguments["arguments"] ?? "[]") +
                (arguments["line_ending"].map { " line_ending=" + $0 } ?? "") +
                (arguments["expected_exit"].map { " expected_exit=" + $0 } ?? "") +
                (arguments["stdin"].flatMap { $0.isEmpty ? nil : " stdin=" + String($0.prefix(180)) } ?? "")
        }
        return name
    }
}

public struct AgentEvent: Codable, Sendable {
    public let operation: String
    public let message: String
    public let success: Bool
    public var artifact: String? = nil
    public var callID: String? = nil
    public var arguments: [String:String]? = nil
    public var logs: [String:String]? = nil
    public var permission: String? = nil
    public var backup: String? = nil
    public var comparison: String? = nil
    public var executionSummary: String? = nil
    public var runDetails: [String]? = nil
    package var webSources: [WebSource]? = nil
    // Older journals have no timestamp and remain readable on resume.
    public var timestamp: TimeInterval? = Date().timeIntervalSince1970

    // Links are supplied only by the live session. A project journal cannot
    // provide trusted links on replay, and must not retain visited URLs.
    private enum CodingKeys: String, CodingKey {
        case operation, message, success, artifact, callID, arguments, logs, permission
        case backup, comparison, executionSummary, runDetails, timestamp
    }
}

extension AgentEvent {
    public init(operation: String, message: String, success: Bool) {
        self.init(operation: operation, message: message, success: success, artifact: nil)
    }

    /// The journal keeps the model's answer and the host's observations
    /// separate. A plain-text client should still show both.
    package var reportedText: String {
        guard operation == "complete" || operation == "reply" else { return message }
        let japanese = arguments?["language"] == "ja"
        let heading = japanese ? "\n\n検証記録\n" : "\n\nVerification Log\n"
        return message + WebSource.appendix(webSources, japanese: japanese) + (verificationNote.map { heading + $0 } ?? "")
    }

    package var verificationNote: String? {
        let notes = [executionSummary, comparison].compactMap { $0 }
        return notes.isEmpty ? nil : notes.joined(separator: "\n")
    }
}

struct ProcessResult {
    let status: Int32
    let output: String
    let logs: [String:String]
    var artifact: String? = nil
    var outputMismatches = [String: String]()
    var comparison: String? = nil

    func matches(exit: Int32) -> Bool { status >= 0 && status == exit && outputMismatches.isEmpty }

    // Compare with the original bytes, including line endings and output
    // omitted from the preview. Keep the OS exit status in the transcript.
    mutating func check(_ stream: String, expected: String?, in journal: WorkspaceFiles) throws {
        guard let expected else { return }
        guard let file = logs[stream] else { throw EngineError("Missing output log") }
        let actual = try journal.read(file, limit: 4 << 20)
        let wanted = Data(expected.utf8)
        if actual == wanted { return }
        var offset = 0
        while offset < min(actual.count, wanted.count) && actual[offset] == wanted[offset] { offset += 1 }
        // The first differing byte may be a UTF-8 continuation byte.
        // The expected string is valid UTF-8, so its boundary is safe for
        // both excerpts. Preserve the exact byte offset for diagnostics.
        var start = offset
        while start > 0, start < wanted.count, wanted[start] & 0xc0 == 0x80 { start -= 1 }
        func preview(_ bytes: Data) -> String {
            let shown = ToolPreview.prefix(bytes.dropFirst(start), limit: 80)
            guard let segment = String(data: shown, encoding: .utf8) else { return "hex " + ToolPreview.hex(shown) }
            return String(decoding: (try? JSONEncoder().encode(segment)) ?? Data(), as: UTF8.self)
        }
        let position = start == offset ? "this offset" : "byte offset \(start)"
        var detail = "\(stream) differs at byte offset \(offset). Expected \(wanted.count) bytes, got \(actual.count). From \(position): expected \(preview(wanted)), got \(preview(actual))."
        if (wanted.dropFirst(start).first ?? 0) >= 128 || (actual.dropFirst(start).first ?? 0) >= 128 {
            detail += "\nHex from byte offset \(start): expected \(ToolPreview.hex(wanted.dropFirst(start))), got \(ToolPreview.hex(actual.dropFirst(start)))."
        }
        // A normal trailing newline is not an explanation for different
        // content earlier in a line. Look at the actual mismatch.
        let got = actual.dropFirst(offset), want = wanted.dropFirst(offset)
        let actualBreak = got.first == 10 || got.first == 13
        let expectedBreak = want.first == 10 || want.first == 13
        if actualBreak && (want.isEmpty || expectedBreak || want.starts(with: "\\n".utf8) || want.starts(with: "\\r".utf8)) {
            detail += "\nFor literal newlines in expected_\(stream), use a double-quoted JSON string such as \"one\\ntwo\\n\". line_ending changes stdin only."
        }
        if wanted.count <= 300, want.first == UInt8(ascii: "\\") {
            // The check stays failed. Derive the example only from the
            // caller's expectation. All other bytes must already match.
            let endings = [("\\n", "\n"), ("\\r\\n", "\r\n"), ("\\r", "\r")]
            let ending = endings.first { want.elementsEqual($0.0.utf8) && got.elementsEqual($0.1.utf8) }
            let example: String?
            if let ending, let prefix = String(data: wanted.prefix(offset), encoding: .utf8) {
                example = prefix + ending.1
            } else if !expected.contains("\\\\") {
                let text = expected.replacingOccurrences(of: "\\n", with: "\n", options: .literal)
                    .replacingOccurrences(of: "\\r", with: "\r", options: .literal)
                    .replacingOccurrences(of: "\\t", with: "\t", options: .literal)
                example = actual.elementsEqual(text.utf8) ? text : nil
            } else {
                example = nil
            }
            if let example {
                let quoted = String(decoding: try JSONEncoder().encode(example), as: UTF8.self)
                let explanation = ending == nil
                    ? "Backslash sequences arrived literally. If you meant line breaks or tabs, rerun the same input including BOTH double quotes in this parameter."
                    : "Your backslash was received literally. If it was meant as a line break, include BOTH double quotes in this parameter:"
                detail += """

                \(explanation)
                <parameter=expected_\(stream)>
                \(quoted)
                </parameter>
                If a literal backslash was required, keep the original expectation.
                """
            }
        }
        outputMismatches[stream] = detail
    }
}

/// A test failure is a valid finding in verify mode. These counts come from
/// actual command results and never imply how many tests a runner executed.
struct RepeatedCheck: LocalizedError {
    let errorDescription: String?
    init(japanese: Bool) {
        errorDescription = japanese
            ? "同じコマンドと入力の結果があるため、再実行はしませんでした。"
            : "Already ran this command with the same input. Report the recorded result without repeating it."
    }
}

struct VerificationChecks {
    let japanese: Bool
    let directCommand: Bool
    init(japanese: Bool = false, directCommand: Bool = false) {
        self.japanese = japanese
        self.directCommand = directCommand
    }

    private var completed = Set<Data>()
    private var pending: Data?

    mutating func prepare(_ argv: [String], input: String) throws {
        let digest = Data(SHA256.hash(data: try JSONEncoder().encode(argv + [input])))
        guard !completed.contains(digest) else { throw RepeatedCheck(japanese: japanese) }
        pending = digest
    }

    private var builds = 0
    private var runs = 0
    private var unavailable = 0
    private var mismatches = 0
    private var lastMismatch: String?

    mutating func record(_ tool: String, result: ProcessResult, expectedExit: Int32) {
        if let pending { completed.insert(pending) }
        pending = nil
        if tool == "build" { builds += 1 } else { runs += 1 }
        guard !result.matches(exit: expectedExit) else { return }
        mismatches += 1
        if japanese {
            let label = directCommand ? "コマンド" : tool == "build" ? "ビルド" : "プログラムの実行"
            lastMismatch = result.status < 0 ? label + "を中断" :
                "\(label)の終了コード \(result.status)（期待値 \(expectedExit)）" + (result.outputMismatches.isEmpty ? "" : "、出力が不一致")
            return
        }
        let output = result.outputMismatches.isEmpty ? "" : " · Output mismatch"
        let label = directCommand ? "Command" : tool
        lastMismatch = result.status < 0 ? "\(label) interrupted" :
            "\(label) exited with \(result.status) (expected \(expectedExit))" + output
    }

    mutating func missingResult() { unavailable += 1 }
    var canReport: Bool { builds + runs + unavailable > 0 }

    var summary: String? { summary(runsOnCurrentCopy: 0) }

    func summary(runsOnCurrentCopy: Int) -> String? {
        guard canReport else { return nil }
        if runsOnCurrentCopy > 0 && runsOnCurrentCopy == runs {
            guard builds > 0 else { return nil }
            return japanese ? "ビルド操作は\(builds)回です。" : "Builds: \(builds)."
        }
        if japanese {
            guard builds + runs > 0 else { return "ビルドや実行の結果を取得できませんでした。" }
            if runs == 0 { return "作業用コピーでコマンドを\(builds)回実行しました。テスト項目の件数は集計していません。" }
            return "全体でビルド操作は\(builds)回、プログラムの実行は\(runs)回です。"
        }
        if builds + runs == 0 { return "No build or test results available." }
        if directCommand { return "Commands run in the isolated copy: \(builds). Individual test cases were not counted." }
        return "Builds: \(builds). Program runs: \(runs)."
    }

    var warning: String? {
        var messages = [String]()
        if let lastMismatch {
            messages.append(japanese ? "想定と異なる結果が\(mismatches)回ありました。直近の結果は「\(lastMismatch)」です。"
                                     : "Mismatches: \(mismatches). Last mismatch: \(lastMismatch).")
        }
        if unavailable > 0 {
            messages.append(japanese ? "\(unavailable)回分の結果を確認できませんでした。" : "Checks with missing results: \(unavailable).")
        }
        return messages.isEmpty ? nil : messages.joined(separator: "\n")
    }
}

/// A concurrently launched child may still hold a duplicate until exec.
/// Closing only our handle would leave the session locked in that interval.
final class WorkspaceSessionLock {
    private let file: FileHandle

    init(_ file: FileHandle) throws {
        guard flock(file.fileDescriptor, LOCK_EX | LOCK_NB) == 0 else {
            throw EngineError("Another agent is using this workspace")
        }
        self.file = file
    }

    deinit {
        _ = flock(file.fileDescriptor, LOCK_UN)
        try? file.close()
    }
}

final class CodingWorkspace {
    let root: URL
    let state: URL
    let temp: URL
    let stop: StopToken
    let access: ToolAccess
    let guidance: GuidanceSession?
    var web: WebSession?
    var toolTimer: ToolTimer?
    private(set) var skillOutputs = [String: WorkspaceFiles]()
    var currentPurpose: String?
    // Only installed for the synchronous lifetime of the matching proposal.
    // UI progress is ephemeral. Replaying a journal can never start a command.
    var executionBegan: (() -> Void)?
    func willExecute() throws {
        try stop.checkBeforeAction()
        executionBegan?()
        executionBegan = nil
        try stop.checkBeforeAction()
    }
    var reviewAttempts = 0
    var progress = ToolProgress()
    let sources: WorkspaceFiles
    let journal: WorkspaceFiles
    var permission: String?
    private var logsByTool = [String: [String: String]]()
    var inspected = false
    var unavailableSource = false
    var checks = VerificationChecks()
    var currentPlan = ""
    private var original = [String: String]()
    private var created = Set<String>()
    private var owned = [String: Data]()
    private var partialReads = Set<String>()
    private(set) var removed = Set<String>()
    private var runDirectory: URL? {
        didSet {
            if oldValue != runDirectory {
                runLinks.removeAll()
                comparisons = RunComparisons(japanese: access.context?.japanese == true)
                clearRunVerification()
            }
            if let oldValue, oldValue != runDirectory { try? manager.removeItem(at: oldValue) }
        }
    }
    private var runLinks = [String: String]()
    var comparisons = RunComparisons()
    private var fixtureLinks = [String: String]()
    private var fixtureDirectories = Set<String>()
    private let manager = FileManager.default
    private var builtSources: [String: Data]?
    private var projectImage: URL?
    private(set) var lastProjectRunner: String?
    var hasBuiltChanges: Bool {
        guard let builtSources else { return false }
        return builtSources.keys.contains(where: changed.contains) ||
            removed.contains { builtSources[$0] == nil && (projectImage != nil || $0.hasSuffix(".swift")) }
    }
    private var verifiedBinary: Data?
    private var swiftToolchain: (compiler: URL, sdk: URL)?
    private var observed = [String: Data]()
    private let sessionLock: WorkspaceSessionLock
    let resuming: Bool
    private(set) var lastRunPassed = false
    // A failed assertion blocks completion immediately. When retrying an
    // error case, keep the normal run from this build and runner separate.
    private var normalRunPassed = false
    private(set) var changed = Set<String>()

    private func clearRunVerification() {
        normalRunPassed = false
        lastRunPassed = false
    }

    init(root: URL, stop: StopToken, resume: Bool = false, access: ToolAccess = ToolAccess(),
         guidance: GuidanceSession? = nil, sessionID: UUID? = nil) throws {
        let directory = try WorkspacePaths.projectDirectory(root)
        self.root = directory
        self.stop = stop
        self.access = access
        checks = VerificationChecks(japanese: access.context?.japanese == true, directCommand: access.requestedCommand != nil)
        comparisons = RunComparisons(japanese: access.context?.japanese == true)
        self.guidance = guidance
        if let guidance, guidance.resolver.directory.path != directory.path {
            throw EngineError("Workspace changed during guidance discovery")
        }
        sources = try guidance?.resolver.root ?? WorkspaceFiles(directory)
        try sources.checkIdentity()
        let transient = access.mode.isTemporary
        guard !transient || !resume else { throw EngineError("Temporary sessions cannot resume saved work") }
        resuming = resume
        guard let tempPath = realpath(manager.temporaryDirectory.path, nil) else { throw EngineError("Cannot find the temporary directory") }
        defer { free(tempPath) }
        let temporary = URL(fileURLWithPath: String(cString: tempPath), isDirectory: true)
            .appendingPathComponent("qwen-" + UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: temporary, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        temp = temporary
        var opened = false
        defer { if !opened { try? FileManager.default.removeItem(at: temporary) } }
        let parent = transient ? try WorkspaceFiles(temporary) : sources
        (journal, sessionLock) = try ProjectSessions.open(parent: parent, id: transient ? nil : sessionID, resume: resume)
        state = journal.url
        opened = true
    }
    deinit { try? manager.removeItem(at: temp) }

    func sessionRequest(_ request: String) throws -> String {
        if !resuming {
            try journal.write("request.txt", data: Data(request.utf8))
            return request
        }
        if !request.isEmpty { try appendInstruction(request) }
        return try recoveryRequest()
    }
    func appendInstruction(_ request: String) throws {
        let previous = try journal.exists("instructions.txt") ? try journal.read("instructions.txt") : nil
        let updated = (previous ?? Data()) + Data(("\n" + request).utf8)
        guard updated.count <= 1 << 20 else { throw EngineError("Too many instructions") }
        try journal.write("instructions.txt", data: updated, replacing: previous)
        inspected = false
        unavailableSource = false
        checks = VerificationChecks(japanese: access.context?.japanese == true, directCommand: access.requestedCommand != nil)
        clearRunVerification()
    }

    /// Reopened logs are untrusted. Only restore the pair of output streams
    /// produced by a single command, never arbitrary names from a journal.
    func rememberLogs(_ logs: [String: String], operation: String) {
        guard ["build", "run_program", "run_command"].contains(operation),
              let out = logs["stdout"], let err = logs["stderr"],
              let id = UUID(uuidString: String(out.prefix(36)))?.uuidString,
              out == id + ".stdout.log", err == id + ".stderr.log" else { return }
        let pair = ["stdout": out, "stderr": err]
        logsByTool[operation] = pair
        logsByTool["latest"] = pair
    }

    func readLog(_ stream: String, operation: String?) throws -> String {
        guard let name = logsByTool[operation ?? "latest"]?[stream] else {
            throw EngineError("Select stdout or stderr from the most recent command")
        }
        return try String(decoding: journal.read(name, limit: 4 << 20), as: UTF8.self)
    }

    func recoveryRequest(adding corrections: [String] = []) throws -> String {
        let original = try journal.text("request.txt")
        let previous = try journal.exists("instructions.txt") ? try journal.text("instructions.txt") : ""
        let instructions = previous + corrections.map { "\n" + $0 }.joined()
        guard instructions.utf8.count <= 1 << 20 else { throw EngineError("Too many instructions") }
        let history = try journal.exists("events.jsonl")
            ? String(decoding: journal.read("events.jsonl", limit: 16 << 20, tail: true), as: UTF8.self) : ""
        var recent = [String]()
        var runs = [String:ToolCall]()
        var questions = [String: String]()
        var clarifications = [String]()
        struct Input: Hashable { let command: String?; let arguments: [String]; let stdin: Data }
        var failures = [(Input,String)]()
        for line in history.split(separator:"\n") {
            guard let event = try? JSONDecoder().decode(AgentEvent.self,from:Data(line.utf8)) else { continue }
            if access.routed && event.operation == "objective" && event.arguments?["continuation"] != "true" {
                // Keep compaction scoped to this task. Old failed tests, plans
                // and changes do not create new work in a later phase.
                failures.removeAll()
                clarifications.removeAll()
                questions.removeAll()
                runs.removeAll()
                recent.removeAll()
                currentPlan = ""
                logsByTool.removeAll()
                changed.removeAll()
                removed.removeAll()
            }
            if let logs = event.logs { rememberLogs(logs, operation: event.operation) }
            if !["guidance", "guidance_notice", "guidance_retry", "load_skill", "instruction"].contains(event.operation) {
                recent.append(event.operation + " " + String(event.message.suffix(900)))
            }
            if event.operation == "instruction" { failures.removeAll() }
            if let id = event.callID {
                if event.operation == "start", let question = event.arguments?["question"] {
                    questions[id] = question
                } else if event.operation == "ask_user", event.success, let question = questions.removeValue(forKey: id) {
                    clarifications.append("Q: \(question)\nA: \(event.message)")
                }
            }
            if event.operation == "start", let id = event.callID, let args = event.arguments,
               event.message == "run_program" || event.message.hasPrefix("run_program ") {
                runs[id] = ToolCall(name:"run_program",arguments:args)
            } else if let id = event.callID, let call = runs.removeValue(forKey:id), event.operation == "run_program" {
                let args = call.arguments
                if let argv = try? JSONDecoder().decode([String].self,from:Data((args["arguments"] ?? "[]").utf8)),
                   let input = try? AgentTools.standardInput(args["stdin"] ?? "",lineEnding:args["line_ending"] ?? "as_is") {
                    let key = Input(command:args["command"],arguments:argv,stdin:Data(input.utf8))
                    failures.removeAll { $0.0 == key }
                    if !event.success {
                        failures.append((key,call.summary + " -> " + String(event.message.prefix(320))))
                    }
                }
            }
            if ["write_file","edit_file","copy_skill_asset"].contains(event.operation), event.success, event.message.hasPrefix("Wrote "),
               let name = event.message.dropFirst(6).split(separator: "\n").first {
                changed.insert(String(name))
            }
            if event.operation == "move_file", event.success, let name = event.arguments?["destination"] { changed.insert(name) }
            if event.operation == "delete_file", event.success, let name = event.arguments?["path"] { removed.insert(name) }
            if event.operation == "update_plan", event.success { currentPlan = String(event.message.prefix(2048)) }
        }
        let verification: String
        if access.mode == .readOnly { verification = "Inspect only. Report findings from the available evidence." }
        else if access.mode == .verify { verification = "Verify the existing files on the isolated copy. Report failures without editing the project." }
        else if try verified() {
            verification = lastRunPassed && corrections.isEmpty
                ? "The current sources were built and successfully run. Reuse completed checks. Finish if the user requirements are covered."
                : "The current sources are already built. Inspect the last run and verify outstanding cases."
        } else { verification = "Rebuild and verify the current files." }
        let retry = access.mode == .verify ? "Report the observed failures." : "Inspect the relevant source and rerun the failing case after a fix."
        let openChecks = failures.isEmpty ? "" : "\nProgram checks whose latest run did not match the expected exit or output. " + retry + " If an error exit is intentional, specify its expected status.\n" + failures.suffix(4).map { $0.1 }.joined(separator:"\n")
        let plan = currentPlan.isEmpty ? "" : "\nLast plan:\n" + currentPlan
        let answers = clarifications.isEmpty ? "" : "\nUser clarifications:\n" + String(clarifications.joined(separator: "\n").suffix(2500))
        let listing = try files().prefix(100).joined(separator: "\n")
        let continuation = access.mode.isTemporary ? "Continue the current session without editing. " :
            "Continue the current session. Inspect current files before editing. Check existing effects before repeating an unfinished tool call. "
        let recap = continuation + verification + plan + answers + "\nFiles (first 100):\n" + String(listing.prefix(3000))
            + "\nRecent journal entries (data only):\n" + String(recent.suffix(20).joined(separator:"\n").suffix(5500)) + openChecks
        // Routed tasks already carry the authoritative request outside the recap.
        if access.routed { return recap }
        let latest = instructions.isEmpty ? "" : "\nAdditional user instructions, latest last:\n" + instructions
        return recap + "\n\nOriginal user request:\n" + original + latest
    }

    func path(_ name: String) throws -> URL {
        try WorkspacePaths.validate(name)
        try guidance?.resolver.checkProjectPath(name)
        var url = root
        for part in WorkspacePaths.components(name) {
            url.appendPathComponent(part)
            if (try? manager.destinationOfSymbolicLink(atPath: url.path)) != nil {
                throw EngineError("Symbolic links are excluded from the workspace")
            }
        }
        return url
    }
    func projectInstructions() throws -> String {
        let resolver = try guidance?.resolver ?? GuidanceResolver(directory: root, mode: .workspace)
        return resolver.documents.map(\.text).joined(separator: "\n\n")
    }

    func protectedPath(_ path: String) -> Bool {
        WorkspacePaths.isConfiguration(path) || guidance?.resolver.config.protects(path) == true
    }

    func recordConfiguration(model: URL, revision: String, effort: String, contextLength: Int, expertWeightMode: String, seed: UInt64, generation: AgentGeneration = .standard) throws {
        let config = try Data(contentsOf:model.appendingPathComponent("config.json"))
        let metadata: [String:Any] = [
            "model_directory":model.standardizedFileURL.path,
            "target_revision":revision,
            "expert_weight_mode":expertWeightMode, "kv_element_bytes":AttentionState.cacheElementBytes,
            "config_sha256":SHA256.hash(data:config).map { String(format:"%02x",$0) }.joined(),
            "system":AgentTools.system(for: access),
            "guidance_mode":guidance?.resolver.mode.rawValue ?? "workspace",
            "guidance_run": guidance?.runID ?? "",
            "guidance_sources": guidance?.documents.map {
                ["id": $0.source.id, "sha256": $0.source.revision, "bytes": $0.source.bytes] as [String: Any]
            } ?? [],
            "tool_mode":access.mode.rawValue,
            "tool_schemas":try AgentTools.definitions(for: access, skills: guidance?.hasSkills == true).map { try JSONSerialization.jsonObject(with:Data($0.schema.utf8)) },
            "effort":effort, "temperature":1, "top_k":20, "top_p":0.95, "context_tokens":contextLength,
            "sampler_seed":String(seed), "generation_mode":generation.rawValue,
            "sampler":generation == .verified ? "philox-gumbel-v1" : "rank-cdf-v1"
        ]
        let data = try JSONSerialization.data(withJSONObject:metadata,options:[.sortedKeys,.prettyPrinted])
        try journal.write("configuration-" + UUID().uuidString + ".json", data: data)
    }

    func files(in directory: String = ".") throws -> [String] {
        var failure: Error?
        try sources.checkIdentity()
        let scope = directory == "." ? sources : try WorkspaceFiles(path(directory))
        let keys: Set<URLResourceKey> = [.isRegularFileKey,.isSymbolicLinkKey,.isDirectoryKey,.linkCountKey]
        guard let iterator = manager.enumerator(at: scope.url, includingPropertiesForKeys: Array(keys),
            options: [], errorHandler: { _, error in failure = error; return false }) else {
            throw EngineError("Cannot enumerate workspace")
        }
        var result = [String]()
        let prefix = (root.path + "/").utf8
        for case let url as URL in iterator {
            try stop.check()
            let props = try url.resourceValues(forKeys: keys)
            // FileManager does not descend through symlinks. Calling
            // skipDescendants() on a leaf can skip the next directory instead.
            if props.isSymbolicLink == true { continue }
            let normalized = url.path
            guard normalized.utf8.starts(with: prefix) else { throw EngineError("Unexpected enumerated path") }
            let name = String(decoding: normalized.utf8.dropFirst(prefix.count), as: UTF8.self)
            if WorkspacePaths.excluded(url.lastPathComponent) || !WorkspacePaths.valid(url.lastPathComponent)
                || guidance?.resolver.managesSkillPath(name) == true {
                if props.isDirectory == true { iterator.skipDescendants() }
                continue
            }
            if props.isRegularFile == true && props.linkCount == 1 {
                try WorkspacePaths.validate(name)
                result.append(name)
                guard result.count <= 100_000 else { throw EngineError("Select a smaller project directory") }
            }
        }
        if let failure { throw failure }
        try scope.checkIdentity()
        return result.sorted()
    }

    func read(_ name: String, observe: Bool = true) throws -> String {
        try stop.check()
        try WorkspacePaths.validate(name)
        try guidance?.resolver.checkProjectPath(name)
        let text: String
        do { text = try sources.text(name) }
        catch {
            if runDirectory != nil, (try? sources.exists(name)) == false {
                throw EngineError("No such workspace file. Use read_run_file for data created by run_program.")
            }
            throw error
        }
        if observe { self.observe(name, source: text) }
        return text
    }

    // Test outputs belong to this build only. A read here must never satisfy
    // the requirement to inspect a workspace file before modifying it.
    func readRunFile(_ name: String) throws -> String {
        try stop.checkBeforeAction()
        try WorkspacePaths.validate(name)
        guard access.mode != .readOnly, let runDirectory, try verified() else {
            throw EngineError("Run the current build with run_program before reading its files.")
        }
        return try WorkspaceFiles(runDirectory).text(name)
    }

    func observe(_ name: String, source: String, partial: Bool = false) {
        let digest = Data(SHA256.hash(data: Data(source.utf8)))
        if !partial { partialReads.remove(name) }
        else if observed[name] != digest { partialReads.insert(name) }
        observed[name] = digest
    }

    private func observedText(_ name: String) throws -> String {
        let text = try read(name, observe: false)
        guard observed[name] == Data(SHA256.hash(data: Data(text.utf8))) else {
            throw EngineError("Read the current " + name + " with read_file before changing it")
        }
        return text
    }

    @discardableResult
    func write(_ name: String, content: String) throws -> String {
        try WorkspacePaths.validate(name)
        try guidance?.resolver.checkProjectPath(name)
        let old = try sources.exists(name) ? try observedText(name) : nil
        guard old != nil || observed[name] == nil else {
            throw EngineError("The file disappeared after it was read. Check the workspace before recreating it.")
        }
        return try save(name, old: old, new: content, tool: "write_file")
    }

    func edit(_ name: String, old: String, new: String) throws -> String {
        guard !old.isEmpty else { throw EngineError("Provide a nonempty matching passage") }
        let current = try observedText(name)
        guard let match = current.range(of: old, options: .literal),
              current.range(of: old, options: [.literal, .backwards]) == match else {
            throw EngineError("The passage must occur exactly once")
        }
        return try save(name, old: current, new: current.replacingCharacters(in: match, with: new), tool: "edit_file")
    }

    private func save(_ name: String, old: String?, new: String, tool: String) throws -> String {
        let data = Data(new.utf8)
        guard data.count <= 1_048_576, !data.contains(0) else { throw EngineError("Expected a UTF-8 text file of at most 1 MiB") }
        let ours = old == nil || (owned[name] != nil && owned[name] == observed[name])
        let patch = Self.diff(name: name, old: old, new: new)
        guard !patch.isEmpty else { throw EngineError("File already has this content. No change was made.") }
        let truncating = old?.isEmpty == false && new.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let protected = protectedPath(name) || (!ours && (truncating || (tool == "write_file" && partialReads.contains(name))))
        try authorize(protected ? .protectedChange : (ours ? .create : .replace),
                      tool: tool, title: old == nil ? access.text("Create this file?", "このファイルを作成しますか？") : access.text("Edit this file?", "このファイルを編集しますか？"),
                      details: name + "\n\n" + patch)
        let artifact = try recordPatch(patch)
        try willExecute()
        try sources.write(name, data: data, replacing: old.map { Data($0.utf8) }, mode: 0o644)
        markChange(name, old: old)
        let digest = Data(SHA256.hash(data: data))
        observed[name] = digest
        if tool == "write_file" { partialReads.remove(name) }
        owned[name] = ours ? digest : nil
        return artifact
    }

    func markChange(_ name: String, old: String?) {
        if original[name] == nil && !created.contains(name) {
            if let old { original[name] = old } else { created.insert(name) }
        }
        changed.insert(name)
        clearRunVerification()
        runDirectory = nil
    }

    func recordPatch(_ text: String) throws -> String {
        let file = UUID().uuidString + ".patch"
        try journal.write(file, data: Data(text.utf8))
        return file
    }

    func relocate(_ name: String, to destination: String?) throws -> (patch: String, backup: String?) {
        let text = try observedText(name)
        if let destination {
            try WorkspacePaths.validate(destination)
            try guidance?.resolver.checkProjectPath(destination)
            guard try !sources.exists(destination) else { throw EngineError("Destination already exists") }
            let description = "rename from " + name + "\nrename to " + destination + "\n"
            try authorize(.move, tool: "move_file", title: access.text("Move this file?", "このファイルを移動しますか？"),
                          details: name + "\n→ " + destination + "\n\n" + text)
            guard try !sources.exists(destination) else { throw EngineError("Destination changed during approval") }
            let patch = try recordPatch(description)
            try willExecute()
            try sources.move(name, to: sources, as: destination, expected: Data(text.utf8))
            markChange(name, old: text)
            markChange(destination, old: nil)
            if partialReads.remove(name) != nil { partialReads.insert(destination) }
            observed[destination] = observed.removeValue(forKey: name)
            owned[destination] = owned.removeValue(forKey: name)
            return (patch, nil)
        }
        let backup = UUID().uuidString + ".deleted"
        let description = Self.diff(name: name, old: text, new: nil)
        try authorize(.delete, tool: "delete_file", title: access.text("Delete this file?", "このファイルを削除しますか？"),
                      details: name + access.text("\nRecovery copy: ", "\n復元用コピーの保存先　") + state.path + "/" + backup + "\n\n" + description)
        let patch = try recordPatch(description)
        try willExecute()
        try sources.move(name, to: journal, as: backup, expected: Data(text.utf8))
        markChange(name, old: text)
        observed[name] = nil
        partialReads.remove(name)
        if !created.contains(name) { removed.insert(name) }
        owned[name] = nil
        return (patch, backup)
    }

    func changes(_ path: String?) throws -> String {
        let paths = created.union(original.keys)
        if let path {
            try WorkspacePaths.validate(path)
            guard paths.contains(path) else { throw EngineError("No edits to this path in this run") }
            guard try sources.exists(path) else { return Self.diff(name: path, old: original[path], new: nil) }
            if created.contains(path) {
                let data = try sources.read(path, limit: 16 << 20)
                guard data.count <= 1 << 20, !data.contains(0), let text = String(data: data, encoding: .utf8) else {
                    return "Added \(path) (\(data.count) bytes, SHA-256 \(guidanceDigest(data)))"
                }
                return Self.diff(name: path, old: nil, new: text)
            }
            return try Self.diff(name: path, old: original[path], new: read(path, observe: false))
        }
        var summary = [String]()
        for name in paths.sorted() {
            let exists = try sources.exists(name)
            if created.contains(name) && !exists { continue }
            if let old = original[name], exists, try read(name, observe: false).utf8.elementsEqual(old.utf8) { continue }
            let code = !exists ? "D" : created.contains(name) ? "A" : "M"
            summary.append(code + " " + name)
        }
        return summary.isEmpty ? "No file changes in this run." : summary.joined(separator: "\n")
    }

    private static func diff(name: String, old: String?, new: String?) -> String {
        func lines(_ text: String) -> [String] {
            if text.isEmpty { return [] }
            var result = text.components(separatedBy: "\n")
            if text.utf8.last == 10 { result.removeLast() }
            else { result[result.count-1] += "\n\\ No newline at end of file" }
            return result
        }
        let header = "--- " + (old == nil ? "/dev/null" : "a/" + name) + "\n+++ " + (new == nil ? "/dev/null" : "b/" + name) + "\n"
        let before = lines(old ?? ""), after = lines(new ?? "")
        var begin = 0, suffix = 0
        while begin < min(before.count,after.count), before[begin].utf8.elementsEqual(after[begin].utf8) { begin += 1 }
        if begin == before.count && begin == after.count { return (old == nil) == (new == nil) ? "" : header }
        while suffix < min(before.count,after.count)-begin,
              before[before.count-suffix-1].utf8.elementsEqual(after[after.count-suffix-1].utf8) { suffix += 1 }
        let left = before[begin..<(before.count-suffix)], right = after[begin..<(after.count-suffix)]
        let position = "@@ -\(left.isEmpty ? begin : begin+1),\(left.count) +\(right.isEmpty ? begin : begin+1),\(right.count) @@\n"
        return header + position + left.map { "-" + $0 + "\n" }.joined() + right.map { "+" + $0 + "\n" }.joined()
    }
    private func sourceDigests(all: Bool = false) throws -> [String: Data] {
        var digests = [String: Data]()
        let budget = FileBudget()
        for name in try files() where all || name.hasSuffix(".swift") {
            try stop.check()
            digests[name] = try sources.digest(name, includeMode: all, budget: budget, stop: stop)
        }
        return digests
    }

    private func snapshot(_ inputs: [String: Data], all: Bool = true, includeFixtures: Bool = true) throws -> URL {
        let copy = temp.appendingPathComponent("project-" + UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: copy, withIntermediateDirectories: false)
        var ready = false
        defer { if !ready { try? manager.removeItem(at: copy) } }
        let budget = FileBudget()
        for (name, expected) in inputs {
            try stop.checkBeforeAction()
            let target = copy.appendingPathComponent(name)
            try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard try sources.digest(name, includeMode: all, copyingTo: target, budget: budget, stop: stop) == expected else {
                throw EngineError("Workspace changed while creating the isolated copy")
            }
        }
        // Only recreate relative fixture links that this run made itself.
        if all && includeFixtures {
            let directory = try WorkspaceFiles(copy)
            for name in fixtureDirectories { try directory.mkdir(name, parents: true) }
            for (name, target) in fixtureLinks {
                try directory.createLink(name, to: target)
            }
        }
        ready = true
        return copy
    }

    var binary: URL { state.appendingPathComponent("program") }
    private func toolchain() throws -> (compiler: URL, sdk: URL) {
        if let swiftToolchain { return swiftToolchain }
        // Xcode's selector maintains its own system cache. Resolve two fixed
        // paths before entering the compiler's writable temporary directory.
        func lookup(_ arguments: [String]) throws -> URL {
            let process = Process(), output = Pipe()
            process.executableURL = URL(fileURLWithPath:"/usr/bin/xcrun")
            process.arguments = ["--sdk","macosx"] + arguments
            process.currentDirectoryURL = URL(fileURLWithPath:"/")
            process.standardOutput = output
            process.standardError = output
            try process.run()
            let bytes = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            let path = String(decoding:bytes,as:UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines)
            guard process.terminationStatus == 0, path.hasPrefix("/"), !path.contains("\n") else {
                throw EngineError("Cannot locate the Xcode toolchain: " + path)
            }
            return URL(fileURLWithPath:path)
        }
        let selected = try (compiler:lookup(["--find","swiftc"]),sdk:lookup(["--show-sdk-path"]))
        swiftToolchain = selected
        return selected
    }

    private func compilerLookupCache(_ executable: String, sdk: String, temp: URL) -> String? {
        // Apple's gcc and g++ shims ask xcrun for the SDK platform and Clang.
        // Resolve only these fixed names, with no project arguments or files.
        // The actual command below still runs unchanged inside the sandbox.
        let driver: String
        switch executable {
        case "/Applications/Xcode.app/Contents/Developer/usr/bin/gcc", "/usr/bin/gcc": driver = "clang"
        case "/Applications/Xcode.app/Contents/Developer/usr/bin/g++", "/usr/bin/g++": driver = "clang++"
        default: return nil
        }
        let cache = temp.appendingPathComponent("xcrun_db").path
        let lookup = Process()
        lookup.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        lookup.currentDirectoryURL = URL(fileURLWithPath: "/")
        lookup.arguments = ["--sdk", sdk, "--find", driver]
        lookup.environment = ["PATH":"/usr/bin:/bin", "HOME":temp.path, "TMPDIR":temp.path,
                              "xcrun_db":cache]
        lookup.standardInput = FileHandle.nullDevice
        lookup.standardOutput = FileHandle.nullDevice
        lookup.standardError = FileHandle.nullDevice
        // Even if the lookup fails or times out, keep the shim's cache in
        // this build's directory. Its default per-user cache isn't writable
        // inside the project sandbox.
        let finished = DispatchSemaphore(value: 0)
        lookup.terminationHandler = { _ in finished.signal() }
        do { try lookup.run() } catch { return cache }
        let deadline = ContinuousClock.now.advanced(by: .seconds(10))
        while finished.wait(timeout: .now() + .milliseconds(25)) == .timedOut && lookup.isRunning {
            if stop.isCancelled || stop.hasInstructions || ContinuousClock.now >= deadline {
                if lookup.isRunning { kill(lookup.processIdentifier, SIGKILL) }
                lookup.waitUntilExit()
                break
            }
        }
        return cache
    }

    private func resetBuild() {
        clearRunVerification()
        builtSources = nil
        projectImage = nil
        lastProjectRunner = nil
        verifiedBinary = nil
        runDirectory = nil
    }

    func build() throws -> ProcessResult {
        try stop.checkBeforeAction()
        resetBuild()
        let inputs = try sourceDigests()
        guard !inputs.isEmpty else { throw EngineError("Supply the project build command and arguments. The no-argument build compiles Swift sources.") }
        if inputs["Package.swift"] != nil {
            let args = String(decoding: try JSONEncoder().encode(["build"] + ProjectCommand.swiftPackageOptions), as: UTF8.self)
            throw EngineError("Package.swift is a manifest. Use build with command=swift and arguments=\(args) for a local package inside the host sandbox, or compile just the executable sources with swiftc.")
        }
        let stage = try snapshot(inputs, all: false)
        defer { try? manager.removeItem(at: stage) }
        let candidate = "program-" + UUID().uuidString
        let args = inputs.keys.sorted().map { "./" + $0 }
        try authorizeCommand("build", "swiftc", args, input: "")
        if permission == "approved-once", try inputs != sourceDigests() { throw EngineError("Sources changed during approval") }
        let tools = try toolchain()
        let options = ["-sdk", tools.sdk.path, "-tools-directory", tools.compiler.deletingLastPathComponent().path,
                       "-o", candidate]
        let result = try process(tools.compiler.path, options + args, input: "", kind: .build, directory: stage)
        if result.status == 0 {
            guard try inputs == sourceDigests() else { throw EngineError("Source files changed during compilation") }
            let data = try WorkspaceFiles(stage).read(candidate, limit: 256 << 20)
            let previous = try journal.exists("program") ? try journal.read("program", limit: 256 << 20) : nil
            try journal.write("program", data: data, replacing: previous, mode: 0o755)
            verifiedBinary = Data(SHA256.hash(data: data))
            builtSources = inputs
        }
        return result
    }

    func buildProject(_ command: String, arguments: [String]) throws -> ProcessResult {
        try stop.checkBeforeAction()
        resetBuild()
        let inputs = try sourceDigests(all: true)
        guard !inputs.isEmpty else { throw EngineError("Build needs workspace files") }
        let stage = try snapshot(inputs)
        defer { try? manager.removeItem(at: stage) }
        let executable = try ProjectCommand.executable(command, in: stage)
        try authorizeCommand("build", command, arguments, input: "")
        if permission == "approved-once", try inputs != sourceDigests(all: true) { throw EngineError("Workspace changed during approval") }
        var result = try process(executable.path, arguments, input: "", kind: .build, directory: stage)
        if result.status != 0, let hint = ProjectCommand.buildHint(command, arguments: arguments, output: result.output) {
            return ProcessResult(status: result.status, output: result.output + "\n" + hint, logs: result.logs)
        }
        if result.status == 0 {
            guard try inputs == sourceDigests(all: true) else { throw EngineError("Workspace changed during the build") }
            let image = state.appendingPathComponent("build-" + UUID().uuidString)
            let fingerprint = try ProjectCommand.fingerprint(stage, stop: stop)
            try journal.checkIdentity()
            try manager.moveItem(at: stage, to: image)
            verifiedBinary = fingerprint
            result.artifact = image.lastPathComponent
            projectImage = image
            builtSources = inputs
        }
        return result
    }

    func verified() throws -> Bool {
        guard let verifiedBinary, let builtSources else { return false }
        try journal.checkIdentity()
        if let projectImage {
            return try manager.fileExists(atPath: projectImage.path) && builtSources == sourceDigests(all: true) &&
                verifiedBinary == ProjectCommand.fingerprint(projectImage, stop: stop)
        }
        return try builtSources == sourceDigests() && verifiedBinary == journal.digest("program", includeMode: false)
    }

    private func prepareRunCopy() throws -> URL {
        if let runDirectory { return runDirectory }
        let directory: URL
        if let image = projectImage {
            directory = temp.appendingPathComponent("run-" + UUID().uuidString)
            try manager.copyItem(at: image, to: directory)
        } else {
            directory = try snapshot(sourceDigests(all: true))
        }
        runDirectory = directory
        return directory
    }

    func createFixture(_ fixture: TestFixture) throws {
        try stop.checkBeforeAction()
        guard try verified() else { throw EngineError("Build before adding temporary test inputs.") }
        let copy = try WorkspaceFiles(prepareRunCopy())
        let path = fixture.path
        guard try !copy.exists(path), try !sources.exists(path) else {
            throw EngineError("Test data must have a new path. Existing files cannot be replaced.")
        }
        if let image = projectImage, try WorkspaceFiles(image).exists(path) {
            throw EngineError("Test data cannot replace a build input")
        }
        try authorize(.fixture, tool: "create_fixture", title: access.text("Create test data in the build copy?", "作業用コピーにテストデータを作成しますか？"),
                      details: fixture.description + access.text("\n\nProject files stay unchanged. Rebuilding discards test data. The action remains in the history.", "\n\n元のファイルは変更しません。再ビルドするとテストデータは消え、操作記録は残ります。"))
        if permission == "approved-once" {
            guard try verified(), try !sources.exists(path), try !copy.exists(path) else {
                throw EngineError("The build or test path changed during approval")
            }
        }
        try willExecute()
        switch fixture.kind {
        case let .file(text): try copy.write(path, data: Data(text.utf8))
        case .directory: try copy.mkdir(path, parents: true)
        case let .link(target):
            let checked = try WorkspacePaths.linkTarget(target, at: path) { _ = try copy.exists($0) }
            try copy.createLink(path, to: checked, parents: true)
            runLinks[path] = checked
        }
        comparisons.addedFixture()
    }

    func run(_ args: [String], stdin: String, expectedExit: Int32 = 0, command: String? = nil,
             expectedStdout: String? = nil, expectedStderr: String? = nil) throws -> ProcessResult {
        lastRunPassed = false
        let runner = command ?? lastProjectRunner
        if expectedExit == 0 || runner != lastProjectRunner { normalRunPassed = false }
        guard try verified() else { throw EngineError("Build the current source files before running") }
        var result: ProcessResult
        if let image = projectImage {
            guard let command = runner else { throw EngineError("Supply the built executable or interpreter in run_program.command") }
            // A local executable must also exist in the original build.
            // New test data may persist, but never replace a build input.
            try ProjectCommand.validateRunner(command, in: image)
            let reusing = runDirectory != nil
            let copy = try prepareRunCopy()
            let executable = try ProjectCommand.executable(command, in: copy)
            try authorizeCommand("run_program", command, args, input: stdin)
            do {
                guard try verifiedBinary == ProjectCommand.fingerprint(copy, original: reusing ? image : nil, fixtureLinks: runLinks, stop: stop),
                      try verified() else {
                    throw EngineError("A build file changed before execution. Rebuild first.")
                }
            } catch {
                runDirectory = nil
                throw error
            }
            result = try process(executable.path, args, input: stdin, kind: .project, directory: copy)
        } else {
            guard command == nil else { throw EngineError("Omit command to run the built Swift executable") }
            try authorizeCommand("run_program", "program", args, input: stdin)
            guard try verified() else { throw EngineError("Build changed before execution") }
            let directory = try prepareRunCopy()
            let executable = temp.appendingPathComponent("program-" + UUID().uuidString)
            defer { try? manager.removeItem(at: executable) }
            guard try journal.digest("program", includeMode: false, copyingTo: executable) == verifiedBinary else {
                throw EngineError("Program changed before execution")
            }
            result = try process(executable.path, args, input: stdin, kind: .program, directory: directory)
        }
        try result.check("stdout", expected: expectedStdout, in: journal)
        try result.check("stderr", expected: expectedStderr, in: journal)
        result.comparison = try comparisons.observe(result, in: journal, mode: access.mode, command: runner, arguments: args,
                                                   input: stdin, expectedExit: expectedExit,
                                                   checkedStdout: expectedStdout != nil, checkedStderr: expectedStderr != nil)
        if result.matches(exit: expectedExit) {
            lastProjectRunner = runner
            if result.status == 0 { normalRunPassed = true }
            lastRunPassed = normalRunPassed
        }
        return result
    }

    func utility(_ name: String, arguments: [String], input: String) throws -> ProcessResult {
        if name.contains(" ") {
            // Accept only the two documented informational query forms.
            // No shell parsing or splitting of file names and project commands.
            let pair = name.split(separator: " ").map(String.init)
            if arguments.isEmpty, pair.count == 2,
               pair[0] == "which" || ProjectCommand.isVersionQuery(pair[0], [pair[1]]) {
                return try utility(pair[0], arguments: [pair[1]], input: input)
            }
            throw EngineError("Provide one utility name in command. Put options and paths in the arguments JSON array.")
        }
        if name == "which" {
            guard arguments.count == 1, input.isEmpty else { throw EngineError("Use which NAME for one installed tool") }
            let tool = try ProjectCommand.installed(arguments[0])
            try authorizeCommand("run_command", name, arguments, input: "")
            return ProcessResult(status: 0, output: tool.path + "\n", logs: [:])
        }
        if ProjectCommand.isVersionQuery(name, arguments) {
            guard input.isEmpty else { throw EngineError("Version queries do not accept input") }
            let tool = try ProjectCommand.installed(name)
            try authorizeCommand("run_command", name, arguments, input: "")
            let empty = temp.appendingPathComponent("version-" + UUID().uuidString, isDirectory: true)
            try manager.createDirectory(at: empty, withIntermediateDirectories: false)
            defer { try? manager.removeItem(at: empty) }
            return try process(tool.path, arguments, input: "", kind: .project, directory: empty)
        }
        if name == "mkdir" {
            let parents = arguments.first == "-p"
            let paths = arguments.dropFirst(parents ? 1 : 0)
            guard !paths.isEmpty, paths.count <= 32 else { throw EngineError("Use mkdir [-p] DIRECTORY ...") }
            for path in paths { try WorkspacePaths.validate(path) }
            try authorizeCommand("run_command", name, arguments, input: "",
                                 effect: paths.contains(where: protectedPath) ? .protectedChange : .create)
            for path in paths {
                try stop.checkBeforeAction()
                try sources.mkdir(path, parents: parents)
                fixtureDirectories.insert(path)
            }
            runDirectory = nil
            return ProcessResult(status: 0, output: "", logs: [:])
        }
        if name == "ln" {
            guard arguments.count == 3, arguments[0] == "-s", !arguments[1].isEmpty,
                  arguments[1].utf8.first != 47, !arguments[1].utf8.contains(0) else {
                throw EngineError("Use ln -s TARGET LINK with relative paths inside the workspace")
            }
            let target = try WorkspacePaths.linkTarget(arguments[1], at: arguments[2]) { _ = try path($0) }
            let from = WorkspacePaths.components(arguments[2]).dropLast()
            try authorizeCommand("run_command", name, ["-s", target, arguments[2]], input: "",
                                 effect: protectedPath(arguments[2]) ? .protectedChange : .create)
            try sources.createLink(arguments[2], to: target)
            if !from.isEmpty { fixtureDirectories.insert(from.joined(separator: "/")) }
            fixtureLinks[arguments[2]] = target
            runDirectory = nil
            return ProcessResult(status: 0, output: "", logs: [:])
        }
        let commands = ["ls":"/bin/ls","cat":"/bin/cat","sort":"/usr/bin/sort",
                        "wc":"/usr/bin/wc","cmp":"/usr/bin/cmp","diff":"/usr/bin/diff","test":"/bin/test"]
        guard let cmd = commands[name] else {
            var message = "run_command only supports workspace utilities. For project tests, first compile or syntax-check the current sources with build, then use run_program."
            if let hint = ProjectCommand.versionHint(name) { message += " " + hint }
            throw EngineError(message)
        }
        try authorizeCommand("run_command", name, arguments, input: input)
        let copy = try snapshot(sourceDigests(all: true))
        defer { try? manager.removeItem(at: copy) }
        return try process(cmd, arguments, input: input, kind: .utility, directory: copy)
    }

    func repository(path: String?, staged: String?) throws -> String {
        let query = try RepositoryQuery(root: root, path: path, staged: staged)
        let tool = path == nil ? "git_status" : "git_diff"
        let scope = path.map { (query.staged ? access.text("Staged diff", "ステージ済みの差分") : access.text("Unstaged diff", "未ステージの差分")) + "\n" + $0 }
            ?? access.text("Changed files", "変更されたファイル")
        try authorize(.repository, tool: tool, title: access.text("Read Git data?", "ローカルのGit情報を読み取りますか？"),
                      details: scope + access.text("\n\nAirin will read a copy of the files, local history and the Git index.\n\n", "\n\nファイルのコピー、ローカルの履歴、Gitのインデックスを読みます。\n\n") +
                        String(decoding: JSONEncoder().encode(["git"] + query.arguments), as: UTF8.self))
        let inputs: [String: Data]
        if let path {
            _ = try read(path, observe: false)
            inputs = [path: try sources.digest(path, includeMode: true, budget: FileBudget(), stop: stop)]
        } else {
            inputs = try sourceDigests(all: true)
        }
        let copy = try snapshot(inputs, includeFixtures: false)
        defer { try? manager.removeItem(at: copy) }
        try query.prepare(in: copy)
        return try process(query.executable.path, query.arguments, input: "", kind: .utility,
                           directory: copy, repository: query).output
    }

    func record(_ event: AgentEvent) throws {
        let (out, _) = try journal.file("events.jsonl", flags: O_WRONLY | O_CREAT | O_APPEND)
        defer { try? out.close() }
        try out.write(contentsOf: JSONEncoder().encode(event) + [10])
    }

    private func authorizeCommand(_ tool: String, _ command: String, _ arguments: [String],
                                  input: String, effect: ToolEffect = .execute, origin: String = "") throws {
        let argv = [command] + arguments
        guard argv.count <= 2048, !argv.contains(where: { $0.utf8.contains(0) }),
              argv.reduce(0, { $0 + $1.utf8.count }) <= 128 << 10, input.utf8.count <= 1 << 20 else {
            throw EngineError("Invalid or oversized command, arguments or stdin")
        }
        if access.mode == .verify, access.routed, !access.allowsRepeatedCheck, tool == "build" || tool == "run_program" {
            try checks.prepare(argv, input: input)
        }
        let description = effect == .execute ? access.text("Run in an isolated copy?", "作業用コピーで実行しますか？") : access.text("Change the project folder?", "プロジェクト内のファイルを変更しますか？")
        try authorize(effect, tool: tool, title: description,
                      details: origin + String(decoding: JSONEncoder().encode(argv), as: UTF8.self) +
                      (input.isEmpty ? "" : access.text("\n\nStandard input (\(input.utf8.count) bytes)\n", "\n\n標準入力（\(input.utf8.count)バイト）\n") + input))
    }

    func runSkill(_ script: SkillScript, from selected: GuidanceSession.Active,
                  arguments: [String], input: String) throws -> (ProcessResult, String) {
        let command = try ProjectCommand.installed(script.interpreter).path
        let info = selected.entry.info
        let limit = 16 << 20
        var remaining = limit
        var resources = [(String, Data)]()
        var manifest = ""
        for name in script.files {
            let data = try selected.files.read(name, limit: remaining)
            remaining -= data.count
            resources.append((name, data))
            manifest += name + " SHA-256 " + guidanceDigest(data) + "\n"
        }
        let folder = ".skill-" + UUID().uuidString + "/"
        let argv = [folder + script.path] + arguments
        try authorizeCommand("run_skill_script", command, argv, input: input, origin: info.source + "\n" + manifest)
        // Confirm the reviewed bytes again and execute exactly that copy.
        for (name, data) in resources {
            guard try selected.files.read(name, limit: data.count) == data else {
                throw EngineError("Skill file changed during approval")
            }
        }
        // Keep a fresh output area. An existing workspace file must not be
        // presented as something the skill has just produced.
        let inputs = try sourceDigests(all: true).filter {
            WorkspacePaths.components($0.key).first?.lowercased() != "outputs"
        }
        let directory = try snapshot(inputs, includeFixtures: false)
        defer { try? manager.removeItem(at: directory) }
        let files = try WorkspaceFiles(directory)
        for (name, data) in resources { try files.write(folder + name, data: data) }
        try files.mkdir("outputs", parents: false)
        let result = try process(command, argv, input: input, kind: .skill, directory: directory)
        if result.status == 0 {
            if let prior = skillOutputs.removeValue(forKey: info.id) { try? manager.removeItem(at: prior.url) }
            if try files.entryType("outputs") == S_IFDIR {
                let output = temp.appendingPathComponent("outputs-" + UUID().uuidString)
                try manager.moveItem(at: directory.appendingPathComponent("outputs"), to: output)
                skillOutputs[info.id] = try WorkspaceFiles(output)
            }
        }
        return (result, guidanceDigest(Data(manifest.utf8)))
    }

    private enum CommandKind { case build, project, program, utility, skill }

    private func process(_ command: String, _ args: [String], input: String, kind: CommandKind, directory: URL, repository: RepositoryQuery? = nil) throws -> ProcessResult {
        try stop.checkBeforeAction()
        let id = UUID().uuidString
        // Use the same private directory whether a compiler reads TMPDIR
        // directly or asks Darwin for the per-user temporary directory.
        let processTemp = temp.deletingLastPathComponent().appendingPathComponent("qwen-run-" + id, isDirectory: true)
        try manager.createDirectory(at: processTemp, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? manager.removeItem(at: processTemp) }
        let inputURL = processTemp.appendingPathComponent(id + ".in")
        try Data(input.utf8).write(to: inputURL)
        func logHandle(_ suffix: String) throws -> FileHandle {
            let fd = open(processTemp.appendingPathComponent(id + suffix).path,O_CREAT | O_EXCL | O_NOFOLLOW | O_RDWR,0o600)
            guard fd >= 0 else { throw EngineError("Cannot create process log") }
            return FileHandle(fileDescriptor:fd,closeOnDealloc:true)
        }
        let stdout = try logHandle(".out"), stderr = try logHandle(".err"), stdin = try FileHandle(forReadingFrom:inputURL)
        defer { try? stdout.close(); try? stderr.close(); try? stdin.close() }
        let programPolicy = """
        (deny default)
        (import "system.sb")
        (deny network* file-write*)
        (allow process-exec (literal (param "EXE")))
        (allow file-read-metadata sysctl-read)
        (allow file-read* (subpath "/System") (subpath "/usr/lib") (subpath "/Library/Apple") (literal "/dev/null") (literal "/dev/urandom") (subpath (param "PROJECT")) (subpath (param "TEMP")))
        (allow file-write* (subpath (param "TEMP")) (literal "/dev/null"))
        (allow file-read* file-map-executable (literal (param "EXE")))
        """
        var policy: String
        switch kind {
        case .project, .build, .skill: policy = ProjectCommand.policy
        case .program: policy = programPolicy + "\n(allow file-write* (subpath (param \"PROJECT\")))"
        case .utility: policy = programPolicy
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
        func canonical(_ url: URL) -> String {
            if let name = realpath(url.path, nil) { defer { free(name) }; return String(cString:name) }
            return url.path
        }
        // An original project can itself live under a readable toolchain
        // directory. Access the isolated copy even in that case.
        var parameters = ["-D", "ORIGINAL=" + root.path]
        if let repository {
            try repository.objects.checkIdentity()
            parameters += ["-D", "OBJECTS=" + repository.objects.url.path]
            policy += """

            (deny file-read-data (require-all (subpath (param "ORIGINAL")) (require-not (subpath (param "OBJECTS")))))
            (allow file-read* (subpath (param "OBJECTS")))
            (deny process-fork)
            """
        } else {
            policy += "\n(deny file-read-data file-write* (subpath (param \"ORIGINAL\")))"
        }
        p.arguments = parameters + ["-D", "TEMP=" + canonical(processTemp), "-D", "PROJECT=" + canonical(directory),
                       "-D", "EXE=" + canonical(URL(fileURLWithPath: command)),
                       "-p", "(version 1)\n" + policy, command] + args
        p.currentDirectoryURL = directory
        // Foundation uses Darwin's per-user temporary directory for atomic saves.
        // TMPDIR alone does not redirect its item-replacement directories.
        p.environment = ["PATH":"/usr/bin:/bin","HOME":processTemp.path,"TMPDIR":processTemp.path,"LC_CTYPE":"UTF-8",
                         "DIRHELPER_USER_DIR_SUFFIX":processTemp.lastPathComponent,
                         "CLANG_MODULE_CACHE_PATH":processTemp.appendingPathComponent("modules").path]
        if let repository {
            p.environment?["GIT_CONFIG_NOSYSTEM"] = "1"
            p.environment?["GIT_CONFIG_GLOBAL"] = "/dev/null"
            p.environment?["GIT_ATTR_NOSYSTEM"] = "1"
            p.environment?["GIT_TERMINAL_PROMPT"] = "0"
            p.environment?["GIT_OBJECT_DIRECTORY"] = repository.objects.url.path
            p.environment?["GIT_WORK_TREE"] = directory.path
            p.environment?["GIT_DIR"] = directory.appendingPathComponent(".git").path
        }
        if kind == .build || kind == .project || kind == .skill {
            p.environment?["PATH"] = ProjectCommand.searchPath.joined(separator:":")
            if let sdk = try? toolchain().sdk.path {
                p.environment?["SDKROOT"] = sdk
                // Never reuse a cache after project code has run.
                if kind == .build, let cache = compilerLookupCache(command, sdk: sdk, temp: processTemp) {
                    p.environment?["xcrun_db"] = cache
                }
            }
            p.environment?["GOCACHE"] = processTemp.appendingPathComponent("go-cache").path
            p.environment?["GOPROXY"] = "off"
            p.environment?["GOTOOLCHAIN"] = "local"
            p.environment?["PYTHONDONTWRITEBYTECODE"] = "1"
            // Apple's Ruby consults system gem directories even with a
            // private GEM_HOME. Keep the system interpreter offline and local.
            if command == "/usr/bin/ruby" { p.environment?["RUBYOPT"] = "--disable-gems" }
        }
        p.standardInput = stdin; p.standardOutput = stdout; p.standardError = stderr
        try willExecute()
        try p.run()
        let pid = p.processIdentifier
        let hasGroup = pid > 1 && getpgid(pid) == pid
        let deadline = ContinuousClock.now.advanced(by: .seconds(kind == .build ? 120 : 20))
        var failure: String?
        func size(_ handle: FileHandle) -> Int64 {
            var statbuf = stat()
            return fstat(handle.fileDescriptor,&statbuf) == 0 ? statbuf.st_size : 0
        }
        let limit = 4_194_304
        while p.isRunning {
            if stop.isCancelled || stop.hasInstructions || ContinuousClock.now >= deadline || size(stdout)+size(stderr) > limit {
                if hasGroup { kill(-pid, SIGKILL) } else { kill(pid, SIGKILL) }
                failure = stop.isCancelled ? "Cancelled" : "Process exceeded its time or output limit"
                break
            }
            Thread.sleep(forTimeInterval: 0.04)
        }
        p.waitUntilExit()
        if hasGroup { kill(-pid, SIGKILL) }
        if p.terminationReason != .exit && failure == nil { failure = "Terminated by signal \(p.terminationStatus)" }
        if size(stdout)+size(stderr) > limit { failure = "Process exceeded its output limit" }
        if let repository {
            try stop.checkBeforeAction()
            guard failure == nil, p.terminationStatus == 0 else {
                throw EngineError(failure ?? "Cannot inspect this Git checkout (exit \(p.terminationStatus))")
            }
            try stdout.seek(toOffset: 0)
            let filtered = try repository.output(stdout.read(upToCount: limit) ?? Data(), original: sources)
            return ProcessResult(status: 0, output: filtered, logs: [:])
        }
        func capture(_ handle: FileHandle, log: String) throws -> String {
            try handle.seek(toOffset:0)
            let data = try handle.read(upToCount:limit) ?? Data()
            if kind != .skill { try journal.write(log, data: data) }
            return String(decoding:data.count > 12000 ? Data(data.prefix(6000)) + Data("\n…\n".utf8) + Data(data.suffix(6000)) : data,as:UTF8.self)
        }
        let outName = id + ".stdout.log", errName = id + ".stderr.log"
        let out = try capture(stdout,log:outName), err = try capture(stderr,log:errName)
        try stop.checkBeforeAction()
        let output = [failure,out.isEmpty ? nil : out,err.isEmpty ? nil : "stderr:\n" + err].compactMap { $0 }.joined(separator:"\n")
        return ProcessResult(status:failure == nil ? p.terminationStatus : -1,output:output,logs:kind == .skill ? [:] : ["stdout":outName,"stderr":errName])
    }
}

