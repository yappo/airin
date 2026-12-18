import Foundation

/// Grants apply to one invocation of implement(). They never come from a
/// project file, a previous journal, a tool response, or model-generated text.
public enum ToolMode: String, Sendable, CaseIterable {
    case standard
    case confirm
    case workspace
    case readOnly = "read-only"
    case verify

    public var isTemporary: Bool {
        switch self {
        case .standard, .confirm, .workspace: false
        case .readOnly, .verify: true
        }
    }

    // A missing positional value must not turn the next permission flag
    // into a request running with the default write access.
    package static func isOptionToken(_ value: String) -> Bool {
        value.hasPrefix("--") && !value.contains(where: \.isWhitespace)
    }

    public var title: String {
        switch self {
        case .standard: "Standard"
        case .confirm: "Always Ask"
        case .workspace: "Auto Edit"
        case .readOnly: "Read Only"
        case .verify: "Verify Only"
        }
    }

    public var explanation: String {
        switch self {
        case .standard: "Airin asks before editing existing files or settings. It can create files and run code in an isolated copy automatically."
        case .confirm: "Ask before every file change, build or command."
        case .workspace: "Allow automatic edits to existing files for this request. Airin still asks before moves, deletions and settings changes."
        case .readOnly: "Inspect files without saving results or running the project. Git access requires approval."
        case .verify: "Build and test in an isolated copy. Project files stay unchanged and results are not saved. Git access requires approval."
        }
    }
}

public struct ToolAccess: Sendable {
    public let mode: ToolMode
    let present: (@Sendable (AgentInteraction) -> Void)?
    package var web: WebAccess = .off
    var context: TurnContext?
    var confirmExecution = false
    var allowsRepeatedCheck = false
    // An optional additional restriction, never a source of tool arguments.
    var requestedCommand: [String]?
    var objective: String?
    var projectRecord: String?
    func text(_ english: String, _ japanese: String) -> String { context?.text(english, japanese) ?? english }
    var routed = false

    public init(mode: ToolMode = .standard, present: (@Sendable (AgentInteraction) -> Void)? = nil) {
        self.mode = mode
        self.present = present
    }
}

/// A fresh one-shot channel for each prompt. A clarification cannot grant a
/// permission, and a delayed response cannot apply to the next operation.
public final class AgentInteraction: Identifiable, @unchecked Sendable {
    public enum Kind: Sendable { case permission, question }
    public enum Response: Equatable, Sendable {
        case allowOnce, deny, answer(String)
        case search(query: String, allowParallel: Bool)
    }

    public let id = UUID()
    public let kind: Kind
    public let workspace: URL
    private let destination: String?
    public let tool: String
    public let title: String
    package let japanese: Bool
    package let purpose: String
    public let details: String
    package let webQuery: String?
    package let allowBackupChoice: Bool
    private let condition = NSCondition()
    private var response: Response?
    private var closed = false

    init(kind: Kind, workspace: URL, tool: String, title: String, details: String, destination: String? = nil,
         webQuery: String? = nil, allowBackupChoice: Bool = false,
         context: TurnContext? = nil, purpose: String? = nil) {
        japanese = context?.japanese == true
        self.purpose = Self.display(purpose ?? "")
        self.kind = kind
        self.workspace = workspace
        self.destination = destination
        self.tool = tool
        self.title = title
        self.details = Self.display(details)
        self.webQuery = webQuery
        self.allowBackupChoice = allowBackupChoice
    }

    public var displayWorkspace: String { Self.display(destination ?? workspace.path) }

    /// A connector can wait for the user without blocking a Swift worker thread.
    func approve(stop: StopToken) async throws -> Bool {
        defer { condition.withLock { closed = true } }
        while true {
            try stop.checkBeforeAction()
            try Task.checkCancellation()
            if let value = condition.withLock({ response }) { return value == .allowOnce }
            try await Task.sleep(for: .milliseconds(60))
        }
    }

    /// Render control sequences as text, including terminal escapes and
    /// bidirectional overrides in a proposed patch. Keep genuine line breaks.
    package static func display(_ string: String) -> String {
        var visible = ""
        for scalar in string.unicodeScalars {
            if scalar != "\n" && scalar != "\t" &&
                (scalar.properties.generalCategory == .control || scalar.properties.isBidiControl) {
                visible += String(format: "\\u{%04X}", scalar.value)
            } else { visible.unicodeScalars.append(scalar) }
        }
        return visible
    }

    @discardableResult
    public func respond(_ value: Response) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard !closed, response == nil else { return false }
        switch (kind, value) {
        case (.permission, .allowOnce), (_, .deny): break
        case let (.permission, .search(query, backup)):
            guard webQuery != nil, !backup || allowBackupChoice,
                  (try? WebPolicy.query(query)) == query else { return false }
        case let (.question, .answer(text)):
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  text.utf8.count <= 8192 else { return false }
        default: return false
        }
        response = value
        condition.signal()
        return true
    }

    func wait(stop: StopToken) throws -> Response {
        condition.lock()
        defer { closed = true; condition.unlock() }
        while response == nil {
            try stop.checkBeforeAction()
            _ = condition.wait(until: Date(timeIntervalSinceNow: 0.08))
        }
        try stop.checkBeforeAction()
        return response ?? .deny
    }
}

extension ToolAccess {
    /// Model commentary is optional, never authorization. Drop unsuitable
    /// text and use the host's action-specific declaration in its place.
    func publicPurpose(_ text: String?, for tools: [String]) -> String? {
        guard let text, text.count <= 300, !text.contains(where: \.isNewline),
              !text.contains("<"), !text.contains(">"), !text.contains("\u{60}"),
              (try? WebPolicy.query(text)) == text else { return nil }
        func mentions(_ pattern: String) -> Bool {
            text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
        }
        if context?.japanese == true {
            guard mentions(#"[\p{sc=Hiragana}\p{sc=Katakana}]"#),
                  !JapaneseProse(text, request: objective ?? "").needsCorrection else { return nil }
        } else if context?.language == "en", mentions(#"[\p{sc=Hiragana}\p{sc=Katakana}]"#) { return nil }
        // Suppress conflicting, premature or misleading statements. The
        // actual command, destination and scope always come from the host.
        guard !mentions(#"承認済|許可済|送信済|実行済|削除済|許可不要|自動承認|(?:already|permission|approved|no consent)\b"#) else { return nil }
        let operations = Set(tools)
        let transfers: Set<String> = ["web_search", "web_fetch", "web_read"]
        let commands: Set<String> = ["build", "run_program", "run_command", "run_skill_script"]
        let writes: Set<String> = ["edit_file", "write_file", "delete_file", "move_file", "copy_skill_asset", "create_fixture", "run_command"]
        let changes = !operations.isDisjoint(with: writes)
        let sends = !operations.isDisjoint(with: transfers)
        let runs = !operations.isDisjoint(with: commands)
        if changes || sends || runs {
            guard !mentions(#"見るだけ|読むだけ|読み取り専用|確認するだけ|変更しません|行いません|送信しません|実行しません|read.only|only (?:look|read)|won't|will not|no (?:changes|edits|network)"#) else { return nil }
        }
        if !changes && mentions(#"(?:削除|編集|上書き|変更|作成|移動)(?:し|を行)|\b(?:delet|edit|writ|remov|mov|overwrit)\w*"#) { return nil }
        if !operations.contains("delete_file") && mentions(#"削除します|\bdelete\b"#) { return nil }
        if !sends && mentions(#"送信します|ウェブで検索|外部に送|\b(?:upload|send|browse online)\b"#) { return nil }
        if !runs && mentions(#"実行します|起動します|\b(?:execute|run the)\b"#) { return nil }
        return text
    }
}

struct SupersededTool: Error {}

extension StopToken {
    func checkBeforeAction() throws {
        try check()
        if hasInstructions { throw SupersededTool() }
    }
}

enum ToolEffect {
    case create, replace, move, delete, protectedChange, execute, fixture, repository

    func allowed(in mode: ToolMode) -> Bool {
        switch mode {
        case .readOnly: self == .repository
        case .verify: self == .repository || self == .execute || self == .fixture
        case .standard, .confirm, .workspace: true
        }
    }

    func needsApproval(in mode: ToolMode) -> Bool {
        switch self {
        case .protectedChange, .delete, .move, .repository: true
        case .replace: mode != .workspace
        case .create, .execute, .fixture: mode == .confirm
        }
    }
}

struct PermissionDenied: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// The model proposes tool arguments. Only the host makes this decision,
/// after resolving the paths, executable, actual stdin and replacement text.
extension CodingWorkspace {
    private func response(to prompt: AgentInteraction, via present: (AgentInteraction) -> Void) throws -> AgentInteraction.Response {
        // Terminal presentation can itself block on user input.
        let start = toolTimer.map { _ in ProcessInfo.processInfo.systemUptime }
        defer { if let start { toolTimer?.waited(ProcessInfo.processInfo.systemUptime - start) } }
        present(prompt)
        return try prompt.wait(stop: stop)
    }

    func authorize(_ effect: ToolEffect, tool: String, title: String,
                   details: @autoclosure () throws -> String) throws {
        try stop.checkBeforeAction()
        guard effect.allowed(in: access.mode) else {
            permission = access.mode.rawValue
            throw PermissionDenied("This action is unavailable in \(access.mode.title) mode.")
        }
        guard effect.needsApproval(in: access.confirmExecution ? .confirm : access.mode) else {
            permission = "automatic"
            return
        }
        guard let present = access.present else {
            permission = "unavailable"
            throw PermissionDenied("This action requires approval. Resume in an interactive window or terminal.")
        }
        let reason: String = switch effect {
        case .execute: access.text("I want to check the behavior with this command in a separate copy.",
                                   "動作を検証するため、作業用コピーで次のコマンドを実行します。")
        case .repository: access.text("I need the local Git changes to distinguish the work under review.",
                                      "今回の変更箇所を特定するため、ローカルのGitの情報を参照します。")
        case .fixture: access.text("I need test inputs to check the requested behavior.",
                                   "指定された動作を確認するため、テスト用の入力を用意します。")
        case .move: access.text("I propose moving the file to the destination below.", "次のファイルを指定先に移します。")
        case .delete: access.text("I propose removing this file and retaining a recovery copy.",
                                  "このファイルをプロジェクトから削除し、復元用のコピーを残します。")
        default: access.text("I propose the following change to the project.", "依頼に沿って、次の内容をプロジェクトに反映します。")
        }
        let prompt = AgentInteraction(kind: .permission, workspace: root, tool: tool,
                                      title: title, details: try details(), context: access.context,
                                      purpose: access.publicPurpose(currentPurpose, for: [tool]) ?? reason)
        permission = "pending"
        guard try response(to: prompt, via: present) == .allowOnce else {
            permission = "denied"
            throw PermissionDenied(access.text("This action was denied. Work stopped before it ran.", "この操作は拒否されたため実行せず、作業を停止しました。"))
        }
        permission = "approved-once"
        try stop.checkBeforeAction()
    }

    func clarify(_ question: String) throws -> String {
        guard !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              question.utf8.count <= 2048 else { throw EngineError("Expected a concise question") }
        // A clarification is model-authored prose. Ask for a corrected
        // question before showing it. Never translate the actual user data.
        if access.context?.japanese == true {
            guard question.range(of: #"[\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Han}]"#,
                                 options: .regularExpression) != nil,
                  !JapaneseProse(question, request: access.objective ?? "").needsCorrection else {
                throw EngineError("利用者にはまだ質問していません。確認したい内容を日本語で質問してください。")
            }
        } else if access.context?.language == "en",
                  question.range(of: #"\p{sc=Hiragana}"#, options: .regularExpression) != nil,
                  TurnContext(question).japanese {
            throw EngineError("No question was sent. Ask the user in English, preserving quoted material.")
        }
        guard let present = access.present else {
            throw EngineError("No interactive user is available. Use only known facts and do not assume consent.")
        }
        try stop.checkBeforeAction()
        let prompt = AgentInteraction(kind: .question, workspace: root, tool: "ask_user",
                                      title: access.text("Question about your request", "ご依頼についての確認"), details: question, context: access.context, purpose: currentPurpose)
        guard case let .answer(text) = try response(to: prompt, via: present) else {
            throw EngineError("The user skipped this question. No permission was granted.")
        }
        return text
    }
}

extension AgentEvent {
    package static func toolTitle(_ operation: String, japanese: Bool) -> String {
        func text(_ en: String, _ ja: String) -> String { japanese ? ja : en }
        return switch operation {
        case "connector_list": text("Check connector", "接続先を確認")
        case "connector_read": text("Read from connector", "接続先から取得")
        case "web_search": text("Web search", "ウェブ検索")
        case "web_fetch": text("Fetch page", "ページを取得")
        case "web_read": text("Read page", "ページを確認")
        case "guidance": text("Instructions", "指示")
        case "guidance_notice": text("Review instructions and skills", "指示とスキルを確認")
        case "guidance_retry": text("Check folder instructions", "フォルダの指示を確認")
        case "load_skill": text("Select skill", "スキル選択")
        case "read_skill_resource": text("Skill resources", "スキルの資料")
        case "copy_skill_asset": text("Copy asset", "素材をコピー")
        case "run_skill_script": text("Skill script", "スキルの実行")
        case "list_files": text("List files", "ファイル一覧")
        case "read_file": text("Read file", "ファイルを読む")
        case "create_fixture": text("Create test data", "テストデータ作成")
        case "read_run_file": text("Read from build copy", "作業用コピーを読む")
        case "search_files": text("Search", "検索")
        case "write_file": text("Write file", "ファイルの書き込み")
        case "edit_file": text("Edit file", "ファイルの編集")
        case "delete_file": text("Delete", "ファイルの削除")
        case "move_file": text("Move file", "ファイルの移動")
        case "show_changes": text("Review changes", "変更点を確認")
        case "git_status": text("Git status", "Gitの状態")
        case "git_diff": text("Git diff", "Gitの差分")
        case "read_log": text("Read log", "ログを読む")
        case "ask_user": text("Question", "質問")
        case "update_plan": text("Plan", "計画")
        case "denied": text("Permission denied", "許可の拒否")
        case "build": text("Build", "ビルド")
        case "run_program": text("Run", "プログラムの実行")
        case "run_command": text("Command", "コマンド")
        case "context": text("Context limit reached", "入力上限に到達")
        case "verification": text("Continue verification", "検証の状況")
        case "tool_error": text("Action failed", "操作に失敗")
        default: operation
        }
    }
}
