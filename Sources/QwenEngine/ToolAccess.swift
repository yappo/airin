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
        case .standard: "標準"
        case .confirm: "毎回確認"
        case .workspace: "自動編集"
        case .readOnly: "読み取り専用"
        case .verify: "検証のみ"
        }
    }

    public var explanation: String {
        switch self {
        case .standard: "既存ファイルの変更や設定の変更は確認します。新規作成と隔離したコピーでの実行は自動です。"
        case .confirm: "ファイルの変更と、ビルドやコマンドの実行を毎回確認します。"
        case .workspace: "この依頼では既存ファイルも自動で編集します。移動、削除、設定の変更などは確認します。"
        case .readOnly: "ファイルの調査だけを行います。保存とプロジェクトの実行は行いません。Git の参照は確認します。"
        case .verify: "隔離したコピーでビルドやテストを実行します。作業フォルダを変更せず、検証結果は保存しません。Git の参照は確認します。"
        }
    }
}

public struct ToolAccess: Sendable {
    public let mode: ToolMode
    let present: (@Sendable (AgentInteraction) -> Void)?
    package var web: WebAccess = .off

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
    public let details: String
    package let webQuery: String?
    package let allowBackupChoice: Bool
    private let condition = NSCondition()
    private var response: Response?
    private var closed = false

    init(kind: Kind, workspace: URL, tool: String, title: String, details: String, destination: String? = nil,
         webQuery: String? = nil, allowBackupChoice: Bool = false) {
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
    func authorize(_ effect: ToolEffect, tool: String, title: String,
                   details: @autoclosure () throws -> String) throws {
        try stop.checkBeforeAction()
        guard effect.allowed(in: access.mode) else {
            permission = access.mode.rawValue
            throw PermissionDenied("「\(access.mode.title)」では、この操作は実行できません。")
        }
        guard effect.needsApproval(in: access.mode) else {
            permission = "automatic"
            return
        }
        guard let present = access.present else {
            permission = "unavailable"
            throw PermissionDenied("確認が必要な操作を実行せずに停止しました。対話可能な画面または端末で再開してください。")
        }
        let prompt = AgentInteraction(kind: .permission, workspace: root, tool: tool,
                                      title: title, details: try details())
        permission = "pending"
        present(prompt)
        guard try prompt.wait(stop: stop) == .allowOnce else {
            permission = "denied"
            throw PermissionDenied("操作が許可されなかったため停止しました。実行内容を変更するには指示を追加して再開してください。")
        }
        permission = "approved-once"
        try stop.checkBeforeAction()
    }

    func clarify(_ question: String) throws -> String {
        guard !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              question.utf8.count <= 2048 else { throw EngineError("Expected a concise question") }
        guard let present = access.present else {
            throw EngineError("No interactive user is available. Use only known facts and do not assume consent.")
        }
        try stop.checkBeforeAction()
        let prompt = AgentInteraction(kind: .question, workspace: root, tool: "ask_user",
                                      title: "依頼内容についての質問", details: question)
        present(prompt)
        guard case let .answer(text) = try prompt.wait(stop: stop) else {
            throw EngineError("The user skipped this question. No permission was granted.")
        }
        return text
    }
}
