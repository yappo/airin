import Foundation
import Observation
import QwenEngine

/// A stable recipient for the lifetime of a run, even while a different conversation
/// is on screen. Never holds the connector bearer token or sends drafts on selection.
@MainActor @Observable
final class SessionPage: Identifiable {
    struct QueuedInstruction {
        let text: String
        let skills: [SkillInfo]
    }

    let id = UUID()
    let workspace: URL?
    let sessionID: UUID?
    let chat: Discussion?
    var saved: ProjectRecord
    var transient = ProjectRecord()
    var hasJournal = false
    var dialogue: ProjectDialogue?
    var loaded = false
    var toolMode: ToolMode = .standard
    var guidanceMode: GuidanceMode = .workspace
    var selectedSkills = [SkillInfo]()
    var appliedSources = [String]()
    var activeSkills = [String]()
    var queue = [QueuedInstruction]()
    var pending: [String] { queue.map(\.text) }
    var interaction: AgentInteraction?
    var interactionDraft = ""
    var allowBackup = false
    var started: Date?
    var stopping = false
    var progress = ""
    private var generatedBeforeTurn = 0
    var notice: String?
    var error: String?
    var unread = false
    var showReview = false
    var titleHint = ""
    var expanded = Set<UUID>()
    var expandedGroups = Set<UUID>()
    var scrollOffset: CGFloat?
    var language: String?
    var currentExplanation: String?
    var partialReply = ""
    var inputComposing = false
    var runID: UUID?
    private var projectDraft = ""
    var draft: String {
        get { chat?.draft ?? projectDraft }
        set {
            if let chat { chat.draft = newValue } else { projectDraft = newValue }
        }
    }
    var project: ProjectRecord {
        get { toolMode.isTemporary ? transient : saved }
        set { if toolMode.isTemporary { transient = newValue } else { saved = newValue } }
    }
    var title: String {
        if let chat { return chat.title }
        let request = saved.request.isEmpty ? titleHint : saved.request
        let title = request.split(whereSeparator: \.isNewline).first ?? ""
        return title.isEmpty ? "New Session" : String(title.prefix(55))
    }
    func text(_ en: String, _ ja: String) -> String { language == "ja" ? ja : en }

    // The counters in the monitor cover the whole request. Show the position
    // in this turn, but keep the same average over active model time.
    func updateProgress(_ sample: InferenceSnapshot) {
        let reading = sample.phase == .prefill
        if reading { generatedBeforeTurn = sample.generatedTokens }
        let count = reading ? sample.inputTokens : sample.generatedTokens
        let seconds = reading ? sample.prefillSeconds : sample.decodeSeconds
        let position = reading ? "\(sample.promptPosition) / \(sample.promptLength)"
                               : String(sample.generatedTokens - generatedBeforeTurn)
        let speed = count > 0 && seconds > 0 ? String(format: " (%.1f tok/s)", Double(count) / seconds) : ""
        progress = tokenProgress(reading: reading, position: position, speed: speed)
    }

    private func tokenProgress(reading: Bool, position: String, speed: String) -> String {
        let phase = reading ? text("Reading ", "読み込み中　") : text("Generating ", "出力中　")
        return phase + position + text(position == "1" ? " token" : " tokens", " トークン") + speed
    }

    func updateProgress(_ message: String) {
        if message.hasPrefix("Reading the request, file list") {
            progress = text(message, "依頼と直近の結果を再確認しています")
        } else if let match = message.wholeMatch(of: /(Reading|Generating) ([0-9]+(?: \/ [0-9]+)?) tokens(.*)/) {
            progress = tokenProgress(reading: match.1 == "Reading", position: String(match.2), speed: String(match.3))
        } else {
            progress = message
        }
    }

    var status: String? {
        if let interaction { return interaction.kind == .permission ? text("Waiting for approval", "許可待ち") : text("Waiting for answer", "回答待ち") }
        if started != nil { return stopping ? text("Stopping", "停止中") : text("Working", "実行中") }
        if error != nil { return text("Failed", "失敗") }
        if unread { return text("Completed · Unread", "完了・未読") }
        return nil
    }

    init(workspace: URL? = nil, sessionID: UUID? = nil, chat: Discussion? = nil) {
        self.workspace = workspace
        self.sessionID = sessionID
        self.chat = chat
        saved = ProjectRecord(sessionID: sessionID)
    }

    func remember(_ messages: [AgentEvent]) {
        guard !toolMode.isTemporary, hasJournal, !messages.isEmpty else { return }
        do { try dialogue?.store(messages) }
        catch { notice = text("Could not save this conversation on this Mac.", "このMacに会話を保存できませんでした。") }
    }

    func present(_ request: AgentInteraction) {
        interactionDraft = request.webQuery ?? ""
        allowBackup = false
        interaction = request
    }

    func clearInteraction() {
        interaction = nil
        interactionDraft = ""
        allowBackup = false
    }
}
