import Foundation
import Observation
import QwenEngine

/// One bucket per second, even at a high decode rate. A gap means that phase
/// did no work. Divide by its measured time, never by tool or user wait time.
struct SpeedHistory {
    struct Bucket {
        let second: Int
        var input = 0, output = 0
        var prefill = 0.0, decode = 0.0
        var inputRate: Double? { prefill > 0 ? Double(input) / prefill : nil }
        var outputRate: Double? { decode > 0 ? Double(output) / decode : nil }
    }

    static let length = 60
    private(set) var buckets = [Bucket]()

    func recentRate(input: Bool, end: Int) -> Double? {
        var count = 0, seconds = 0.0
        for bucket in buckets.reversed() where (0..<3).contains(end - bucket.second) {
            count += input ? bucket.input : bucket.output
            seconds += input ? bucket.prefill : bucket.decode
        }
        return seconds > 0 ? Double(count) / seconds : nil
    }

    mutating func record(_ value: InferenceSnapshot, after previous: InferenceSnapshot) {
        let second = Int(value.uptime)
        buckets.removeAll { $0.second <= second - Self.length }
        guard value.inputTokens > previous.inputTokens || value.generatedTokens > previous.generatedTokens else { return }
        if buckets.last?.second != second { buckets.append(Bucket(second: second)) }
        let i = buckets.count - 1
        buckets[i].input += value.inputTokens - previous.inputTokens
        buckets[i].output += value.generatedTokens - previous.generatedTokens
        buckets[i].prefill += value.prefillSeconds - previous.prefillSeconds
        buckets[i].decode += value.decodeSeconds - previous.decodeSeconds
    }
}

/// Keep just the operation names and counters. Arguments, file contents,
/// model output and permission responses belong to the main window.
struct ToolUsage {
    enum Outcome: String {
        case proposed = "Proposed", running = "Running", done = "Success", difference = "Mismatch", failed = "Failed", denied = "Denied", stopped = "Interrupted"
    }

    struct Entry: Identifiable {
        let id: String
        let title: String
        var count = 0
        var successes = 0
        var outcome = Outcome.proposed
        var seconds = 0.0
    }

    private var activeID: String?
    private var started = 0.0
    private var startTime: TimeInterval?
    private(set) var entries = [Entry]()
    struct WebUsage {
        var requests = 0
        var communicating = 0.0
        var confirmations = 0
        var waiting = 0.0
        var tokens = 0
    }
    private(set) var web = WebUsage()
    var current: Entry? { activeID == nil ? nil : entries.first }
    var count: Int { entries.reduce(0) { $0 + $1.count } }
    var successes: Int { entries.reduce(0) { $0 + $1.successes } }

    mutating func receive(_ event: AgentEvent, now: Double) {
        guard let id = event.callID else { return }
        if event.operation == "start" {
            guard activeID == nil else { return }
            let activity = Activity(start: event)
            let name = activity.operation
            let old = entries.firstIndex { $0.id == name }
            var entry = old.map { entries.remove(at: $0) } ?? Entry(id: name, title: activity.title)
            entry.count += 1
            entry.outcome = .proposed
            entries.insert(entry, at: 0)
            activeID = id
            started = now
            startTime = event.timestamp
        } else if activeID == id {
            if event.operation == "progress" {
                entries[0].outcome = .running
                return
            }
            if current?.id.hasPrefix("web_") == true, let counts = event.arguments {
                web.requests += Int(counts["requests"] ?? "") ?? 0
                web.communicating += (Double(counts["milliseconds"] ?? "") ?? 0) / 1000
                web.confirmations += Int(counts["confirmations"] ?? "") ?? 0
                web.waiting += (Double(counts["waitMilliseconds"] ?? "") ?? 0) / 1000
                web.tokens += Int(counts["tokens"] ?? "") ?? 0
            }
            let outcome: Outcome = switch event.operation {
            case "denied": .denied
            case "skipped": .stopped
            case _ where event.success && event.comparison != nil: .difference
            default: event.success ? .done : .failed
            }
            end(outcome, now: now, timestamp: event.timestamp)
        }
    }

    mutating func end(_ outcome: Outcome, now: Double, timestamp: TimeInterval? = nil) {
        guard activeID != nil else { return }
        entries[0].outcome = outcome
        // The command itself can succeed while different line endings produce different output.
        if outcome == .done || outcome == .difference { entries[0].successes += 1 }
        // The UI can receive a whole batch at once. Prefer the worker's
        // timestamps; use uptime for an interrupted call with no result.
        if let timestamp, let startTime, timestamp >= startTime {
            entries[0].seconds += timestamp - startTime
        } else {
            entries[0].seconds += max(0, now - started)
        }
        activeID = nil
    }
}

/// Tracks only the current or most recent request in this process. SwiftUI
/// observes this separately so sampling never invalidates the transcript.
@Observable @MainActor
final class RunMonitor {
    enum Status { case idle, running, finished, stopped, failed }
    enum Step: Equatable {
        case phase(InferenceSnapshot.Phase)
        case tool(String, ToolUsage.Outcome)
    }

    private(set) var status = Status.idle
    private(set) var settings: ModelSettings?
    private(set) var kind = ""
    private(set) var isChat = false
    private(set) var webAvailable = false
    private(set) var started = 0.0
    private(set) var ended: Double?
    private(set) var latest = InferenceSnapshot()
    private(set) var history = SpeedHistory()
    private(set) var tools = ToolUsage()
    private(set) var connector: ConnectorTiming?
    private(set) var recent = [Step]()

    func begin(_ job: Job, now: Double = ProcessInfo.processInfo.systemUptime) {
        started = now
        ended = nil
        status = .running
        settings = job.settings
        switch job.kind {
        case .chat:
            isChat = true
            kind = "Chat"
        case .project:
            isChat = false
            kind = switch job.toolMode {
            case .readOnly: "Inspect"
            case .verify: "Verify"
            case .standard, .confirm, .workspace: "Code"
            }
        }
        latest = InferenceSnapshot()
        history = SpeedHistory()
        tools = ToolUsage()
        webAvailable = job.web != .off && job.connector == nil
        connector = job.connector == nil ? nil : ConnectorTiming()
        recent = []
    }

    func receive(_ value: InferenceSnapshot) {
        history.record(value, after: latest)
        if value.turn != latest.turn || value.phase != latest.phase {
            append(.phase(value.phase))
        }
        latest = value
    }

    func receive(_ timing: ConnectorTiming) {
        connector = timing
    }

    func receive(_ event: AgentEvent, now: Double = ProcessInfo.processInfo.systemUptime) {
        guard event.callID != nil else { return }
        let previous = tools.current?.outcome
        tools.receive(event, now: now)
        guard previous != tools.current?.outcome, let tool = tools.entries.first else { return }
        // Replace the pending call with its name, then its outcome. A fast
        // operation remains visible even between two screen updates.
        if previous != nil || recent.last == .phase(.toolCall) { _ = recent.popLast() }
        append(.tool(tool.title, tool.outcome))
    }

    private func append(_ step: Step) {
        recent.append(step)
        if recent.count > 5 { recent.removeFirst() }
    }

    func finish(_ result: Status, now: Double = ProcessInfo.processInfo.systemUptime) {
        if let current = tools.current {
            tools.end(.stopped, now: now)
            _ = recent.popLast()
            append(.tool(current.title, .stopped))
        }
        ended = now
        status = result
    }
}
