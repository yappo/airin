import CryptoKit
import Foundation

/// Opt-in instrumentation for project work. Each model reply gets its own
/// timer, even when a reply is abandoned or no tool is run.
package struct ToolTiming {
    package enum Feedback: String, Codable { case silent, measured, masked }

    package struct Sample: Encodable {
        var inputHash = ""
        var outputHash: String?
        var inputTokens = 0
        var cachedTokens = 0
        var prefillSeconds = 0.0
        var proposed = 0
        var accepted = 0
        var reasoningTokens = 0
        var decodeTokens = 0
        var reasoningSeconds = 0.0
        var decodeSeconds = 0.0
        var boundarySeconds = 0.0
        var boundaryTokens = 0
        var boundaryReasoningTokens = 0
        var toolSeconds = 0.0
        var waitSeconds = 0.0
        var calls = 0
        var feedback = ""
    }

    let feedback: Feedback
    let receive: ((Sample) -> Void)?

    package init(_ feedback: Feedback, receive: ((Sample) -> Void)? = nil) {
        self.feedback = feedback
        self.receive = receive
    }
}

final class ToolTimer {
    private let timing: ToolTiming
    private var endThinking: Int?
    private(set) var sample = ToolTiming.Sample()
    private var batchStart: Double?

    init(_ timing: ToolTiming, endThinking: Int?) {
        self.timing = timing
        self.endThinking = endThinking
    }

    private func digest(_ ids: [Int]) -> String {
        ids.withUnsafeBytes { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
    }

    func begin(_ input: [Int], cached: Int) {
        sample.cachedTokens = cached
        if timing.receive != nil { sample.inputHash = digest(input) }
    }

    func read(_ count: Int, seconds: Double) {
        sample.inputTokens += count
        sample.prefillSeconds += seconds
    }

    func generated(_ tokens: ArraySlice<Int>, seconds: Double, proposed: Int? = nil) {
        if let proposed, proposed > 0 {
            sample.proposed += proposed
            sample.accepted += tokens.count - 1
        }
        // As in InferenceRecorder, </think> belongs to reasoning. A verified
        // round has just one elapsed time. Split it by committed token count,
        // and keep its full duration as a conservative allocation error bound.
        var reasoning = 0
        if let endThinking {
            if let index = tokens.firstIndex(of: endThinking) {
                reasoning = index - tokens.startIndex + 1
                self.endThinking = nil
            } else {
                reasoning = tokens.count
            }
        }
        let share: Double
        if reasoning == 0 { share = 0 }
        else if reasoning == tokens.count { share = seconds }
        else {
            share = seconds * Double(reasoning) / Double(tokens.count)
            sample.boundarySeconds = seconds
            sample.boundaryTokens = tokens.count
            sample.boundaryReasoningTokens = reasoning
        }
        sample.reasoningTokens += reasoning
        sample.decodeTokens += tokens.count - reasoning
        sample.reasoningSeconds += share
        sample.decodeSeconds += seconds - share
    }

    func completed(_ output: [Int]) {
        if timing.receive != nil { sample.outputHash = digest(output) }
    }

    func startCall(at now: Double = ProcessInfo.processInfo.systemUptime) {
        if batchStart == nil { batchStart = now }
        sample.calls += 1
    }

    func waited(_ seconds: Double) {
        sample.waitSeconds += seconds
    }

    func result(at now: Double = ProcessInfo.processInfo.systemUptime) {
        guard let batchStart else { return }
        sample.toolSeconds = max(0, now - batchStart - sample.waitSeconds)
    }

    func feedback() -> String {
        guard batchStart != nil, timing.feedback != .silent else { return "" }
        func seconds(_ value: Double) -> String {
            timing.feedback == .masked ? "—" : String(Int(value.rounded()))
        }
        sample.feedback = "\nreasoning \(seconds(sample.reasoningSeconds))秒, decode \(seconds(sample.decodeSeconds))秒, tool \(seconds(sample.toolSeconds))秒"
        return sample.feedback
    }

    func publish() { timing.receive?(sample) }
}
