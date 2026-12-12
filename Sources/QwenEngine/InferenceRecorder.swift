import Foundation
import Metal

/// One value per update. No prompt, generated text, logits or token IDs leave the decoder.
package struct InferenceSnapshot: Sendable {
    package enum Phase: Sendable { case prefill, reasoning, toolCall, answer }

    /// The currently populated positions, not the total traffic over multiple context windows.
    package struct Context: Sendable {
        package var reused = 0
        package var instructions = 0
        package var prompt = 0
        package var toolResults = 0
        package var generated = 0
        package var used: Int { reused + instructions + prompt + toolResults + generated }
    }

    package var uptime = 0.0
    package var phase = Phase.prefill
    package var turn = 0
    package var promptLength = 0
    package var promptPosition = 0
    package var context = Context()
    package var refreshes = 0
    package var kvBufferBytes = 0
    /// Each committed position occupies one row in every K and V buffer.
    /// This is the valid region of the allocation, not resident memory.
    package func validKVBytes(capacity: Int) -> Int? {
        guard capacity > 0, kvBufferBytes > 0, kvBufferBytes.isMultiple(of: capacity) else { return nil }
        return (kvBufferBytes / capacity) * context.used
    }

    package var inputTokens = 0
    package var cachedInputTokens = 0
    package var prefillSeconds = 0.0
    package var generatedTokens = 0
    package var reasoningTokens = 0
    package var toolTokens = 0
    package var answerTokens: Int { generatedTokens - reasoningTokens - toolTokens }
    package var decodeSeconds = 0.0
    package var proposed = 0
    package var accepted = 0
    package var rounds = 0

    package init() {}
}

extension CodingAgent {
    package func observeInference(_ receive: ((InferenceSnapshot) -> Void)?) {
        inferenceRecorder = receive.map { publish in
            var kvBytes = 0
            decoder.visitAttentionStates { _, state in
                kvBytes += state.keys.buffer.length + state.values.buffer.length
            }
            let userFrame = try? [tokenizer.special("<|im_start|>")] + tokenizer.encode("user\n")
            return InferenceRecorder(markers: .init(endThinking: try? tokenizer.special("</think>"),
                                                    openTool: try? tokenizer.special("<tool_call>"),
                                                    closeTool: try? tokenizer.special("</tool_call>"),
                                                    userFrame: userFrame ?? []),
                                     kvBytes: kvBytes, publish: publish)
        }
    }
}

/// Owned by the worker for one request, across any number of tool turns.
/// Accounting runs outside the prefill/decode timers. The CLI leaves this unset.
final class InferenceRecorder {
    struct Markers {
        let endThinking, openTool, closeTool: Int?
        let userFrame: [Int]

        // Both chat and project prompts start with system frames. Only the
        // tokenizer can insert a real frame marker, even if the text quotes one.
        func instructionLength(in prompt: [Int]) -> Int {
            guard let start = userFrame.first else { return 0 }
            return prompt.indices.first { prompt[$0] == start && prompt[$0...].starts(with: userFrame) } ?? 0
        }
    }

    private let publish: (InferenceSnapshot) -> Void
    private let markers: Markers
    private var snapshot = InferenceSnapshot()
    private var output = InferenceSnapshot.Phase.answer
    private var isToolResult = false
    private var instructionEnd = 0

    init(markers: Markers, kvBytes: Int, publish: @escaping (InferenceSnapshot) -> Void) {
        self.markers = markers
        self.publish = publish
        snapshot.kvBufferBytes = kvBytes
    }

    func begin(previous: Int, prompt: [Int], restored: Int, thinking: Bool, metrics: RunMetrics, now: Double) {
        // On a fresh request any existing positions belong to the preceding chat.
        // Later nonempty contexts are continued by feeding framed tool results.
        isToolResult = snapshot.turn > 0 && previous > 0
        if !isToolResult { snapshot.context = .init(reused: previous + restored) }
        instructionEnd = previous == 0 ? markers.instructionLength(in: prompt) : 0
        snapshot.turn += 1
        snapshot.promptLength = prompt.count
        snapshot.promptPosition = restored
        snapshot.phase = .prefill
        output = thinking ? .reasoning : .answer
        send(metrics, now: now)
    }

    func read(through position: Int, metrics: RunMetrics, now: Double) {
        let delta = position - snapshot.promptPosition
        if isToolResult {
            snapshot.context.toolResults += delta
        } else {
            // The restored part of a common prefix already counts as reused.
            let instructions = max(0, min(position, instructionEnd) - snapshot.promptPosition)
            snapshot.context.instructions += instructions
            snapshot.context.prompt += delta - instructions
        }
        snapshot.promptPosition = position
        if position == snapshot.promptLength || now - snapshot.uptime >= 0.5 {
            send(metrics, now: now)
        }
    }

    func generated(_ tokens: ArraySlice<Int>, metrics: RunMetrics, now: Double) {
        // A single verified round can cross more than one delimiter. Count the
        // closing token with its block, then switch roles for the next token.
        let first = snapshot.phase == .prefill
        for token in tokens {
            if output == .reasoning {
                snapshot.phase = .reasoning
                snapshot.reasoningTokens += 1
                if token == markers.endThinking { output = .answer }
            } else if output == .toolCall || token == markers.openTool {
                snapshot.phase = .toolCall
                snapshot.toolTokens += 1
                output = token == markers.closeTool ? .answer : .toolCall
            } else {
                snapshot.phase = .answer
            }
        }
        snapshot.context.generated += tokens.count
        if first || now - snapshot.uptime >= 0.5 { send(metrics, now: now) }
    }

    func send(_ metrics: RunMetrics, now: Double) {
        snapshot.uptime = now
        snapshot.inputTokens = metrics.inputTokens
        snapshot.cachedInputTokens = metrics.cachedInputTokens
        snapshot.prefillSeconds = metrics.prefillSeconds
        snapshot.generatedTokens = metrics.generatedTokens
        snapshot.decodeSeconds = metrics.decodeSeconds
        snapshot.refreshes = metrics.contextRefreshes
        if let verification = metrics.verification {
            snapshot.proposed = verification.proposedTokens
            snapshot.accepted = verification.acceptedTokens
            snapshot.rounds = verification.rounds
        }
        publish(snapshot)
    }
}
