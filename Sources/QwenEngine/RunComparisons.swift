import CryptoKit
import Foundation

/// Truncate only the display. An exact comparison always uses the whole log.
enum ToolPreview {
    static func prefix(_ bytes: Data, limit: Int) -> Data {
        guard bytes.count > limit else { return bytes }
        var end = bytes.startIndex + limit
        // A UTF-8 scalar can have up to three continuation bytes. Keep the
        // work bounded even when a program wrote binary data.
        for _ in 0..<3 {
            guard end > bytes.startIndex, bytes[end] & 0xc0 == 0x80 else { break }
            end -= 1
        }
        return bytes[..<end]
    }

    static func hex(_ bytes: Data) -> String {
        bytes.isEmpty ? "(end)" : bytes.prefix(8).map { String(format: "%02X", $0) }.joined(separator: " ")
    }
}

/// Relate tests the agent chose to run. No additional execution or
/// assumption that two formats are equivalent is made on the user's behalf.
struct RunComparisons {
    private struct Stream {
        let digest: Data
        let preview: String

        init(_ file: String?, in journal: WorkspaceFiles) throws {
            guard let file else { throw EngineError("Missing process log") }
            let bytes = try journal.read(file, limit: 4 << 20)
            digest = Data(SHA256.hash(data: bytes))
            let text = String(decoding: ToolPreview.prefix(bytes, limit: 160), as: UTF8.self)
            preview = String(decoding: try JSONEncoder().encode(text), as: UTF8.self)
                + (bytes.count > 160 ? "… (\(bytes.count) bytes)" : "")
        }

        func difference(from old: Stream) -> String {
            if old.preview == preview { return "same preview, different bytes in full logs" }
            return "\(old.preview) → \(preview)"
        }
    }

    private struct Sample {
        let input: Data
        let receipt: String
        let ending: String
        let stdout: Stream
        let stderr: Stream
    }

    private struct Output: Hashable {
        let group: Data
        let input: Data
        let stream: String
    }

    private var last = [Data: Sample]()
    private var unmatched = Set<Output>()
    private var variations = [Output: String]()
    private var review: (outputs: [Output], message: String)?

    // A model can claim it tested an input it never supplied. Report the
    // actual calls independently. Keep only bounded previews, not another
    // copy of the full logs, and do not replay any commands for this report.
    private var runs = 0
    private var withExpectations = 0
    private var matched = 0
    private var inputEndings = [String: Int]()
    private(set) var runDetails = [String]()

    var runSummary: String? {
        guard runs > 0 else { return nil }
        var summary = "Program runs on this copy: \(runs)."
        if withExpectations > 0 {
            summary += " Output and exit code matched in \(matched) of \(withExpectations) runs with expected output."
        } else {
            summary += " No expected output specified."
        }
        if inputEndings["No input"] == runs { return summary + "\nStandard input was empty for all runs." }
        let counts = ["LF", "CRLF", "CR", "No trailing newline", "No input"].map { "\($0): \(inputEndings[$0, default: 0])" }
        return summary + "\nStandard input: " + counts.joined(separator: ", ")
    }

    private mutating func record(_ result: ProcessResult, command: String?, arguments: [String], input: String,
                                 sample: Sample, expectedExit: Int32, checksOutput: Bool) throws {
        runs += 1
        inputEndings[input.isEmpty ? "No input" : sample.ending, default: 0] += 1
        if checksOutput {
            withExpectations += 1
            if result.matches(exit: expectedExit) { matched += 1 }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        func preview(_ text: String) throws -> String {
            let value = String(decoding: ToolPreview.prefix(Data(text.utf8.prefix(161)), limit: 160), as: UTF8.self)
            return String(decoding: try encoder.encode(value), as: UTF8.self) +
                (text.utf8.count > 160 ? "… (\(text.utf8.count) bytes)" : "")
        }
        let argv = try encoder.encode([command ?? "program"] + arguments)
        let invocation = String(decoding: ToolPreview.prefix(argv, limit: 240), as: UTF8.self) + (argv.count > 240 ? "…" : "")
        var lines = ["\(runs). " + invocation, "Standard input: " + (try preview(input)), "Standard output: " + sample.stdout.preview]
        if sample.stderr.preview != "\"\"" { lines.append("Standard error: " + sample.stderr.preview) }
        var status = result.status < 0 ? "Run interrupted" : "Exit code \(result.status) (expected \(expectedExit))"
        if checksOutput && result.status >= 0 {
            status += result.outputMismatches.isEmpty ? " · Output matched" : " · Output mismatch"
        } else if !checksOutput { status += " · No expected output" }
        lines.append(status)
        if runDetails.count == 12 { runDetails.removeFirst() }
        runDetails.append(AgentInteraction.display(lines.joined(separator: "\n")))
    }

    mutating func addedFixture() {
        // New files may legitimately change a program's output. Start new
        // comparisons, but retain the evidence from previous assertions.
        last.removeAll()
    }

    /// A later success with no expectation is not a byte-for-byte check.
    /// Keep this evidence independent of the model's conclusion.
    var notice: String? {
        var lines = [String]()
        if !unmatched.isEmpty {
            lines.append("Unresolved output mismatches: \(unmatched.count). No later run matched with the same input.")
        }
        if !variations.isEmpty {
            lines.append("Output varied when only line endings changed. Outputs without verified expectations: \(variations.count).")
            lines += variations.values.sorted().prefix(3)
        }
        return lines.isEmpty ? nil : AgentInteraction.display(lines.joined(separator: "\n"))
    }

    static func ending(of input: String) -> String {
        input.hasSuffix("\r\n") ? "CRLF" : input.hasSuffix("\n") ? "LF" : input.hasSuffix("\r") ? "CR" : "none"
    }

    mutating func observe(_ result: ProcessResult, in journal: WorkspaceFiles, mode: ToolMode, command: String?,
                          arguments: [String], input: String, expectedExit: Int32,
                          checkedStdout: Bool, checkedStderr: Bool) throws -> String? {
        var body = try AgentTools.standardInput(input, lineEnding: "lf")
        if body.hasSuffix("\n") { body.removeLast() }
        // Preserve every other byte, including spaces and extra blank lines.
        let encoded = try JSONEncoder().encode([command ?? ""] + arguments + [body])
        let key = Data(SHA256.hash(data: encoded))
        let ending = Self.ending(of: input)
        let sample = try Sample(
            input: Data(SHA256.hash(data: Data(input.utf8))),
            receipt: "\(input.utf8.count) bytes, final line ending \(ending)",
            ending: ending == "none" ? "No trailing newline" : ending,
            stdout: Stream(result.logs["stdout"], in: journal),
            stderr: Stream(result.logs["stderr"], in: journal))
        try record(result, command: command, arguments: arguments, input: input, sample: sample,
                   expectedExit: expectedExit, checksOutput: checkedStdout || checkedStderr)
        guard result.status >= 0 else { return nil }
        let previous = last.updateValue(sample, forKey: key)
        let stdout = Output(group: key, input: sample.input, stream: "stdout")
        let stderr = Output(group: key, input: sample.input, stream: "stderr")
        for (output, checked) in [(stdout, checkedStdout), (stderr, checkedStderr)] where checked {
            if result.outputMismatches[output.stream] == nil {
                unmatched.remove(output)
                variations.removeValue(forKey: output)
            } else {
                variations.removeValue(forKey: output)
                unmatched.insert(output)
            }
        }
        guard let previous, previous.input != sample.input else { return nil }
        var differences = [String]()
        var outputs = [Output]()
        for (output, current, old, checked) in [(stdout, sample.stdout, previous.stdout, checkedStdout),
                                               (stderr, sample.stderr, previous.stderr, checkedStderr)]
                where !checked && current.digest != old.digest {
            differences.append("\(output.stream): " + current.difference(from: old))
            let label = output == stdout ? "Standard output" : "Standard error"
            let change = old.preview == current.preview ? "Looks identical but the bytes differ" : current.difference(from: old)
            let format = previous.ending == sample.ending ? "Input with different internal line endings" : "\(previous.ending) → \(sample.ending)"
            variations[output] = "\(label) (\(format)) \(change)"
            outputs.append(output)
        }
        guard !differences.isEmpty else { return nil }
        let example = String(decoding: try JSONEncoder().encode(String(body.prefix(120))), as: UTF8.self)
        let observation = """
        On the same build and arguments, stdin differed only in line endings.
        Text: \(example). Earlier: \(previous.receipt). Now: \(sample.receipt).
        \(differences.joined(separator: "\n"))
        """
        // A verification request can be a bounded observation of two
        // intentionally different results. Never ask it for extra cases or
        // reject its answer because the outputs differ.
        if mode == .verify {
            return observation + "\nReport the observed difference without modifying the program. It may be intended. Stay within the requested checks."
        }
        let note = """
        Check the input format. \(observation)
        Predict the result for each form from the user's specification, independently of this program. If the specification ignores line endings, the results must agree. Account for program state. Check the smallest valid boundary inputs, such as an empty line and one character with each ending when applicable. Use expected_stdout or expected_stderr to verify the prediction. Inspect the source, correct unintended differences and retest.
        """
        review = (outputs, note)
        return note
    }

    /// Ask for one review before accepting a conclusion. Programs may
    /// intentionally distinguish formats, so this is not a failed assertion.
    mutating func takeReview() -> String? {
        defer { review = nil }
        guard let review, review.outputs.contains(where: { variations[$0] != nil }) else { return nil }
        return review.message
    }
}
