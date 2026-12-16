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
    let japanese: Bool
    init(japanese: Bool = false) { self.japanese = japanese }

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
    private(set) var runs = 0
    private var nonzero = [Int32: Int]()
    private var withExpectations = 0
    private var matched = 0
    private var inputEndings = [String: Int]()
    private(set) var runDetails = [String]()

    var runSummary: String? {
        guard runs > 0 else { return nil }
        if japanese {
            var text = "作業用コピーでプログラムを\(runs)回実行しました。"
            if withExpectations > 0 {
                text += "出力の期待値を指定した\(withExpectations)回のうち、出力と終了コードの両方が一致したのは\(matched)回です。"
            } else {
                text += "出力の期待値は指定されていません。"
            }
            if !nonzero.isEmpty {
                let counts = nonzero.keys.sorted().map { "終了コード\($0)が\(nonzero[$0, default: 0])回" }
                text += counts.joined(separator: "、") + "ありました。"
            }
            text += "テスト項目の件数は集計していません。"
            if inputEndings["No input"] == runs { return text + "\n標準入力は全回とも空でした。" }
            let counts = [("LF", "LF"), ("CRLF", "CRLF"), ("CR", "CR"), ("No trailing newline", "末尾の改行なし"), ("No input", "入力なし")]
                .compactMap { key, label in inputEndings[key].map { "\(label) \($0)回" } }
            return text + "\n標準入力の内訳　" + counts.joined(separator: "、")
        }
        var summary = "Program runs on this copy: \(runs)."
        if withExpectations > 0 {
            summary += " Output and exit code matched in \(matched) of \(withExpectations) runs with expected output."
        } else {
            summary += " No expected output specified."
        }
        if !nonzero.isEmpty {
            let counts = nonzero.keys.sorted().map { "exit \($0) × \(nonzero[$0, default: 0])" }
            summary += " Nonzero exits: " + counts.joined(separator: ", ") + "."
        }
        if inputEndings["No input"] == runs { return summary + "\nStandard input was empty for all runs." }
        let counts = ["LF", "CRLF", "CR", "No trailing newline", "No input"].map { "\($0): \(inputEndings[$0, default: 0])" }
        return summary + "\nStandard input: " + counts.joined(separator: ", ")
    }

    private mutating func record(_ result: ProcessResult, command: String?, arguments: [String], input: String,
                                 sample: Sample, expectedExit: Int32, checksOutput: Bool) throws {
        runs += 1
        if result.status > 0 { nonzero[result.status, default: 0] += 1 }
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
        var lines = ["\(runs). " + invocation, (japanese ? "標準入力　" : "Standard input: ") + (try preview(input)),
                     (japanese ? "標準出力　" : "Standard output: ") + sample.stdout.preview]
        if sample.stderr.preview != "\"\"" { lines.append((japanese ? "標準エラー出力　" : "Standard error: ") + sample.stderr.preview) }
        var status = result.status < 0
            ? (japanese ? "実行中断" : "Run interrupted")
            : (japanese ? "終了コード \(result.status)（期待値 \(expectedExit)）" : "Exit code \(result.status) (expected \(expectedExit))")
        if checksOutput && result.status >= 0 {
            status += result.outputMismatches.isEmpty
                ? (japanese ? " · 出力が一致" : " · Output matched")
                : (japanese ? " · 出力が不一致" : " · Output mismatch")
        } else if !checksOutput { status += japanese ? " · 出力の期待値なし" : " · No expected output" }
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
            lines.append(japanese
                ? "期待値と異なる出力が\(unmatched.count)件あり、同じ条件で一致を再確認できていません。標準出力と標準エラー出力は別々に数えています。"
                : "Unresolved output mismatches: \(unmatched.count). No later run matched with the same input. Standard output and standard error are counted separately.")
        }
        if !variations.isEmpty {
            lines.append(japanese
                ? "入力の改行だけを変えると結果が変わりました。期待値を確認できていない出力が\(variations.count)件あります。"
                : "Output varied when only line endings changed. Outputs without verified expectations: \(variations.count).")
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
            let label = output == stdout ? (japanese ? "標準出力" : "Standard output") : (japanese ? "標準エラー出力" : "Standard error")
            let change = old.preview == current.preview ? (japanese ? "抜粋は同じですが、全体のバイト列が異なります" : "Looks identical but the bytes differ") : current.difference(from: old)
            func ending(_ value: String) -> String { japanese && value == "No trailing newline" ? "末尾の改行なし" : value }
            let format = previous.ending == sample.ending
                ? (japanese ? "入力内の改行が異なります" : "Input with different internal line endings")
                : "\(ending(previous.ending)) → \(ending(sample.ending))"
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
