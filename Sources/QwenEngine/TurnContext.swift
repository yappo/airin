import Foundation
import NaturalLanguage

/// Per-message context. Never part of the reusable prefix, visible request or a tool argument.
package struct TurnContext: Sendable {
    package let language: String
    let permitsForeignText: Bool
    let englishWithJapaneseExplanation: Bool
    var checksJapanese: Bool { japanese && (!permitsForeignText || englishWithJapaneseExplanation) }
    let requested: Date
    let timeZone: TimeZone

    package init(_ request: String, previous: String? = nil, now: Date = .now,
                 timeZone: TimeZone = .current) {
        language = Self.answerLanguage(request, previous: previous)
        permitsForeignText = request.range(of: #"(?i)翻訳|訳し|英訳|和訳|英文|原文|そのまま|そのままに|一字一句|引用|多言語|対訳|[語文]で(?:書|作|出力|生成|併記)|translate|verbatim|quote|bilingual|literally"#, options: .regularExpression) != nil
        // A requested English deliverable can have a separate explanation in
        // Japanese. Keep the deliverable untouched. Verbatim requests win.
        englishWithJapaneseExplanation = permitsForeignText &&
            request.range(of: #"英文|英語で"#, options: .regularExpression) != nil &&
            request.range(of: #"日本語で"#, options: .regularExpression) != nil &&
            request.range(of: #"(?i)中国語|原文|そのまま|一字一句|引用|verbatim|quote"#, options: .regularExpression) == nil
        requested = now
        self.timeZone = timeZone
    }

    private static func answerLanguage(_ request: String, previous: String?) -> String {
        // Only classify the user's prose. A quoted answer, code or a URL often occupies most of a message.
        let prose = request.replacingOccurrences(of: #"(?s)\x60{3}.*?\x60{3}|\x60[^\x60\n]+\x60|https?://\S+|「[^」]*」|『[^』]*』|“[^”]*”|"[^"\n]*""#,
                                                  with: " ", options: .regularExpression)
            .split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix(">") }
            .joined(separator: "\n")
        let lower = prose.lowercased().replacingOccurrences(
            of: #"(?:英語|日本語|中国語)で(?:回答|返事|返答|説明|解説)(?:しない|するな|しなくて|しません)|(?:do not|don't|never)\s+(?:answer|reply|respond|explain|write) in \w+"#,
            with: " ", options: .regularExpression)
        let directives = [
            ("ja", #"(?:answer|reply|respond|explain|write) (?:only )?in japanese\b|日本語で(?:お願い|回答|返|答|話|説明|解説)|(?:回答|返事|説明|解説|言語)は日本語"#),
            ("en", #"(?:answer|reply|respond|explain|write) (?:only )?in english\b|英語で(?:お願い|回答|返|答|話|説明|解説)|(?:回答|返事|説明|解説|言語)は英語"#),
            ("zh", #"(?:answer|reply|respond) in chinese\b|中国語で(?:回答|返|答|説明)|用中文(?:回答|回复)"#)
        ]
        if let last = directives.compactMap({ code, pattern -> (String, String.Index)? in
            lower.range(of: pattern, options: [.regularExpression, .backwards]).map { (code, $0.lowerBound) }
        }).max(by: { $0.1 < $1.1 }) { return last.0 }
        if prose.range(of: #"[\p{sc=Hiragana}\p{sc=Katakana}]"#, options: .regularExpression) != nil { return "ja" }
        let fallback = previous ?? Locale.preferredLanguages.first.map { String($0.prefix(2)) } ?? "en"
        guard prose.filter(\.isLetter).count > 2, !prose.hasPrefix("/") else { return fallback }
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(prose)
        guard let detected = recognizer.dominantLanguage else { return fallback }
        if prose.filter(\.isLetter).count < 8, previous != nil, detected != .japanese { return fallback }
        return String(detected.rawValue.prefix(2))
    }

    package var japanese: Bool { language == "ja" }
    package func text(_ english: String, _ japanese: String) -> String { self.japanese ? japanese : english }

    static func stamp(_ date: Date, in zone: TimeZone) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.timeZone = zone
        formatter.dateFormat = "yyyy-MM-dd EEEE HH:mm:ss xxx"
        return formatter.string(from: date) + " (\(zone.identifier))"
    }

    var instruction: String {
        let rule = japanese
            ? "回答、作業の説明、見出し、質問は一貫して自然な日本語で書いてください。日本語の文中に中国語や英語の説明を混ぜず、引用、コード、固有名詞、指定言語の成果物は原文のまま残してください。"
            : "Use \(Locale(identifier: "en").localizedString(forLanguageCode: language) ?? language) for all explanations, questions and headings unless the user requests another language. Preserve quotes, code, names and requested deliverable language."
        let time = Self.stamp(requested, in: timeZone)
        let clock = text(
            "Mac local clock at this request: \(time). Use this for relative dates. You know the local time. No lookup is needed for time alone. Do not invent schedules. Never send these notes to tools.",
            "依頼を受けた時点のMacの現地日時は \(time) です。相対的な日時はこれを基準にします。現在時刻は検索や聞き返しをせずに答えられます。時刻表や営業時間は推測しないでください。この補足はツールに送らないでください。")
        return rule + "\n" + clock
    }

    var clock: @Sendable () -> Date = { .now }

    func refresh(at date: Date? = nil, zone: TimeZone = .current) -> String {
        let date = date ?? clock()
        guard floor(date.timeIntervalSince1970 / 60) != floor(requested.timeIntervalSince1970 / 60)
                || zone.identifier != timeZone.identifier else { return "" }
        let time = Self.stamp(date, in: zone)
        return text("\nCurrent local clock: \(time). Relative dates still refer to the request time.",
                    "\n回答時点のMacの現地日時は \(time) です。依頼文の相対的な日時の基準は依頼時のままです。")
    }
    // Keep the current instruction separate from user text and the
    // reusable prefix, including when replaying a previous conversation.
    var questionInstruction: String {
        guard japanese else { return instruction }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        let minute = String(format: "%02d:%02d", calendar.component(.hour, from: requested),
                            calendar.component(.minute, from: requested))
        return instruction +
            "\n今回求められた内容だけを指定の形式で返してください。個人の予定は利用者の正確な言葉に基づき、訂正前の条件や、前の回答に含まれた推測は使わないでください。" +
            "現在時刻を尋ねられたら、端末の時計（\(minute)）を丸めずに使ってください。"
    }
}

extension QwenTokenizer {
    func question(_ request: String, context: TurnContext) throws -> [Int] {
        return try frame(role: "system", content: context.questionInstruction) + frame(role: "user", content: request)
    }
}
