import Darwin
import Foundation

// Never surface errors, headers or response text supplied by a remote host.
enum WebFailure: Error, LocalizedError, Equatable {
    case invalidURL, sensitive, proxy, privateAddress, robots, redirect, connection, timeout, tls
    case limit, size, protocolMismatch, access, unsupported, encoding, empty, denied, unavailable, noResults
    case http(Int)

    var mayUseBackup: Bool {
        switch self {
        case .connection, .timeout, .http(408), .http(429), .http(500...599): true
        default: false
        }
    }

    var errorDescription: String? {
        switch self {
        case .invalidURL: "公開サイトの HTTPS URL を指定してください。認証情報、IP アドレスや特殊なポートは使用できません。"
        case .sensitive: "秘密情報やローカルのパスを含む可能性があります。公開できる短い検索語または URL を指定してください。"
        case .proxy: "プロキシ経由では接続先を検証できないため、通信しませんでした。"
        case .privateAddress: "接続先に公開インターネット以外のアドレスが含まれるため、接続しませんでした。"
        case .robots: "サイトが自動取得を許可していないか、取得条件を確認できませんでした。"
        case .redirect: "別のサイトへの転送、または繰り返しの転送を停止しました。移動先を確認して直接指定してください。"
        case .connection: "接続できませんでした。ネットワークと接続先を確認してください。"
        case .tls: "接続先と安全な通信を確立できなかったため、取得を中止しました。"
        case .timeout: "Web の応答が制限時間内に届きませんでした。"
        case .limit: "この依頼で調べられる量の上限に達しました。"
        case .size: "受信量の上限を超えたため、取得を中止しました。"
        case .protocolMismatch: "検索サービスからの応答形式を確認できませんでした。"
        case .access: "接続先が認証や支払いを要求したか、アクセスを拒否しました。ログインや課金は行いません。"
        case .unsupported: "この種類のページは読めません。HTML、Markdown、テキスト、JSON に対応しています。"
        case .encoding: "ページの文字コードを判別できませんでした。"
        case .empty: "本文を読み取れませんでした。JavaScript やログインが必要な可能性があります。"
        case .denied: "この Web 操作は許可されなかったため、実行していません。"
        case .unavailable: "この依頼で許可された Web 操作ではありません。"
        case .noResults: "条件に合う公開 HTTPS ページが見つかりませんでした。"
        case .http(429): "接続先の利用上限に達しました。しばらく待ってからお試しください。"
        case .http(let code): "接続先が HTTP \(code) を返しました。"
        }
    }
}

enum WebPolicy {
    static func display(_ value: String, length: Int) -> String {
        let clean = value.unicodeScalars.prefix(length).map { s -> String in
            if s.properties.isBidiControl || s.properties.generalCategory == .control { return " " }
            return String(s)
        }.joined()
        return clean.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    private static func unsafe(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.properties.isBidiControl || $0.properties.generalCategory == .control }
    }

    private static func sensitive(_ value: String) -> Bool {
        let text = value.lowercased()
        let markers = ["-----begin ", "authorization:", "bearer ", "basic auth", "set-cookie:", "cookie:",
                       "sk-proj-", "sk-ant-", "ghp_", "github_pat_", "xoxb-", "xoxp-", "ssh-rsa ",
                       "file://", ":\\users\\"]
        return markers.contains(where: text.contains) ||
            text.range(of: #"(?:^|[^a-z0-9])(?:sk-[a-z0-9_-]{12,}|akia[a-z0-9]{16}|eyj[a-z0-9_-]+\.[a-z0-9_-]+\.)|(?:token|secret|password|passwd|api[-_ ]?key|auth|signature|access[-_ ]?key)\s*[:=]"#,
                       options: .regularExpression) != nil
    }

    static func query(_ value: String) throws -> String {
        let query = value.trimmingCharacters(in: .whitespacesAndNewlines)
        // Public paths like example.org/users/ are ordinary URLs. A local
        // path in proposed search terms, however, should never leave the Mac.
        let paths = ["/users/", "/private/", "/home/", "/var/", "/tmp/", "~/"]
        let lower = query.lowercased()
        guard !query.isEmpty, query.utf8.count <= 512, !unsafe(query), !sensitive(query),
              !paths.contains(where: lower.contains),
              !query.contains("://"), !query.contains("@"), !query.contains("\u{200b}"),
              query.range(of: #"[A-Za-z0-9+/_-]{64,}"#, options: .regularExpression) == nil
        else { throw WebFailure.sensitive }
        return query
    }

    static func domain(_ value: String) throws -> String {
        let host = value.lowercased()
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        guard (3...253).contains(host.utf8.count), labels.count > 1,
              labels.allSatisfy({ label in
                  (1...63).contains(label.utf8.count) && label.first != "-" && label.last != "-" &&
                  label.utf8.allSatisfy { (97...122).contains($0) || (48...57).contains($0) || $0 == 45 }
              }), let tld = labels.last, tld.utf8.contains(where: { (97...122).contains($0) }),
              !["localhost", "local", "internal", "lan", "home", "arpa", "test", "invalid", "onion"].contains(tld)
        else { throw WebFailure.invalidURL }
        var literal = in_addr()
        guard inet_aton(host, &literal) == 0 else { throw WebFailure.invalidURL }
        return host
    }

    // Validate the exact representation passed to the transfer. Fragments
    // are useful for locating a section but are never included on the wire.
    static func page(_ raw: String) throws -> URL {
        guard raw.utf8.count <= 4096, !unsafe(raw), !raw.contains("\\"),
              !raw.contains(where: \.isWhitespace), raw.lowercased().hasPrefix("https://"),
              var parts = URLComponents(string: raw), parts.scheme?.lowercased() == "https",
              let name = parts.host, parts.user == nil, parts.password == nil,
              parts.port == nil || parts.port == 443
        else { throw WebFailure.invalidURL }
        let host = try domain(name)
        let authority = raw.dropFirst(8).prefix { !"/?#".contains($0) }.lowercased()
        guard authority == host || authority == host + ":443" else { throw WebFailure.invalidURL }
        parts.scheme = "https"
        parts.host = host
        parts.port = nil
        if parts.path.isEmpty { parts.path = "/" }
        let decoded = parts.path + "?" + (parts.query ?? "") + "#" + (parts.fragment ?? "")
        guard !unsafe(decoded), !decoded.contains("\\"), !sensitive(decoded),
              !parts.path.split(separator: "/").contains(where: { $0 == "." || $0 == ".." }) else {
            throw WebFailure.sensitive
        }
        let forbidden = ["key","sig","session","sessionid","sid","auth","access_token","jwt","credential",
                         "password","token","secret","signature","code","api_key","apikey","policy","x-amz-credential",
                         "x-amz-signature","x-goog-signature","x-goog-credential"]
        guard !(parts.queryItems ?? []).contains(where: { forbidden.contains($0.name.lowercased()) })
        else { throw WebFailure.sensitive }
        guard let url = parts.url, url.host == host, url.absoluteString.utf8.count <= 4096 else {
            throw WebFailure.invalidURL
        }
        return url
    }

    static func target(_ url: URL) -> URL {
        var parts = URLComponents(url: url, resolvingAgainstBaseURL: true)!
        parts.fragment = nil
        return parts.url!
    }

    static func relative(_ link: String, to base: URL) throws -> URL {
        guard !link.contains("\\"), !unsafe(link),
              let resolved = URL(string: link, relativeTo: base)?.absoluteURL else { throw WebFailure.redirect }
        let url = try page(resolved.absoluteString)
        guard url.host == base.host else { throw WebFailure.redirect }
        return url
    }
}
