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

    func display(for access: ToolAccess) -> String {
        guard access.context?.japanese == true else { return localizedDescription }
        return switch self {
        case .invalidURL: "認証情報、IPアドレス、独自のポート番号を含まない公開HTTPSのURLを入力してください。"
        case .sensitive: "秘密情報かローカルのパスが含まれる可能性があります。公開できる短い検索語かURLを使ってください。"
        case .proxy: "プロキシ経由で送信先を確認できなかったため、接続しませんでした。"
        case .privateAddress: "非公開のアドレスが含まれるため接続しませんでした。"
        case .robots: "サイトが自動取得を許可していないか、アクセス規則を確認できませんでした。"
        case .redirect: "別サイトへの転送または転送の繰り返しを止めました。送信先を確認してください。"
        case .connection: "接続できません。通信状況と送信先を確認してください。"
        case .tls: "安全な接続を確立できませんでした。"
        case .timeout: "応答の待ち時間を超えました。"
        case .limit: "今回の依頼で利用できるウェブ操作の上限に達しました。"
        case .size: "応答が大きすぎるため取得できません。"
        case .protocolMismatch: "検索サービスから想定外の形式の応答を受け取りました。"
        case .access: "サイトがアクセスを拒否したか、認証や支払いが必要です。"
        case .unsupported: "HTML、Markdown、テキスト、JSONのいずれかを指定してください。"
        case .encoding: "ページの文字コードが不明です。"
        case .empty: "ページ本文を取得できません。JavaScriptやログインが必要な可能性があります。"
        case .denied: "ウェブへのアクセスを拒否したため、この操作は行いませんでした。"
        case .unavailable: "許可の範囲外のウェブ操作です。"
        case .noResults: "該当する公開HTTPSページが見つかりません。"
        case .http(429): "サービスの利用上限に達しました。時間をおいて再度お試しください。"
        case .http(let code): "サーバーがHTTP \(code)を返しました。"
        }
    }

    var errorDescription: String? {
        switch self {
        case .invalidURL: "Enter a public HTTPS URL without credentials, IP addresses or custom ports."
        case .sensitive: "Possible secret or local path detected. Use a short public query or URL."
        case .proxy: "Could not verify the destination through a proxy. No connection was made."
        case .privateAddress: "The destination includes a nonpublic address. No connection was made."
        case .robots: "The site disallows automated access or its rules could not be verified."
        case .redirect: "Blocked a cross-site or repeated redirect. Check the destination and enter it directly."
        case .connection: "Cannot connect. Check your network and the destination."
        case .tls: "Could not establish a secure connection."
        case .timeout: "The web request timed out."
        case .limit: "Web limit reached for this request."
        case .size: "Response size limit exceeded."
        case .protocolMismatch: "Unexpected response format from the search service."
        case .access: "The site requires authentication or payment, or denied access. Airin cannot sign in or pay."
        case .unsupported: "Unsupported page type. Use HTML, Markdown, text or JSON."
        case .encoding: "Unknown page encoding."
        case .empty: "Could not extract page text. The page may require JavaScript or sign-in."
        case .denied: "Web access denied. The operation was skipped."
        case .unavailable: "This web operation is outside the scope of your approval."
        case .noResults: "No matching public HTTPS pages found."
        case .http(429): "Service rate limit reached. Try again later."
        case .http(let code): "The server returned HTTP \(code)."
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
