import Foundation

/// Errors leaving the connector boundary must not carry a server body, path,
/// token, search term, or SDK diagnostic into logs or the monitor.
package struct ConnectorError: LocalizedError, Equatable {
    package let message: String
    package var errorDescription: String? { message }
    package init(_ message: String) { self.message = message }

    static let invalid = Self("接続設定が正しくありません。名前、アカウント、接続先を確認してください。")
    package static let denied = Self("許可されなかったため読み取りを中止しました。")
    package static let changed = Self("接続設定または操作の定義が変わりました。接続先を確認し直してください。")
    static let unavailable = Self("接続先から有効な応答を受け取れませんでした。接続先と MCP の設定を確認してください。")
    static let auth = Self("接続先で認証またはアクセス権の確認が必要です。")
    static let tooLarge = Self("操作一覧または応答が大きすぎます。取得範囲を絞ってください。")
    package static let input = Self("指定された引数は読み取り操作の定義と一致しません。")
    static let schema = Self("この操作のデータ形式には対応していません。")
    static let result = Self("取得結果の形式を確認できませんでした。")
    static let timeout = Self("接続先の応答が制限時間内に届きませんでした。")
}

package struct ConnectorEndpoint: Hashable, Codable, Sendable {
    package enum Kind: String, Codable, Sendable { case http, stdio }
    package var kind: Kind
    package var address: String
    package var arguments: [String]
    package var bearer: Bool

    package init(kind: Kind, address: String, arguments: [String] = [], bearer: Bool = false) {
        self.kind = kind
        self.address = address
        self.arguments = arguments
        self.bearer = bearer
    }

    package var display: String {
        switch kind {
        case .http: address
        case .stdio: ([address] + arguments).map { $0.debugDescription }.joined(separator: " ")
        }
    }

    package func validate() throws {
        guard !address.isEmpty, address.utf8.count <= 2048, address.safeLabel else { throw ConnectorError.invalid }
        switch kind {
        case .http:
            guard arguments.isEmpty, !address.contains("\\"),
                  let parts = URLComponents(string: address, encodingInvalidCharacters: false),
                  let host = parts.host?.lowercased(), !host.isEmpty,
                  parts.user == nil, parts.password == nil, parts.query == nil, parts.fragment == nil,
                  parts.url?.absoluteString == address, (1...65535).contains(parts.port ?? 443),
                  parts.scheme == "https" || (parts.scheme == "http" && ["127.0.0.1", "[::1]"].contains(host))
            else { throw ConnectorError("HTTPS の URL またはこの Mac の http://127.0.0.1 などを指定してください。URL に認証情報、クエリ、フラグメントは使えません。") }
        case .stdio:
            guard !bearer, address.hasPrefix("/"), arguments.count <= 64,
                  arguments.allSatisfy({ $0.safeLabel && $0.utf8.count <= 2048 }),
                  arguments.reduce(0, { $0 + $1.utf8.count }) <= 8192 else {
                throw ConnectorError("実行ファイルの絶対パスと引数を確認してください。")
            }
        }
    }
}

extension String {
    var safeLabel: Bool {
        unicodeScalars.allSatisfy {
            !$0.properties.isBidiControl && $0.properties.generalCategory != .control &&
            ![0x2028, 0x2029].contains($0.value)
        }
    }
}

/// The saved grant pins the *reviewed definition*, never just a server hint.
/// Bearer tokens, arguments proposed by the model and retrieved data are not persisted.
package struct ConnectorProfile: Identifiable, Hashable, Codable, Sendable {
    package let id: UUID
    package let name: String
    package let account: String
    package let endpoint: ConnectorEndpoint
    package let grants: [String: String]
    package var label: String { account.isEmpty ? name : "\(name)（\(account)）" }

    package init(name: String, account: String, endpoint: ConnectorEndpoint,
                 reviewed: [ConnectorOperation], reads: Set<String>) throws {
        var grants = [String: String]()
        for tool in reviewed where reads.contains(tool.name) {
            guard tool.unavailableReason == nil, grants[tool.name] == nil else {
                throw ConnectorError("読み取り専用の操作を選んでください。")
            }
            grants[tool.name] = tool.fingerprint
        }
        guard !grants.isEmpty, grants.count == reads.count else {
            throw ConnectorError("一覧から読み取り操作を1つ以上選んでください。")
        }
        try self.init(name: name, account: account, endpoint: endpoint, grants: grants)
    }

    package init(id: UUID = UUID(), name: String, account: String, endpoint: ConnectorEndpoint,
                 grants: [String: String]) throws {
        self.id = id
        self.name = name
        self.account = account
        self.endpoint = endpoint
        self.grants = grants
        try validate()
    }

    package static func validateLabel(name: String, account: String) throws {
        guard !name.isEmpty, name.count <= 60, account.count <= 100,
              [name, account].allSatisfy({ $0.safeLabel && $0 == $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        else { throw ConnectorError("接続名を1〜60文字、アカウントを100文字以内で入力し、前後の空白を取り除いてください。") }
    }

    package func validate() throws {
        try endpoint.validate()
        try Self.validateLabel(name: name, account: account)
        guard !grants.isEmpty, grants.count <= 128,
              grants.allSatisfy({ ConnectorOperation.validName($0.key) && $0.value.count == 64 && $0.value.allSatisfy(\.isHexDigit) })
        else { throw ConnectorError.invalid }
    }
}

/// One app-private file shared by the GUI and CLI. Never search a workspace,
/// a skill, the working directory or a model-selected path for configuration.
package struct ConnectorStore: Sendable {
    private let directory: URL
    private var file: URL { directory.appendingPathComponent("connectors.json") }

    package init(directory: URL = URL.applicationSupportDirectory
        .appendingPathComponent("Local Coding Agent", isDirectory: true)) {
        self.directory = directory
    }

    package func load() throws -> [ConnectorProfile] {
        guard FileManager.default.fileExists(atPath: file.path) else { return [] }
        do {
            let attributes = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            guard attributes.isRegularFile == true, attributes.isSymbolicLink == false,
                  let size = attributes.fileSize, size < 2 << 20 else { throw ConnectorError.invalid }
            let items = try JSONDecoder().decode([ConnectorProfile].self, from: Data(contentsOf: file))
            guard Set(items.map(\.id)).count == items.count, Set(items.map(\.label)).count == items.count else {
                throw ConnectorError.invalid
            }
            for item in items { try item.validate() }
            return items
        } catch { throw ConnectorError("保存済みコネクターの設定を読み込めませんでした。") }
    }

    package func save(_ profile: ConnectorProfile, replacing previous: ConnectorProfile? = nil) throws {
        try profile.validate()
        try update { items in
            if let previous {
                guard let index = items.firstIndex(of: previous) else { throw ConnectorError.changed }
                items.remove(at: index)
            }
            guard !items.contains(where: { $0.id == profile.id || $0.label == profile.label }) else {
                throw ConnectorError("同じ接続名とアカウントが登録されています。")
            }
            items.append(profile)
        }
    }

    package func remove(_ profile: ConnectorProfile) throws {
        try update { items in
            guard let index = items.firstIndex(of: profile) else { throw ConnectorError.changed }
            items.remove(at: index)
        }
    }

    private func update(_ edit: (inout [ConnectorProfile]) throws -> Void) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
        let lock = open(directory.appendingPathComponent("connectors.lock").path,
                        O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_EXLOCK | O_NONBLOCK, 0o600)
        guard lock >= 0 else { throw ConnectorError("コネクターの設定をロックできませんでした。") }
        defer { close(lock) }
        var items = try load()
        try edit(&items)
        let data = try JSONEncoder().encode(items)
        guard data.count < 2 << 20 else { throw ConnectorError.tooLarge }
        try data.write(to: file, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
}
