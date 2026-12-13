import AgentConnectors
import Darwin
import Foundation
import QwenEngine

struct ConnectorOptions {
    let name: String
    let account: String
    let endpoint: ConnectorEndpoint
    let reads: Set<String>

    init(_ arguments: [String]) throws {
        let invalid = EngineError("接続名と --url または --stdio を指定してください。読み取り操作は --read で個別に指定できます。")
        var args = arguments[...]
        guard let name = args.popFirst(), !name.hasPrefix("--") else { throw invalid }
        var account: String?, url: String?, path: String?
        var reads = Set<String>(), bearer = false, argv = [String]()
        while let flag = args.popFirst() {
            if flag == "--", path != nil {
                argv = Array(args)
                break
            }
            if flag == "--bearer", !bearer { bearer = true; continue }
            guard let value = args.popFirst(), !value.isEmpty, !value.hasPrefix("--") else { throw invalid }
            switch flag {
            case "--account" where account == nil: account = value
            case "--url" where url == nil: url = value
            case "--stdio" where path == nil: path = value
            case "--read" where reads.insert(value).inserted: break
            default: throw invalid
            }
        }
        guard (url == nil) != (path == nil), let address = url ?? path else { throw invalid }
        endpoint = ConnectorEndpoint(kind: path == nil ? .http : .stdio, address: address, arguments: argv, bearer: bearer)
        try endpoint.validate()
        try ConnectorProfile.validateLabel(name: name, account: account ?? "")
        self.name = name
        self.account = account ?? ""
        self.reads = reads
    }
}

enum ConnectorCLI {
    private static let interactive = EngineError("確認できる対話端末から実行してください。パイプではコネクターを利用できません。")

    private static func show(_ message: String) {
        FileHandle.standardError.write(Data(AgentInteraction.display(message).utf8))
    }

    private static func prompt(_ message: String, stop: StopToken, secret: Bool = false) throws -> String {
        guard !stop.isCancelled else { throw CancellationError() }
        guard ToolOptions.interactive, tcflush(STDIN_FILENO, TCIFLUSH) == 0 else { throw interactive }
        var previous = termios()
        if secret {
            guard tcgetattr(STDIN_FILENO, &previous) == 0 else { throw interactive }
            var hidden = previous
            hidden.c_lflag &= ~tcflag_t(ECHO)
            guard tcsetattr(STDIN_FILENO, TCSAFLUSH, &hidden) == 0 else { throw interactive }
        }
        defer {
            if secret { _ = tcsetattr(STDIN_FILENO, TCSAFLUSH, &previous); show("\n") }
        }
        show(message + "\n> ")
        guard let answer = ToolOptions.line(stop: stop) else { throw ConnectorError.denied }
        return answer
    }

    private static func confirm(_ message: String, stop: StopToken) throws {
        guard try prompt(message + "\n許可する場合だけ yes と入力してください。", stop: stop) == "yes" else {
            throw ConnectorError.denied
        }
    }

    private static func credential(_ endpoint: ConnectorEndpoint, stop: StopToken) throws -> String? {
        guard endpoint.bearer else { return nil }
        return try prompt("\(endpoint.address) に送る Bearer トークンを入力してください。保存しません。", stop: stop, secret: true)
    }

    static func run(_ args: [String], store: ConnectorStore = ConnectorStore()) async throws {
        let usage = EngineError("qwen-agent --help で connectors と connected-chat の使い方を確認してください。")
        guard args.count >= 2 else { throw usage }
        let once = args[0] == "connected-chat" && args.count >= 5 && args[2] == "--once"
        let profiles = once ? [] : try store.load()
        if args == ["connectors", "list"] {
            for item in profiles {
                print(AgentInteraction.display("\(item.label)\t\(item.endpoint.kind.rawValue)\t\(item.grants.keys.sorted().joined(separator: ", "))"))
            }
            if profiles.isEmpty { print("登録された接続先はありません。") }
            return
        }
        guard ToolOptions.interactive else { throw interactive }
        let stop = StopToken()
        signal(SIGINT, SIG_IGN)
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        interrupt.setEventHandler { stop.cancel() }
        interrupt.resume()
        defer { interrupt.cancel() }
        if once || (args[0] == "connectors" && args[1] == "add") {
            let options = try ConnectorOptions(Array(args.dropFirst(once ? 4 : 2)))
            let endpoint = options.endpoint
            let notice = endpoint.kind == .stdio
                ? "このプログラムはあなたの権限で起動し、ファイル操作や外部通信が可能です。信頼できる場合に限り許可してください。引数に秘密情報を含めないでください。"
                : "この URL に接続します。"
            try confirm("\(notice)\n\(endpoint.display)\n操作一覧を取得しますか？", stop: stop)
            let token = try credential(endpoint, stop: stop)
            let tools = try await ConnectorSession.inspect(endpoint, token: token, stopped: { stop.isCancelled })
            let candidates = tools.filter { options.reads.isEmpty || options.reads.contains($0.name) }
            for tool in candidates {
                let kind = tool.unavailableReason ?? (tool.readOnlyHint == true ? "読み取りの申告あり" : "読み取りの申告なし")
                show("\(tool.name)（\(kind)）\n  \(String(tool.summary.prefix(500)).debugDescription)\n")
            }
            var reads = options.reads
            if reads.isEmpty {
                let text = try prompt("内容を確認した読み取り専用の操作名をスペースで区切って入力してください。", stop: stop)
                reads = Set(text.split(whereSeparator: \.isWhitespace).map(String.init))
            }
            let profile = try ConnectorProfile(name: options.name, account: options.account, endpoint: endpoint, reviewed: tools, reads: reads)
            for tool in tools where reads.contains(tool.name) { show("\(tool.name)　\(tool.schema)\n") }
            if once {
                try confirm("今回だけ \(profile.label) の上記の操作を読み取り専用として使いますか？設定は保存しません。", stop: stop)
                let request = ConnectorRequest(profile: profile, store: nil, token: token)
                try await chat(model: args[1], prompt: args[3], using: request, json: false, stop: stop)
                return
            }
            try confirm("\(profile.label) に上記の操作を読み取り専用として登録しますか？\n接続先と起動引数は保存されます。秘密情報を含めないでください。", stop: stop)
            try store.save(profile)
            print("登録しました。\(profile.label)")
            return
        }
        guard args.count >= 3 else { throw usage }
        guard let profile = profiles.first(where: { $0.label == args[2] || $0.id.uuidString == args[2] }) else {
            throw EngineError("接続先が見つかりません。connectors list の接続名を指定してください。")
        }
        if args[0] == "connectors", args[1] == "remove", args.count == 3 {
            try confirm("\(profile.label) の登録を削除しますか？", stop: stop)
            try store.remove(profile)
            print("登録を削除しました。")
            return
        }
        guard args[0] == "connected-chat", args.count == 4 || (args.count == 5 && args[4] == "--json") else { throw usage }
        let token = try credential(profile.endpoint, stop: stop)
        let request = ConnectorRequest(profile: profile, store: store, token: token)
        try await chat(model: args[1], prompt: args[3], using: request, json: args.count == 5, stop: stop)
    }

    private static func chat(model: String, prompt: String, using connection: ConnectorRequest,
                             json: Bool, stop: StopToken) async throws {
        let context = try QwenDecoder.selectedContextLength(ProcessInfo.processInfo.environment["QWEN_CONTEXT_TOKENS"])
        let agent = try CodingAgent(modelDirectory: URL(fileURLWithPath: model, isDirectory: true),
                                    contextLength: context, reuseToolPrefix: false)
        let access = try ToolOptions([], command: "chat").access(stop: stop)
        let reply = try await agent.connectedChat(prompt, using: connection, stop: stop, access: access)
        if json {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            print(String(decoding: try encoder.encode(reply), as: UTF8.self))
        } else { print(AgentInteraction.display(reply.displayedText)) }
    }
}
