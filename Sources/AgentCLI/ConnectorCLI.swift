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
        let invalid = EngineError("Specify a name and either --url or --stdio. Use --read to select individual read operations.")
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
    private static let interactive = EngineError("Use an interactive terminal to approve connector requests. Pipes are unsupported.")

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
        guard try prompt(message + "\nType yes to allow this request.", stop: stop) == "yes" else {
            throw ConnectorError.denied
        }
    }

    private static func credential(_ endpoint: ConnectorEndpoint, stop: StopToken) throws -> String? {
        guard endpoint.bearer else { return nil }
        return try prompt("Enter the bearer token for \(endpoint.address). It will not be saved.", stop: stop, secret: true)
    }

    static func run(_ args: [String], store: ConnectorStore = ConnectorStore()) async throws {
        let usage = EngineError("Run qwen-agent --help for connectors and connected-chat usage.")
        guard args.count >= 2 else { throw usage }
        let once = args[0] == "connected-chat" && args.count >= 5 && args[2] == "--once"
        let profiles = once ? [] : try store.load()
        if args == ["connectors", "list"] {
            for item in profiles {
                print(AgentInteraction.display("\(item.label)\t\(item.endpoint.kind.rawValue)\t\(item.grants.keys.sorted().joined(separator: ", "))"))
            }
            if profiles.isEmpty { print("No connectors configured.") }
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
                ? "This program runs with your permissions and can access files and the network. Only run programs you trust. Keep secrets out of arguments."
                : "Airin will connect to this URL."
            try confirm("\(notice)\n\(endpoint.display)\nList available tools?", stop: stop)
            let token = try credential(endpoint, stop: stop)
            let tools = try await ConnectorSession.inspect(endpoint, token: token, stopped: { stop.isCancelled })
            let candidates = tools.filter { options.reads.isEmpty || options.reads.contains($0.name) }
            for tool in candidates {
                let kind = tool.unavailableReason ?? (tool.readOnlyHint == true ? "Declared read-only" : "No read-only declaration")
                show("\(tool.name) (\(kind))\n  \(String(tool.summary.prefix(500)).debugDescription)\n")
            }
            var reads = options.reads
            if reads.isEmpty {
                let text = try prompt("Enter the names of verified read-only tools, separated by spaces.", stop: stop)
                reads = Set(text.split(whereSeparator: \.isWhitespace).map(String.init))
            }
            let profile = try ConnectorProfile(name: options.name, account: options.account, endpoint: endpoint, reviewed: tools, reads: reads)
            for tool in tools where reads.contains(tool.name) { show("\(tool.name) \(tool.schema)\n") }
            if once {
                try confirm("Use these tools as read-only for \(profile.label) this time? Settings will not be saved.", stop: stop)
                let request = ConnectorRequest(profile: profile, store: nil, token: token)
                try await chat(model: args[1], prompt: args[3], using: request, json: false, stop: stop)
                return
            }
            try confirm("Save these tools as read-only for \(profile.label)?\nAirin saves the endpoint and launch arguments. Keep secrets out of both.", stop: stop)
            try store.save(profile)
            print("Saved \(profile.label).")
            return
        }
        guard args.count >= 3 else { throw usage }
        guard let profile = profiles.first(where: { $0.label == args[2] || $0.id.uuidString == args[2] }) else {
            throw EngineError("Connector not found. Choose a name from connectors list.")
        }
        if args[0] == "connectors", args[1] == "remove", args.count == 3 {
            try confirm("Remove \(profile.label)?", stop: stop)
            try store.remove(profile)
            print("Connector removed.")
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
