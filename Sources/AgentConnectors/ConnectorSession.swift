import Darwin
import Foundation
import MCP

/// A connection lives for one setup inspection or one question. The SDK never
/// receives roots, sampling, elicitation, app rendering or task capabilities.
package actor ConnectorSession {
    private let endpoint: ConnectorEndpoint
    private let token: String?
    private let client: Client
    private var child: LocalServer?
    private var open = false
    private var closed = false
    private let stopped: @Sendable () -> Bool

    package init(endpoint: ConnectorEndpoint, token: String? = nil,
                 stopped: @escaping @Sendable () -> Bool = { false }) throws {
        try endpoint.validate()
        if endpoint.bearer {
            guard let token, (1...8192).contains(token.utf8.count),
                  token.utf8.allSatisfy({ (33...126).contains($0) }) else { throw ConnectorError.auth }
        } else if token != nil { throw ConnectorError.invalid }
        self.endpoint = endpoint
        self.token = token
        self.stopped = stopped
        var options: Client.Configuration = [
            .discoveryTimeout(.seconds(5)), .connectTimeout(.seconds(15)),
            .requestTimeout(.seconds(30)), .multiRoundTrip(.disabled),
        ]
        options.isStrict = true
        client = Client(name: "Airin", version: "0.1", configuration: options)
    }

    package static func inspect(_ endpoint: ConnectorEndpoint, token: String? = nil,
                                stopped: @escaping @Sendable () -> Bool = { false }) async throws -> [ConnectorOperation] {
        let session = try Self(endpoint: endpoint, token: token, stopped: stopped)
        do {
            let tools = try await session.list()
            await session.close()
            return tools
        } catch {
            await session.close()
            throw error
        }
    }

    package func close() async {
        guard !closed else { return }
        closed = true
        await client.disconnect()
        await child?.finish()
        child = nil
    }

    private func check() throws {
        try Task.checkCancellation()
        if closed || stopped() { throw CancellationError() }
    }

    private func connect() async throws {
        try check()
        let transport: any Transport
        switch endpoint.kind {
        case .http:
            guard let url = URL(string: endpoint.address) else { throw ConnectorError.invalid }
            transport = ConnectorHTTP(url: url, bearer: token)
        case .stdio:
            let server = try LocalServer(endpoint)
            child = server
            transport = server.transport
        }
        let info = try await client.connect(transport: transport)
        try check()
        guard info.capabilities.tools != nil else {
            throw ConnectorError("This server offers no MCP tools.")
        }
        open = true
    }

    private func list() async throws -> [ConnectorOperation] {
        try await cancellable {
            try await self.pages()
        }
    }

    private func pages() async throws -> [ConnectorOperation] {
        if !open { try await connect() }
        var cursor: String?
        var seen = Set<String>(), names = Set<String>()
        var operations = [ConnectorOperation]()
        var size = 0
        repeat {
            try check()
            let page = try await client.listTools(cursor: cursor)
            guard page.tools.count <= 512 - names.count else { throw ConnectorError.tooLarge }
            for tool in page.tools {
                guard names.insert(tool.name).inserted else { throw ConnectorError.result }
                guard tool.isVisibleToModel, ConnectorOperation.validName(tool.name) else { continue }
                let operation = try ConnectorOperation(tool)
                if let token, operation.name.contains(token) || operation.summary.contains(token) || operation.schema.contains(token) {
                    throw ConnectorError.result
                }
                size += operation.schema.utf8.count + operation.summary.utf8.count
                guard size <= 2 << 20 else { throw ConnectorError.tooLarge }
                operations.append(operation)
            }
            cursor = page.nextCursor
            if let cursor {
                guard !cursor.isEmpty, cursor.utf8.count <= 4096,
                      seen.count < 31, seen.insert(cursor).inserted else { throw ConnectorError.result }
            }
        } while cursor != nil
        try check()
        return operations
    }

    package func available(for profile: ConnectorProfile) async throws -> [ConnectorOperation] {
        try profile.validate()
        guard profile.endpoint == endpoint else { throw ConnectorError.changed }
        let tools = try await list().filter { profile.grants[$0.name] != nil }
        guard tools.count == profile.grants.count, tools.allSatisfy({
            $0.unavailableReason == nil && profile.grants[$0.name] == $0.fingerprint
        }) else { throw ConnectorError.changed }
        return tools.sorted { $0.name < $1.name }
    }

    /// Always refresh the definition after the user's decision. A new
    /// endpoint, a changed grant, or a different schema needs fresh consent.
    package func read(_ prepared: PreparedRead, for profile: ConnectorProfile,
                      current: @escaping @Sendable () throws -> Bool) async throws -> ConnectorEvidence {
        let operation = prepared.operation
        guard profile.grants[operation.name] == operation.fingerprint, try current() else { throw ConnectorError.changed }
        _ = try await available(for: profile)
        try check()
        guard try current() else { throw ConnectorError.changed }
        let client = self.client, stopped = self.stopped
        let reply = try await cancellable {
            try Task.checkCancellation()
            guard !stopped() else { throw CancellationError() }
            guard try current() else { throw ConnectorError.changed }
            return try await client.callTool(name: operation.name, arguments: prepared.arguments)
        }
        try check()
        guard try current() else { throw ConnectorError.changed }
        let evidence = try operation.evidence(reply)
        if let token, evidence.text.contains(token) || evidence.links.contains(where: { $0.contains(token) }) {
            throw ConnectorError.result
        }
        return evidence
    }

    /// Translate StopToken to Swift cancellation even while the process or
    /// network is silent. Do not print peer-supplied errors or stderr.
    private func cancellable<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) async throws -> T {
        try check()
        do {
            let stopped = self.stopped
            return try await withThrowingTaskGroup(of: T.self) { group in
                group.addTask(operation: body)
                group.addTask {
                    while !stopped() { try await Task.sleep(for: .milliseconds(80)) }
                    throw CancellationError()
                }
                defer { group.cancelAll() }
                guard let result = try await group.next() else { throw CancellationError() }
                return result
            }
        } catch is CancellationError { throw CancellationError() }
        catch let error as ConnectorError { throw error }
        catch is RequestTimeoutError { throw ConnectorError.timeout }
        catch MCPError.transportError(let status as HTTPStatusError) {
            switch status.statusCode {
            case 401, 403: throw ConnectorError.auth
            case 300...399: throw ConnectorError("Redirect blocked. Enter the correct URL directly.")
            case 429: throw ConnectorError("Server rate limit reached. Try again later.")
            default: throw ConnectorError("The server returned HTTP \(status.statusCode).")
            }
        } catch {
            try check()
            throw ConnectorError.unavailable
        }
    }
}

/// Standard I/O means running a trusted program with the current user's
/// privileges. The caller confirms the exact path and argv before construction.
private struct LocalServer: Sendable {
    let process: Process
    let input: Pipe
    let output: Pipe
    let directory: URL
    let transport: StdioTransport

    init(_ endpoint: ConnectorEndpoint) throws {
        let program = Process()
        let input = Pipe(), output = Pipe()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-mcp-" + UUID().uuidString)
        program.executableURL = URL(fileURLWithPath: endpoint.address)
        program.arguments = endpoint.arguments
        program.currentDirectoryURL = directory
        program.environment = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin",
                               "LANG": "en_US.UTF-8", "HOME": directory.path, "TMPDIR": directory.path]
        program.standardInput = input
        program.standardOutput = output
        program.standardError = FileHandle.nullDevice
        let fd = input.fileHandleForWriting.fileDescriptor
        guard fcntl(fd, F_SETNOSIGPIPE, 1) != -1 else { throw ConnectorError.unavailable }
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do { try program.run() }
        catch {
            try? manager.removeItem(at: directory)
            throw ConnectorError("Could not start the program. Check its absolute path and execute permissions.")
        }
        self.process = program
        self.input = input
        self.output = output
        self.directory = directory
        transport = StdioTransport(input: .init(rawValue: output.fileHandleForReading.fileDescriptor),
                                   output: .init(rawValue: fd), maximumMessageLength: 4 << 20)
    }

    func finish() async {
        try? input.fileHandleForWriting.close()
        try? output.fileHandleForReading.close()
        for i in 0..<20 where process.isRunning {
            if i == 5 { process.terminate() }
            try? await Task.sleep(for: .milliseconds(20))
        }
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        try? FileManager.default.removeItem(at: directory)
    }
}
