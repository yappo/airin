import Foundation
import Logging
import MCP

/// MCP's client owns version negotiation, request IDs, method/name/parameter
/// headers, and JSON-RPC. The HTTP boundary must enforce the approved URL even
/// for 307/308 redirects, where stripping credentials would still leak a body.
private final class FixedDestination: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

actor ConnectorHTTP: Transport {
    nonisolated let logger = Logger(label: "connectors", factory: { _ in SwiftLogNoOpLogHandler() })
    private let url: URL
    private let bearer: String?
    private let session: URLSession
    private let channel = AsyncThrowingStream<Data, Error>.makeStream()
    private var posts = [ID: Task<Void, Error>]()
    private var version: String?
    private var sessionID: String?
    private var closed = false
    private var connected = false

    init(url: URL, bearer: String?) {
        // URLSession supplies "/" on the response even if the registered
        // origin had no path. Normalize that one case before pinning the URL.
        self.url = url.path(percentEncoded: true).isEmpty ? url.appending(path: "/") : url
        self.bearer = bearer
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.httpShouldSetCookies = false
        config.timeoutIntervalForRequest = 20
        config.timeoutIntervalForResource = 35
        session = URLSession(configuration: config, delegate: FixedDestination(), delegateQueue: nil)
    }

    func connect() throws {
        guard !closed else { throw MCPError.connectionClosed }
        guard !connected else { throw MCPError.alreadyConnected }
        connected = true
    }

    func receive() -> AsyncThrowingStream<Data, Error> { channel.stream }

    func disconnect() {
        guard !closed else { return }
        closed = true
        for task in posts.values { task.cancel() }
        session.invalidateAndCancel()
        channel.continuation.finish()
        sessionID = nil
    }

    func didNegotiate(protocolVersion version: String) {
        self.version = version
        if !Version.handshake.contains(version) { sessionID = nil }
    }

    func abandonRequest(_ id: ID) -> Bool {
        guard let task = posts[id] else { return false }
        task.cancel()
        return true
    }

    private struct Envelope: Decodable {
        let id: ID?
        let method: String?
        struct Parameters: Decodable {
            let _meta: [String: Value]?
        }
        let params: Parameters?
    }

    func send(_ data: Data, options: TransportSendOptions) async throws {
        guard connected, !closed else { throw MCPError.connectionClosed }
        try Task.checkCancellation()
        let outgoing = try JSONDecoder().decode(Envelope.self, from: data)
        let id = outgoing.method == nil ? nil : outgoing.id
        let revision = outgoing.params?._meta?["io.modelcontextprotocol/protocolVersion"]?.stringValue
            ?? version ?? Version.latestHandshake
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.httpBody = data
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue(revision, forHTTPHeaderField: "MCP-Protocol-Version")
        for (key, value) in options.headers {
            guard key.lowercased().hasPrefix("mcp-") else { throw ConnectorError.input }
            request.setValue(value, forHTTPHeaderField: key)
        }
        if let sessionID { request.setValue(sessionID, forHTTPHeaderField: "Mcp-Session-Id") }
        if let bearer { request.setValue("Bearer " + bearer, forHTTPHeaderField: "Authorization") }
        let task = Task { [request] in
            try await self.post(request, id: id, initializing: outgoing.method == "initialize")
        }
        if let id { posts[id] = task }
        defer { if let id { posts[id] = nil } }
        try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }

    private func post(_ request: URLRequest, id: ID?, initializing: Bool) async throws {
        try Task.checkCancellation()
        let (bytes, raw) = try await session.bytes(for: request)
        defer { bytes.task.cancel() }
        guard let response = raw as? HTTPURLResponse, response.url == url else { throw ConnectorError.unavailable }
        let status = response.statusCode
        guard (200...299).contains(status) else {
            throw MCPError.transportError(HTTPStatusError(statusCode: status, isSessionExpired: status == 404 && sessionID != nil))
        }
        guard let id else { return }
        if initializing, let value = response.value(forHTTPHeaderField: "Mcp-Session-Id") {
            guard !value.isEmpty, value.utf8.count <= 1024, value.utf8.allSatisfy({ (33...126).contains($0) })
            else { throw ConnectorError.unavailable }
            sessionID = value
        }
        let sse = response.mimeType == "text/event-stream"
        guard sse || response.mimeType == "application/json" else { throw ConnectorError.unavailable }
        var size = 0
        var body = Data()
        var stream = EventStream()
        for try await byte in bytes {
            size += 1
            guard size <= 4 << 20 else { throw ConnectorError.tooLarge }
            if sse {
                if let frame = stream.consume(byte), try deliver(frame, for: id) { return }
            } else { body.append(byte) }
        }
        guard !sse, try deliver(body, for: id) else { throw ConnectorError.unavailable }
    }

    private func deliver(_ data: Data, for id: ID) throws -> Bool {
        let message = try JSONDecoder().decode(Envelope.self, from: data)
        // No inbound capabilities are advertised. Ignore unrelated progress
        // notifications. A response for a different request is never evidence.
        if message.method != nil && message.id == nil { return false }
        guard message.id == id, message.method == nil else { throw ConnectorError.unavailable }
        channel.continuation.yield(data)
        return true
    }
}

/// Incremental SSE framing. A server can keep the stream open after returning
/// the result. Never buffer an unbounded line waiting for EOF.
package struct EventStream {
    package init() {}
    private var line = Data()
    private var data = Data()
    private var cr = false
    private var first = true

    package mutating func consume(_ byte: UInt8) -> Data? {
        defer { cr = byte == 13 }
        if cr && byte == 10 { return nil }
        guard byte == 10 || byte == 13 else { line.append(byte); return nil }
        defer { line.removeAll(keepingCapacity: true) }
        if first {
            first = false
            if line.starts(with: [239,187,191]) { line.removeFirst(3) }
        }
        if line.isEmpty {
            defer { data = Data() }
            return data.isEmpty ? nil : data
        }
        if line.starts(with: "data:".utf8) {
            var content = line.dropFirst(5)
            if content.first == 32 { content = content.dropFirst() }
            if !data.isEmpty { data.append(10) }
            data.append(content)
        }
        return nil
    }
}
