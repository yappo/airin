import CWebTransport
import CFNetwork
import Foundation

struct WebRequest: Sendable {
    enum Kind: Sendable {
        case robots, page
        case search(body: String, session: String?)

        var accept: String {
            switch self {
            case .robots: "text/plain"
            case .page: "text/markdown, text/html;q=0.95, text/plain;q=0.9, application/json;q=0.8, application/xhtml+xml;q=0.7"
            case .search: "application/json, text/event-stream"
            }
        }
        var limit: Int {
            switch self {
            case .robots: 512 << 10
            case .page: 2 << 20
            case .search: 1 << 20
            }
        }
    }

    let url: URL
    let kind: Kind
}

struct WebResponse: Sendable {
    let status: Int
    let headers: [String: String]
    let body: Data
    var mime: String {
        headers["content-type"]?.split(separator: ";").first?.trimmingCharacters(in: .whitespaces).lowercased() ?? ""
    }

    func requireSuccess() throws {
        switch status {
        case 200...299: return
        case 401...403, 407: throw WebFailure.access
        case 300...399: throw WebFailure.redirect
        default: throw WebFailure.http(status)
        }
    }
}

protocol WebTransport {
    func load(_ request: WebRequest, limit: Int, timeout: TimeInterval, stop: StopToken) throws -> WebResponse
}

// A request owns all callback storage. Only the transfer queue mutates the
// buffers. On cancellation the caller can return even during DNS resolution;
// the worker keeps the storage alive and checks the latch before connecting.
private final class Transfer: @unchecked Sendable {
    let stop: StopToken
    let deadline: TimeInterval
    let limit: Int
    let abandoned = StopToken()
    var status = 0
    var body = Data()
    var headerBytes = 0
    var headers = [String: String]()

    init(stop: StopToken, timeout: TimeInterval, limit: Int) {
        self.stop = stop
        self.deadline = ProcessInfo.processInfo.systemUptime + timeout
        self.limit = limit
    }

    var expired: Bool { ProcessInfo.processInfo.systemUptime >= deadline }
    var interrupted: Bool { abandoned.isCancelled || stop.isCancelled || stop.hasInstructions || expired }

    func append(_ bytes: UnsafePointer<UInt8>, count: Int, header: Bool) -> Bool {
        guard !interrupted else { return false }
        if header {
            headerBytes += count
            guard headerBytes <= 65536 else { return false }
            let line = String(decoding: UnsafeBufferPointer(start: bytes, count: count), as: UTF8.self)
            if line.hasPrefix("HTTP/") { headers.removeAll() }
            if let colon = line.firstIndex(of: ":") {
                let name = line[..<colon].lowercased()
                if ["location", "content-type", "mcp-session-id", "cache-control"].contains(name) {
                    headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }
        } else {
            guard count <= limit - body.count else { return false }
            body.append(bytes, count: count)
        }
        return true
    }

    func perform(_ request: WebRequest, timeout: Double) {
        var json: String?, sessionID: String?
        if case let .search(body, session) = request.kind {
            json = body
            sessionID = session.map { "Mcp-Session-Id: " + $0 }
        }
        status = web_request(request.url.absoluteString, request.url.host!, "Accept: " + request.kind.accept, json,
                             sessionID, Int(timeout * 1000), Unmanaged.passUnretained(self).toOpaque(), {
            context, bytes, count, header in
            guard let context, let bytes else { return false }
            return Unmanaged<Transfer>.fromOpaque(context).takeUnretainedValue().append(bytes, count: count, header: header)
        }, { context in
            guard let context else { return true }
            return Unmanaged<Transfer>.fromOpaque(context).takeUnretainedValue().interrupted
        })
    }
}

struct PublicWebTransport: WebTransport {
    private static var proxyConfigured: Bool {
        let proxy = CFNetworkCopySystemProxySettings()?.takeRetainedValue() as? [String: Any] ?? [:]
        if ["HTTPSEnable", "SOCKSEnable", "ProxyAutoConfigEnable", "ProxyAutoDiscoveryEnable"].contains(where: {
            (proxy[$0] as? NSNumber)?.boolValue == true
        }) { return true }
        return ProcessInfo.processInfo.environment.contains {
            ["https_proxy","all_proxy"].contains($0.key.lowercased()) && !$0.value.isEmpty
        }
    }

    func load(_ request: WebRequest, limit: Int, timeout: TimeInterval, stop: StopToken) throws -> WebResponse {
        try stop.checkBeforeAction()
        guard !Self.proxyConfigured else { throw WebFailure.proxy }
        let job = Transfer(stop: stop, timeout: timeout, limit: limit)
        let done = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async {
            job.perform(request, timeout: timeout)
            done.signal()
        }
        defer { job.abandoned.cancel() }
        while done.wait(timeout: .now() + .milliseconds(50)) == .timedOut {
            try stop.checkBeforeAction()
            if job.expired { throw WebFailure.timeout }
        }
        try stop.checkBeforeAction()
        if job.expired { throw WebFailure.timeout }
        switch job.status {
        case Int(WEB_FORBIDDEN): throw WebFailure.privateAddress
        case Int(WEB_TIMEOUT): throw WebFailure.timeout
        case Int(WEB_TLS): throw WebFailure.tls
        case Int(WEB_FULL): throw WebFailure.size
        case 100...599: return WebResponse(status: job.status, headers: job.headers, body: job.body)
        default: throw WebFailure.connection
        }
    }
}

final class WebConnection {
    let transport: any WebTransport
    let stop: StopToken
    private(set) var requests = 0
    private(set) var received = 0
    private(set) var elapsed = 0.0

    init(stop: StopToken, transport: any WebTransport = PublicWebTransport()) {
        self.stop = stop
        self.transport = transport
    }

    func send(_ url: URL, _ kind: WebRequest.Kind) throws -> WebResponse {
        try stop.checkBeforeAction()
        let target = WebPolicy.target(try WebPolicy.page(url.absoluteString))
        if case .search(_, let session) = kind {
            guard SearchProvider.allCases.contains(where: { $0.endpoint == target }) else { throw WebFailure.invalidURL }
            if let session {
                guard (1...1024).contains(session.utf8.count), session.utf8.allSatisfy({ (33...126).contains($0) })
                else { throw WebFailure.protocolMismatch }
            }
        }
        let limit = min(kind.limit, (12 << 20) - received)
        let timeout = min(10, 45 - elapsed)
        guard requests < 24, timeout > 0.01, limit > 0 else { throw WebFailure.limit }
        requests += 1
        let start = ProcessInfo.processInfo.systemUptime
        defer { elapsed += ProcessInfo.processInfo.systemUptime - start }
        let response: WebResponse
        do {
            response = try transport.load(WebRequest(url: target, kind: kind), limit: limit, timeout: timeout, stop: stop)
        } catch {
            try stop.checkBeforeAction()
            received += limit // conservatively debit an interrupted transfer
            throw error as? WebFailure ?? WebFailure.connection
        }
        try stop.checkBeforeAction()
        received += response.body.count
        guard response.body.count <= limit else { throw WebFailure.size }
        return response
    }
}
