import AgentConnectors
import Foundation

struct WebCandidate: Equatable {
    let url: URL
    let title: String
    let snippet: String
    let published: String?
}

// These are built-in, anonymous search endpoints. No connector profile, secret,
// server instructions, schema defaults or other server tools are inherited.
enum SearchProvider: String, CaseIterable {
    case exa = "Exa", parallel = "Parallel"

    var endpoint: URL {
        switch self {
        case .exa: URL(string: "https://mcp.exa.ai/mcp?tools=web_search_advanced_exa")!
        case .parallel: URL(string: "https://mcp.parallel.ai/mcp")!
        }
    }

    var tool: String { self == .exa ? "web_search_advanced_exa" : "web_search" }

    static func objective(_ query: String) -> String { "Find public sources from the publisher about “\(query)”." }

    private typealias Object = [String: Any]

    // Only this fixed subset of the 2025-11-25 handshake is needed. Use the
    // same address checks, time/byte budget and cancellation as for page GETs.
    func search(_ value: String, domain: String?, using web: WebConnection) throws -> [WebCandidate] {
        let query = try WebPolicy.query(value)
        let domain = try domain.map(WebPolicy.domain)
        var session: String?
        func post(_ method: String, _ params: Object, id: Int?) throws -> Object {
            var message: Object = ["jsonrpc": "2.0", "method": method, "params": params]
            message["id"] = id
            let body = String(decoding: try JSONSerialization.data(withJSONObject: message), as: UTF8.self)
            let response = try web.send(endpoint, .search(body: body, session: session))
            try response.requireSuccess()
            guard let id else { return [:] }
            if method == "initialize" { session = response.headers["mcp-session-id"] }
            return try Self.rpc(response, id: id)
        }

        let ready = try post("initialize", ["protocolVersion": "2025-11-25", "capabilities": Object(),
            "clientInfo": ["name": "Airin", "version": "1.0"]], id: 1)
        guard ready["protocolVersion"] as? String == "2025-11-25",
              (ready["capabilities"] as? Object)?["tools"] is Object else { throw WebFailure.protocolMismatch }
        _ = try post("notifications/initialized", [:], id: nil)
        let list = try post("tools/list", [:], id: 2)
        var arguments: Object
        switch self {
        case .exa:
            arguments = ["query": query, "type": "auto", "numResults": 3, "textMaxCharacters": 220]
            if let domain { arguments["includeDomains"] = [domain] }
        case .parallel:
            guard domain == nil else { throw WebFailure.unavailable }
            arguments = ["objective": Self.objective(query), "search_queries": [query]]
        }
        guard let tools = list["tools"] as? [Object],
              let entry = tools.first(where: { $0["name"] as? String == tool }),
              let schema = entry["inputSchema"] as? Object,
              let properties = schema["properties"] as? Object,
              arguments.keys.allSatisfy({ properties[$0] != nil }),
              (schema["required"] as? [String] ?? []).allSatisfy({ arguments[$0] != nil })
        else { throw WebFailure.protocolMismatch }

        let result = try post("tools/call", ["name": tool, "arguments": arguments], id: 3)
        if result["isError"] as? Bool == true { throw WebFailure.protocolMismatch }
        let object: Object?
        switch self {
        case .exa:
            guard let content = result["content"] as? [Object],
                  let text = content.first(where: { $0["type"] as? String == "text" })?["text"] as? String else {
                throw WebFailure.protocolMismatch
            }
            object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? Object
        case .parallel: object = result["structuredContent"] as? Object
        }
        guard let results = object?["results"] as? [Object] else { throw WebFailure.protocolMismatch }
        var seen = Set<URL>(), items = [WebCandidate]()
        for hit in results.prefix(20) {
            guard let raw = hit["url"] as? String else { throw WebFailure.protocolMismatch }
            guard let url = try? WebPolicy.page(raw), let host = url.host,
                  domain == nil || domain == host || host.hasSuffix("." + (domain ?? "")),
                  seen.insert(WebPolicy.target(url)).inserted else { continue }
            let title = WebPolicy.display(hit["title"] as? String ?? host, length: 120)
            let snippet = hit["text"] as? String ?? (hit["excerpts"] as? [String])?.first ?? ""
            let date = (hit["publishedDate"] ?? hit["publish_date"]) as? String
            items.append(WebCandidate(url: url, title: title, snippet: WebPolicy.display(snippet, length: 220),
                                      published: date.map { WebPolicy.display($0, length: 32) }))
            if items.count == 3 { break }
        }
        return items
    }

    private static func rpc(_ response: WebResponse, id: Int) throws -> Object {
        func decode(_ data: Data) throws -> Object? {
            guard let envelope = try? JSONSerialization.jsonObject(with: data) as? Object,
                  envelope["jsonrpc"] as? String == "2.0" else { throw WebFailure.protocolMismatch }
            if envelope["method"] != nil, envelope["id"] == nil { return nil }
            guard let number = envelope["id"] as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number == NSNumber(value: id), envelope["method"] == nil, envelope["error"] == nil,
                  let result = envelope["result"] as? Object else { throw WebFailure.protocolMismatch }
            return result
        }

        switch response.mime {
        case "application/json":
            if let result = try decode(response.body) { return result }
        case "text/event-stream":
            var stream = EventStream()
            for byte in response.body {
                if let frame = stream.consume(byte), let result = try decode(frame) { return result }
            }
        default: break
        }
        throw WebFailure.protocolMismatch
    }
}
