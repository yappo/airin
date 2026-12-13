import Foundation
import MCP
import Testing
@testable import AgentConnectors

@Test func swiftSDKPeerWithTypedArgumentsAndOutputSchema() async throws {
    let server = Server(info: .init(name: "fixture", version: "1"), capabilities: .init(tools: .init()))
    let schema: Value = ["type": "object", "required": ["n"], "properties": ["n": ["type": "integer"]]]
    let operation = Tool(name: "echo", inputSchema: schema, annotations: [.readOnly], outputSchema: schema)
    await server.setHandler(for: ListTools.self) { _, _ in .init(tools: [operation]) }
    await server.setHandler(for: CallTool.self) { request, _ in
        #expect(request.name == operation.name)
        #expect(request.arguments == ["n": 21])
        return .init(structuredContent: .object(request.arguments ?? [:]))
    }
    let (local, peer) = InMemoryTransport.makePair()
    let client = Client(name: "test", version: "1", configuration: .strict)
    try await server.start(transport: peer)
    do {
        try await client.connect(transport: local)
        let listing = try await client.listTools()
        let read = try ConnectorOperation(#require(listing.tools.first)).prepare(#"{"n":21}"#)
        let response = try await client.callTool(name: read.operation.name, arguments: read.arguments)
        let result = try read.operation.evidence(response)
        #expect(result.text == #"{"n":21}"# && !result.partial)
    } catch {
        await client.disconnect()
        await server.stop()
        throw error
    }
    await client.disconnect()
    await server.stop()
}

/// Optional adapter for the official conformance runner. Only its local
/// initialize and add_numbers fixtures are supported. No saved data is used.
@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_MCP_TEST_URL"] != nil))
func mcpConformanceFixture() async throws {
    let env = ProcessInfo.processInfo.environment
    let raw = try #require(env["AGENT_MCP_TEST_URL"])
    var components = try #require(URLComponents(string: raw))
    try #require(components.scheme == "http" && ["localhost", "127.0.0.1"].contains(components.host ?? ""))
    try #require(components.port != nil && ["", "/", "/mcp"].contains(components.path))
    components.host = "127.0.0.1"
    let url = try #require(components.url)
    let endpoint = ConnectorEndpoint(kind: .http, address: url.absoluteString)
    try endpoint.validate()
    switch env["MCP_CONFORMANCE_SCENARIO"] {
    case "initialize":
        // This scenario is pinned to 2025-11-25 and advertises no tools.
        let client = Client(name: "LocalCodingAgent", version: "0.1", configuration: .handshake)
        let result = try await client.connect(transport: ConnectorHTTP(url: url, bearer: nil))
        await client.disconnect()
        #expect(result.protocolVersion == "2025-11-25")
    case "tools_call":
        let listing = try await ConnectorSession.inspect(endpoint)
        let profile = try ConnectorProfile(name: "test", account: "", endpoint: endpoint,
                                           reviewed: listing, reads: ["add_numbers"])
        let session = try ConnectorSession(endpoint: endpoint)
        do {
            let allowed = try await session.available(for: profile)
            let input = try #require(allowed.first).prepare(#"{"a":12,"b":25}"#)
            let result = try await session.read(input, for: profile) { true }
            #expect(result.text.contains("37"))
        } catch {
            await session.close()
            throw error
        }
        await session.close()
    default:
        Issue.record("Unsupported conformance fixture")
    }
}
