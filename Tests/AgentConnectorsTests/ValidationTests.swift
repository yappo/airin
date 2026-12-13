import Foundation
import MCP
import Testing
@testable import AgentConnectors

private func operation(_ schema: Value, output: Value? = nil) throws -> ConnectorOperation {
    try ConnectorOperation(Tool(name: "search_files", description: "Search", inputSchema: schema,
                                annotations: [.readOnly], outputSchema: output))
}

@Test func typedArgumentsCannotBeCoercedOrReinterpretedAsLocalToolOptions() throws {
    let tool = try operation([
        "type": "object", "required": ["path", "arguments", "nested"],
        "properties": [
            "path": ["type": "string"],
            "arguments": ["type": "array", "items": ["type": ["integer", "boolean", "null"]]],
            "nested": ["type": "object", "required": ["key"], "properties": [
                "key": ["type": "string"], "value": ["type": "number"],
            ], "additionalProperties": false],
        ],
    ])
    let valid = #"{"arguments":[true,42,null],"nested":{"key":"a:b \"x\" \\ </parameter>","value":2.75},"path":"../not-a-local-path"}"#
    let read = try tool.prepare(valid)
    #expect(read.arguments["path"] == "../not-a-local-path")
    #expect(read.arguments["arguments"] == .array([.bool(true), .int(42), .null]))
    #expect(read.arguments["nested"]?.objectValue?["value"] == .double(2.75))
    #expect(try JSONDecoder().decode([String: Value].self, from: Data(read.display.utf8)) == read.arguments)
    for invalid in [
        #"{"path":1,"arguments":[],"nested":{"key":"hi"}}"#,
        #"{"path":"a","arguments":["42"],"nested":{"key":"hi"}}"#,
        #"{"path":"a","arguments":[],"nested":{"key":"hi","key":"ambiguous"}}"#,
        #"{"path":"a","arguments":[],"nested":{"key":"hi","other":null}}"#,
        #"{"path":"a","arguments":[],"nested":{"key":"hi","value":0.123456789123456789}}"#,
        #"{"path":"a","arguments":[],"nested":{"key":"hi"},"send":true}"#,
        #"{"path":"a","arguments":[],"nested":{}}"#,
        #"{"path":"a","arguments":null,"nested":{"key":"hi"}}"#,
        #"{"path":"a","arguments":[true],"nested":{"key":"hi"},}"#,
        #"{"path":"a","arguments":[],"nested":{"key":"hi"}} {}"#, "[]", "null", #""{}""#,
        String(repeating: " ", count: 20_000) + valid,
    ] {
        #expect(throws: ConnectorError.input) { try tool.prepare(invalid) }
    }
}

@Test func schemaReferencesAreLocalBoundedAndAcyclic() throws {
    let schema: Value = [
        "type": "object", "$defs": ["Count": ["type": "integer", "minimum": 1]],
        "properties": ["limit": ["$ref": "#/$defs/Count"]]
    ]
    let tool = try operation(schema)
    #expect(try tool.prepare(#"{"limit":1}"#).arguments["limit"] == 1)
    #expect(throws: ConnectorError.input) { try tool.prepare(#"{"limit":0}"#) }
    let unsupported: [Value] = [
        ["type": "object", "properties": ["arg": ["$ref": "https://example.invalid/schema"]]],
        ["type": "object", "properties": ["arg": ["$ref": "#/$defs/missing"]]],
        ["type": "object", "$defs": ["loop": ["$ref": "#/$defs/loop"]]],
        ["type": "object", "properties": ["arg": ["pattern": ".*"]]],
        ["type": "object", "$schema": "http://json-schema.org/draft-07/schema#"],
        ["type": "array"], .null,
    ]
    for item in unsupported {
        let disabled = try operation(item)
        #expect(disabled.unavailableReason != nil)
        #expect(throws: ConnectorError.schema) { try disabled.prepare("{}") }
    }
}

@Test func onlyVerifiedEvidenceReachesTheModelAndPaginationIsVisible() throws {
    let tool = try operation(["type": "object"], output: [
        "type": "object", "required": ["count"], "properties": ["count": ["type": "integer"]],
    ])
    let duplicate = Tool.Content.text("untrusted parallel copy")
    let data: Value = ["count": 1, "nextPageToken": "opaque-cursor"]
    let evidence = try tool.evidence(.init(content: [duplicate], structuredContent: data))
    #expect(evidence.text == #"{"count":1}"#)
    #expect(evidence.partial)
    #expect(throws: ConnectorError.result) { try tool.evidence(.init(content: [duplicate])) }
    #expect(throws: ConnectorError.result) { try tool.evidence(.init(structuredContent: ["count": "1"])) }
    #expect(throws: ConnectorError.self) { try tool.evidence(.init(structuredContent: data, isError: true)) }
    let simple = try operation(["type": "object"])
    let text = try simple.evidence(.init(content: [.text(#"{"items":[],"next_cursor":"SECRET"}"#)]))
    #expect(text.partial && !text.text.contains("SECRET"))
    let large = try simple.evidence(.init(content: [.text(String(repeating: "x", count: 72_000))]))
    #expect(large.partial && large.text.utf8.count == 65_536)
    #expect(throws: ConnectorError.self) { try simple.evidence(.init(content: [])) }
}

@Test func sourceLinksMustBeExplicitAndNeverIncludeLocalOrSignedURIs() throws {
    let tool = try operation(["type": "object"])
    let evidence = try tool.evidence(.init(content: [
        .resource(.init(uri: "https://example.invalid/a", body: .text("an embedded resource"))),
        .resourceLink(.init(name: "reference", uri: "https://example.invalid/b")),
        .resourceLink(.init(name: "local", uri: "file:///tmp/x")),
        .resourceLink(.init(name: "private", uri: "https://example.invalid/private?token=secret")),
        .resourceLink(.init(name: "secret", uri: "https://user:password@example.invalid/path")),
        .resourceLink(.init(name: "duplicate", uri: "https://example.invalid/a")),
    ]))
    #expect(evidence.links == ["https://example.invalid/a", "https://example.invalid/b"])
    #expect(evidence.text == "an embedded resource")
    let structured = try tool.evidence(.init(structuredContent: ["html_url": "https://example.invalid/items/1"]))
    #expect(structured.links == ["https://example.invalid/items/1"])
}

@Test func endpointsExcludeImplicitDestinationsAndCredentialLeakage() throws {
    for address in ["https://example.invalid/mcp", "http://127.0.0.1:8912/mcp", "http://[::1]/mcp"] {
        try ConnectorEndpoint(kind: .http, address: address).validate()
    }
    for address in ["", "http://example.invalid/mcp", "http://localhost/mcp", "file:///etc/hosts",
                    "https://u:p@example.invalid", "https://example.invalid/?key=abc",
                    "https://example.invalid/#fragment", "https://example.invalid:70000",
                    "http://127.0.0.1.other.invalid/", "https://a\\@example.invalid", "https://a\nb",
                    "https://example.invalid/\u{202e}"] {
        #expect(throws: ConnectorError.self) { try ConnectorEndpoint(kind: .http, address: address).validate() }
    }
    #expect(throws: ConnectorError.self) { try ConnectorEndpoint(kind: .stdio, address: "program").validate() }
    #expect(throws: ConnectorError.self) { try ConnectorEndpoint(kind: .stdio, address: "/bin/test", bearer: true).validate() }
    let endpoint = ConnectorEndpoint(kind: .http, address: "https://example.invalid", bearer: true)
    for token in [nil, "", "line\nbreak", "two words"] as [String?] {
        #expect(throws: ConnectorError.auth) { try ConnectorSession(endpoint: endpoint, token: token) }
    }
}

@Test func grantsAreExplicitPrivateAndInvalidatedOnReplacement() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let store = ConnectorStore(directory: directory)
    defer { try? FileManager.default.removeItem(at: directory) }
    #expect(try store.load().isEmpty)
    let endpoint = ConnectorEndpoint(kind: .http, address: "https://example.invalid", bearer: true)
    let tool = try operation(["type": "object"])
    let write = try ConnectorOperation(Tool(name: "write", annotations: [.readOnly(false)]))
    let destructive = try ConnectorOperation(Tool(name: "other", annotations: [.readOnly, .destructive]))
    let tools = [tool, write, destructive]
    func profile(_ account: String, _ reads: Set<String>) throws -> ConnectorProfile {
        try ConnectorProfile(name: "ファイル", account: account, endpoint: endpoint, reviewed: tools, reads: reads)
    }
    for names: Set<String> in [[], ["missing"], ["write"], ["search_files", "other"]] {
        #expect(throws: ConnectorError.self) { try profile("仕事用", names) }
    }
    let work = try profile("仕事用", ["search_files"])
    let home = try profile("個人用", ["search_files"])
    try store.save(work)
    try store.save(home)
    #expect(throws: ConnectorError.self) { try store.save(work) }
    #expect(try store.load() == [work, home])
    let replacement = try profile("仕事用", ["search_files"])
    try store.save(replacement, replacing: work)
    #expect(throws: ConnectorError.changed) { try store.remove(work) }
    try store.remove(replacement)
    #expect(try store.load() == [home])
    let file = directory.appendingPathComponent("connectors.json")
    let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
    #expect(attributes[.posixPermissions] as? Int == 0o600)
    let saved = try String(contentsOf: file, encoding: .utf8)
    #expect(!saved.contains("inputSchema") && !saved.contains("description") && !saved.contains("token"))
    try Data("corrupt".utf8).write(to: file)
    #expect(throws: ConnectorError.self) { try store.load() }
    #expect(throws: ConnectorError.self) { try store.save(work) }
}
