import Testing
@testable import AgentCLI

@Test func connectorCLIRequiresOneExplicitDestinationAndSeparateProgramArguments() throws {
    let local = try ConnectorOptions(["予定表", "--account", "テスト", "--read", "list_events", "--stdio",
                                      "/usr/bin/python3", "--", "-B", "/test data/calendar.py", "--read", "value"])
    #expect(local.endpoint.arguments == ["-B", "/test data/calendar.py", "--read", "value"])
    #expect(local.name == "予定表" && local.account == "テスト" && local.reads == ["list_events"])
    let remote = try ConnectorOptions(["予定表", "--url", "https://example.invalid/mcp", "--bearer"])
    #expect(remote.endpoint.bearer && remote.reads.isEmpty)
    for arguments in [
        [], ["name"], ["name", "--url"], ["name", "--url", "--bearer"],
        [" ", "--url", "https://example.invalid"], ["bad\nname", "--stdio", "/bin/test"],
        ["name", "--url", "https://example.invalid", "--stdio", "/bin/test"],
        ["name", "--url", "https://example.invalid", "--bearer", "secret"],
        ["name", "--url", "https://example.invalid", "--read", "read", "--read", "read"],
        ["name", "--stdio", "relative"], ["name", "--stdio", "/bin/test", "--bearer"],
        ["name", "--stdio", "/bin/test", "missing-separator"],
        ["name", "--stdio", "/bin/test", "--permissions", "workspace"],
    ] {
        #expect(throws: (any Error).self) { try ConnectorOptions(arguments) }
    }
}
