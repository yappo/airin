import Testing
import QwenEngine
@testable import AgentCLI

@Test func cliModesApplyToJustOneInvocation() throws {
    for command in ["implement", "resume"] {
        let options = try ToolOptions([], command: command)
        #expect(options.mode == .standard)
        #expect(options.effort == "high")
        let automatic = try ToolOptions(["off", "--permissions", "workspace"], command: command)
        #expect(automatic.mode == .workspace)
        #expect(automatic.effort == "off")
        #expect(try ToolOptions(["--permissions=confirm"], command: command).mode == .confirm)
        #expect(try ToolOptions([], command: command).mode == .standard)
    }
    #expect(try ToolOptions(["--permissions=read-only"], command: "implement").mode == .readOnly)
    #expect(try ToolOptions(["low"], command: "inspect").mode == .readOnly)
    #expect(try ToolOptions(["--permissions=verify"], command: "implement").mode == .verify)
    #expect(try ToolOptions(["low"], command: "verify").mode == .verify)
    #expect(throws: EngineError.self) { try ToolOptions(["--permissions=read-only"], command: "resume") }
    #expect(throws: EngineError.self) { try ToolOptions(["--permissions=verify"], command: "resume") }
    #expect(throws: EngineError.self) { try ToolOptions(["--permissions=verify"], command: "inspect") }
    #expect(throws: EngineError.self) { try ToolOptions(["--permissions=read-only"], command: "verify") }
    for mode in ["standard", "workspace", "confirm"] {
        #expect(throws: EngineError.self) { try ToolOptions(["--permissions", mode], command: "inspect") }
        #expect(throws: EngineError.self) { try ToolOptions(["--permissions", mode], command: "verify") }
    }
}

@Test func cliRejectsUnknownAndDuplicateOptionsBeforeOpeningAWorkspace() {
    for flag in ["--permissions=read-only", "--permissions", "--permission"] {
        #expect(throws: EngineError.self) { try ToolOptions([], command: "implement", request: flag) }
    }
    #expect(throws: Never.self) { try ToolOptions([], command: "implement", request: "--help の説明文を更新してください") }
    for args in [
        ["--permission", "read-only"], ["--permissions"], ["--permissions="], ["--permissions", "always"],
        ["--permissions=read-only", "--permissions", "workspace"], ["low", "off"], ["high", "--unknown"]
    ] {
        #expect(throws: EngineError.self) { try ToolOptions(args, command: "implement") }
    }
}
