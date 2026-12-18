import Foundation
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

@Test func cliGuidanceDoesNotChangePermissionsOrAllowAmbiguousFlags() throws {
    let options = try ToolOptions(["off", "--skill", "a", "--guidance=codex", "--skill=user:b"], command: "inspect")
    #expect(options.mode == .readOnly && options.guidance.mode == .codex && options.effort == "off")
    #expect(options.guidance.skills == ["a", "user:b"])
    #expect(try ToolOptions([], command: "implement").guidance.mode == .workspace)
    for invalid in [["--skill"], ["--skill="], ["--guidance=unknown"], ["--guidance=codex", "--guidance", "off"],
                    ["--skill", "--permissions=workspace"], ["--guidance", "off", "--skill", "a"]] {
        #expect(throws: EngineError.self) { try ToolOptions(invalid, command: "implement") }
    }
    for command in ["skills", "instructions"] {
        #expect(try ToolOptions(["--guidance", "off"], command: command).guidance.mode == .off)
        #expect(throws: EngineError.self) { try ToolOptions(["--skill", "a"], command: command) }
        #expect(throws: EngineError.self) { try ToolOptions(["--permissions", "confirm"], command: command) }
    }
}

@Test func additionalProjectSessionsRequireAnExplicitUUID() throws {
    let id = UUID()
    for command in ["inspect", "verify", "instructions", "skills"] {
        #expect(throws: EngineError.self) { try ToolOptions(["--session", id.uuidString], command: command) }
    }
    for command in ["implement", "resume"] {
        let args = ["--session", id.uuidString.lowercased()]
        #expect(try ToolOptions(args, command: command).sessionID == id)
        #expect(try ToolOptions([], command: command).sessionID == nil)
        #expect(throws: EngineError.self) { try ToolOptions(args + args, command: command) }
        #expect(throws: EngineError.self) { try ToolOptions(["--session", "../primary"], command: command) }
    }
}

@Test func toolTimingIsOptInForProjectCommandsOnly() throws {
    for command in ["implement", "resume", "inspect", "verify"] {
        #expect(try ToolOptions([], command: command).toolTiming == nil)
        #expect(try ToolOptions(["--tool-timing=off"], command: command).toolTiming == nil)
        #expect(try ToolOptions(["--tool-timing", "measured"], command: command).toolTiming != nil)
        for args in [["--tool-timing=off", "--tool-timing=measured"], ["--tool-timing=unknown"], ["--tool-timing"]] {
            #expect(throws: EngineError.self) { try ToolOptions(args, command: command) }
        }
    }
    for command in ["skills", "instructions"] {
        #expect(throws: EngineError.self) { try ToolOptions(["--tool-timing=measured"], command: command) }
    }
    #expect(throws: EngineError.self) { try ChatOptions(["--tool-timing=measured", "hello"]) }
}
