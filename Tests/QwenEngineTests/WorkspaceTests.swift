import Foundation
import Testing
@testable import QwenEngine

private func withWorkspace(_ body: (CodingWorkspace) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:root, withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:root) }
    try body(CodingWorkspace(root:root, stop:StopToken()))
}

@Test func validatesModelMetadataThroughSnapshotLinks() throws {
    try withWorkspace { workspace in
        let data = workspace.root.appendingPathComponent("blob")
        let config = workspace.root.appendingPathComponent("config.json")
        try Data("hello\n".utf8).write(to:data)
        try FileManager.default.createSymbolicLink(at:config,withDestinationURL:data)
        let file = ModelManifest.File(name:"config.json",bytes:6,sha256:nil,git_blob:"ce013625030ba8dba906f756967f9e9ca394464a")
        let manifest = ModelManifest(revision:"test",files:[file])
        try manifest.checkForInference(in:workspace.root)
        try Data("world\n".utf8).write(to:data)
        #expect(throws:EngineError.self) { try manifest.checkForInference(in:workspace.root) }
        let released = try ModelManifest.bundled()
        #expect(released.files.filter { $0.name.hasSuffix(".safetensors") }.count == 7)
    }
}

@Test func parsesToolCallsWithoutChangingSource() throws {
    let source = "print(\"日本語 <tool_call>\")\n"
    let body = "\n<function=write_file>\n<parameter=path>\nmain.swift\n</parameter>\n<parameter=content>\n" + source + "\n</parameter>\n</function>\n"
    let call = try AgentTools.parse(body)
    #expect(call == ToolCall(name:"write_file",arguments:["path":"main.swift","content":source]))
    let windows = body.replacingOccurrences(of:"\n",with:"\r\n")
    #expect(try AgentTools.parse(windows).arguments["content"] == source.replacingOccurrences(of:"\n",with:"\r\n"))
    #expect(try AgentTools.parse(body.replacingOccurrences(of:"main.swift",with:"\"main.swift\"")).arguments["path"] == "main.swift")
    #expect(throws: EngineError.self) { try AgentTools.parse(body + "another call") }
    let duplicate = body.replacingOccurrences(of:"<parameter=content>",with:"<parameter=path>")
    #expect(throws: EngineError.self) { try AgentTools.parse(duplicate) }
}

@Test func emptyToolInputPreservesFollowingArgumentsAndLineEndings() throws {
    for eol in ["\n","\r\n"] {
        for empty in ["",eol] {
            let body = "<function=run_program>" + eol + "<parameter=stdin>" + eol + empty +
                "</parameter>" + eol + "<parameter=expected_exit>" + eol + "2" + eol +
                "</parameter>" + eol + "</function>" + eol
            let call = try AgentTools.parse(body)
            #expect(call.arguments == ["stdin":"","expected_exit":"2"])
        }
    }
    let mixed = "一\r\n二\r三\n"
    #expect(try AgentTools.standardInput(mixed,lineEnding:"as_is") == mixed)
    #expect(try AgentTools.standardInput(mixed,lineEnding:"lf") == "一\n二\n三\n")
    #expect(try AgentTools.standardInput(mixed,lineEnding:"crlf") == "一\r\n二\r\n三\r\n")
    #expect(try AgentTools.standardInput("end",lineEnding:"crlf") == "end")
    #expect(try AgentTools.standardInput("end",lineEnding:"final_lf") == "end\n")
    #expect(try AgentTools.standardInput("",lineEnding:"final_crlf") == "\r\n")
    #expect(try AgentTools.standardInput("a\nb\r\n\r",lineEnding:"final_crlf") == "a\r\nb\r\n\r\n")
    #expect(throws:EngineError.self) { try AgentTools.standardInput("",lineEnding:"unknown") }
}

@Test func programReceivesAndReportsTheRequestedLineEnding() throws {
    try withWorkspace { ws in
        try ws.write("main.swift",content:"import Foundation\nprint(Array(FileHandle.standardInput.readDataToEndOfFile()))")
        let build = try ws.build()
        try #require(build.status == 0)
        for mode in ["lf","crlf"] {
            let call = ToolCall(name:"run_program",arguments:["stdin":"ab","line_ending":mode])
            let result = try AgentTools.execute(call,in:ws)
            #expect(result.success)
            #expect(result.message.hasPrefix("stdin: 2 UTF-8 bytes, final line ending: none\n"))
            #expect(result.message.contains("line_ending=final_" + mode))
            #expect(result.message.hasSuffix("exit 0\n[97, 98]\n"))
        }
        for (mode, count, ending, observed) in [
            ("final_lf", 3, "LF", "[97, 98, 10]"),
            ("final_crlf", 4, "CRLF", "[97, 98, 13, 10]")
        ] {
            let call = ToolCall(name:"run_program",arguments:["stdin":"ab","line_ending":mode])
            let event = try AgentTools.execute(call,in:ws)
            #expect(event.success)
            #expect(event.message == "stdin: \(count) UTF-8 bytes, final line ending: \(ending)\nexit 0\n\(observed)\n")
        }
        for (mode, observed) in [("lf","[97, 10, 98]"), ("crlf","[97, 13, 10, 98]")] {
            let call = ToolCall(name:"run_program",arguments:["stdin":"a\nb","line_ending":mode])
            let result = try AgentTools.execute(call,in:ws)
            #expect(result.success)
            #expect(result.message == "exit 0\n\(observed)\n")
        }
    }
}

@Test func refusesEscapes() throws {
    try withWorkspace { ws in
        #expect(throws: EngineError.self) { try ws.write("../escape",content:"x") }
        try FileManager.default.createSymbolicLink(at:ws.root.appendingPathComponent("link"),
                                                  withDestinationURL:ws.root.deletingLastPathComponent())
        #expect(throws: EngineError.self) { try ws.write("link/escape",content:"x") }
        #expect(throws: EngineError.self) { try ws.read(".qwen-agent/events.jsonl") }
        #expect(throws: EngineError.self) { try ws.write(".QWEN-AGENT/fake",content:"no") }
        #expect(throws: EngineError.self) { try ws.write("nested/.GiT/config",content:"no") }
        try ws.write("fixtures/.gitignore",content:"logs/\n")
        #expect(try ws.read("fixtures/.gitignore") == "logs/\n")
        let listed = try ws.files()
        #expect(listed == ["fixtures/.gitignore"])
    }
}

@Test func rangeEditAndWorkspaceCommands() throws {
    try withWorkspace { ws in
        let mkdir = try ws.utility("mkdir",arguments:["資料"],input:"")
        try #require(mkdir.status == 0, "\(mkdir.output)")
        try ws.write("資料/test.txt",content:"one\naaa\nthree\n")
        let row = try AgentTools.execute(ToolCall(name:"read_file",arguments:["path":"資料/test.txt","start_line":"2","end_line":"2"]),in:ws)
        #expect(row.message == "aaa")
        #expect(throws:EngineError.self) { try ws.edit("資料/test.txt",old:"aa",new:"X") }
        _ = try ws.edit("資料/test.txt",old:"three",new:"three and four")
        let cat = try ws.utility("cat",arguments:["資料/test.txt"],input:"")
        #expect(cat.output == "one\naaa\nthree and four\n")
        let link = try ws.utility("ln",arguments:["-s","..","資料/親"],input:"")
        #expect(link.status == 0, "\(link.output)")
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath:ws.root.appendingPathComponent("資料/親").path) == "./..")
        #expect(throws: EngineError.self) { try ws.utility("ln",arguments:["-s","../..","資料/外"],input:"") }
        #expect(throws: EngineError.self) { try ws.utility("ln",arguments:["-s","../.git","資料/管理"],input:"") }
        #expect(throws: EngineError.self) { try ws.utility("ln",arguments:["資料/test.txt","copy"],input:"") }
    }
}

@Test func buildErrorRepairExecutionAndIsolation() throws {
    try withWorkspace { ws in
        try ws.write("main.swift",content:"print(unknownName)\n")
        let bad = try ws.build()
        #expect(bad.status != 0)
        #expect(bad.output.contains("unknownName"), "\(bad.output)")
        let forbidden = ws.temp.deletingLastPathComponent().appendingPathComponent("escape-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: forbidden) }
        try ws.write("main.swift",content:#"""
        import Foundation
        let path = CommandLine.arguments[1]
        let data = Data("invalid".utf8)
        do {
            try data.write(to: URL(fileURLWithPath: path))
            print("escaped")
        } catch {
            print("contained " + (readLine() ?? ""))
        }
        """#)
        let built = try ws.build()
        try #require(built.status == 0, "\(built.output)")
        let result = try ws.run([forbidden.path],stdin:"Swift\n")
        #expect(result.status == 0, "\(result.output)")
        #expect(result.output == "contained Swift\n", "\(result.output)")
        #expect(!FileManager.default.fileExists(atPath: forbidden.path))
        #expect(try ws.verified())
        try ws.write("main.swift",content:"print(9)\n")
        #expect(try !ws.verified())
        #expect(throws: EngineError.self) { try ws.run([],stdin:"") }
    }
}

@Test func checksExpectedFailureWithoutDiscardingVerifiedHappyPath() throws {
    try withWorkspace { ws in
        try ws.write("main.swift",content:"import Darwin\nexit(CommandLine.arguments.count == 1 ? 0 : 2)")
        let built = try ws.build()
        try #require(built.status == 0)
        let invalid = ToolCall(name:"run_program",arguments:["arguments":"[\"bad\"]","expected_exit":"2"])
        let errorCase = try AgentTools.execute(invalid,in:ws)
        #expect(errorCase.success)
        #expect(!ws.lastRunPassed)
        _ = try ws.run([],stdin:"")
        _ = try AgentTools.execute(invalid,in:ws)
        #expect(ws.lastRunPassed)
        let unexpected = try ws.run(["bad"],stdin:"")
        #expect(unexpected.status == 2)
        #expect(!ws.lastRunPassed)
    }
}

@Test func reportsWhichToolParameterContainsInvalidArguments() throws {
    try withWorkspace { ws in
        for name in ["run_program", "run_command"] {
            var parameters = ["arguments":#"[{"room":"A"}]"#]
            if name == "run_command" { parameters["command"] = "ls" }
            let call = ToolCall(name:name, arguments:parameters)
            do {
                _ = try AgentTools.execute(call,in:ws)
                Issue.record("Expected rejection of an object in the argument list")
            } catch let error as EngineError {
                #expect(error.localizedDescription.contains(name))
                #expect(error.localizedDescription.contains("array of command-line strings"))
                #expect(error.localizedDescription.contains("stdin"))
            }
        }
    }
}

@Test func swiftFoundationCanAtomicallySaveInWorkspace() throws {
    try withWorkspace { ws in
        try ws.write("main.swift",content:#"""
        import Foundation
        let fm = FileManager.default
        let data = Data("初期値".utf8)
        let output = URL(fileURLWithPath: "記録.json")
        guard fm.createFile(atPath:output.path,contents:data) else { exit(1) }
        try Data("更新".utf8).write(to:output,options:.atomic)
        print(try String(contentsOf:output,encoding:.utf8))
        """#)
        let build = try ws.build()
        try #require(build.status == 0, "\(build.output)")
        let run = try ws.run([],stdin:"")
        #expect(run.status == 0,"\(run.output)")
        #expect(run.output == "更新\n")
    }
}


@Test func projectCommandsBuildAndRunSourcesWithoutAnExtensionFilter() throws {
    try withWorkspace { ws in
        try ws.write("convert",content:"import sys\nprint(int(sys.stdin.read()) * 3)")
        let build = try AgentTools.execute(ToolCall(name:"build",arguments:["arguments":#"["python3","-m","py_compile","convert"]"#]), in:ws)
        try #require(build.success,"\(build.message)")
        #expect(ws.hasBuiltChanges)
        let run = try ws.run(["convert"],stdin:"-4",command:"python3")
        #expect(run.status == 0 && run.output == "-12\n","\(run.output)")
        #expect(ws.lastRunPassed)
        let next = try ws.run(["convert"],stdin:"8")
        #expect(next.status == 0 && next.output == "24\n")
        try FileManager.default.setAttributes([.posixPermissions:0o755],ofItemAtPath:ws.root.appendingPathComponent("convert").path)
        #expect(try !ws.verified())
        let rebuilt = try ws.buildProject("python3",arguments:["-m","py_compile","convert"])
        try #require(rebuilt.status == 0)
        #expect(throws:EngineError.self) { try ws.run(["convert"],stdin:"8") }
        try ws.write("convert",content:"print(1)")
        #expect(try !ws.verified())
        #expect(throws:EngineError.self) { try ws.run(["convert"],stdin:"",command:"python3") }
    }
}

@Test func nativeProjectBuildProducesARunnableArtifactAndProtectsTheSession() throws {
    try withWorkspace { ws in
        let source = "#include <stdio.h>\nint main(int n,char **args){FILE *p=fopen(args[1],\"w\");if(p){fclose(p);return 2;}puts(\"ok\");return 0;}"
        try ws.write("main.c",content:source)
        let built = try ws.buildProject("clang",arguments:["main.c","-o","check"])
        try #require(built.status == 0,"\(built.output)")
        let outside = ws.state.appendingPathComponent("unexpected")
        let ran = try ws.run([outside.path],stdin:"",command:"./check")
        #expect(ran.status == 0 && ran.output == "ok\n","\(ran.output)")
        #expect(!FileManager.default.fileExists(atPath:outside.path))
        #expect(throws:EngineError.self) { try ws.run([],stdin:"",command:"../check") }
        let receipt = try #require(built.artifact)
        try Data("replaced".utf8).write(to:ws.state.appendingPathComponent(receipt).appendingPathComponent("check"))
        #expect(try !ws.verified())
    }
}

@Test func installedNodeChecksAndExecutesAProject() throws {
    try withWorkspace { ws in
        guard (try? ProjectCommand.executable("node",in:ws.root)) != nil else { return }
        try ws.write("main.js",content:"console.log(process.argv[2].toUpperCase());")
        let build = try ws.buildProject("node",arguments:["--check","main.js"])
        try #require(build.status == 0,"\(build.output)")
        let run = try ws.run(["main.js","ok"],stdin:"",command:"node")
        #expect(run.status == 0 && run.output == "OK\n","\(run.output)")
    }
}

@Test func installedXcodeCompilerShimCanReadLicenseReceipt() throws {
    try withWorkspace { ws in
        try ws.write("main.c",content:"int main(void) { return 0; }")
        let result = try ws.buildProject("gcc",arguments:["main.c","-o","check"])
        try #require(result.status == 0,"\(result.output)")
        let run = try ws.run([],stdin:"",command:"./check")
        #expect(run.status == 0)
    }
}

@Test func compilerReceivesItsSelectedDriverName() throws {
    try withWorkspace { ws in
        try ws.write("main.swift",content:"print(37)")
        let result = try ws.buildProject("swiftc",arguments:["main.swift","-o","selected-driver"])
        try #require(result.status == 0,"\(result.output)")
        let run = try ws.run([],stdin:"",command:"./selected-driver")
        #expect(run.output == "37\n","\(run.output)")
    }
}
