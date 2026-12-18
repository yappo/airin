import Foundation
import QwenEngine

func main() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    let usage = """
    qwen-agent instructions|skills WORKSPACE [--guidance workspace|codex|off]
    qwen-agent implement MODEL WORKSPACE REQUEST [high|off|low|xhigh] [--permissions MODE]
    qwen-agent resume MODEL WORKSPACE ADDITIONAL_INSTRUCTION [high|off|low|xhigh] [--permissions MODE]
    qwen-agent inspect MODEL WORKSPACE REQUEST [high|off|low|xhigh]
    qwen-agent verify MODEL WORKSPACE REQUEST [high|off|low|xhigh]
      Project commands also accept --guidance workspace|codex|off and repeatable --skill NAME_OR_ID.
      --tool-timing off|measured optionally appends elapsed seconds to model-facing tool results (default off).
      Quote '$skill-name' in the request to prevent shell expansion.
      MODE: standard (default), confirm, workspace, read-only, verify
      --session UUID selects a separate project conversation (implement or resume).
      read-only and verify are temporary and cannot resume saved work.
      Approval requires an interactive terminal. Move and delete always require approval.
    qwen-agent chat MODEL [--json] [WEB_OPTIONS] [--] PROMPT [FOLLOW_UP ...]
      Chat and project commands accept --web off|ask (ask on interactive terminals, otherwise off).
      --web-query QUERY authorizes one Exa search and reading public results. Optional --web-fallback parallel.
      --web-url HTTPS_URL reads one public page directly. Explicit inputs apply only to the first request.
    qwen-agent connectors list
    qwen-agent connectors remove LABEL
    qwen-agent connectors add NAME [--account ACCOUNT] [--read TOOL ...] --url URL [--bearer]
    qwen-agent connectors add NAME [--account ACCOUNT] [--read TOOL ...] --stdio ABSOLUTE_PATH [-- ARG ...]
    qwen-agent connected-chat MODEL LABEL PROMPT [--json]
    qwen-agent connected-chat MODEL --once PROMPT NAME [same connection options as connectors add]
      Adding and using a connector requires an interactive terminal. Credentials are never command arguments.
    qwen-agent generate MODEL PROMPT [max-new-tokens]
    qwen-agent benchmark MODEL PROMPT [max-new-tokens] [--warm]
    qwen-agent tokenize|chat-tokens|tool-fixture MODEL TEXT
    qwen-agent logits MODEL JSON_TOKEN_IDS
    qwen-agent continuation MODEL JSON_TOKEN_IDS [max-new-tokens]
    qwen-agent trace MODEL JSON_TOKEN_IDS OUTPUT_PREFIX
    qwen-agent projection|row SAMPLE_CHECKPOINT TENSOR_NAME
    qwen-agent ple|ngram MODEL JSON_TOKEN_IDS
    qwen-agent recurrent|attention BLOCK_CHECKPOINT TOKEN_COUNT [JSON_POSITIONS]
    """
    if args == ["--help"] || args == ["-h"] { print(usage); return }
    if let command = args.first, command == "instructions" || command == "skills" {
        guard args.count >= 2, !ToolMode.isOptionToken(args[1]) else { throw EngineError(usage) }
        let options = try ToolOptions(Array(args.dropFirst(2)), command: command)
        let info = try GuidanceOverview.discover(in: URL(fileURLWithPath: args[1], isDirectory: true), mode: options.guidance.mode)
        if command == "instructions" {
            for source in info.instructions { print(AgentInteraction.display("\(source.id)\t\(source.bytes) bytes")) }
            if info.instructions.isEmpty { print("No instructions apply.") }
        } else {
            for skill in info.skills {
                let policy = skill.implicit ? "" : " (explicit selection only)"
                let dependencies = skill.dependencies.isEmpty ? "" : "\n  Dependencies: " + skill.dependencies.joined(separator: ", ")
                print(AgentInteraction.display("$\(skill.name)\(policy)\t\(skill.id)\t\(skill.source)\n  \(skill.description)" + dependencies))
            }
            if info.skills.isEmpty { print("No skills available.") }
        }
        for note in info.warnings {
            FileHandle.standardError.write(Data((AgentInteraction.display(note) + "\n").utf8))
        }
        return
    }
    guard args.count >= 3 else { throw EngineError(usage) }
    let dir = URL(fileURLWithPath: args[1], isDirectory:true)
    if args[0] == "ple" {
        let tokens = try JSONDecoder().decode([Int].self,from:Data(args[2].utf8))
        print(String(decoding:try JSONEncoder().encode(EngineValidation.embeddingTrace(directory:dir,tokens:tokens)),as:UTF8.self))
        return
    }
    if args[0] == "ngram" {
        let tokens = try JSONDecoder().decode([Int].self,from:Data(args[2].utf8))
        print(String(decoding:try JSONEncoder().encode(EngineValidation.embeddingIndices(directory:dir,tokens:tokens)),as:UTF8.self))
        return
    }
    if args[0] == "benchmark" {
        var options = Array(args.dropFirst(3))
        let warm = options.last == "--warm"
        if warm { options.removeLast() }
        guard options.count <= 1, let count = Int(options.first ?? "64") else { throw EngineError(usage) }
        let context = try QwenDecoder.selectedContextLength(ProcessInfo.processInfo.environment["QWEN_CONTEXT_TOKENS"])
        try Benchmark.run(directory:dir,prompt:args[2],count:count,includeWarm:warm,contextLength:context)
        return
    }
    if args[0] == "experts" {
        print(String(decoding:try JSONEncoder().encode(EngineValidation.experts(directory:dir,count:Int(args[2]) ?? 4)),as:UTF8.self))
        return
    }
    if args[0] == "tool-fixture" {
        print(String(decoding:try EngineValidation.toolFixture(directory:dir,request:args[2]),as:UTF8.self))
        return
    }
    if args[0] == "row" {
        let result = try EngineValidation.embeddingRow(directory:dir,name:args[2],index: args.count > 3 ? Int(args[3]) ?? 0 : 0)
        print(String(decoding:try JSONEncoder().encode(result),as:UTF8.self))
        return
    }
    if args[0] == "recurrent" || args[0] == "attention" {
        let positions = args.count > 3 ? try Set(JSONDecoder().decode([Int].self,from:Data(args[3].utf8))) : nil
        let result = try EngineValidation.attentionBranch(directory:dir,count:Int(args[2]) ?? 4,recurrent:args[0] == "recurrent",positions:positions)
        print(String(decoding: try JSONEncoder().encode(result),as:UTF8.self))
        return
    }
    if ["implement", "resume", "inspect", "verify", "chat"].contains(args[0]) {
        let chat = args[0] == "chat" ? try ChatOptions(Array(args.dropFirst(2))) : nil
        guard chat != nil || args.count >= 4 else { throw EngineError(usage) }
        let options = try ToolOptions(args[0] == "chat" ? [] : Array(args.dropFirst(4)), command: args[0],
                                      request: args[0] == "chat" ? "" : args[3])
        let stop = StopToken()
        signal(SIGINT,SIG_IGN)
        let interrupt = DispatchSource.makeSignalSource(signal:SIGINT,queue:.global())
        interrupt.setEventHandler { stop.cancel() }
        interrupt.resume()
        defer { interrupt.cancel() }
        let context = try QwenDecoder.selectedContextLength(ProcessInfo.processInfo.environment["QWEN_CONTEXT_TOKENS"])
        let agent = try CodingAgent(modelDirectory:dir,contextLength:context,reuseToolPrefix:false)
        if let chat {
            var history = [ChatExchange]()
            for (i, prompt) in chat.prompts.enumerated() {
                var access = options.access(stop: stop)
                access.web = i == 0 || chat.web == .ask ? chat.web : .off
                let cached = i > 0 && agent.canContinueChat(web: access.web)
                let reply = try agent.chat(prompt, continuing: cached, history: cached ? [] : history,
                                           stop: stop, access: access, event: { event in
                    if event.operation.hasPrefix("web_") {
                        FileHandle.standardError.write(Data((AgentInteraction.display(event.message) + "\n").utf8))
                    }
                })
                var exchange = ChatExchange(request: prompt, answer: reply.text)
                exchange.language = reply.language
                exchange.webSources = reply.webSources
                history.append(exchange)
                if chat.json { print(String(decoding:try JSONEncoder().encode(reply),as:UTF8.self)) }
                else { print(AgentInteraction.display(reply.displayedText)) }
            }
            return
        }
        agent.toolTiming = options.toolTiming
        let summary = try agent.implement(args[3], workspace: URL(fileURLWithPath: args[2], isDirectory: true), effort: options.effort,
                                          resume: args[0] == "resume", stop: stop, access: options.access(stop: stop), guidance: options.guidance, sessionID: options.sessionID) { event in
            if let data = try? JSONEncoder().encode(event) { FileHandle.standardError.write(data + [10]) }
        }
        print(AgentInteraction.display(summary))
        return
    }
    if args[0] == "projection" {
        let values = try EngineValidation.projection(directory: dir, name: args[2])
        print(String(decoding: try JSONEncoder().encode(values), as: UTF8.self))
        return
    }
    let tokenizer = try QwenTokenizer(directory:dir)
    switch args[0] {
    case "tokenize": print(try String(decoding:JSONEncoder().encode(tokenizer.encode(args[2])),as:UTF8.self))
    case "chat-tokens": print(try String(decoding:JSONEncoder().encode(tokenizer.chatPrompt(args[2])),as:UTF8.self))
    case "logits", "generate", "trace", "continuation":
        let decoder = try QwenDecoder(directory:dir)
        let tracing = args[0] == "trace"
        if tracing && args.count != 4 { throw EngineError(usage) }
        let ids: [Int]
        if args[0] != "generate" {
            ids = try JSONDecoder().decode([Int].self,from:Data(args[2].utf8))
        } else { ids = try tokenizer.chatPrompt(args[2],effort:"off") }
        guard !ids.isEmpty else { throw EngineError("Empty input") }
        if tracing {
            if ids.count > 1 { _ = try decoder.prefill(ids.dropLast(), logits:false) }
            var trace = Data()
            let logits = try decoder.step(ids[ids.count-1]) { _, row in
                row.withUnsafeBytes { trace.append(contentsOf:$0) }
            }
            try trace.write(to:URL(fileURLWithPath:args[3]+".layers.f32"),options:.atomic)
            try logits.withUnsafeBytes { try Data($0).write(to:URL(fileURLWithPath:args[3]+".logits.f32"),options:.atomic) }
            return
        }
        var logits = try decoder.prefill(ids[...])
        if args[0] == "logits" {
            for i in logits.indices.sorted(by:{logits[$0] > logits[$1]}).prefix(10) { print("\(i)\t\(logits[i])") }
        } else {
            let limit = args.count > 3 ? Int(args[3]) ?? 128 : 128
            var answer = [Int]()
            for _ in 0..<max(0,limit) {
                guard let id = logits.indices.max(by:{logits[$0] < logits[$1]}) else { throw EngineError("Missing logits") }
                if id == 248046 || id == 248044 { break }
                answer.append(id)
                logits = try decoder.step(id)
            }
            if args[0] == "continuation" { print(String(decoding:try JSONEncoder().encode(answer),as:UTF8.self)) }
            else { print(tokenizer.decode(answer)) }
        }
    default: throw EngineError("Unknown command \(args[0])")
    }
}
do {
    let arguments = Array(CommandLine.arguments.dropFirst())
    if arguments.first == "connectors" || arguments.first == "connected-chat" {
        try await ConnectorCLI.run(arguments)
    } else { try main() }
} catch {
    FileHandle.standardError.write(Data("qwen-agent: \(AgentInteraction.display(error.localizedDescription))\n".utf8))
    exit(1)
}

