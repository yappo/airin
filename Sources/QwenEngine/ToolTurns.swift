import Foundation

enum TurnResult { case finished(String), next([Int]) }

struct ToolTurns {
    let tokenizer: QwenTokenizer
    let effort: String
    let ws: CodingWorkspace

    private func toolText(_ text: String) -> String {
        if text.count <= 6000 { return text }
        return String(text.prefix(3000)) + "\n…\n" + String(text.suffix(3000))
    }

    func consume(_ answer: [Int], event: (AgentEvent) -> Void) throws -> TurnResult {
        let end = try tokenizer.special("<|im_end|>")
        let open = try tokenizer.special("<tool_call>"), close = try tokenizer.special("</tool_call>")
        let endThinking = try tokenizer.special("</think>")
        var visible = answer[...]
        if let last = visible.firstIndex(of:endThinking) { visible = visible[visible.index(after:last)...] }
        else if effort != "off" { throw EngineError("Assistant ended inside its reasoning block") }
        var results = [AgentEvent]()
        while let begin = visible.firstIndex(of: open) {
            try ws.stop.check()
            if ws.stop.hasInstructions { return .next([]) }
            let body = visible[visible.index(after:begin)...]
            guard let finish = body.firstIndex(of: close) else { throw EngineError("Unterminated tool call") }
            let id = UUID().uuidString
            var result: AgentEvent
            do {
                var call = try AgentTools.parse(tokenizer.decode(Array(body[..<finish])))
                if call.name == "run_program", call.arguments["command"] == nil, let runner = ws.lastProjectRunner {
                    var arguments = call.arguments
                    arguments["command"] = runner
                    call = ToolCall(name:call.name,arguments:arguments)
                }
                let intent = AgentEvent(operation:"start",message:call.summary,success:true,callID:id,arguments:call.arguments)
                try ws.record(intent); event(intent)
                if ws.stop.hasInstructions {
                    let skipped = AgentEvent(operation:"skipped",message:call.summary,success:false,callID:id)
                    try ws.record(skipped); event(skipped)
                    return .next([])
                }
                result = try AgentTools.execute(call, in:ws)
            } catch is CancellationError { throw CancellationError() }
            catch { result = AgentEvent(operation:"tool_error",message:error.localizedDescription,success:false) }
            result.callID = id
            results.append(result)
            try ws.record(result); event(result)
            visible = body[body.index(after:finish)...]
        }
        if results.isEmpty {
            if ws.stop.hasInstructions { return .next([]) }
            if ws.lastRunPassed, ws.hasBuiltChanges, try ws.verified() {
                let summary = tokenizer.decode(Array(visible)).trimmingCharacters(in:.whitespacesAndNewlines)
                let done = AgentEvent(operation:"complete",message:summary,success:true)
                try ws.record(done); event(done)
                return .finished(summary)
            }
            let check = AgentEvent(operation:"verification",message:"Completion needs changed source files and a successful run of their current build. Continue with the tools.",success:false)
            results.append(check); try ws.record(check); event(check)
        }
        var pending = [end] + tokenizer.encode("\n")
        for result in results {
            pending += try tokenizer.frame(role:"tool",content:toolText(result.message))
        }
        pending += try tokenizer.assistantPrefix(effort:effort)
        return .next(pending)
    }
}
