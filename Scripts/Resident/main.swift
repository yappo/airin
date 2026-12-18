// SwiftPM links the same engine and transitive dependencies as the app.
// A single CodingAgent owns one decoder for the entire measurement.
// The caller supplies fresh project directories and grades their contents.
import Foundation
import QwenEngine

struct Job: Decodable {
    let id: String
    let prompts: [String]
    let chat: Bool
}
struct Result: Encodable {
    let id: String
    let start, end: Double
    let pid: Int32
    let replies: [ChatReply]
    let projectAction: String?
}

func run() throws {
    let args = CommandLine.arguments
    let timing = args.count == 4 && args.last == "--tool-timing"
    guard args.count == 3 || timing else { throw EngineError("Usage: qwen-resident MODEL OUTPUT_DIRECTORY [--tool-timing]") }
    let output = URL(fileURLWithPath:args[2],isDirectory:true)
    let model = try CodingAgent(modelDirectory:URL(fileURLWithPath:args[1],isDirectory:true),
                                contextLength:32768,expertWeightMode:.mapped,reuseToolPrefix: !timing)
    if timing { return try TimingBenchmark.run(model: model, output: output) }
    let process = ProcessInfo.processInfo
    while let line = readLine() {
        let job = try JSONDecoder().decode(Job.self, from:Data(line.utf8))
        guard !job.prompts.isEmpty, !job.id.isEmpty, job.id.allSatisfy(\.isNumber) else {
            throw EngineError("Expected a numbered job with at least one prompt")
        }
        let start = process.systemUptime
        var replies = [ChatReply]()
        var action: String?
        if job.chat {
            for (i, prompt) in job.prompts.enumerated() {
                replies.append(try model.chat(prompt, continuing:i > 0, generation:.verified))
            }
        } else {
            let workspace = output.appendingPathComponent(job.id,isDirectory:true)
            try FileManager.default.createDirectory(at:workspace,withIntermediateDirectories:false)
            _ = try model.implement(job.prompts[0],workspace:workspace,generation:.verified) { event in
                // A reply or temporary inspection can finish without a project journal.
                // Preserve the observed action without changing how the request is routed.
                switch event.operation {
                case "objective": action = event.arguments?["intent"] ?? "objective"
                case "reply", "stopped": action = event.operation
                default: break
                }
            }
        }
        let result = Result(id:job.id,start:start,end:process.systemUptime,
                            pid:process.processIdentifier,replies:replies,projectAction:action)
        try FileHandle.standardOutput.write(contentsOf:JSONEncoder().encode(result) + [10])
    }
}

do { try run() } catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
