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
    let ready: Double?
    let pid: Int32
    let replies: [ChatReply]
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count == 3 else { throw EngineError("Usage: resident MODEL OUTPUT_DIRECTORY") }
    let output = URL(fileURLWithPath:args[2],isDirectory:true)
    let model = try CodingAgent(modelDirectory:URL(fileURLWithPath:args[1],isDirectory:true),
                                contextLength:32768,expertWeightMode:.mapped)
    let process = ProcessInfo.processInfo
    var ready: Double?
    while let line = readLine() {
        let job = try JSONDecoder().decode(Job.self, from:Data(line.utf8))
        guard !job.prompts.isEmpty, !job.id.isEmpty, job.id.allSatisfy(\.isNumber) else {
            throw EngineError("Expected a numbered job with at least one prompt")
        }
        let start = process.systemUptime
        var replies = [ChatReply]()
        if job.chat {
            for (i, prompt) in job.prompts.enumerated() {
                replies.append(try model.chat(prompt, continuing:i > 0, generation:.verified))
            }
        } else {
            let workspace = output.appendingPathComponent(job.id,isDirectory:true)
            try FileManager.default.createDirectory(at:workspace,withIntermediateDirectories:false)
            _ = try model.implement(job.prompts[0],workspace:workspace,generation:.verified) { event in
                if ready == nil, event.operation == "progress", event.message.hasPrefix("応答を生成中") {
                    ready = process.systemUptime
                }
            }
        }
        let result = Result(id:job.id,start:start,end:process.systemUptime,ready:ready,
                            pid:process.processIdentifier,replies:replies)
        try FileHandle.standardOutput.write(contentsOf:JSONEncoder().encode(result) + [10])
    }
}

do { try run() } catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
