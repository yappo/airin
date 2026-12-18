import Foundation
import QwenEngine

/// Separate protocol for paired project runs. The normal resident benchmark
/// and the application never install a timing observer or a fixed date.
enum TimingBenchmark {
    struct Trial: Decodable {
        let id: Int
        let request: String
        let seed: UInt64
        let feedback: ToolTiming.Feedback
        let inspect: Bool
        let limit: Int
        let files: [String: String]
        let epoch: Int
    }

    struct Observation: Encodable {
        let id: Int
        let start, end: Double
        let error: String?
        let answer: String?
        let events: [AgentEvent]
        let turns: [ToolTiming.Sample]
    }

    static func run(model: CodingAgent, output: URL) throws {
        while let line = readLine() {
            let job = try JSONDecoder().decode(Trial.self, from: Data(line.utf8))
            guard (1...3600).contains(job.limit), job.id >= 0 else { throw EngineError("Invalid trial") }
            let root = output.appendingPathComponent(String(job.id), isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
            for (name, contents) in job.files {
                guard name.wholeMatch(of: /[a-zA-Z0-9_][a-zA-Z0-9_.-]*/) != nil else {
                    throw EngineError("Expected a single fixture filename")
                }
                try Data(contents.utf8).write(to: root.appendingPathComponent(name), options: .withoutOverwriting)
            }
            let instant = Date(timeIntervalSince1970: Double(job.epoch))
            model.projectClock = { instant }
            var turns = [ToolTiming.Sample]()
            model.toolTiming = ToolTiming(job.feedback) { turns.append($0) }
            var events = [AgentEvent]()
            let stop = StopToken()
            let timeout = DispatchWorkItem { stop.cancel() }
            let access = ToolAccess(mode: job.inspect ? .readOnly : .workspace)
            var answer: String?, failure: String?
            let start = ProcessInfo.processInfo.systemUptime
            DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(job.limit), execute: timeout)
            do {
                answer = try model.implement(job.request, workspace: root, effort: "high", seed: job.seed,
                                             generation: .verified, stop: stop, access: access,
                                             guidance: GuidanceOptions(mode: .off)) { event in
                    if event.operation != "progress" && event.operation != "reply_fragment" { events.append(event) }
                }
            } catch {
                failure = error.localizedDescription
            }
            let end = ProcessInfo.processInfo.systemUptime
            timeout.cancel()
            model.toolTiming = nil
            let result = Observation(id: job.id, start: start, end: end, error: failure, answer: answer,
                                     events: events, turns: turns)
            try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(result) + [10])
        }
    }
}
