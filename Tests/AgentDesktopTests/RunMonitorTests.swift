import Darwin
import Foundation
import Testing
@testable import AgentDesktop
import QwenEngine

@Test @MainActor func monitorDistinguishesInvestigationVerificationAndEditing() {
    let run = RunMonitor()
    let settings = ModelSettings(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    for (mode, kind) in [(ToolMode.readOnly, "Inspect"), (.verify, "Verify"), (.standard, "Code"),
                         (.confirm, "Code"), (.workspace, "Code")] {
        run.begin(Job(kind: .project(FileManager.default.temporaryDirectory, resume: false),
                      settings: settings, request: "test", toolMode: mode, interactive: true))
        #expect(run.kind == kind && !run.isChat)
    }
}

@Test func monitorRatesUseActiveTimeAndOnlyKeepTheLastMinute() throws {
    var history = SpeedHistory()
    var previous = InferenceSnapshot()
    var value = previous
    func add(_ time: Double, input: Int = 0, output: Int = 0, seconds: Double) {
        value.uptime = time
        value.inputTokens += input
        value.generatedTokens += output
        if input > 0 { value.prefillSeconds += seconds }
        if output > 0 { value.decodeSeconds += seconds }
        history.record(value, after: previous)
        previous = value
    }
    add(0.25, input: 20, seconds: 0.25)
    add(0.5, output: 5, seconds: 0.25)
    add(0.9, output: 15, seconds: 0.25)
    #expect(history.buckets.count == 1)
    #expect(history.buckets.first?.inputRate == 80)
    #expect(history.buckets.first?.outputRate == 40)
    add(1.5, output: 10, seconds: 0.5)
    #expect(history.recentRate(input: false, end: 1) == 30)
    #expect(history.recentRate(input: false, end: 5) == nil)
    for i in 100...1000 { add(Double(i), output: 42, seconds: 1) }
    #expect(history.buckets.count == 60)
    #expect(history.buckets.first?.second == 941)
    #expect(history.recentRate(input: true, end: 1000) == nil)
}

@Test func monitorGroupsToolsByNameAndPairsResultsByCallID() {
    var tools = ToolUsage()
    func receive(_ operation: String, _ id: String?, _ now: Double, success: Bool = true) {
        var event = AgentEvent(operation: operation, message: "read_file secret.txt", success: success)
        event.callID = id
        event.timestamp = now + 100
        tools.receive(event, now: 25)
    }
    receive("progress", nil, 0)
    receive("tool_error", nil, 1, success: false)
    #expect(tools.count == 0)
    receive("start", "a", 1)
    receive("read_file", "b", 2)
    #expect(tools.current?.id == "read_file")
    receive("read_file", "a", 4)
    receive("read_file", "a", 4)
    receive("start", "b", 5)
    receive("denied", "b", 10, success: false)
    #expect(tools.entries.count == 1 && tools.count == 2)
    #expect(tools.successes == 1 && tools.current == nil)
    #expect(tools.entries.first?.outcome == .denied)
    #expect(tools.entries.first?.seconds == 8)
    receive("start", "c", 11)
    tools.end(.stopped, now: 26)
    #expect(tools.entries.first?.outcome == .stopped)
    #expect(tools.current == nil)
    #expect(tools.entries.first?.seconds == 9)
}

@Test @MainActor func monitorKeepsFastToolsVisibleWithoutRepeatingTokenUpdates() {
    let run = RunMonitor()
    var snapshot = InferenceSnapshot()
    snapshot.turn = 1
    run.receive(snapshot)
    snapshot.phase = .reasoning
    for _ in 0..<50 { run.receive(snapshot) }
    snapshot.phase = .toolCall
    run.receive(snapshot)
    var start = AgentEvent(operation: "start", message: "read_file secret.txt", success: true)
    start.callID = "a"
    run.receive(start)
    #expect(run.recent.last == .tool("Read file", .proposed))
    var progress = AgentEvent(operation: "progress", message: "Reading", success: true)
    progress.callID = "other"
    run.receive(progress)
    #expect(run.recent.last == .tool("Read file", .proposed))
    progress.callID = "a"
    run.receive(progress)
    #expect(run.recent == [.phase(.prefill), .phase(.reasoning), .tool("Read file", .running)])
    var end = AgentEvent(operation: "read_file", message: "private", success: true)
    end.callID = "a"
    run.receive(end)
    #expect(run.recent.last == .tool("Read file", .done))
    for i in 2...20 {
        snapshot.turn = i
        snapshot.phase = .prefill
        run.receive(snapshot)
        snapshot.phase = .reasoning
        run.receive(snapshot)
    }
    #expect(run.recent.count == 5)
}

@Test func monitorFlagsOutputDifferencesEvenWhenTheCommandSucceeded() {
    var tools = ToolUsage()
    var start = AgentEvent(operation: "start", message: "run_program", success: true)
    start.callID = "test"
    tools.receive(start, now: 1)
    var result = AgentEvent(operation: "run_program", message: "exit 0", success: true)
    result.callID = start.callID
    result.comparison = "with and without a trailing newline"
    tools.receive(result, now: 2)
    #expect(tools.entries.first?.outcome == .difference)
    #expect(tools.successes == 1)
    #expect(tools.current == nil)
}

@Test func monitorCpuCounterWrapAndMissingSamples() {
    var old = host_cpu_load_info_data_t(), next = host_cpu_load_info_data_t()
    #expect(MachineSampler.usage(from: old, to: next) == nil)
    old.cpu_ticks = (UInt32.max - 1, 2, 10, 5)
    next.cpu_ticks = (0, 3, 16, 6)
    #expect(MachineSampler.usage(from: old, to: next) == 40)
    #expect(MachineSample().memoryPercent == nil)
    let machine = MachineSample(physical: 100, wired: 40, compressed: 8, anonymous: 12, swap: 20,
                                footprint: 32, metal: 40)
    #expect(machine.estimatedUsed == 60 && machine.memoryPercent == 60)
    #expect(MonitorFormat.bytes(nil) == "—")
    #expect(MonitorFormat.bytes(0) == "0 B")
    #expect(MonitorFormat.elapsed(3601) == "1:00:01")
}

@Test @MainActor func monitorKeepsDeniedAndInterruptedToolsDistinct() {
    var start = AgentEvent(operation: "start", message: "write_file private.txt", success: true)
    start.callID = "write"
    var denial = AgentEvent(operation: "denied", message: "test", success: false)
    denial.callID = start.callID
    let run = RunMonitor()
    run.receive(start, now: 1)
    run.receive(denial, now: 2)
    run.finish(.failed, now: 3)
    #expect(run.recent == [.tool("Write file", .denied)])
    #expect(run.tools.entries.first?.outcome == .denied)
    let next = RunMonitor()
    next.receive(start, now: 4)
    next.finish(.stopped, now: 7)
    #expect(next.recent == [.tool("Write file", .stopped)])
    #expect(next.tools.current == nil)
    #expect(next.tools.entries.first?.seconds == 3)
}

@Test func monitorSamplesThisMacWithoutLoadingWeights() async throws {
    let sampler = MachineSampler()
    let sample = await sampler.sample()
    #expect(sample.cpu == nil)
    #expect(sample.physical == ProcessInfo.processInfo.physicalMemory)
    #expect(sample.footprint != nil)
    #expect(sample.estimatedUsed != nil)
    try await Task.sleep(for: .milliseconds(250))
    let next = await sampler.sample()
    if let cpu = next.cpu { #expect((0...100).contains(cpu)) }
    if let gpu = next.gpu { #expect((0...100).contains(gpu)) }
    if ProcessInfo.processInfo.environment["AGENT_MONITOR_PREVIEWS"] != nil { print(next) }
}

private struct MonitorWorker: Worker {
    func run(_ job: Job, stop: StopToken, updates: AsyncStream<Update>.Continuation) async throws {
        var value = InferenceSnapshot()
        value.uptime = ProcessInfo.processInfo.systemUptime
        value.generatedTokens = 3
        value.decodeSeconds = 1
        value.turn = 1
        updates.yield(.inference(value))
        switch job.request {
        case "停止":
            while !stop.isCancelled { try await Task.sleep(for: .milliseconds(1)) }
            throw CancellationError()
        case "失敗": throw EngineError("テスト")
        default: updates.yield(.answer("完了", speed: 3))
        }
    }
}

@Test @MainActor func monitorFollowsSessionLifetimeIndependentlyOfTheWindow() async throws {
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!, worker: MonitorWorker())
    var settings = session.settings
    settings.directory = FileManager.default.temporaryDirectory
    session.configure(settings)
    let run = session.monitor
    #expect(run.status == .idle)
    session.newChat()
    for (request, status) in [("質問", RunMonitor.Status.finished), ("停止", .stopped), ("失敗", .failed)] {
        session.draft = request
        session.send()
        #expect(run.status == .running && run.latest.generatedTokens == 0)
        #expect(run.history.buckets.isEmpty)
        if request == "停止" { session.stop() }
        for _ in 0..<500 where session.busy { try await Task.sleep(for: .milliseconds(2)) }
        #expect(run.status == status)
        #expect(run.latest.generatedTokens == 3)
        #expect(run.ended != nil && run.isChat && run.tools.count == 0)
    }
}
