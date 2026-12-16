import AppKit
import SwiftUI
import Testing
@testable import AgentDesktop
import QwenEngine

@MainActor
private func exampleRun() -> RunMonitor {
    let run = RunMonitor()
    var settings = ModelSettings(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    settings.directory = URL(fileURLWithPath: "/example/Qwen4-35B-A3B-oQ4e-mtp")
    let job = Job(kind: .project(FileManager.default.temporaryDirectory, resume: false), settings: settings,
                  request: "", toolMode: .standard, interactive: true)
    run.begin(job, now: 0)
    var value = InferenceSnapshot()
    value.cachedInputTokens = 1_792
    value.context.reused = value.cachedInputTokens
    value.kvBufferBytes = 640 << 20
    for i in 1...60 {
        value.uptime = Double(i)
        value.turn = (i - 1) / 20 + 1
        if (i - 1) % 20 < 4 {
            value.phase = .prefill
            let tokens = 180 + i % 7 * 17
            value.inputTokens += tokens
            if i == 1 { value.context.instructions += 21; value.context.prompt += tokens - 21 }
            else if i <= 4 { value.context.prompt += tokens }
            else { value.context.toolResults += tokens }
            value.prefillSeconds += 1
        } else {
            let count = 30 + (i * 13) % 25
            value.phase = i % 20 < 10 ? .reasoning : .toolCall
            value.generatedTokens += count
            value.context.generated += count
            if value.phase == .reasoning { value.reasoningTokens += count }
            else { value.toolTokens += count }
            value.decodeSeconds += 1
            value.proposed += 45
            value.accepted += 28
            value.rounds += 12
        }
        run.receive(value)
    }
    for (i, name) in ["list_files", "read_file", "read_file", "search_files", "write_file"].enumerated() {
        var start = AgentEvent(operation: "start", message: name, success: true)
        start.callID = "\(i)"
        run.receive(start, now: 40)
        var end = AgentEvent(operation: name, message: "", success: name != "search_files")
        end.callID = start.callID
        run.receive(end, now: 41)
    }
    return run
}

@MainActor private func dashboard(run: RunMonitor, machine: MachineSample) -> MonitorDashboard {
    let settings = run.settings ?? ModelSettings(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    return MonitorDashboard(run: run, settings: settings, machine: machine, now: max(60, run.latest.uptime))
}

private let exampleMac = MachineSample(cpu: 34, gpu: 95, device: "Apple M4", thermal: .fair,
    power: "Battery Power", pressure: 1, physical: 32 << 30, wired: 22 << 30, compressed: 762 << 20,
    anonymous: 3 << 30, swap: 0, footprint: 2 << 30, peak: 3 << 30, metal: 20 << 30, recommended: 24 << 30)

@Test @MainActor func monitorFitsAtMinimumAndDefaultSizes() {
    _ = NSApplication.shared
    let run = exampleRun()
    for size in [CGSize(width: 400, height: 450), CGSize(width: 700, height: 560), CGSize(width: 820, height: 680)] {
        let view = NSHostingController(rootView: dashboard(run: run, machine: exampleMac))
        let fit = view.sizeThatFits(in: size)
        #expect(fit.width <= size.width)
        #expect(fit.height <= size.height)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AGENT_MONITOR_PREVIEWS"] != nil))
@MainActor func exportMonitorPreviews() throws {
    _ = NSApplication.shared
    let output = try #require(ProcessInfo.processInfo.environment["AGENT_MONITOR_PREVIEWS"])
    let directory = URL(fileURLWithPath: output, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let run = exampleRun()
    for (name, width, height, dark) in [
        ("idle", 820, 680, false), ("running", 820, 680, false),
        ("narrow", 400, 680, false), ("dark", 700, 680, true)
    ] {
        try render(dashboard(run: name == "idle" ? RunMonitor() : run,
                             machine: name == "idle" ? MachineSample() : exampleMac),
                   in: directory, name: name, width: width, height: height, dark: dark)
    }
    var input = run.latest
    input.turn = 14
    input.phase = .prefill
    input.promptPosition = 12_450
    input.promptLength = 21_536
    input.inputTokens = 123_456
    input.context.reused = 0
    input.context.instructions = 1_813
    input.context.prompt = 21_000
    input.context.generated = 7_089
    input.refreshes = 3
    run.receive(input)
    try render(dashboard(run: run, machine: exampleMac), in: directory, name: "long-input", width: 400)
    try render(MonitorDashboard(run: run, settings: try #require(run.settings), machine: exampleMac,
                                now: 60, interaction: .permission), in: directory, name: "waiting")
    var call = AgentEvent(operation: "start", message: "run_program", success: true)
    call.callID = "comparison"
    run.receive(call)
    var result = AgentEvent(operation: "run_program", message: "exit 0", success: true)
    result.callID = call.callID
    result.comparison = "LF / CRLF"
    run.receive(result)
    var fixture = AgentEvent(operation: "start", message: "create_fixture", success: true)
    fixture.callID = "fixture"
    run.receive(fixture)
    try render(dashboard(run: run, machine: exampleMac), in: directory, name: "tools-narrow", width: 400)
}

@MainActor private func render(_ dashboard: MonitorDashboard, in directory: URL, name: String,
                               width: Int = 820, height: Int = 680, dark: Bool = false) throws {
    let view = NSHostingView(rootView: dashboard.environment(\.colorScheme, dark ? .dark : .light))
    view.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
    view.frame = CGRect(x: 0, y: 0, width: width, height: height)
    view.layoutSubtreeIfNeeded()
    let image = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
    view.cacheDisplay(in: view.bounds, to: image)
    let png = try #require(image.representation(using: .png, properties: [:]))
    try png.write(to: directory.appendingPathComponent("\(name).png"))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_MONITOR_MODEL"] != nil))
@MainActor func monitorFollowsLiveToolsAndReusedPrefix() async throws {
    let environment = ProcessInfo.processInfo.environment
    let model = try #require(environment["QWEN_MONITOR_MODEL"])
    let previews = environment["AGENT_MONITOR_PREVIEWS"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    let directory = try testDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    try "照合番号は MIZU-427 です。\n".write(to: directory.appendingPathComponent("note.txt"),
                                           atomically: true, encoding: .utf8)
    let session = Session(defaults: UserDefaults(suiteName: UUID().uuidString)!)
    var settings = session.settings
    settings.contextLength = 8192
    settings.directory = URL(fileURLWithPath: model, isDirectory: true)
    session.configure(settings)
    try #require(await session.openWorkspace(directory))
    session.selectMode(.readOnly)
    let run = session.monitor
    let sampler = MachineSampler()
    var captured = Set<String>()
    var common = 0
    for attempt in 1...2 {
        // The timeline keeps earlier exchanges. The monitor belongs to this run only.
        let previousCount = session.project.activities.count
        session.draft = "read_file で note.txt を読み、照合番号だけを答えてください。"
        session.send()
        let deadline = ContinuousClock.now + .seconds(90)
        while session.running && ContinuousClock.now < deadline {
            if let interaction = session.interaction { session.respond(to: interaction, with: .deny) }
            if let previews, run.latest.turn > 0 {
                let name = "live-\(run.latest.phase)"
                if captured.insert(name).inserted {
                    _ = NSApplication.shared
                    try FileManager.default.createDirectory(at: previews, withIntermediateDirectories: true)
                    try render(dashboard(run: run, machine: await sampler.sample()), in: previews, name: name)
                }
            }
            try await Task.sleep(for: .milliseconds(150))
        }
        if session.running { session.stop() }
        try #require(run.status == .finished, "実機調査が完了しませんでした \(session.error ?? "")")
        let value = run.latest
        let current = session.project.activities.dropFirst(previousCount)
        let calls = current.filter { $0.start != nil }
        #expect(calls.contains { $0.operation == "read_file" && $0.result?.success == true })
        #expect(current.last?.result?.message.contains("MIZU-427") == true)
        #expect(run.tools.count == calls.count && run.tools.successes > 0)
        #expect(run.tools.successes == calls.filter { $0.result?.success == true }.count)
        #expect(value.turn >= 2 && value.context.toolResults > 0)
        #expect(value.context.used == value.inputTokens + value.cachedInputTokens + value.generatedTokens)
        #expect(value.context.instructions + value.context.reused > 0 && value.context.prompt > 0)
        if attempt == 1 { common = value.context.instructions }
        else { #expect(value.context.instructions + value.context.reused == common) }
        #expect(value.toolTokens > 0 && value.answerTokens > 0)
        #expect((value.cachedInputTokens > 0) == (attempt == 2))
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent(".qwen-agent").path))
        print("monitor inspection \(attempt) tools=\(calls.count) snapshot=\(value)")
        if let previews {
            try render(dashboard(run: run, machine: await sampler.sample()), in: previews,
                       name: "live-inspection-\(attempt)")
        }
    }
}
