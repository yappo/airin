import SwiftUI
import QwenEngine

extension View {
    func monitorPanel() -> some View {
        self.padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Color.primary.opacity(0.075)))
            .accessibilityElement(children: .contain)
    }
}

struct MonitorSegment: Identifiable {
    let id: String
    let count: Int
    let color: Color

    init(_ title: String, _ count: Int, _ color: Color) {
        id = title
        self.count = count
        self.color = color
    }

    var legend: some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(id).foregroundStyle(.secondary)
            Text(MonitorFormat.count(count)).fontWeight(.medium)
        }
        .font(.callout).fixedSize().accessibilityElement(children: .combine)
    }
}

struct SegmentBar: View {
    let segments: [MonitorSegment]
    let capacity: Int

    var body: some View {
        GeometryReader { frame in
            HStack(spacing: 0) {
                ForEach(segments) { part in
                    part.color.frame(width: frame.size.width * Double(part.count) / Double(max(1, capacity)))
                }
            }
        }
        .frame(height: 9)
        .background(Color.primary.opacity(0.08))
        .clipShape(Capsule())
        .accessibilityHidden(true)
    }
}

struct OutputPanel: View {
    let run: RunMonitor
    let verified: Bool

    var body: some View {
        let value = run.latest
        let parts = [
            MonitorSegment("Thinking", value.reasoningTokens, .indigo),
            MonitorSegment("Tools", value.toolTokens, .purple),
            MonitorSegment("Answer", value.answerTokens, .teal)
        ]
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Output breakdown").font(.headline)
                Spacer()
                Text(run.isChat ? "Thinking off" : "Tokens").foregroundStyle(.secondary)
            }
            SegmentBar(segments: parts, capacity: value.generatedTokens)
            HStack {
                ForEach(parts) { part in
                    if part.id != parts.first?.id { Spacer(minLength: 4) }
                    part.legend
                }
            }
            .help("Thinking and tool calls include their delimiter tokens. Other generated tokens count toward the answer.")
            Spacer(minLength: 0)
            HStack {
                Text("Draft acceptance").foregroundStyle(.secondary)
                Spacer()
                if verified && value.proposed > 0 {
                    Text("\(MonitorFormat.count(value.accepted)) / \(MonitorFormat.count(value.proposed))")
                        .foregroundStyle(.secondary)
                    Text(MonitorFormat.percent(100 * Double(value.accepted) / Double(value.proposed)))
                        .fontWeight(.semibold)
                } else { Text(verified ? "—" : "Off") }
            }
            .help("Share of draft tokens accepted by the main model. Verification rounds with proposals: \(value.rounds).")
        }
        .frame(minHeight: 108)
        .monitorPanel()
    }
}

extension ToolUsage.Outcome {
    var symbol: some View {
        Image(systemName: self == .done ? "checkmark.circle.fill" :
              self == .running ? "clock" : self == .proposed ? "circle.dashed" : "exclamationmark.circle.fill")
            .foregroundStyle(self == .done ? Color.green : self == .running ? .purple : self == .proposed ? .secondary : .orange)
    }
}

struct ToolsPanel: View {
    let run: RunMonitor
    @State private var expanded = false

    var body: some View {
        let tools = run.tools
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Tools").font(.headline)
                if tools.count > 0 {
                    Text("Calls: \(tools.count)  ·  Successful: \(tools.successes)").foregroundStyle(.secondary)
                }
                Spacer()
                if !tools.entries.isEmpty {
                    Button("Details") { expanded = true }
                        .buttonStyle(.link)
                        .popover(isPresented: $expanded, arrowEdge: .trailing) {
                            VStack(alignment: .leading, spacing: 12) {
                                Text("Tool Activity").font(.headline)
                                ForEach(tools.entries) { entry in
                                    row(entry, detailed: true)
                                }
                                Text("Total time for completed calls includes time waiting for approval.")
                                    .font(.caption).foregroundStyle(.secondary)
                                if tools.web.requests > 0 || tools.web.confirmations > 0 {
                                    Divider()
                                    LabeledContent("Web requests (\(tools.web.requests))", value: MonitorFormat.duration(tools.web.communicating))
                                    LabeledContent("Approvals (\(tools.web.confirmations))", value: MonitorFormat.duration(tools.web.waiting))
                                    LabeledContent("Search results and page text sent to the model", value: "\(tools.web.tokens) tokens")
                                }
                                if let timing = run.connector {
                                    Divider()
                                    LabeledContent("Connector traffic", value: MonitorFormat.duration(timing.communicating))
                                    LabeledContent("Approvals (\(timing.confirmations))", value: MonitorFormat.duration(timing.waiting))
                                    LabeledContent("Retrieved text", value: "\(timing.resultBytes) B" + (timing.partial ? " (partial)" : ""))
                                }
                            }
                            .padding().frame(width: 420).monospacedDigit()
                        }
                }
            }
            if tools.entries.isEmpty {
                Label(run.isChat && run.connector == nil && !run.webAvailable ? "Tools are off for this chat" : "No calls yet", systemImage: "wrench.and.screwdriver")
                    .foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 67)
            } else {
                if let timing = run.connector, timing.stage != .idle {
                    switch timing.stage {
                    case .waiting: Text("Waiting for approval").foregroundStyle(.secondary)
                    case .listing: Text("Checking available tools").foregroundStyle(.secondary)
                    case .reading: Text("Reading from connector").foregroundStyle(.secondary)
                    case .idle: EmptyView()
                    }
                }
                ForEach(tools.entries.prefix(3)) { entry in row(entry, detailed: false) }
            }
            Spacer(minLength: 0)
        }
        .frame(minHeight: 108, alignment: .topLeading)
        .onChange(of: run.started) { expanded = false }
        .monitorPanel()
    }

    private func row(_ entry: ToolUsage.Entry, detailed: Bool) -> some View {
        HStack(spacing: 8) {
            Text(detailed ? entry.id : entry.title)
                .lineLimit(1).help(entry.id)
            Spacer(minLength: 0)
            if detailed {
                Text("Successful: \(entry.successes) / \(entry.count)").foregroundStyle(.secondary)
                Text(MonitorFormat.duration(entry.seconds)).frame(width: 76, alignment: .trailing)
            } else { Text("Calls: \(entry.count)").foregroundStyle(.secondary) }
            HStack(spacing: 4) {
                entry.outcome.symbol.accessibilityHidden(true)
                Text(entry.outcome.rawValue)
            }.font(.callout).fixedSize().frame(minWidth: 89, alignment: .trailing)
                .help(entry.outcome == .difference
                      ? "The program ran successfully but output varied by line ending. See the main window for details."
                      : entry.outcome.rawValue)
        }
        .accessibilityElement(children: .combine)
    }
}

extension MachineSample {
    var summary: some View {
        HStack(spacing: 6) {
            Text("CPU \(MonitorFormat.percent(cpu))")
            Spacer()
            Text("GPU \(MonitorFormat.percent(gpu))")
            Spacer()
            Text("Memory \(MonitorFormat.percent(memoryPercent))")
            Spacer()
            Text("Pressure: \(pressureLabel)").foregroundStyle((pressure ?? 0) > 1 ? Color.orange : .secondary)
        }
        .font(.callout).foregroundStyle(.secondary)
        .accessibilityElement(children: .combine)
    }

    var pressureLabel: String {
        switch pressure {
        case 1: "Normal"
        case 2: "Warning"
        case 4: "Critical"
        default: "—"
        }
    }
}

struct MachinePanel: View {
    let value: MachineSample
    let kvBytes: Int
    let validKVBytes: Int?
    let wide: Bool

    private var thermal: String {
        switch value.thermal {
        case .nominal: "Normal"
        case .fair: "Fair"
        case .serious: "Serious"
        case .critical: "Critical"
        default: "—"
        }
    }

    private var power: String {
        switch value.power {
        case "AC Power": "AC power"
        case "Battery Power": "Battery"
        case "UPS Power": "UPS"
        default: "—"
        }
    }

    var body: some View {
        let columns = wide ? AnyLayout(HStackLayout(alignment: .top, spacing: 20))
                           : AnyLayout(VStackLayout(alignment: .leading, spacing: 14))
        columns {
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    Text("This Mac").font(.headline)
                    Spacer()
                    Text(value.device ?? "—").foregroundStyle(.secondary)
                }
                meter("CPU", percent: value.cpu, color: .blue)
                meter("GPU", percent: value.gpu, color: .indigo)
                    .help("Overall GPU utilization reported by the driver. A dash means unavailable.")
                item("Thermal state", thermal)
                    .foregroundStyle((value.thermal?.rawValue ?? 0) >= 2 ? Color.orange : .primary)
                item("Power", value.lowPower ? power + " · Low Power Mode" : power)
            }.frame(maxWidth: .infinity)
            if wide { Divider().frame(height: 144) }
            else { Divider() }
            VStack(alignment: .leading, spacing: wide ? 7 : 9) {
                HStack {
                    Text("Memory").font(.headline)
                    Spacer()
                    Text("Pressure: \(value.pressureLabel)")
                        .foregroundStyle((value.pressure ?? 0) > 1 ? Color.orange : .secondary)
                }
                item("Estimated usage", MonitorFormat.bytes(value.estimatedUsed) + " / " + MonitorFormat.bytes(value.physical))
                    .help("Sum of wired, compressed and nonpurgeable anonymous memory.")
                meter("Usage", percent: value.memoryPercent, color: .teal)
                item("Anonymous", MonitorFormat.bytes(value.anonymous))
                    .help("Memory without a backing file, excluding purgeable pages.")
                item("Wired", MonitorFormat.bytes(value.wired))
                item("Compressed", MonitorFormat.bytes(value.compressed))
                item("Swap", MonitorFormat.bytes(value.swap))
            }.frame(maxWidth: .infinity)
            if wide { Divider().frame(height: 144) }
            else { Divider() }
            VStack(alignment: .leading, spacing: wide ? 7 : 9) {
                Text("Airin").font(.headline)
                item("Physical footprint", MonitorFormat.bytes(value.footprint))
                item("Peak since launch", MonitorFormat.bytes(value.peak))
                item("Metal allocations", MonitorFormat.bytes(value.metal))
                    .help("Metal resources overlap with the physical footprint. Avoid adding the two values.")
                item("Metal working set", MonitorFormat.bytes(value.recommended))
                    .help("Recommended working set for good performance.")
                item("KV cache allocated", MonitorFormat.bytes(kvBytes > 0 ? UInt64(kvBytes) : nil))
                    .help("Memory allocated for the main model’s keys and values for this task. Excludes draft and index storage.")
                item("Active KV cache", MonitorFormat.bytes(validKVBytes.map { UInt64($0) }))
                    .help("Keys and values in use by the current context.")
            }.frame(maxWidth: .infinity)
        }.monitorPanel()
    }

    private func item(_ label: String, _ detail: String) -> some View {
        HStack(spacing: 4) {
            Text(label).foregroundStyle(.secondary)
            Spacer(minLength: 0)
            Text(detail).fixedSize()
        }
        .font(.callout)
        .accessibilityElement(children: .combine)
    }

    private func meter(_ label: String, percent: Double?, color: Color) -> some View {
        HStack(spacing: 9) {
            Text(label).fontWeight(.medium)
            GeometryReader { size in
                Capsule().fill(Color.primary.opacity(0.08))
                    .overlay(alignment: .leading) {
                        Capsule().fill(color).frame(width: size.size.width * min(100, percent ?? 0) / 100)
                    }
            }
            .frame(height: 7).accessibilityHidden(true)
            Text(MonitorFormat.percent(percent)).frame(width: 40, alignment: .trailing)
        }
        .accessibilityElement(children: .combine)
    }
}
