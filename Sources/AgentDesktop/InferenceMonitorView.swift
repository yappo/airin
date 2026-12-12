import SwiftUI
import QwenEngine

struct InferenceMonitorView: View {
    let session: Session
    @State private var machine = MachineSample()
    @State private var now = ProcessInfo.processInfo.systemUptime

    var body: some View {
        MonitorDashboard(run: session.monitor, settings: session.monitor.settings ?? session.settings,
                         machine: machine, now: now, interaction: session.interaction?.kind,
                         stopping: session.stopping, pending: !session.pending.isEmpty)
            .task {
                let sampler = MachineSampler()
                while !Task.isCancelled {
                    machine = await sampler.sample()
                    now = ProcessInfo.processInfo.systemUptime
                    try? await Task.sleep(for: .seconds(1), tolerance: .milliseconds(100))
                }
            }
    }
}

enum MonitorFormat {
    static func count(_ value: Int) -> String {
        value.formatted(.number.locale(Locale(identifier: "ja_JP")))
    }

    static func elapsed(_ value: TimeInterval) -> String {
        let seconds = max(0, Int(value))
        return seconds >= 3600
            ? String(format: "%d:%02d:%02d", seconds / 3600, seconds / 60 % 60, seconds % 60)
            : String(format: "%02d:%02d", seconds / 60, seconds % 60)
    }

    static func duration(_ value: TimeInterval) -> String {
        if value > 0 && value < 0.1 { return "0.1 秒未満" }
        return String(format: "%.1f 秒", value)
    }

    static func percent(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.0f%%", value)
    }

    static func bytes(_ value: UInt64?) -> String {
        guard let value else { return "—" }
        if value == 0 { return "0 B" }
        if value < 1 << 20 { return "< 1 MiB" }
        if value < 1 << 30 { return String(format: "%.0f MiB", Double(value) / 1_048_576) }
        return String(format: "%.1f GiB", Double(value) / 1_073_741_824)
    }
}

struct MonitorDashboard: View {
    let run: RunMonitor
    let settings: ModelSettings
    let machine: MachineSample
    let now: Double
    var interaction: AgentInteraction.Kind?
    var stopping = false
    var pending = false
    @Environment(\.openWindow) private var openWindow

    private var snapshot: InferenceSnapshot { run.latest }
    private var time: Double { run.ended ?? max(now, snapshot.uptime) }
    private var elapsed: Double { run.status == .idle ? 0 : max(0, time - run.started) }
    private var span: Int { min(SpeedHistory.length, max(10, Int(elapsed) + 1)) }

    var body: some View {
        GeometryReader { frame in
            let wide = frame.size.width >= 700
            let columns = wide ? AnyLayout(HStackLayout(alignment: .top, spacing: 16))
                               : AnyLayout(VStackLayout(alignment: .leading, spacing: 10))
            VStack(spacing: 0) {
                VStack(alignment: .leading, spacing: wide ? 11 : 7) {
                    header(wide: wide)
                    if !run.recent.isEmpty { RecentSteps(steps: run.recent) }
                    if !wide { machine.summary }
                }
                .padding(.horizontal, wide ? 20 : 16).padding(.vertical, wide ? 13 : 10)
                Divider()
                ScrollView {
                    VStack(spacing: wide ? 12 : 10) {
                        VStack(spacing: wide ? 15 : 10) {
                            HStack(spacing: wide ? 16 : 12) {
                                speed(input: true, wide: wide)
                                Divider().frame(height: wide ? 88 : 96)
                                speed(input: false, wide: wide)
                            }
                            Divider()
                            context(wide: wide)
                        }
                        .monitorPanel()
                        columns {
                            OutputPanel(run: run, verified: settings.generation == .verified)
                            ToolsPanel(run: run)
                        }
                        MachinePanel(value: machine, kvBytes: snapshot.kvBufferBytes,
                                     validKVBytes: snapshot.validKVBytes(capacity: settings.contextLength), wide: wide)
                    }
                    .padding(wide ? 16 : 10)
                }
                .background(Color.primary.opacity(0.035))
            }
        }
        .monospacedDigit()
        .frame(minWidth: 400, minHeight: 450)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func state(wide: Bool) -> (text: String, icon: String, color: Color) {
        switch run.status {
        case .idle: return ("依頼を待っています", "waveform.path.ecg", .secondary)
        case .finished: return ("依頼が完了しました", "checkmark", .green)
        case .stopped: return ("停止しました", "stop.fill", .secondary)
        case .failed:
            if run.tools.entries.first?.outcome == .denied {
                return ("操作が許可されず停止しました", "lock.shield", .orange)
            }
            return ("エラーで終了しました", "exclamationmark.triangle.fill", .orange)
        case .running: break
        }
        if stopping { return ("停止しています", "stop.fill", .orange) }
        if let interaction {
            return interaction == .permission ? ("許可を待っています", "lock.shield", .orange)
                                               : ("回答を待っています", "questionmark.bubble", .orange)
        }
        if pending { return ("追加の指示を反映中", "text.append", .indigo) }
        if let tool = run.tools.current {
            return (wide ? "ツールを実行中  ·  \(tool.title)" : "\(tool.title)中", "wrench.and.screwdriver", .purple)
        }
        if snapshot.turn == 0 { return ("モデルを準備中", "cpu", .indigo) }
        switch snapshot.phase {
        case .prefill: return (snapshot.turn == 1 ? "入力を読み込み中" : "追加入力を読み込み中", "arrow.down.to.line", .blue)
        case .reasoning: return ("推論中", "brain", .indigo)
        case .toolCall: return ("ツール呼び出しを生成中", "chevron.left.forwardslash.chevron.right", .purple)
        case .answer: return ("回答を生成中", "text.alignleft", .teal)
        }
    }

    private func header(wide: Bool) -> some View {
        let status = state(wide: wide)
        let model = settings.directory?.lastPathComponent ?? "モデル未選択"
        let weights = switch settings.weightMode {
        case .mapped: "全層 GPU"
        case .selected: "選択転送"
        case .hybrid: "ハイブリッド"
        }
        return HStack(spacing: 12) {
            Image(systemName: status.icon).font(.system(size: 19, weight: .medium))
                .foregroundStyle(status.color).frame(width: 40, height: 40)
                .background(status.color.opacity(0.13), in: RoundedRectangle(cornerRadius: 11))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 9) {
                    let reading = run.status == .running && snapshot.phase == .prefill && snapshot.turn > 0
                        && run.tools.current == nil && !stopping && !pending && interaction == nil
                    Text(!wide && reading ? "入力中" : status.text)
                        .font(.title2.weight(.semibold)).lineLimit(1).minimumScaleFactor(0.8)
                    if reading {
                        Text("\(MonitorFormat.count(snapshot.promptPosition)) / \(MonitorFormat.count(snapshot.promptLength))")
                            .foregroundStyle(.secondary).font(.callout).fixedSize()
                    }
                }
                if interaction != nil && !stopping {
                    Button("メインウインドウで確認", action: { openWindow(id: "main") }).buttonStyle(.link)
                } else {
                    Text(verbatim: model + "  ·  " + weights).lineLimit(1).truncationMode(.middle)
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 0)
            if run.status != .idle {
                VStack(alignment: .trailing, spacing: 3) {
                    Text(MonitorFormat.elapsed(elapsed)).font(.system(size: 19, weight: .medium, design: .rounded))
                    Text(snapshot.turn > 0 ? "\(run.kind)  ·  \(snapshot.turn) ターン" : run.kind)
                        .font(.caption).foregroundStyle(.secondary)
                }
                .fixedSize().accessibilityElement(children: .combine)
            }
        }
    }

    private func speed(input: Bool, wide: Bool) -> some View {
        let tokens = input ? snapshot.inputTokens : snapshot.generatedTokens
        let seconds = input ? snapshot.prefillSeconds : snapshot.decodeSeconds
        let color: Color = input ? .blue : .teal
        let recent = run.history.recentRate(input: input, end: Int(time))
        let layout = wide ? AnyLayout(HStackLayout(spacing: 14)) : AnyLayout(VStackLayout(alignment: .leading, spacing: 5))
        return VStack(alignment: .leading, spacing: wide ? 7 : 5) {
            HStack {
                Image(systemName: input ? "arrow.down.left" : "arrow.up.right").foregroundStyle(color).accessibilityHidden(true)
                Text(input ? "入力" : "確定出力").font(.headline)
                Spacer()
                Text(MonitorFormat.count(tokens) + (wide ? " トークン" : "")).fontWeight(.medium)
                    .accessibilityLabel("\(MonitorFormat.count(tokens)) トークン")
            }
            layout {
                HStack(alignment: .firstTextBaseline, spacing: 5) {
                    Text("平均").font(.callout).foregroundStyle(.secondary)
                    Text(seconds > 0 ? String(format: "%.1f", Double(tokens) / seconds) : "—")
                        .font(.system(size: wide ? 32 : 25, weight: .semibold, design: .rounded))
                    Text("tok/s").font(.callout).foregroundStyle(.secondary)
                }.lineLimit(1).minimumScaleFactor(0.8).layoutPriority(1)
                SpeedPlot(buckets: run.history.buckets, input: input, color: color,
                          end: Int(time), span: span)
                    .frame(height: wide ? 37 : 22)
            }
            HStack {
                if wide {
                    Text(seconds > 0 ? "処理時間 \(MonitorFormat.duration(seconds))" : "処理時間 —")
                    Spacer()
                }
                if let recent, run.status == .running {
                    Text("直近3秒  " + String(format: "%.1f tok/s", recent))
                } else {
                    Text(seconds > 0 ? (wide ? "直近 \(span) 秒の推移" : "処理時間 \(MonitorFormat.duration(seconds))") : "未計測")
                }
            }.font(.callout).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .contain)
        .help(input ? "新たに読み込んだトークン数と処理時間から計算します。共通指示のキャッシュ \(snapshot.cachedInputTokens) トークンは含めません。"
                    : "モデル本体が確定した出力の平均速度です。入力処理、ツールの実行、許可待ちの時間は含みません。")
    }

    private func context(wide: Bool) -> some View {
        let context = snapshot.context
        let capacity = settings.contextLength
        let used = context.used
        let remaining = max(0, capacity - used)
        let ratio = Double(used) / Double(capacity)
        let parts = [
            MonitorSegment("共通指示", context.instructions, .indigo),
            MonitorSegment("依頼・履歴", context.prompt, .blue),
            MonitorSegment("再利用", context.reused, .orange),
            MonitorSegment("ツール結果", context.toolResults, .purple),
            MonitorSegment("生成", context.generated, .teal)
        ]
        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
                Text("コンテキスト").font(.headline)
                Text(String(format: "%.1f%%", ratio * 100)).fontWeight(.semibold)
                    .foregroundStyle(ratio >= 0.9 ? Color.orange : .primary)
                Spacer()
                if snapshot.refreshes > 0 {
                    Text("再構成 \(snapshot.refreshes) 回").font(.callout).foregroundStyle(.secondary)
                }
                Text("\(MonitorFormat.count(used)) / \(MonitorFormat.count(capacity))")
                if wide { Text("残り \(MonitorFormat.count(remaining))").foregroundStyle(.secondary) }
            }
            SegmentBar(segments: parts, capacity: capacity)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), alignment: .leading), count: wide ? parts.count : 2),
                      alignment: .leading, spacing: 7) {
                ForEach(parts) { $0.legend }
                if !wide { MonitorSegment("残り", remaining, .secondary.opacity(0.25)).legend }
            }
        }
        .help("共通指示にはツール定義を、依頼・履歴にはプロジェクトの指示を含めます。引き継いだ相談とキャッシュから復元した共通指示は再利用にだけ数えます。")
    }
}

private struct RecentSteps: View {
    let steps: [RunMonitor.Step]

    var body: some View {
        HStack(spacing: 12) {
            Text("直近の流れ").foregroundStyle(.secondary)
            ViewThatFits(in: .horizontal) {
                path(5)
                path(3)
                path(1)
            }
        }
        .font(.callout).frame(height: 18)
        .accessibilityElement(children: .combine)
    }

    private func path(_ length: Int) -> some View {
        HStack(spacing: 8) {
            ForEach(steps.indices.suffix(length), id: \.self) { index in
                if index > max(0, steps.count - length) {
                    Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.tertiary)
                        .accessibilityHidden(true)
                }
                switch steps[index] {
                case .phase(.prefill): Text("入力")
                case .phase(.reasoning): Text("推論")
                case .phase(.toolCall): Text("ツールの準備")
                case .phase(.answer): Text("回答")
                case let .tool(title, outcome):
                    HStack(spacing: 4) {
                        outcome.symbol.accessibilityLabel(outcome.rawValue)
                        Text(title)
                    }
                }
            }
        }.fixedSize()
    }
}

private struct SpeedPlot: View {
    let buckets: [SpeedHistory.Bucket]
    let input: Bool
    let color: Color
    let end: Int
    let span: Int

    var body: some View {
        let points = buckets.filter { end - $0.second < span }
        let rate: KeyPath<SpeedHistory.Bucket, Double?> = input ? \.inputRate : \.outputRate
        let peak = points.compactMap { $0[keyPath: rate] }.max()
        let description = peak.map { String(format: "直近 %d 秒の最高速度 %.1f tok/s", span, $0) } ?? "計測値なし"
        Canvas { context, size in
            let step = size.width / CGFloat(span)
            let baseline = CGRect(x: 0, y: size.height - 1, width: size.width, height: 1)
            context.fill(Path(baseline), with: .color(.secondary.opacity(0.25)))
            guard let peak, peak > 0 else { return }
            for point in points {
                guard let speed = point[keyPath: rate] else { continue }
                let x = CGFloat(span - 1 - end + point.second) * step
                let h = max(1, size.height * speed / peak)
                let rect = CGRect(x: x, y: size.height - h, width: max(1, step * 0.8), height: h)
                context.fill(Path(roundedRect: rect, cornerRadius: min(2, step / 3)), with: .color(color.opacity(0.75)))
            }
        }
        .accessibilityLabel(description).help(description)
    }
}
