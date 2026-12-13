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
            MonitorSegment("推論", value.reasoningTokens, .indigo),
            MonitorSegment("ツール", value.toolTokens, .purple),
            MonitorSegment("回答", value.answerTokens, .teal)
        ]
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("出力の内訳").font(.headline)
                Spacer()
                Text(run.isChat ? "推論オフ" : "トークン").foregroundStyle(.secondary)
            }
            SegmentBar(segments: parts, capacity: value.generatedTokens)
            HStack {
                ForEach(parts) { part in
                    if part.id != parts.first?.id { Spacer(minLength: 4) }
                    part.legend
                }
            }
            .help("推論とツール呼び出しは、区切りのトークンを含みます。回答はその外側に生成した分です。")
            Spacer(minLength: 0)
            HStack {
                Text("先読みの採用率").foregroundStyle(.secondary)
                Spacer()
                if verified && value.proposed > 0 {
                    Text("\(MonitorFormat.count(value.accepted)) / \(MonitorFormat.count(value.proposed))")
                        .foregroundStyle(.secondary)
                    Text(MonitorFormat.percent(100 * Double(value.accepted) / Double(value.proposed)))
                        .fontWeight(.semibold)
                } else { Text(verified ? "—" : "オフ") }
            }
            .help("先読みで提案した候補のうち、モデル本体が採用した割合です。提案を伴う検証は \(value.rounds) 回。")
        }
        .frame(minHeight: 108)
        .monitorPanel()
    }
}

extension ToolUsage.Outcome {
    var symbol: some View {
        Image(systemName: self == .done ? "checkmark.circle.fill" :
              self == .running ? "clock" : "exclamationmark.circle.fill")
            .foregroundStyle(self == .done ? Color.green : self == .running ? .purple : .orange)
    }
}

struct ToolsPanel: View {
    let run: RunMonitor
    @State private var expanded = false

    var body: some View {
        let tools = run.tools
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("ツール").font(.headline)
                if tools.count > 0 {
                    Text("\(tools.count) 回  ·  成功 \(tools.successes)").foregroundStyle(.secondary)
                }
                Spacer()
                if !tools.entries.isEmpty {
                    Button("詳細") { expanded = true }
                        .buttonStyle(.link)
                        .popover(isPresented: $expanded, arrowEdge: .trailing) {
                            VStack(alignment: .leading, spacing: 12) {
                                Text("ツール別の実行状況").font(.headline)
                                ForEach(tools.entries) { entry in
                                    row(entry, detailed: true)
                                }
                                Text("時間は終了した呼び出しの合計で、確認待ちを含みます。")
                                    .font(.caption).foregroundStyle(.secondary)
                                if tools.web.requests > 0 || tools.web.confirmations > 0 {
                                    Divider()
                                    LabeledContent("Web の通信（\(tools.web.requests) 回）", value: MonitorFormat.duration(tools.web.communicating))
                                    LabeledContent("確認待ち（\(tools.web.confirmations) 回）", value: MonitorFormat.duration(tools.web.waiting))
                                    LabeledContent("モデルに渡した検索結果と本文", value: "\(tools.web.tokens) トークン")
                                }
                                if let timing = run.connector {
                                    Divider()
                                    LabeledContent("コネクターの通信", value: MonitorFormat.duration(timing.communicating))
                                    LabeledContent("確認待ち（\(timing.confirmations) 回）", value: MonitorFormat.duration(timing.waiting))
                                    LabeledContent("取得したテキスト", value: "\(timing.resultBytes) B" + (timing.partial ? "（一部）" : ""))
                                }
                            }
                            .padding().frame(width: 420).monospacedDigit()
                        }
                }
            }
            if tools.entries.isEmpty {
                Label(run.isChat && run.connector == nil && !run.webAvailable ? "この相談ではツールを使いません" : "まだ呼び出しはありません", systemImage: "wrench.and.screwdriver")
                    .foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 67)
            } else {
                if let timing = run.connector, timing.stage != .idle {
                    switch timing.stage {
                    case .waiting: Text("許可を待っています").foregroundStyle(.secondary)
                    case .listing: Text("操作一覧を確認中").foregroundStyle(.secondary)
                    case .reading: Text("接続先から読み取り中").foregroundStyle(.secondary)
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
                Text("成功 \(entry.successes) / \(entry.count)").foregroundStyle(.secondary)
                Text(MonitorFormat.duration(entry.seconds)).frame(width: 76, alignment: .trailing)
            } else { Text("\(entry.count) 回").foregroundStyle(.secondary) }
            HStack(spacing: 4) {
                entry.outcome.symbol.accessibilityHidden(true)
                Text(entry.outcome.rawValue)
            }.font(.callout).frame(width: 59, alignment: .trailing)
                .help(entry.outcome == .difference
                      ? "実行は成功しましたが、改行形式によって出力が異なります。詳細はメインウインドウで確認できます。"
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
            Text("メモリ \(MonitorFormat.percent(memoryPercent))")
            Spacer()
            Text("圧迫度 \(pressureLabel)").foregroundStyle((pressure ?? 0) > 1 ? Color.orange : .secondary)
        }
        .font(.callout).foregroundStyle(.secondary)
        .accessibilityElement(children: .combine)
    }

    var pressureLabel: String {
        switch pressure {
        case 1: "通常"
        case 2: "警告"
        case 4: "危険"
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
        case .nominal: "通常"
        case .fair: "やや高い"
        case .serious: "高い"
        case .critical: "危険"
        default: "—"
        }
    }

    private var power: String {
        switch value.power {
        case "AC Power": "電源接続"
        case "Battery Power": "バッテリー"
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
                    Text("この Mac").font(.headline)
                    Spacer()
                    Text(value.device ?? "—").foregroundStyle(.secondary)
                }
                meter("CPU", percent: value.cpu, color: .blue)
                meter("GPU", percent: value.gpu, color: .indigo)
                    .help("ドライバが報告する GPU 全体の使用率です。取得できない場合は — を表示します。")
                item("熱状態", thermal)
                    .foregroundStyle((value.thermal?.rawValue ?? 0) >= 2 ? Color.orange : .primary)
                item("電源", value.lowPower ? power + "・省電力" : power)
            }.frame(maxWidth: .infinity)
            if wide { Divider().frame(height: 144) }
            else { Divider() }
            VStack(alignment: .leading, spacing: wide ? 7 : 9) {
                HStack {
                    Text("メモリ").font(.headline)
                    Spacer()
                    Text("圧迫度  \(value.pressureLabel)")
                        .foregroundStyle((value.pressure ?? 0) > 1 ? Color.orange : .secondary)
                }
                item("使用量の概算", MonitorFormat.bytes(value.estimatedUsed) + " / " + MonitorFormat.bytes(value.physical))
                    .help("固定メモリ、圧縮後のメモリ、破棄可能な分を除いた匿名ページを合計した概算です。")
                meter("使用率", percent: value.memoryPercent, color: .teal)
                item("匿名メモリ", MonitorFormat.bytes(value.anonymous))
                    .help("アプリなどが使用する、ファイルに紐づかないメモリ。破棄可能な分を除きます。")
                item("固定", MonitorFormat.bytes(value.wired))
                item("圧縮", MonitorFormat.bytes(value.compressed))
                item("スワップ", MonitorFormat.bytes(value.swap))
            }.frame(maxWidth: .infinity)
            if wide { Divider().frame(height: 144) }
            else { Divider() }
            VStack(alignment: .leading, spacing: wide ? 7 : 9) {
                Text("このアプリ").font(.headline)
                item("物理フットプリント", MonitorFormat.bytes(value.footprint))
                item("起動後の最大値", MonitorFormat.bytes(value.peak))
                item("Metal 確保量", MonitorFormat.bytes(value.metal))
                    .help("Metal デバイスのリソース確保量。物理フットプリントとは重なるため合算できません。")
                item("Metal 推奨サイズ", MonitorFormat.bytes(value.recommended))
                    .help("性能への影響を抑えられる作業サイズの目安です。")
                item("本体の KV 確保量", MonitorFormat.bytes(kvBytes > 0 ? UInt64(kvBytes) : nil))
                    .help("この依頼でモデル本体がキーと値のために確保した容量。先読み用や索引用の領域は含めません。")
                item("うち有効な KV", MonitorFormat.bytes(validKVBytes.map { UInt64($0) }))
                    .help("確保済みの領域のうち、現在のコンテキストに対応するキーと値のサイズです。")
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
