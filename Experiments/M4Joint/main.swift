import CryptoKit
import Darwin
import Foundation
import Metal

// Single request, greedy target, GPU prefill. Never execute generated text.
let usage = """
  Usage: airin-joint [--profile speed|bandwidth|adaptive|broad|boundary|overlap|eight|reference]
                     [--target split|gpu|cpu|positions-2|positions-4|relay] [--max-tokens 128] [--model PATH] [--serial] [--json] [--audit] [--repeat N] [--timed-wait] [--work-stealing]
                     [--] [PROMPT]
  --timed-wait uses bounded WFxT waits for CPU workers (enabled by overlap).
  --work-stealing lets the coordinator execute CPU partitions that have not yet started.
  --repeat N processes the same request sequentially with fresh state, one JSON object per line.
  If PROMPT is missing, read one UTF-8 request from standard input.
  split runs the last 16 layers on CPU with int8 activations. gpu uses CPU for proposals
  and checks all 40 layers on GPU. The usual Airin executable is unchanged.
  cpu runs all 40 layers on CPU. The GPU assists on vocabulary rows unless --serial is given.
  positions-2 and positions-4 alternate two or four positions per processor (speed or reference).
  relay starts a new GPU group after each correction. With adaptive the CPU can defer
  verifying the following group until the GPU confirms the preceding inputs.
  boundary searches every word at the first group boundary and shares the output rows (split only).
  eight lets the GPU verify two groups of four together while the CPU drafts the next group.
  overlap also starts the first two layers early when safe (split only).
  --serial waits at each boundary. --audit includes SHA-256 for all target scores and timing traces.
  """
let rootURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
  .deletingLastPathComponent()
extension Bundle {
  static let module = Bundle(url: rootURL.appendingPathComponent("Resources.bundle"))!
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }

func best(_ scores: [Float]) throws -> Int {
  guard scores.count == 248320 else { throw EngineError("Missing output projection") }
  let id = scores.withUnsafeBufferPointer { selectBest($0.baseAddress, Int32($0.count)) }
  guard id >= 0 else { throw EngineError("Non-finite output projection") }
  return Int(id)
}

enum Profile: String, Codable {
  case speed, bandwidth, adaptive, broad, boundary, overlap, eight, reference
}

enum Target: String, Codable {
  case split, gpu, cpu, relay
  case two = "positions-2"
  case four = "positions-4"

  var span: Int {
    switch self {
    case .split, .gpu: return 0
    case .two: return 2
    case .four, .cpu, .relay: return 4
    }
  }
}

struct Plan: Codable {
  var profile = Profile.speed
  var length = 128
  var serial = false
  var verify = false
  var target = Target.split
  var verifiesOnGPU: Bool { target == .gpu }
  var byPosition: Bool { target.span != 0 }
  var relay: Bool { target == .relay }
  var delayUncertain: Bool { relay && profile == .adaptive && !serial }

  var adaptive: Bool { profile == .adaptive }
  var twoPanels: Bool { verifiesOnGPU && profile == .eight }
  var fourAtOnce: Bool { profile == .speed || twoPanels }
  var trust: Double { 0.92 }
  var boundary: Bool { profile == .boundary || profile == .overlap }
  var scanAllDrafts: Bool { profile == .broad || boundary }
  var useHistory: Bool { relay || (profile != .reference && !scanAllDrafts) }
  var chunk: Int { fourAtOnce ? 4 : profile == .reference ? 1 : 2 }
  var width: Int {
    switch profile {
    case .reference: return relay ? 15 : 0
    case .bandwidth: return 11
    default: return 15
    }
  }
  var lead: Int { profile == .speed ? 1 : 2 }
  var filter: Double { target == .cpu ? 0 : byPosition ? 0.26 : fourAtOnce ? 0.8 : scanAllDrafts ? 0.5 : 0.6 }
  var floor: Double { target == .cpu ? 0.24 : byPosition ? 0.22 : fourAtOnce ? 0.28 : scanAllDrafts ? 0.24 : 0.25 }
}

struct Request {
  var plan = Plan()
  var model = rootURL.deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent(".models/Qwen4-35B-A3B-oQ4e-mtp")
  var prompt = ""
  var json = false
  var repetitions = 1
  var timedWait = false
  var workStealing = false
  init() throws {
    var args = CommandLine.arguments.dropFirst()
    func next(_ name: String) throws -> String {
      guard let value = args.popFirst() else { throw EngineError("Missing value for " + name) }
      return value
    }
    while let a = args.popFirst() {
      switch a {
      case "--help", "-h":
        print(usage)
        exit(0)
      case "--model": model = URL(fileURLWithPath: try next(a))
      case "--target":
        guard let target = Target(rawValue: try next(a)) else { throw EngineError(usage) }
        plan.target = target
      case "--profile":
        guard let p = Profile(rawValue: try next(a)) else { throw EngineError(usage) }
        plan.profile = p
      case "--timed-wait": timedWait = true
      case "--work-stealing": workStealing = true
      case "--repeat":
        guard let n = Int(try next(a)), (1...16).contains(n) else {
          throw EngineError("Choose 1 to 16 consecutive requests")
        }
        repetitions = n
        json = true
      case "--max-tokens":
        guard let n = Int(try next(a)), (2...1024).contains(n) else {
          throw EngineError("Choose 2 to 1024 output tokens")
        }
        plan.length = n
      case "--serial": plan.serial = true
      case "--json": json = true
      case "--audit":
        plan.verify = true
        json = true
      case "--": prompt = try next(a)
      default:
        guard !a.hasPrefix("-") else { throw EngineError(usage) }
        prompt = a
      }
      if !prompt.isEmpty {
        guard args.isEmpty else { throw EngineError("Pass one quoted prompt as the last argument") }
        break
      }
    }
    if prompt.isEmpty {
      guard isatty(STDIN_FILENO) == 0,
        let text = String(data: FileHandle.standardInput.readDataToEndOfFile(), encoding: .utf8),
        !text.isEmpty
      else { throw EngineError(usage) }
      prompt = text
    }
    if plan.byPosition && ![Profile.reference, .speed].contains(plan.profile)
      && !(plan.relay && plan.profile == .adaptive)
    {
      throw EngineError("Use speed or reference with this target. Relay also supports adaptive.")
    }
    if plan.profile == .eight && !plan.verifiesOnGPU {
      throw EngineError("The eight profile requires --target gpu")
    }
    if plan.boundary && plan.verifiesOnGPU {
      throw EngineError("The boundary and overlap profiles require --target split")
    }
    if plan.profile == .overlap { timedWait = true }
    if plan.profile == .reference { plan.serial = true }
  }
}

final class Worker {
  let front, ple: [Slice]
  let logits: Slice
  let archive: Slice?
  let projection: SharedProjection?
  var alternatives = 0
  var confirmedCount = 0
  var cutoffs = [Int]()
  var confidence = [Double]()
  var deferredSeconds = 0.0
  var candidates = [Int]()
  let acceptedStreams: Slice?
  var phases = [[Int]]()
  var waits = [[Double]]()
  var selectedAlternatives = 0
  var completeSearches = 0
  var preencoded: MTLCommandBuffer?
  // Index in fronts, independent of any discarded follower commands.
  var anchorWork = [[Double]]()
  var decisionScores = [String]()

  func appendDecision(_ values: UnsafePointer<Float>) {
    let bytes = Data(bytes: values, count: 248320 * MemoryLayout<Float>.size)
    decisionScores.append(SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined())
  }
  var early: MTLCommandBuffer?
  var host = [[Double]](), fronts = [[Double]]()
  var scores = [String](), draftTimes = [[Double]]()
  init(_ g: MetalGraph, _ plan: Plan) throws {
    acceptedStreams = try plan.relay && plan.profile == .reference ? g.allocate(8 * 8192) : nil
    archive = try plan.boundary ? g.allocateBytes(2 * 1024 * 1024) : nil
    projection = try (plan.boundary || plan.byPosition) && !plan.serial ? SharedProjection(g) : nil
    if plan.byPosition {
      // The CPU and GPU take adjacent ranges within one input. When
      // both groups are full, the second starts at span * 2048 floats.
      front = []
      ple = [try g.allocate(2 * plan.target.span * 2048)]
    } else {
      // The eight profile has at most two jobs. A partial group can only
      // occur at the end of a draft. Each job owns its CPU-written inputs.
      let jobs = plan.twoPanels ? 2 : 8
      let capacity = plan.twoPanels ? 8 : 4
      front = try (0..<jobs).map { _ in try g.allocate(capacity * 8192) }
      ple = try (0..<jobs).map { _ in try g.allocate(capacity * 2048) }
    }
    logits = try g.allocate(4 * 248320)
  }
  func append(_ values: UnsafeBufferPointer<Float>) {
    let bytes = Data(bytes: values.baseAddress!, count: values.count * 4)
    scores.append(SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined())
  }
}

struct Readout: Encodable {
  let countersBefore, countersAfter: [Int64]
  let begin, end, intervalSeconds, uncertaintySeconds: Double
  let cpu, gpu, other, read, write, total, percent, gbPerToken: Double
  init(_ before: [Int64], _ after: [Int64], _ times: (Double, Double, Double, Double), _ count: Int)
    throws
  {
    guard zip(before, after).allSatisfy({ $0 <= $1 }) else {
      throw EngineError("Hardware counters reset")
    }
    countersBefore = before
    countersAfter = after
    let (a, b, c, d) = times
    begin = b
    end = c
    let dt = ((d - b) + (c - a)) / 2
    intervalSeconds = dt
    uncertaintySeconds = d - a - (c - b)
    let rates = zip(before, after).map { Double($1 - $0) / 1e9 / dt }
    read = rates[0]
    write = rates[1]
    total = read + write
    percent = 100 * total / 120
    cpu = rates[4...7].reduce(0, +)
    gpu = rates[2] + rates[3]
    other = total - cpu - gpu
    gbPerToken = count > 0 ? total * dt / Double(count) : 0
  }
}
struct Timeline: Encodable {
  let host, device, fronts, drafts: [[Double]]
  let scores: [String]
}
struct Response: Encodable {
  let plan: Plan
  let revision, text: String
  let inputCount: Int
  let inputTokens: [Int]?
  let peakSwapGrowthBytes, peakMetalAllocationBytes: UInt64
  let worstThermalState: Int
  let tokens: [Int], kept: [Int], proposed: [Int]
  let stopped: Bool
  let confirmed: Int
  let prefillSeconds, setupSeconds, decodeSeconds, tokensPerSecond: Double
  let submittedGroups, discardedGroups: Int
  let concurrentSeconds: Double
  let systemGBps: Readout?
  let trace: Timeline?
  let work: Timeline?
  let completeSearches, alternatives, selectedAlternatives: Int
  let sharedRows: [SharedProjection.Job]
  let phases: [[Int]]
  let anchorWork: [[Double]]
  let decisionScores: [String]?
  let timedWait: Bool
  let reclaimedPartitions: Int64?
  let cutoffs: [Int]
  let confidence: [Double]
  let deferredSeconds: Double
  let waits: [[Double]]
}

// Metal can report overlapping start/end timestamps even on a single
// queue. Retain the original command order in the trace for attribution.
func deviceCoverage(_ commands: [[Double]]) throws -> [[Double]] {
  var spans = [[Double]]()
  for t in commands.sorted(by: { $0[0] < $1[0] }) {
    guard t[0] > 0, t[1] >= t[0] else { throw EngineError("Invalid GPU timestamp") }
    if let last = spans.last, t[0] <= last[1] {
      spans[spans.count - 1][1] = max(last[1], t[1])
    } else {
      spans.append(t)
    }
  }
  return spans
}

// A new decoder owns fresh attention and recurrent state. Only the
// immutable checkpoint, tokenization and Metal resources survive a reply.
final class LoadedExperiment {
  let tokenizer: QwenTokenizer
  let input: [Int]
  let plan: Plan
  let revision: String
  let graph: MetalGraph
  var monitor: ContextMemoryGuard

  init(_ request: Request) throws {
    guard let device = MTLCreateSystemDefaultDevice(), device.name == "Apple M4",
      Thread.isMainThread, pthread_get_stacksize_np(pthread_self()) >= 4 * 1024 * 1024
    else {
      throw EngineError("Requires the Apple M4 and its main thread")
    }
    guard Bundle(url: rootURL.appendingPathComponent("Resources.bundle")) != nil else {
      throw EngineError("Rebuild airin-joint and its resources together")
    }
    plan = request.plan
    tokenizer = try QwenTokenizer(directory: request.model)
    input = try tokenizer.chatPrompt(request.prompt, effort: "off")
    guard input.count + plan.length <= 2048 else {
      throw EngineError("This experiment supports at most 2048 input and output tokens combined")
    }
    monitor = try ContextMemoryGuard.start(on: device)
    if !configureWorkerWait(request.timedWait) {
      throw EngineError("Timed CPU waits require FEAT_WFxT support")
    }
    let manifest = try ModelManifest.bundled()
    try manifest.checkForInference(in: request.model)
    let checkpoint = try Checkpoint(request.model)
    graph = try MetalGraph(checkpoint, expertWeightMode: .mapped)
    revision = manifest.revision
  }
}

func run(_ request: Request, _ loaded: LoadedExperiment) throws -> Response {
  let tokenizer = loaded.tokenizer, input = loaded.input, plan = loaded.plan
  var guardrails = loaded.monitor
  defer { loaded.monitor = guardrails }
  let graph = loaded.graph
  graph.discard()
  graph.intervals.removeAll(keepingCapacity: true)
  try guardrails.check(graph.device)
  let d = try QwenDecoder(graph: graph, revision: loaded.revision, capacity: 2048)
  guard d.modelRevision == "b2ba2a33a33b9885ec2795ad418bcf54735499d1", d.prefillWidth >= 32 else {
    throw EngineError("Expected Qwen4-35B-A3B-oQ4e-mtp and the M4 matrix kernels")
  }
  if plan.verifiesOnGPU || plan.byPosition { d.limitGPU = 40 }
  let width = plan.width
  let length = plan.length
  let draft = try width > 0 ? NativeDraft(d) : nil
  try guardrails.check(d.graph.device)
  var output = [Int]()
  var widths = [Int]()
  var kept = [Int]()
  var continuing: Chain?
  let start = now()
  for offset in stride(from: 0, to: input.count, by: d.prefillWidth) {
    let limit = min(input.count, offset + d.prefillWidth)
    let s = input[offset..<limit]
    let logits = try d.prefill(s, logits: limit == input.count)
    try guardrails.check(d.graph.device)
    if limit == input.count { output = [try best(logits)] }
    try draft?.observe(s)
  }
  let ready = now()
  try d.bindCPU(plan.byPosition)
  configureWorkerClaims(request.workStealing)
  startDecode()
  defer { endTeam() }
  draft?.useCPUForProposals()
  if draft != nil { prepareDraftSearch(plan.scanAllDrafts ? 1 : 0) }
  let aux = try Worker(d.graph, plan)
  defer { aux.early?.waitUntilCompleted() }
  try guardrails.check(d.graph.device)
  let meter = openBytes() == 1
  defer { closeBytes() }
  var before = [Int64](repeating: 0, count: 8)
  var after = before
  let left = now()
  let markStart = meter && measureBytes(&before) == 1
  let begin = now()
  while output.count < length && ![248044, 248046].contains(output.last!) {
    let id = output.last!
    let chain = continuing ?? Chain(id, min(width + 1, length - output.count), plan)
    precondition(chain.tokens[0] == id && chain.limit == min(width + 1, length - output.count))
    continuing = nil
    let confirmed: [Int]
    if plan.relay {
      confirmed = try d.verifyRelay(chain, plan, aux, draft!)
    } else if plan.byPosition {
      confirmed = try d.verifyPositions(chain, plan, aux, draft)
    } else if plan.verifiesOnGPU {
      confirmed = try d.forecast(chain, plan, aux, draft)
    } else {
      confirmed = try d.advance(chain, plan, aux, draft, length - output.count, &continuing)
    }
    if chain.searched { aux.completeSearches += 1 }
    widths.append(chain.tokens.count)
    kept.append(confirmed.count)
    output += confirmed
    if kept.count % 16 == 0 { try guardrails.check(d.graph.device) }
  }
  let end = now()
  let markEnd = markStart && measureBytes(&after) == 1
  let right = now()
  try guardrails.check(d.graph.device)
  let stopped = [248044, 248046].contains(output.last!)
  let count = max(0, output.count - 1 - (stopped ? 1 : 0))
  let meterData = markEnd ? try Readout(before, after, (left, begin, end, right), count) : nil
  let intervals = d.graph.intervals
  let coverage = try deviceCoverage(intervals + aux.anchorWork.map { Array($0.prefix(2)) })
  var concurrent = 0.0
  for a in aux.host {
    for b in coverage { concurrent += max(0, min(a[1], b[1]) - max(a[0], b[0])) }
  }
  // Host intervals may include waits for a leading Metal stage.
  // Remove those stalls and count shared vocabulary work separately.
  for wait in aux.waits {
    for b in coverage where b[1] > wait[0] && b[0] < wait[1] {
      concurrent -= max(0, min(wait[1], b[1]) - max(wait[0], b[0]))
    }
  }
  if plan.target == .cpu {
    // Only the output rows enter the Metal queue during CPU decode.
    // Record the time this projection overlaps CPU evaluation of other rows.
    for j in aux.projection?.jobs ?? [] {
      concurrent += max(0, min(j.cpuEnd, j.gpuEnd) - max(j.cpuStart, j.gpuStart))
    }
  }
  let timeline =
    plan.verify || (request.json && (plan.relay || plan.profile == .overlap || plan.twoPanels))
    ? Timeline(
      host: aux.host, device: intervals, fronts: aux.fronts, drafts: aux.draftTimes,
      scores: aux.scores) : nil
  return Response(
    plan: plan, revision: d.modelRevision,
    text: tokenizer.decode(Array(output.dropLast(stopped ? 1 : 0))),
    inputCount: input.count, inputTokens: plan.verify ? Array(input) : nil,
    peakSwapGrowthBytes: guardrails.peakSwap - guardrails.swapAtStart,
    peakMetalAllocationBytes: UInt64(guardrails.peakMetal),
    worstThermalState: guardrails.worstThermal,
    tokens: output, kept: kept, proposed: widths, stopped: stopped, confirmed: count,
    prefillSeconds: ready - start, setupSeconds: begin - ready, decodeSeconds: end - begin,
    tokensPerSecond: count == 0 ? 0 : Double(count) / (end - begin),
    submittedGroups: aux.fronts.count, discardedGroups: aux.fronts.filter { $0[4] != 0 }.count,
    concurrentSeconds: max(0, concurrent), systemGBps: meterData, trace: plan.verify ? timeline : nil,
    work: plan.verify ? nil : timeline,
    completeSearches: aux.completeSearches, alternatives: aux.alternatives,
    selectedAlternatives: aux.selectedAlternatives, sharedRows: aux.projection?.jobs ?? [],
    phases: aux.phases, anchorWork: aux.anchorWork,
    decisionScores: plan.verify && plan.verifiesOnGPU ? aux.decisionScores : nil,
    timedWait: request.timedWait,
    reclaimedPartitions: request.workStealing ? reclaimedPartitions() : nil,
    cutoffs: aux.cutoffs, confidence: aux.confidence,
    deferredSeconds: aux.deferredSeconds, waits: aux.waits)
}
func logLine(_ text: String) {
  FileHandle.standardError.write(Data((text + "\n").utf8))
}
do {
  let request = try Request()
  let loaded = try LoadedExperiment(request)
  for _ in 0..<request.repetitions {
    try autoreleasepool {
      let result = try run(request, loaded)
      if request.json {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        try FileHandle.standardOutput.write(contentsOf: encoder.encode(result) + [10])
      } else {
        print(result.text)
        logLine(
          String(
            format: "%d confirmed tokens in %.3f s  %.2f tok/s", result.confirmed, result.decodeSeconds,
            result.tokensPerSecond))
        if let m = result.systemGBps {
          logLine(
            String(
              format:
                "System DRAM %.2f GB/s (%.2f%% of 120 GB/s)  CPU %.2f  GPU %.2f  Other %.2f  %.3f GB/token",
              m.total, m.percent, m.cpu, m.gpu, m.other, m.gbPerToken))
        } else {
          logLine("System DRAM counters unavailable")
        }
      }
    }
  }
} catch {
  logLine(String(describing: error))
  exit(1)
}
