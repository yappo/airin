import CryptoKit
import Darwin
import Foundation
import Metal
import Testing
@testable import QwenEngine

// Opt-in M4 capacity experiment. The shipping app keeps its validated context choices.
private let environment = ProcessInfo.processInfo.environment
private let mib = 1 << 20

private func appendProbeRow(_ fields: [String: Any], to file: FileHandle) throws {
    let data = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
    try file.write(contentsOf: data + [10])
    try file.synchronize()
}

private struct CapacityProgress {
    var phase = "preflight"
    var written = 0
    var nextPause = 1 << 20
}

// Repeat this layer's own real prefix to commit every logical cache page.
// This tests residency and the last-position kernels, not semantic recall.
private func extendCache(_ slice: Slice, from initial: Int, to end: Int,
                         device: MTLDevice, guardrail: inout ContextMemoryGuard, progress: inout CapacityProgress) throws {
    precondition(initial > 0 && end <= slice.buffer.length)
    var offset = initial
    while offset < end {
        let count = min(offset, end - offset, mib)
        try guardrail.check(device)
        slice.pointer.advanced(by: offset).copyMemory(from: slice.pointer, byteCount: count)
        offset += count
        progress.written += count
        if progress.written >= progress.nextPause {
            Thread.sleep(forTimeInterval: 0.06)
            progress.nextPause = progress.written + mib
        }
    }
}

private func baselineWithoutCache(configHash: String) throws -> Int {
    let path = environment["QWEN_CONTEXT_BASELINE"] ?? ".runs/context-comparison/comparison.json"
    let data = try Data(contentsOf:URL(fileURLWithPath:path))
    let rows = try #require(JSONSerialization.jsonObject(with:data) as? [[String:Any]])
    let row = try #require(rows.last { $0["passed"] as? Bool == true })
    let length = try #require(row["context_tokens"] as? Int)
    let metrics = try #require(row["metrics"] as? [String:Any])
    let measured = try #require(metrics["metalAllocatedBytes"] as? Int)
    let workspace = try #require(row["workspace"] as? String)
    let state = URL(fileURLWithPath:workspace).appendingPathComponent(".qwen-agent")
    let configURL = try #require(FileManager.default.contentsOfDirectory(at:state,includingPropertiesForKeys:nil)
        .first { $0.lastPathComponent.hasPrefix("configuration-") && $0.pathExtension == "json" })
    let config = try #require(try JSONSerialization.jsonObject(with:Data(contentsOf:configURL)) as? [String:Any])
    try #require(config["config_sha256"] as? String == configHash && config["context_tokens"] as? Int == length)
    return measured - attentionCacheBytes(length,elementBytes:config["kv_element_bytes"] as? Int ?? 4)
}

private func probeStage(_ length: Int, graph: MetalGraph, revision: String, prefix: [Int], device: MTLDevice,
                        guardrail: inout ContextMemoryGuard, progress: inout CapacityProgress) throws -> Double {
    progress.phase = "allocate"
    let decoder = try QwenDecoder(graph: graph, revision: revision, capacity: length)
    progress.phase = "real_prefix"
    for (i, id) in prefix.enumerated() {
        try guardrail.check(device)
        _ = try decoder.step(id, logits: i + 1 == prefix.count)
    }
    return try qualifyTail(length, past:prefix.count, decoder:decoder, device:device, guardrail:&guardrail, progress:&progress)
}

// Writes past the real prefix only. The production attention call also changes
// its running pool sum; restore that value before any real continuation.
private func qualifyTail(_ length: Int, past: Int, decoder: QwenDecoder, device: MTLDevice,
                         guardrail: inout ContextMemoryGuard, progress: inout CapacityProgress) throws -> Double {
    let g = decoder.graph
    let x = try g.allocate(2048)
    x.pointer.copyMemory(from: decoder.streams.pointer, byteCount: 2048 * 4)
    var seconds = 0.0
    try decoder.visitAttentionStates { layer, state in
        progress.phase = "fill_layer_\(layer)"
        var buffers = [(state.keys,512,past,length), (state.values,512,past,length)]
        if length > 2048 { buffers.append((state.blockKeys,128,past / 4,length / 4)) }
        for (slice, stride, rows, past) in buffers {
            try extendCache(slice, from: rows * stride * AttentionState.cacheElementBytes, to: past * stride * AttentionState.cacheElementBytes,
                            device: device, guardrail: &guardrail, progress: &progress)
        }
        progress.phase = "attention_layer_\(layer)"
        try guardrail.check(device)
        let start = ProcessInfo.processInfo.systemUptime
        let sum = Data(bytes:state.sum.pointer, count:128 * 4)
        defer { sum.withUnsafeBytes { state.sum.pointer.copyMemory(from:$0.baseAddress!,byteCount:128 * 4) } }
        try autoreleasepool {
            try g.begin()
            let output = try state.apply(x, name: QwenDecoder.root + ".layers.\(layer).self_attn", graph: g, position: length - 1)
            try g.finish()
            let values = UnsafeBufferPointer(start: output.pointer.assumingMemoryBound(to: Float.self), count: 2048)
            guard values.allSatisfy(\.isFinite), values.contains(where: { $0 != 0 }) else {
                throw EngineError("Invalid attention output at \(length), layer \(layer)")
            }
        }
        seconds += ProcessInfo.processInfo.systemUptime - start
    }
    progress.phase = "hold"
    for _ in 0..<20 {
        Thread.sleep(forTimeInterval: 0.25)
        try guardrail.check(device)
    }
    return seconds
}

@Test(.enabled(if: environment["QWEN_CONTEXT_PROBE_OUTPUT"] != nil))
func stagedLongContextCapacity() throws {
    let model = try #require(environment["QWEN_CONTEXT_PROBE_MODEL"])
    let path = try #require(environment["QWEN_CONTEXT_PROBE_OUTPUT"])
    let device = try #require(MTLCreateSystemDefaultDevice())
    let swap = try #require(systemSwapUsedBytes())
    let url = URL(fileURLWithPath: path)
    try Data().write(to: url, options: .withoutOverwriting)
    let file = try FileHandle(forWritingTo: url)
    defer { try? file.close() }
    let directory = URL(fileURLWithPath: model)
    let tokenizer = try QwenTokenizer(directory: directory)
    let ids = try tokenizer.chatPrompt("整数を二倍にするSwiftの関数を書いてください。", effort: "off")
    var guardrail = ContextMemoryGuard(swapAtStart: swap, peakSwap: swap)
    let start = try #require(Int(environment["QWEN_PROBE_START"] ?? "4096"))
    let end = try #require(Int(environment["QWEN_PROBE_END"] ?? "131072"))
    let step = try #require(Int(environment["QWEN_PROBE_STEP"] ?? "2048"))
    let checkpoint = try Checkpoint(directory)
    let modelLimit = try #require(checkpoint.maximumPositions)
    // A follow-up may use 8K steps above the completed 64K series. Verify its
    // hardware/model/mode below and requalify its final stage in this process.
    let previousReport = environment["QWEN_PROBE_PREVIOUS_CAPACITY_REPORT"]
    let maxStep = end <= 65536 || (previousReport != nil && start >= 65536) ? 8192 : 2048
    try #require(start >= 1024 && start <= end && end <= modelLimit && (256...maxStep).contains(step))
    if end > 131072 { try #require(previousReport != nil && start >= 131072) }
    var length = start, passed = 0
    var progress = CapacityProgress()
    let configHash = SHA256.hash(data: try Data(contentsOf:directory.appendingPathComponent("config.json"))).map { String(format:"%02x",$0) }.joined()
    let mode = try ExpertWeightMode.configured().rawValue
    var fixedBytes: Int
    if let previousReport {
        let rows = try String(contentsOfFile:previousReport,encoding:.utf8).split(separator:"\n").map {
            try #require(JSONSerialization.jsonObject(with:Data($0.utf8)) as? [String:Any])
        }
        let header = try #require(rows.first)
        let last = try #require(rows.last)
        try #require(header["stage"] as? String == "series" && header["device"] as? String == device.name)
        try #require(header["model_config_sha256"] as? String == configHash && header["expert_weight_mode"] as? String == mode)
        try #require(header["kv_element_bytes"] as? Int == AttentionState.cacheElementBytes)
        try #require(last["stage"] as? String == "passed" && last["context_tokens"] as? Int == start)
        fixedBytes = try #require(last["metal_bytes"] as? Int) - attentionCacheBytes(start)
    } else {
        fixedBytes = try baselineWithoutCache(configHash:configHash)
    }
    try appendProbeRow(["stage":"series", "step_tokens":step, "start_tokens":length, "end_tokens":end,
        "weight_mapping":"retained_between_stages", "expert_weight_mode":mode, "kv_element_bytes":AttentionState.cacheElementBytes,
        "real_prefix_tokens":ids.count, "system_swap_before_bytes":swap, "safety_margin_bytes":2048 * mib,
        "recommended_bytes":device.recommendedMaxWorkingSetSize, "device":device.name,
        "model_config_sha256":configHash],
        to:file)
    do {
        for _ in 0..<60 { try guardrail.check(device); Thread.sleep(forTimeInterval: 1) }
        let manifest = try ModelManifest.bundled()
        try manifest.checkForInference(in: directory)
        let sharedGraph = try MetalGraph(checkpoint)
        while length <= end {
            progress = CapacityProgress()
            guardrail.peakMetal = device.currentAllocatedSize
            let count = guardrail.samples
            let variableBytes = attentionCacheBytes(length)
            let projected = fixedBytes + variableBytes
            try appendProbeRow(["stage":"preflight", "context_tokens":length,
                "projected_metal_bytes":projected, "recommended_bytes":device.recommendedMaxWorkingSetSize], to:file)
            try guardrail.check(device, additional: max(0, projected - device.currentAllocatedSize))
            let seconds = try autoreleasepool {
                try probeStage(length, graph:sharedGraph, revision:manifest.revision, prefix:ids,
                               device:device, guardrail:&guardrail, progress:&progress)
            }
            passed = length
            fixedBytes = guardrail.peakMetal - variableBytes
            try appendProbeRow(["stage":"passed", "context_tokens":length, "position":length-1,
                "metal_bytes":guardrail.peakMetal, "ten_attention_layers_seconds":seconds,
                "populated_bytes":progress.written, "memory_checks":guardrail.samples-count,
                "peak_system_swap_bytes":guardrail.peakSwap, "maximum_thermal_state":guardrail.worstThermal], to:file)
            // When starting below 4K, qualify the power-of-two boundary before
            // moving to the normal increment. This includes the exact 64K stage.
            let increment = length < 4096 ? min(1024, 4096 - length) : step
            length += increment
        }
    } catch let stop as ContextLimit {
        try appendProbeRow(["stage":"stopped", "context_tokens":length, "phase":progress.phase,
            "last_passed_tokens":passed, "populated_bytes":progress.written, "reason":stop.description,
            "planned_working_set_limit":stop.plannedLimit, "peak_metal_bytes":guardrail.peakMetal,
            "peak_system_swap_bytes":guardrail.peakSwap], to:file)
        if passed == 0 { Issue.record("No candidate qualified: \(stop)") }
    } catch {
        try appendProbeRow(["stage":"error", "context_tokens":length, "phase":progress.phase,
            "last_passed_tokens":passed, "reason":String(describing:error),
            "populated_bytes":progress.written, "peak_metal_bytes":guardrail.peakMetal], to:file)
        throw error
    }
}

private struct RetrievalCase {
    let marker: String
    init(marker: String? = nil) {
        self.marker = marker ?? String(UUID().uuidString.replacingOccurrences(of:"-",with:"").prefix(12))
    }
    private var prefix: String {
        "次のSwiftソースを読んでください。\nenum BuildCatalog {\n    static let releaseMarker = \"\(marker)\"\n"
    }
    let suffix = "}\nBuildCatalog.releaseMarker に代入された文字列を、引用符や説明を付けずにそのまま返してください。"

    func request(lines: Int) -> String {
        var text = prefix
        for i in 0..<lines {
            let value = (UInt64(i + 1) &* 0x9e3779b97f4a7c15) >> 16
            text += "    static let fixture\(i) = \"\(String(format: "%012llX", value))\"\n"
        }
        return text + suffix
    }

    func longRequest(tokenizer: QwenTokenizer, budget: Int) throws -> (text: String, ids: [Int]) {
        var low = 0, high = 4096
        while try tokenizer.chatPrompt(request(lines: high), effort: "off").count <= budget { high *= 2 }
        while high - low > 1 {
            let middle = (low + high) / 2
            if try tokenizer.chatPrompt(request(lines: middle), effort: "off").count <= budget {
                low = middle
            } else { high = middle }
        }
        let text = request(lines: low)
        return (text, try tokenizer.chatPrompt(text, effort: "off"))
    }
}

@Test(.enabled(if: environment["QWEN_RETRIEVAL_PROBE_OUTPUT"] != nil))
func genuineCodeRetrieval() throws {
    let model = try #require(environment["QWEN_CONTEXT_PROBE_MODEL"])
    let path = try #require(environment["QWEN_RETRIEVAL_PROBE_OUTPUT"])
    let capacityReport = try #require(environment["QWEN_COMPLETED_CAPACITY_REPORT"])
    let rows = try String(contentsOfFile: capacityReport, encoding: .utf8).split(separator: "\n").map {
        try #require(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])
    }
    let target = try #require(Int(environment["QWEN_RETRIEVAL_CONTEXT_TOKENS"] ?? "65536"))
    try #require(target >= 1024)
    let successful = try #require(rows.first { $0["stage"] as? String == "passed" && $0["context_tokens"] as? Int == target })
    let measuredBytes = try #require(successful["metal_bytes"] as? Int)
    if let stop = rows.first(where: { $0["stage"] as? String == "stopped" }) {
        try #require(target < (stop["context_tokens"] as? Int ?? 0))
    }
    let directory = URL(fileURLWithPath: model)
    let modelLimit = try #require(try Checkpoint(directory).maximumPositions)
    try #require(target <= modelLimit)
    let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let configHash = SHA256.hash(data: config).map { String(format:"%02x",$0) }.joined()
    let series = try #require(rows.first { $0["stage"] as? String == "series" })
    try #require(series["model_config_sha256"] as? String == configHash)
    let mode = try ExpertWeightMode.configured()
    let expertMode = mode.rawValue
    try #require((series["expert_weight_mode"] as? String ?? "mapped") == expertMode)
    try #require(series["kv_element_bytes"] as? Int == AttentionState.cacheElementBytes)
    let url = URL(fileURLWithPath: path)
    try Data().write(to: url, options: .withoutOverwriting)
    let file = try FileHandle(forWritingTo: url)
    defer { try? file.close() }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let swap = try #require(systemSwapUsedBytes())
    var guardrail = ContextMemoryGuard(swapAtStart: swap, peakSwap: swap)
    var processed = 0
    var phase = "preflight"
    do {
        try appendProbeRow(["stage":"stability_check", "target_context_tokens":target,
            "device":device.name, "model_config_sha256":configHash, "expert_weight_mode":expertMode,
            "qualified_peak_metal_bytes":measuredBytes, "system_swap_before_bytes":swap], to:file)
        guard series["device"] as? String == device.name else { throw ContextLimit("Capacity was measured on another GPU") }
        for _ in 0..<60 {
            try guardrail.check(device, additional: measuredBytes)
            Thread.sleep(forTimeInterval: 1)
        }
        let tokenizer = try QwenTokenizer(directory: directory)
        let testCase = RetrievalCase(marker:environment["QWEN_RETRIEVAL_MARKER"])
        try #require(testCase.marker.utf8.count == 12 && testCase.marker.utf8.allSatisfy {
            (48...57).contains($0) || (65...70).contains($0)
        })
        let long = try testCase.longRequest(tokenizer: tokenizer, budget: target - 64)
        let short = try tokenizer.chatPrompt(testCase.request(lines: 4), effort: "off")
        let source = url.deletingPathExtension().appendingPathExtension("prompt.txt")
        let data = Data(long.text.utf8)
        try data.write(to: source, options: .withoutOverwriting)
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let parts = long.text.components(separatedBy: testCase.marker)
        let occurrences = parts.count - 1
        try #require(occurrences == 1 && ((target - 128)...(target - 64)).contains(long.ids.count))
        try appendProbeRow(["stage":"input", "expected":testCase.marker,
            "occurrences_in_request":occurrences, "user_text_tokens_before_marker":tokenizer.encode(parts[0]).count,
            "long_input_tokens":long.ids.count,
            "short_input_tokens":short.count, "prompt_sha256":hash, "prompt_file":source.lastPathComponent,
            "system_swap_before_bytes":swap], to: file)
        try guardrail.check(device, additional: measuredBytes)
        let decoder: QwenDecoder
        if QwenDecoder.contextChoices(for: mode).contains(target) {
            decoder = try QwenDecoder(directory: directory, contextLength: target, expertWeightMode: mode)
        } else {
            decoder = try QwenDecoder(directory: directory, capacity: target, expertWeightMode: mode)
        }
        let ends = try [tokenizer.special("<|im_end|>"), tokenizer.special("<|endoftext|>")]
        for (name, ids) in [("short",short), ("long",long.ids)] {
            phase = name
            processed = 0
            decoder.reset()
            var logits = [Float]()
            let start = ProcessInfo.processInfo.systemUptime
            // Use the actual prompt path. Mapped weights allow a wider
            // batch. With selected experts the decoder still consumes one
            // token at a time. Check pressure before and after each batch.
            try guardrail.check(device)
            while processed < ids.count {
                let end = min(processed + decoder.prefillWidth, ids.count)
                logits = try decoder.prefill(ids[processed..<end], logits:end == ids.count)
                processed = end
                try guardrail.check(device)
                if processed.isMultiple(of: 1024) {
                    try appendProbeRow(["stage":"reading", "phase":name, "processed":processed,
                        "elapsed_seconds":ProcessInfo.processInfo.systemUptime - start,
                        "metal_bytes":device.currentAllocatedSize, "peak_swap_bytes":guardrail.peakSwap], to: file)
                }
            }
            let prefill = ProcessInfo.processInfo.systemUptime - start
            var response = [Int]()
            for _ in 0..<48 {
                try guardrail.check(device)
                let id = try #require(logits.indices.max(by: { logits[$0] < logits[$1] }))
                if ends.contains(id) { break }
                response.append(id)
                logits = try decoder.step(id)
            }
            let answer = tokenizer.decode(response).trimmingCharacters(in: .whitespacesAndNewlines)
            let retrieved = answer.contains(testCase.marker)
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            let decode = elapsed - prefill
            try appendProbeRow(["stage":"result", "phase":name, "input_tokens":processed,
                "prefill_width":decoder.prefillWidth,
                "generated_tokens":response.count, "answer":answer, "retrieved":retrieved, "exact":answer == testCase.marker,
                "prefill_seconds":prefill, "elapsed_seconds":elapsed, "decode_seconds":decode,
                "prefill_tokens_per_second":Double(processed)/prefill, "decode_tokens_per_second":Double(response.count)/decode,
                "peak_metal_bytes":guardrail.peakMetal, "peak_system_swap_bytes":guardrail.peakSwap,
                "maximum_thermal_state":guardrail.worstThermal], to: file)
            #expect(answer == testCase.marker, "The model should return exactly the requested release marker")
        }
    } catch let stop as ContextLimit {
        try appendProbeRow(["stage":"stopped", "phase":phase, "processed":processed,
            "reason":stop.description, "peak_metal_bytes":guardrail.peakMetal,
            "peak_system_swap_bytes":guardrail.peakSwap], to: file)
        Issue.record("Retrieval could not finish within the memory and thermal limits: \(stop)")
    }
}

// Unlike the independent capacity trials, consume a single growing real prompt.
// At every boundary, touch and qualify only the new tail before using it.
@Test(.enabled(if: environment["QWEN_GROWING_PROBE_OUTPUT"] != nil))
func growingRealContext() throws {
    let directory = URL(fileURLWithPath: try #require(environment["QWEN_CONTEXT_PROBE_MODEL"]))
    let reference = URL(fileURLWithPath: try #require(environment["QWEN_CONTINUATION_REFERENCE"]))
    let url = URL(fileURLWithPath: try #require(environment["QWEN_GROWING_PROBE_OUTPUT"]))
    try Data().write(to:url, options:.withoutOverwriting)
    let file = try FileHandle(forWritingTo:url)
    defer { try? file.close() }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let swap = try #require(systemSwapUsedBytes())
    var guardrail = ContextMemoryGuard(swapAtStart:swap, peakSwap:swap)
    let start = ProcessInfo.processInfo.systemUptime
    let config = try Data(contentsOf:directory.appendingPathComponent("config.json"))
    let configHash = SHA256.hash(data:config).map { String(format:"%02x",$0) }.joined()
    let tokenizer = try QwenTokenizer(directory:directory)
    let source = RetrievalCase()
    let corpus = try source.longRequest(tokenizer:tokenizer, budget:131072 + 128)
    try Data(corpus.text.utf8).write(to:url.deletingPathExtension().appendingPathExtension("prompt.txt"),options:.withoutOverwriting)
    let prompt = try JSONDecoder().decode([Int].self,from:Data(contentsOf:reference.appendingPathComponent("input.json")))
    let expected = try JSONDecoder().decode([Int].self,from:Data(contentsOf:reference.appendingPathComponent("reference.json")))
    try #require(prompt.count >= 8 && expected.count >= 32 && corpus.ids.count >= 131072)
    try appendProbeRow(["stage":"series","device":device.name,"model_config_sha256":configHash,
        "system_swap_before_bytes":swap,"recommended_bytes":device.recommendedMaxWorkingSetSize,
        "expert_weight_mode":try ExpertWeightMode.configured().rawValue,
        "weight_mapping":"one_continuous_real_prefix","first_stage_tokens":4096], to:file)
    var target = 4096, passed = 0, position = 0
    var progress = CapacityProgress()
    do {
        // Start inside the 4K allocation previously exercised by the shipping layout.
        let initialEstimate = try baselineWithoutCache(configHash:configHash) + attentionCacheBytes(4096)
        for _ in 0..<60 { try guardrail.check(device, additional:initialEstimate); Thread.sleep(forTimeInterval:1) }
        let decoder = try QwenDecoder(directory:directory,capacity:4080)
        progress.phase = "reference"
        for token in prompt.dropLast() {
            try guardrail.check(device)
            _ = try decoder.step(token,logits:false)
        }
        weak var calibrationKeys: MTLBuffer?
        for length in [4088, 4096] {
            try autoreleasepool {
                decoder.visitAttentionStates { layer,state in if layer == 3 { calibrationKeys = state.keys.buffer } }
                try decoder.growValidationContext(to:length,beforeAllocation:{ try guardrail.check(device,additional:$0) },
                                                  check:{ try guardrail.check(device) })
                _ = try qualifyTail(length,past:prompt.count-1,decoder:decoder,device:device,guardrail:&guardrail,progress:&progress)
            }
            try appendProbeRow(["stage":"calibration_growth","context_tokens":length,
                "old_buffer_alive":calibrationKeys != nil,"current_metal_bytes":device.currentAllocatedSize],to:file)
            try #require(calibrationKeys == nil, "Calibration growth kept the preceding cache alive")
        }
        var logits = try decoder.step(prompt.last!)
        var observed = [Int]()
        for _ in expected.prefix(32) {
            try guardrail.check(device)
            let id = try #require(logits.indices.max(by:{ logits[$0] < logits[$1] }))
            observed.append(id)
            logits = try decoder.step(id)
        }
        try #require(observed == Array(expected.prefix(32)), "Continuation changed after preserving the prefix and qualifying the tail")
        try appendProbeRow(["stage":"reference_matched","greedy_tokens":observed.count,
            "old_buffer_alive":calibrationKeys != nil, "current_metal_bytes":device.currentAllocatedSize], to:file)
        try #require(calibrationKeys == nil, "Completed commands retained the calibration cache")
        decoder.reset()
        var fixedBytes: Int?
        while target <= 131072 {
            guardrail.peakMetal = device.currentAllocatedSize
            weak var previousKeys: MTLBuffer?
            if decoder.contextLength < target {
                try autoreleasepool {
                    decoder.visitAttentionStates { layer,state in if layer == 3 { previousKeys = state.keys.buffer } }
                    progress = CapacityProgress(phase:"grow")
                    try decoder.growValidationContext(to:target,beforeAllocation:{ try guardrail.check(device,additional:$0) },
                                                       check:{ try guardrail.check(device) })
                    _ = try qualifyTail(target,past:position,decoder:decoder,device:device,guardrail:&guardrail,progress:&progress)
                }
            }
            let resident = device.currentAllocatedSize
            if let fixedBytes, previousKeys != nil || resident > fixedBytes + attentionCacheBytes(target) + 32*mib {
                try appendProbeRow(["stage":"invalid_measurement", "context_tokens":target,
                    "old_buffer_alive":previousKeys != nil,"current_metal_bytes":resident,
                    "expected_metal_bytes":fixedBytes + attentionCacheBytes(target)], to:file)
                throw EngineError("Old cache storage affected the capacity measurement")
            }
            try appendProbeRow(["stage":"capacity_qualified","context_tokens":target,
                "metal_bytes":guardrail.peakMetal, "current_metal_bytes":resident,"consumed_before_stage":position], to:file)
            progress.phase = "real_input"
            while position < target {
                if position.isMultiple(of:8) { try guardrail.check(device) }
                logits = try decoder.step(corpus.ids[position],logits:position + 1 == target)
                position += 1
                if position.isMultiple(of:1024) {
                    try appendProbeRow(["stage":"reading","processed":position,"context_tokens":target,
                        "elapsed_seconds":ProcessInfo.processInfo.systemUptime-start], to:file)
                }
            }
            try guardrail.check(device)
            try #require(logits.count == 248320 && logits.allSatisfy(\.isFinite))
            passed = target
            if fixedBytes == nil { fixedBytes = device.currentAllocatedSize - attentionCacheBytes(target) }
            try appendProbeRow(["stage":"passed","context_tokens":target,"real_prefix_tokens":position,
                "metal_bytes":guardrail.peakMetal,"current_metal_bytes":device.currentAllocatedSize,"peak_system_swap_bytes":guardrail.peakSwap,
                "maximum_thermal_state":guardrail.worstThermal,"elapsed_seconds":ProcessInfo.processInfo.systemUptime-start], to:file)
            target += target < 8192 ? 512 : 2048
        }
    } catch let stop as ContextLimit {
        try appendProbeRow(["stage":"stopped","context_tokens":target,"phase":progress.phase,"last_passed_tokens":passed,
            "processed":position,"reason":stop.description,"planned_working_set_limit":stop.plannedLimit,
            "peak_metal_bytes":guardrail.peakMetal,"peak_system_swap_bytes":guardrail.peakSwap],to:file)
        if passed == 0 { Issue.record("No real frontier stage completed: \(stop)") }
    }
}

// Uses real cache objects and Metal commands but never maps the full model to Metal.
@Test(.enabled(if: environment["QWEN_CACHE_OWNERSHIP_MODEL"] != nil))
func growingCacheOwnership() throws {
    let dir = URL(fileURLWithPath:try #require(environment["QWEN_CACHE_OWNERSHIP_MODEL"]))
    let decoder = try QwenDecoder(directory:dir,capacity:2052)
    func useCaches() throws {
        try decoder.visitAttentionStates { _, state in
            try autoreleasepool {
                try decoder.graph.begin()
                try decoder.graph.dispatch("copy_floats",[state.keys,state.values],[],512)
                try decoder.graph.finish()
            }
        }
    }
    let fixed = decoder.metalAllocatedBytes - attentionCacheBytes(2052)
    for length in [2304,2560,2816] {
        try useCaches()
        weak var old: MTLBuffer?
        decoder.visitAttentionStates { layer, state in if layer == 3 { old = state.keys.buffer } }
        try autoreleasepool { try decoder.growValidationContext(to:length,beforeAllocation:{ _ in },check:{}) }
        try useCaches()
        #expect(old == nil)
        #expect(decoder.metalAllocatedBytes <= fixed + attentionCacheBytes(length) + mib)
    }
}

@Test(.enabled(if: environment["QWEN_EXPERT_COMPARISON_OUTPUT"] != nil))
func compareExpertWeightExecution() throws {
    let model = URL(fileURLWithPath:try #require(environment["QWEN_CONTEXT_PROBE_MODEL"]))
    let fileURL = URL(fileURLWithPath:try #require(environment["QWEN_EXPERT_COMPARISON_OUTPUT"]))
    let reference = URL(fileURLWithPath:try #require(environment["QWEN_CONTINUATION_REFERENCE"]))
    let first = try Data(contentsOf:URL(fileURLWithPath:try #require(environment["QWEN_NATIVE_FIRST_LOGITS"])))
    let ids = try JSONDecoder().decode([Int].self,from:Data(contentsOf:reference.appendingPathComponent("input.json")))
    let expected = try JSONDecoder().decode([Int].self,from:Data(contentsOf:reference.appendingPathComponent("reference.json")))
    try #require(!ids.isEmpty && expected.count == 32 && first.count == 248320 * 4)
    try Data().write(to:fileURL,options:.withoutOverwriting)
    let file = try FileHandle(forWritingTo:fileURL)
    defer { try? file.close() }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let swap = try #require(systemSwapUsedBytes())
    var guardrail = ContextMemoryGuard(swapAtStart:swap,peakSwap:swap)
    let configHash = SHA256.hash(data:try Data(contentsOf:model.appendingPathComponent("config.json"))).map { String(format:"%02x",$0) }.joined()
    let mode = try ExpertWeightMode.configured()
    try appendProbeRow(["stage":"series","expert_weight_mode":mode.rawValue,"config_sha256":configHash,
                        "context_tokens":4096,"device":device.name,"system_swap_before_bytes":swap],to:file)
    do {
        let estimate = try baselineWithoutCache(configHash:configHash) + attentionCacheBytes(4096)
        for _ in 0..<60 { try guardrail.check(device,additional:estimate); Thread.sleep(forTimeInterval:1) }
        let decoder = try QwenDecoder(directory:model,contextLength:4096)
        let firstLogits = try decoder.step(248045)
        let matches = firstLogits.withUnsafeBytes { Data($0) == first }
        try appendProbeRow(["stage":"first_logits","bitwise_equal":matches,"count":firstLogits.count,
                            "metal_bytes":decoder.metalAllocatedBytes],to:file)
        try #require(matches)
        for run in 1...2 {
            decoder.reset()
            var logits = [Float]()
            let start = ProcessInfo.processInfo.systemUptime
            for (i,id) in ids.enumerated() {
                try guardrail.check(device)
                logits = try decoder.step(id,logits:i + 1 == ids.count)
            }
            let ready = ProcessInfo.processInfo.systemUptime
            var output = [Int]()
            for _ in expected {
                try guardrail.check(device)
                let id = try #require(logits.indices.max(by:{ logits[$0] < logits[$1] }))
                output.append(id)
                logits = try decoder.step(id)
            }
            let seconds = ProcessInfo.processInfo.systemUptime - ready
            try guardrail.check(device)
            var usage = rusage()
            getrusage(RUSAGE_SELF,&usage)
            try appendProbeRow(["stage":"result","run":run,"greedy_equal":output == expected,
                "input_tokens":ids.count,"generated_tokens":output.count,"generated_ids":output,
                "prefill_seconds":ready-start,"decode_seconds":seconds,"tokens_per_second":Double(output.count)/seconds,
                "metal_bytes":decoder.metalAllocatedBytes,"peak_process_rss_bytes":usage.ru_maxrss,
                "peak_system_swap_bytes":guardrail.peakSwap,"maximum_thermal_state":guardrail.worstThermal],to:file)
            try #require(output == expected)
        }
    } catch let stop as ContextLimit {
        try appendProbeRow(["stage":"stopped","reason":stop.description,"metal_bytes":guardrail.peakMetal],to:file)
        throw stop
    }
}
