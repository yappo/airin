import Darwin
import Foundation
import QwenEngine

enum Benchmark {
    static func run(directory: URL, prompt: String, count: Int, includeWarm: Bool, contextLength: Int) throws {
        guard (1...2048).contains(count) else { throw EngineError("Benchmark length must be 1 to 2048 tokens") }
        let start = ProcessInfo.processInfo.systemUptime
        let initialSwap = systemSwapUsedBytes()
        let tokenizer = try QwenTokenizer(directory:directory)
        let input = try tokenizer.chatPrompt(prompt,effort:"off")
        let decoder = try QwenDecoder(directory:directory,contextLength:contextLength)
        let cold = try measure(decoder, tokenizer, input:input, count:count, start:start,
                               initialSwap:initialSwap, mode:"fresh_process")
        if includeWarm {
            let warmStart = ProcessInfo.processInfo.systemUptime, swap = systemSwapUsedBytes()
            decoder.reset()
            let warm = try measure(decoder, tokenizer, input:input, count:count, start:warmStart,
                                   initialSwap:swap, mode:"reused_model")
            guard warm == cold else { throw EngineError("Greedy tokens differed after the session reset") }
        }
    }

    private static func measure(_ decoder: QwenDecoder, _ tokenizer: QwenTokenizer, input: [Int],
                                count: Int, start: TimeInterval, initialSwap: UInt64?, mode: String) throws -> [Int] {
        let loaded = ProcessInfo.processInfo.systemUptime
        var logits = [Float]()
        for (i,id) in input.enumerated() { logits = try decoder.step(id,logits:i+1==input.count) }
        let ready = ProcessInfo.processInfo.systemUptime
        var ids = [Int]()
        var decodeBoundaries = [ready]
        for _ in 0..<count {
            guard let id = logits.indices.max(by:{ logits[$0] < logits[$1] }) else { throw EngineError("Missing logits") }
            if id == 248046 || id == 248044 { break }
            ids.append(id)
            logits = try decoder.step(id)
            decodeBoundaries.append(ProcessInfo.processInfo.systemUptime)
        }
        let finish = ProcessInfo.processInfo.systemUptime
        var usage = rusage()
        getrusage(RUSAGE_SELF,&usage)
        var result: [String:Any] = [
            "mode":mode,
            "context_tokens":decoder.contextLength,
            "expert_weight_mode":decoder.expertWeightMode,
            "gpu":decoder.gpuName, "physical_memory_bytes":ProcessInfo.processInfo.physicalMemory,
            "metal_allocated_bytes":decoder.metalAllocatedBytes,
            "metal_recommended_working_set_bytes":decoder.recommendedWorkingSetBytes,
            "input_tokens":input.count, "generated_tokens":ids.count,
            "load_seconds":loaded-start, "prefill_seconds":ready-loaded,
            "first_prediction_seconds":ready-start, "decode_seconds":finish-ready,
            "prefill_tokens_per_second":Double(input.count)/max(ready-loaded,0.000001),
            "decode_tokens_per_second":Double(ids.count)/max(finish-ready,0.000001),
            "process_peak_resident_bytes":usage.ru_maxrss,
            "thermal_state":ProcessInfo.processInfo.thermalState.rawValue,
            "text":tokenizer.decode(ids)
        ]
        if let initialSwap, let final = systemSwapUsedBytes() {
            result["system_swap_before_bytes"] = initialSwap
            result["system_swap_after_bytes"] = final
        }
        let half = ids.count / 2
        if half > 0 {
            result["decode_half_tokens"] = half
            result["first_half_decode_tokens_per_second"] = Double(half) / (decodeBoundaries[half] - ready)
            result["last_half_decode_tokens_per_second"] = Double(half) / (decodeBoundaries[ids.count] - decodeBoundaries[ids.count - half])
        }
        if let footprint = processMemoryFootprint() {
            result["process_footprint_bytes"] = footprint.currentBytes
            result["process_lifetime_peak_footprint_bytes"] = footprint.lifetimePeakBytes
        }
        print(String(decoding:try JSONSerialization.data(withJSONObject:result,options:[.sortedKeys]),as:UTF8.self))
        return ids
    }
}

