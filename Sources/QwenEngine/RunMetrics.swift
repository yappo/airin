import Darwin
import Foundation

public func processMemoryFootprint() -> (currentBytes: UInt64, lifetimePeakBytes: UInt64)? {
    var usage = rusage_info_v4()
    let status = withUnsafeMutableBytes(of: &usage) { buffer in
        proc_pid_rusage(getpid(), RUSAGE_INFO_V4, buffer.baseAddress!.assumingMemoryBound(to: rusage_info_t?.self))
    }
    guard status == 0 else { return nil }
    return (usage.ri_phys_footprint, usage.ri_lifetime_max_phys_footprint)
}

public func systemSwapUsedBytes() -> UInt64? {
    var value = xsw_usage(), length = MemoryLayout<xsw_usage>.size
    guard sysctlbyname("vm.swapusage",&value,&length,nil,0) == 0 else { return nil }
    return value.xsu_used
}

struct DecodeMeasurement: Encodable {
    let startUptime, endUptime: Double
    let gpuSeconds: Double?
    let confirmedTokens: Int
    var draftGPUTime: DraftGPUTime?
    var outputKind: String?
    var proposedDraftTokens: Int?
    var targetBatchWidths: [Int]?
    var targetBatchProfiles: [TargetBatchProfile]?
}

struct DraftGPUTime: Encodable {
    var proposing = 0.0
    var updatingHistory = 0.0

    func since(_ earlier: Self) -> Self {
        Self(proposing: proposing - earlier.proposing, updatingHistory: updatingHistory - earlier.updatingHistory)
    }
}

struct VerificationMetrics: Encodable {
    var rounds = 0
    var proposedTokens = 0
    var acceptedTokens = 0
}

struct RunMetrics: Encodable {
    var verification: VerificationMetrics?
    let contextTokens: Int
    let swapBeforeBytes = systemSwapUsedBytes()
    var swapAfterBytes: UInt64?
    // Cached positions are excluded from measured prefill throughput.
    var guidanceDiscoverySeconds = 0.0
    var instructionTokens = 0
    var skillCatalogTokens = 0
    var skillBodyTokens = 0
    var cachedInputTokens = 0
    var prefixCaptureSeconds = 0.0
    var prefixRestoreSeconds = 0.0
    var inputTokens = 0
    var generatedTokens = 0
    var prefillSeconds = 0.0
    var decodeSeconds = 0.0
    var decodeMeasurements: [DecodeMeasurement]?
    var prefillTokensPerSecond: Double?
    var decodeTokensPerSecond: Double?
    var longestReplyTokens = 0
    var peakContextTokens = 0
    var contextRefreshes = 0
    var metalAllocatedBytes = 0
    var processFootprintBytes: UInt64?
    var sampledPeakProcessFootprintBytes: UInt64?
    var processLifetimePeakFootprintBytes: UInt64?
    // Cumulative decode time at every 128 generated tokens, excluding tools and prefill.
    var decodeSecondsAt128TokenIntervals = [Double]()

    mutating func sample(_ decoder: QwenDecoder) {
        if prefillSeconds > 0 { prefillTokensPerSecond = Double(inputTokens) / prefillSeconds }
        if decodeSeconds > 0 { decodeTokensPerSecond = Double(generatedTokens) / decodeSeconds }
        peakContextTokens = max(peakContextTokens, contextTokens - decoder.remainingTokens)
        metalAllocatedBytes = max(metalAllocatedBytes, decoder.metalAllocatedBytes)
        if let footprint = processMemoryFootprint() {
            processFootprintBytes = footprint.currentBytes
            sampledPeakProcessFootprintBytes = max(sampledPeakProcessFootprintBytes ?? 0, footprint.currentBytes)
            processLifetimePeakFootprintBytes = footprint.lifetimePeakBytes
        }
    }
}
