import Metal

struct TargetBatchProfile: Encodable {
    let width: Int
    var stageNanoseconds: [String: UInt64] = [:]
}

/// Diagnostic only. Sampling on this GPU requires separating consecutive stages into compute encoders.
final class MetalStageProfiler {
    private let device: MTLDevice
    private let timestamps: MTLCounterSet
    private let stagesPerPage = 2048
    private var pages = [MTLCounterSampleBuffer]()
    private var labels = [String]()
    private var clockStart: (cpu: MTLTimestamp, gpu: MTLTimestamp)?
    private(set) var batches = [TargetBatchProfile]()

    init(device: MTLDevice) throws {
        guard device.supportsCounterSampling(.atStageBoundary),
              let timestamps = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
        else { throw EngineError("Metal stage timestamps are unavailable on this GPU") }
        self.device = device
        self.timestamps = timestamps
    }

    func beginBatch(width: Int) {
        batches.append(TargetBatchProfile(width: width))
    }

    func resetRound() {
        batches.removeAll(keepingCapacity: true)
    }

    func selectStage(_ kernel: String, parameters: [Int], command: MTLCommandBuffer,
                     encoder: inout MTLComputeCommandEncoder?) throws {
        let label: String
        switch kernel {
        case "affine_prompt", "affine_q8_2", "affine_q8_3", "affine_q8_4", "affine_q8_tiles", "affine_q8_matrix", "affine_q8_narrow",
             "affine_mv_four", "affine_mv", "grouped_expert_gate", "grouped_expert_down":
            label = kernel + " " + parameters.prefix(4).map(String.init).joined(separator: "x")
        default:
            label = kernel
        }
        guard labels.last != label else { return }
        if labels.isEmpty { clockStart = device.sampleTimestamps() }
        let pageIndex = labels.count / stagesPerPage
        let sample = 2 * (labels.count % stagesPerPage)
        if pageIndex == pages.count {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = timestamps
            descriptor.sampleCount = stagesPerPage * 2
            descriptor.storageMode = .shared
            pages.append(try device.makeCounterSampleBuffer(descriptor: descriptor))
        }
        let pass = MTLComputePassDescriptor()
        let attachment = pass.sampleBufferAttachments[0]!
        attachment.sampleBuffer = pages[pageIndex]
        attachment.startOfEncoderSampleIndex = sample
        attachment.endOfEncoderSampleIndex = sample + 1
        encoder?.endEncoding()
        encoder = command.makeComputeCommandEncoder(descriptor: pass)
        guard encoder != nil else { throw EngineError("Cannot start a timed Metal encoder") }
        labels.append(label)
    }

    func resolveCompletedCommand() throws {
        guard !labels.isEmpty else { return }
        let clockEnd = device.sampleTimestamps()
        guard let clockStart, clockEnd.cpu > clockStart.cpu, clockEnd.gpu > clockStart.gpu else {
            throw EngineError("Metal clock calibration did not advance")
        }
        let nsPerTick = Double(clockEnd.cpu - clockStart.cpu) / Double(clockEnd.gpu - clockStart.gpu)
        defer { labels.removeAll(keepingCapacity: true) }
        let last = batches.index(before: batches.endIndex)
        for start in stride(from: 0, to: labels.count, by: stagesPerPage) {
            let count = min(stagesPerPage, labels.count - start)
            guard let data = try pages[start / stagesPerPage].resolveCounterRange(0..<count * 2),
                  data.count == count * 2 * MemoryLayout<UInt64>.stride
            else { throw EngineError("Missing Metal stage timestamps") }
            try data.withUnsafeBytes { raw in
                let stamps = raw.bindMemory(to: UInt64.self)
                for i in 0..<count {
                    let begin = stamps[2 * i], end = stamps[2 * i + 1]
                    guard begin != UInt64.max, end != UInt64.max, end >= begin else {
                        throw EngineError("Invalid Metal stage timestamp")
                    }
                    let duration = UInt64((Double(end - begin) * nsPerTick).rounded())
                    batches[last].stageNanoseconds[labels[start + i], default: 0] += duration
                }
            }
        }
    }
}
