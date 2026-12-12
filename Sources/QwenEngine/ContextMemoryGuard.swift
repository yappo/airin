import Darwin
import Foundation
import Metal

private let mib = 1 << 20

struct ContextLimit: LocalizedError, CustomStringConvertible {
    let description: String
    let plannedLimit: Bool
    var errorDescription: String? { description }
    init(_ reason: String, plannedLimit: Bool = false) {
        description = reason
        self.plannedLimit = plannedLimit
    }
}

struct ContextMemoryGuard {
    let swapAtStart: UInt64
    var peakSwap: UInt64
    var peakMetal = 0
    var worstThermal = 0
    var samples = 0

    static func start(on device: MTLDevice, additional: Int = 0) throws -> Self {
        guard let swap = systemSwapUsedBytes() else { throw ContextLimit("Memory telemetry unavailable") }
        var monitor = Self(swapAtStart:swap, peakSwap:swap)
        try monitor.check(device, additional:additional)
        return monitor
    }

    mutating func check(_ device: MTLDevice, additional: Int = 0) throws {
        var pressure: Int32 = 0, size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nil, 0) == 0,
              let swap = systemSwapUsedBytes() else { throw ContextLimit("Memory telemetry unavailable") }
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        samples += 1
        worstThermal = max(worstThermal, thermal)
        peakSwap = max(peakSwap, swap)
        peakMetal = max(peakMetal, device.currentAllocatedSize)
        guard pressure == 1 else { throw ContextLimit("System memory pressure level \(pressure)") }
        guard swap <= swapAtStart + UInt64(256 * mib) else { throw ContextLimit("System swap grew by more than 256 MiB") }
        guard thermal < ProcessInfo.ThermalState.serious.rawValue else { throw ContextLimit("Thermal state \(thermal)") }
        let reserved = UInt64(device.currentAllocatedSize) + UInt64(2048 * mib)
        let limit = device.recommendedMaxWorkingSetSize
        guard additional >= 0, reserved <= limit, UInt64(additional) <= limit - reserved else {
            throw ContextLimit("Stage would leave less than 2 GiB under the Metal working-set recommendation", plannedLimit: true)
        }
    }
}

func attentionCacheBytes(_ length: Int, elementBytes: Int = AttentionState.cacheElementBytes) -> Int {
    let page = Int(getpagesize())
    let rounded: (Int) -> Int = { (($0 + page - 1) / page) * page }
    return 10 * (2 * rounded(length * 512 * elementBytes) + rounded(max(1,length / 4) * 128 * elementBytes) + rounded(128 * 4))
}
