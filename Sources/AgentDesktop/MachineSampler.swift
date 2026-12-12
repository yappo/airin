import Darwin
import Foundation
import IOKit.ps
import Metal
import QwenEngine

struct MachineSample: Sendable {
    var cpu: Double?
    var gpu: Double?
    var device: String?
    var thermal: ProcessInfo.ThermalState?
    var power: String?
    var lowPower = false
    var pressure: Int32?
    var physical: UInt64?
    var wired: UInt64?
    var compressed: UInt64?
    var anonymous: UInt64?
    var swap: UInt64?
    var footprint: UInt64?
    var peak: UInt64?
    var metal: UInt64?
    var recommended: UInt64?

    var estimatedUsed: UInt64? {
        guard let wired, let compressed, let anonymous else { return nil }
        return wired + compressed + anonymous
    }

    var memoryPercent: Double? {
        guard let estimatedUsed, let physical, physical > 0 else { return nil }
        return Double(estimatedUsed) * 100 / Double(physical)
    }
}

/// Only the monitor window owns this sampler. No polling from the decoder or
/// the main actor, and no subprocesses, privileged tools or IOReport sessions.
actor MachineSampler {
    private let host = mach_host_self()
    private let gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
    private lazy var device = MTLCreateSystemDefaultDevice()
    private var previous: host_cpu_load_info_data_t?

    deinit {
        mach_port_deallocate(mach_task_self_, host)
        if gpu != IO_OBJECT_NULL { IOObjectRelease(gpu) }
    }

    func sample() -> MachineSample {
        let process = ProcessInfo.processInfo
        var value = MachineSample()
        value.cpu = cpuPercent()
        value.device = device?.name
        value.metal = device.map { UInt64($0.currentAllocatedSize) }
        value.recommended = device?.recommendedMaxWorkingSetSize
        // Optional driver counter for the entire GPU, as in Scripts/monitor-mac.swift.
        if gpu != IO_OBJECT_NULL,
           let stats = IORegistryEntryCreateCFProperty(gpu, "PerformanceStatistics" as CFString,
                                                       kCFAllocatorDefault, 0)?.takeRetainedValue() as? [String: Any],
           let usage = stats["Device Utilization %"] as? NSNumber, (0...100).contains(usage.doubleValue) {
            value.gpu = usage.doubleValue
        }
        value.thermal = process.thermalState
        value.lowPower = process.isLowPowerModeEnabled
        if let sources = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
           let source = IOPSGetProvidingPowerSourceType(sources)?.takeUnretainedValue() {
            value.power = source as String
        }
        var pressure: Int32 = 0, size = MemoryLayout<Int32>.size
        if sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nil, 0) == 0 {
            value.pressure = pressure
        }
        value.physical = process.physicalMemory
        value.swap = systemSwapUsedBytes()
        if let footprint = processMemoryFootprint() {
            value.footprint = footprint.currentBytes
            value.peak = footprint.lifetimePeakBytes
        }
        var vm = vm_statistics64_data_t()
        let words = MemoryLayout.size(ofValue: vm) / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(words)
        let status = withUnsafeMutablePointer(to: &vm) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: words) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        if status == KERN_SUCCESS {
            let page = UInt64(getpagesize())
            value.wired = UInt64(vm.wire_count) * page
            value.compressed = UInt64(vm.compressor_page_count) * page
            value.anonymous = UInt64(max(vm.internal_page_count, vm.purgeable_count) - vm.purgeable_count) * page
        }
        return value
    }

    private func cpuPercent() -> Double? {
        var load = host_cpu_load_info_data_t()
        let words = MemoryLayout.size(ofValue: load) / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(words)
        let status = withUnsafeMutablePointer(to: &load) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: words) {
                host_statistics(host, HOST_CPU_LOAD_INFO, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { previous = nil; return nil }
        defer { previous = load }
        guard let previous else { return nil }
        return Self.usage(from: previous, to: load)
    }

    static func usage(from before: host_cpu_load_info_data_t, to after: host_cpu_load_info_data_t) -> Double? {
        // USER, SYSTEM, IDLE, NICE. Each cumulative natural_t counter may wrap.
        let a = before.cpu_ticks, b = after.cpu_ticks
        let busy = Double(b.0 &- a.0) + Double(b.1 &- a.1) + Double(b.3 &- a.3)
        let total = busy + Double(b.2 &- a.2)
        return total > 0 ? busy * 100 / total : nil
    }
}
