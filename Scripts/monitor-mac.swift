// Run alongside offline trials. Agent memory fields refer to the single running desktop app.
import AppKit
import Darwin
import Foundation
import IOKit.ps

guard CommandLine.arguments.count == 3,
      let duration = Int(CommandLine.arguments[1]), duration > 0,
      let interval = Int(CommandLine.arguments[2]), interval > 0 else {
    FileHandle.standardError.write(Data("Usage: swift Scripts/monitor-mac.swift DURATION_SECONDS INTERVAL_SECONDS\n".utf8))
    exit(2)
}
// Launch Services can briefly omit Xcode during a long run. A prior PID
// alone is not proof that Xcode is still alive. Ask the kernel for the
// process start time again so that exits and PID reuse still stop the test.
func processStart(_ pid: pid_t) -> UInt64? {
    guard pid > 0 else { return nil }
    var usage = rusage_info_v4()
    let status = withUnsafeMutableBytes(of: &usage) {
        proc_pid_rusage(pid, RUSAGE_INFO_V4, $0.baseAddress!.assumingMemoryBound(to: rusage_info_t?.self))
    }
    guard status == 0, usage.ri_proc_start_abstime > 0, usage.ri_proc_exit_abstime == 0 else { return nil }
    return usage.ri_proc_start_abstime
}

struct XcodeMonitor {
    private var lastSeen = [pid_t: UInt64]()
    mutating func count(_ listed: [pid_t], startTime: (pid_t) -> UInt64?) -> Int {
        if !listed.isEmpty {
            lastSeen.removeAll(keepingCapacity: true)
            for pid in listed { lastSeen[pid] = startTime(pid) }
            return listed.count
        }
        lastSeen = lastSeen.filter { pid, start in startTime(pid) == start }
        return lastSeen.count
    }
}

var xcode = XcodeMonitor()
let start = ProcessInfo.processInfo.systemUptime
let host = mach_host_self()
let gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
defer { if gpu != IO_OBJECT_NULL { IOObjectRelease(gpu) } }
while true {
    let uptime = ProcessInfo.processInfo.systemUptime
    let elapsed = uptime - start
    let agents = NSRunningApplication.runningApplications(withBundleIdentifier: "local.qwen.CodingAgent")
    let listed = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.dt.Xcode")
    let xcodeCount = xcode.count(listed.map { $0.processIdentifier }, startTime: processStart)
    var sample: [String: Any] = [
        "timestamp": Date().timeIntervalSince1970,
        "uptime": uptime,
        "elapsed_seconds": elapsed,
        "thermal_state": ProcessInfo.processInfo.thermalState.rawValue,
        "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
        "xcode_instances": xcodeCount,
        "xcode_listed_instances": listed.count,
        "safari_instances": NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.Safari").count,
        "agent_instances": agents.count
    ]
    // The driver reports utilization for the whole device. It does not expose shader occupancy here.
    if gpu != IO_OBJECT_NULL,
       let statistics = IORegistryEntryCreateCFProperty(gpu, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?
        .takeRetainedValue() as? [String: Any],
       let utilization = statistics["Device Utilization %"] as? NSNumber,
       (0...100).contains(utilization.doubleValue) {
        sample["system_gpu_device_utilization_percent"] = utilization
    }
    if let sources = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
       let source = IOPSGetProvidingPowerSourceType(sources)?.takeUnretainedValue() {
        sample["power_source"] = source as String
    }
    if agents.count == 1, let pid = agents.first?.processIdentifier {
        var usage = rusage_info_v4()
        let status = withUnsafeMutableBytes(of: &usage) {
            proc_pid_rusage(pid, RUSAGE_INFO_V4, $0.baseAddress!.assumingMemoryBound(to: rusage_info_t?.self))
        }
        if status == 0 {
            sample["agent_pid"] = pid
            sample["agent_footprint_bytes"] = usage.ri_phys_footprint
            sample["agent_lifetime_peak_footprint_bytes"] = usage.ri_lifetime_max_phys_footprint
            sample["agent_disk_read_bytes"] = usage.ri_diskio_bytesread
        }
    }
    var swap = xsw_usage(), swapBytes = MemoryLayout<xsw_usage>.size
    if sysctlbyname("vm.swapusage", &swap, &swapBytes, nil, 0) == 0 {
        sample["system_swap_bytes"] = swap.xsu_used
    }
    var pressure: Int32 = 0, pressureBytes = MemoryLayout<Int32>.size
    if sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &pressureBytes, nil, 0) == 0 {
        sample["system_memory_pressure_level"] = pressure
    }
    var freeIndicator: Int32 = 0, indicatorBytes = MemoryLayout<Int32>.size
    if sysctlbyname("kern.memorystatus_level", &freeIndicator, &indicatorBytes, nil, 0) == 0 {
        sample["system_memory_free_percent"] = freeIndicator
    }
    var memory = vm_statistics64_data_t()
    let words = MemoryLayout.size(ofValue: memory) / MemoryLayout<integer_t>.stride
    var count = mach_msg_type_number_t(words)
    let status = withUnsafeMutablePointer(to: &memory) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: words) {
            host_statistics64(host, HOST_VM_INFO64, $0, &count)
        }
    }
    if status == KERN_SUCCESS {
        let pageBytes = UInt64(getpagesize())
        sample["system_free_page_bytes"] = UInt64(memory.free_count) * pageBytes
        sample["system_wired_bytes"] = UInt64(memory.wire_count) * pageBytes
        sample["system_compressor_bytes"] = UInt64(memory.compressor_page_count) * pageBytes
        sample["system_file_backed_bytes"] = UInt64(memory.external_page_count) * pageBytes
        sample["system_swapin_pages_total"] = memory.swapins
        sample["system_swapout_pages_total"] = memory.swapouts
    }
    let json = try JSONSerialization.data(withJSONObject: sample, options: .sortedKeys)
    FileHandle.standardOutput.write(json + [10])
    let remaining = Double(duration) - elapsed
    if remaining <= 0 { break }
    Thread.sleep(forTimeInterval: min(Double(interval), remaining))
}
