// Private, optional M4 telemetry for monitor-bandwidth.m only. Never linked
// into the desktop app. Do not label missing data as zero or as "unlimited".
#import <IOKit/pwr_mgt/IOPMLib.h>
#import <sys/sysctl.h>

typedef struct {
    BOOL enabled;
    io_connect_t smc;
    CFTypeRef cltm, power;
    CFMutableDictionaryRef cltmChannels, powerChannels;
} ThermalReader;

// AppleSMC key-info and read-bytes requests. Only query 4-byte temperature
// keys. Reject a different ABI, data type, or length instead of guessing.
typedef struct {
    uint32_t key;
    uint8_t version[6];
    uint16_t padding;
    uint32_t limits[4];
    uint32_t length, type;
    uint8_t attributes, reserved[3], result, status, command;
    uint32_t index;
    uint8_t data[32];
} SMCRead;
_Static_assert(sizeof(SMCRead) == 80 && offsetof(SMCRead, data) == 48, "SMC key layout");

static BOOL smcQuery(io_connect_t port, const SMCRead *request, SMCRead *response) {
    size_t size = sizeof(*response);
    return IOConnectCallStructMethod(port, 2, request, sizeof(*request), response, &size) == KERN_SUCCESS
        && size == sizeof(*response) && !response->result;
}

static NSNumber *temperature(io_connect_t port, const char *name) {
    SMCRead request = {.command = 9}, info = {0}, answer = {0};
    for (int i = 0; i < 4; ++i) request.key = request.key * 256 + (unsigned char)name[i];
    if (!smcQuery(port, &request, &info) || info.type != 0x666c7420 /* flt */ || info.length != 4) return nil;
    request.length = info.length;
    request.command = 5;
    if (!smcQuery(port, &request, &answer)) return nil;
    float value;
    memcpy(&value, answer.data, sizeof(value));
    return isfinite(value) && value > 0 && value < 140 ? @(value) : nil;
}

static void openThermalReader(ThermalReader *reader) {
    char chip[128] = {0};
    size_t length = sizeof(chip);
    if (sysctlbyname("machdep.cpu.brand_string", chip, &length, NULL, 0) || strcmp(chip, "Apple M4")) return;
    reader->enabled = YES;
    io_service_t smc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (smc) {
        if (IOServiceOpen(smc, mach_task_self(), 0, &reader->smc) != KERN_SUCCESS) reader->smc = 0;
        IOObjectRelease(smc);
    }
    reader->cltm = subscribe(@"GPU Stats", @"CLTM-induced GPU Performance States", &reader->cltmChannels);
    reader->power = subscribe(@"GPU Stats", @"GPU Power Controller States", &reader->powerChannels);
}

static NSDictionary *readThermalSample(ThermalReader *reader) {
    NSProcessInfo *process = NSProcessInfo.processInfo;
    double begin = process.systemUptime;
    NSMutableDictionary *row = [NSMutableDictionary dictionary];
    // These are cumulative times, not instantaneous limits. GPU_CLTM state
    // numbers and physical GPUPH state numbers are different on this M4.
    NSDictionary *limits = residency(reader->cltm, reader->cltmChannels, @"GPU_CLTM", @"");
    NSDictionary *power = residency(reader->power, reader->powerChannels, @"PWRCTRL", @"");
    if (limits[@"NO_CLTM"] && limits[@"OFF"]) row[@"gpu_cltm_24Mticks"] = limits;
    if (power[@"PWR_ZONE"]) row[@"gpu_power_24Mticks"] = power;
    row[@"state"] = @(process.thermalState);
    row[@"low_power_mode"] = @(process.lowPowerModeEnabled);
    uint32_t warning;
    if (IOPMGetThermalWarningLevel(&warning) == kIOReturnSuccess) row[@"iopm_thermal_warning"] = @(warning);
    CFDictionaryRef cpu = NULL;
    if (IOPMCopyCPUPowerStatus(&cpu) == kIOReturnSuccess && cpu) {
        NSDictionary *status = CFBridgingRelease(cpu);
        for (NSString *key in @[@"CPU_Speed_Limit", @"CPU_Available_CPUs", @"CPU_Scheduler_Limit"]) {
            if ([status[key] isKindOfClass:NSNumber.class]) row[key] = status[key];
        }
    }
    // Community mapping for the base M4 only. Keep the actual IDs for review.
    // https://github.com/exelban/stats/blob/master/Modules/Sensors/values.swift
    if (reader->smc) {
        NSMutableDictionary *sensors = [NSMutableDictionary dictionary];
        for (NSString *key in @[@"Tg0G", @"Tg0H", @"Tg0K", @"Tg0L", @"Tg0d", @"Tg0e", @"Tg0j", @"Tg0k",
                                @"Te05", @"Te0S", @"Te09", @"Te0H", @"Tp01", @"Tp05", @"Tp09", @"Tp0D",
                                @"Tp0V", @"Tp0Y", @"Tp0b", @"Tp0e"]) {
            NSNumber *value = temperature(reader->smc, key.UTF8String);
            if (value) sensors[key] = value;
        }
        if (sensors.count) row[@"sensors_c"] = sensors;
    }
    double finish = process.systemUptime;
    row[@"uptime"] = @((begin + finish) / 2);
    row[@"sample_seconds"] = @(finish - begin);
    return row;
}

static void closeThermalReader(ThermalReader *reader) {
    if (reader->smc) IOServiceClose(reader->smc);
    if (reader->cltmChannels) CFRelease(reader->cltmChannels);
    if (reader->cltm) CFRelease(reader->cltm);
    if (reader->powerChannels) CFRelease(reader->powerChannels);
    if (reader->power) CFRelease(reader->power);
}
