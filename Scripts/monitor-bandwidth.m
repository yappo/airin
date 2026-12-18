// Build separately from the app. IOReport and its AMC channel names are private macOS interfaces.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <errno.h>
#import <inttypes.h>
#import <math.h>
#import <stdlib.h>
#import <string.h>

extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern CFTypeRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef, CFMutableDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);

extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int32_t);
extern uint64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);

static CFTypeRef subscribe(NSString *groupName, NSString *subgroup, CFMutableDictionaryRef *selected) {
    NSDictionary *group = CFBridgingRelease(IOReportCopyChannelsInGroup((__bridge CFStringRef)groupName,
        (__bridge CFStringRef)subgroup, 0, 0, 0));
    if (!group) return NULL;
    NSMutableDictionary *channels = [group mutableCopy];
    return IOReportCreateSubscription(NULL, (__bridge CFMutableDictionaryRef)channels, selected, 0, NULL);
}

static NSDictionary *residency(CFTypeRef sub, CFMutableDictionaryRef selected, NSString *channelName, NSString *prefix) {
    if (!sub || !selected) return nil;
    NSDictionary *samples = CFBridgingRelease(IOReportCreateSamples(sub, selected, NULL));
    NSMutableDictionary *ticks = [NSMutableDictionary dictionary];
    for (NSDictionary *channel in samples[@"IOReportChannels"]) {
        CFDictionaryRef entry = (__bridge CFDictionaryRef)channel;
        NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(entry);
        if (![name isEqual:channelName]) continue;
        NSString *unit = (__bridge NSString *)IOReportChannelGetUnitLabel(entry);
        if (ticks.count || ![unit isEqual:@"24Mticks"]) return nil;
        for (int32_t i = 0; i < IOReportStateGetCount(entry); i++) {
            NSString *state = (__bridge NSString *)IOReportStateGetNameForIndex(entry, i);
            if (!state.length) return nil;
            NSString *key = [prefix stringByAppendingString:state];
            if (ticks[key]) return nil;
            ticks[key] = @(IOReportStateGetResidency(entry, i));
        }
    }
    return ticks.count > 1 ? ticks : nil;
}

#include "monitor-thermal.h"

static NSDictionary *readCounters(CFTypeRef subscription, CFMutableDictionaryRef channels) {
    NSDictionary *samples = CFBridgingRelease(IOReportCreateSamples(subscription, channels, NULL));
    NSArray *names = @[@"GFX DCS RD", @"GFX DCS WR", @"DCS RD", @"DCS WR"];
    // These system-wide counters are only available on some machines.
    NSArray *cpu = @[@"PCPU DCS RD", @"PCPU DCS WR", @"ECPU DCS RD", @"ECPU DCS WR"];
    BOOL validCPU = YES;
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    for (NSDictionary *channel in samples[@"IOReportChannels"]) {
        CFDictionaryRef entry = (__bridge CFDictionaryRef)channel;
        NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(entry);
        BOOL optional = [cpu containsObject:name];
        if (!optional && ![names containsObject:name]) continue;
        NSString *unit = (__bridge NSString *)IOReportChannelGetUnitLabel(entry);
        int64_t counter = IOReportSimpleGetIntegerValue(entry, 0);
        if (![unit isEqualToString:@"B"] || values[name] || counter < 0) {
            if (!optional) return nil;
            validCPU = NO;
            continue;
        }
        values[name] = @(counter);
    }
    for (NSString *name in names) if (!values[name]) return nil;
    if (!validCPU || values.count != names.count + cpu.count) [values removeObjectsForKeys:cpu];
    return values;
}

static long positiveInteger(const char *text) {
    char *end = NULL;
    errno = 0;
    long result = strtol(text, &end, 10);
    return !errno && end != text && !*end && result > 0 ? result : 0;
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    BOOL withStates = argc == 4 && !strcmp(argv[3], "--gpu-states");
    long count = argc == 3 || withStates ? positiveInteger(argv[1]) : 0;
    long interval = argc == 3 || withStates ? positiveInteger(argv[2]) : 0;
    if (count < 2 || !interval) {
        fprintf(stderr, "Usage: monitor-bandwidth SAMPLE_COUNT INTERVAL_MILLISECONDS [--gpu-states] (at least 2 samples)\n");
        return 2;
    }
    CFMutableDictionaryRef selected = NULL, stateChannels = NULL;
    CFTypeRef sub = subscribe(@"AMC Stats", nil, &selected);
    CFTypeRef states = withStates ? subscribe(@"GPU Stats", @"GPU Performance States", &stateChannels) : NULL;
    if (!sub || !selected || (withStates && (!states || !stateChannels))) {
        fprintf(stderr, "Requested IOReport channel subscription unavailable\n"); return 1;
    }
    int status = 0;
    NSDictionary *last = nil;
    io_service_t gpu = withStates ? IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator")) : 0;
    ThermalReader thermal = {0};
    if (withStates) openThermalReader(&thermal);
    double nextUtilization = 0;
    for (long i = 0; i < count; i++) { @autoreleasepool {
        double start = NSProcessInfo.processInfo.systemUptime;
        NSDictionary *current = readCounters(sub, selected);
        NSDictionary *ticks = withStates ? residency(states, stateChannels, @"GPUPH", @"GPUPH ") : nil;
        double finish = NSProcessInfo.processInfo.systemUptime;
        if (withStates && !ticks[@"GPUPH OFF"]) { fprintf(stderr, "Missing or ambiguous GPU performance states\n"); status = 1; break; }
        if (!current) { fprintf(stderr, "Missing or ambiguous AMC byte counters\n"); status = 1; break; }
        NSMutableDictionary *row = [current mutableCopy];
        if (ticks) [row addEntriesFromDictionary:ticks];
        for (NSString *name in last) {
            if (!row[name] || [row[name] unsignedLongLongValue] < [last[name] unsignedLongLongValue]) {
                fprintf(stderr, "Counter disappeared or reset\n"); status = 1; break;
            }
        }
        if (status) break;
        last = [row copy];
        row[@"uptime"] = @((start + finish) / 2);
        if (withStates && finish >= nextUtilization) {
            if (thermal.enabled) row[@"thermal"] = readThermalSample(&thermal);
            NSDictionary *stats = gpu ? CFBridgingRelease(IORegistryEntryCreateCFProperty(
                gpu, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0)) : nil;
            NSNumber *utilization = stats[@"Device Utilization %"];
            double sampled = NSProcessInfo.processInfo.systemUptime;
            if ([utilization isKindOfClass:NSNumber.class] && utilization.doubleValue >= 0 && utilization.doubleValue <= 100) {
                row[@"system_gpu_device_utilization_percent"] = utilization;
                row[@"gpu_utilization_uptime"] = @((finish + sampled) / 2);
            }
            nextUtilization = sampled + 1;
        }
        NSData *line = [NSJSONSerialization dataWithJSONObject:row options:0 error:NULL];
        if (!line || fwrite(line.bytes, 1, line.length, stdout) != line.length || putchar('\n') == EOF || fflush(stdout)) {
            status = 1; break;
        }
        if (i + 1 < count) [NSThread sleepForTimeInterval:interval / 1000.0];
    }}
    closeThermalReader(&thermal);
    if (gpu) IOObjectRelease(gpu);
    if (states) CFRelease(states);
    if (stateChannels) CFRelease(stateChannels);
    CFRelease(sub);
    CFRelease(selected);
    return status;
}}
