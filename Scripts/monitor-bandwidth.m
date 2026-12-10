// Build separately from the app. IOReport and its AMC channel names are private macOS interfaces.
#import <Foundation/Foundation.h>
#import <errno.h>
#import <inttypes.h>
#import <math.h>
#import <stdlib.h>

extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern CFTypeRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef, CFMutableDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);

static NSDictionary *readCounters(CFTypeRef subscription, CFMutableDictionaryRef channels) {
    NSDictionary *samples = CFBridgingRelease(IOReportCreateSamples(subscription, channels, NULL));
    NSArray *names = @[@"GFX DCS RD", @"GFX DCS WR", @"DCS RD", @"DCS WR"];
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    for (NSDictionary *channel in samples[@"IOReportChannels"]) {
        CFDictionaryRef entry = (__bridge CFDictionaryRef)channel;
        NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(entry);
        if (![names containsObject:name]) continue;
        NSString *unit = (__bridge NSString *)IOReportChannelGetUnitLabel(entry);
        int64_t counter = IOReportSimpleGetIntegerValue(entry, 0);
        if (![unit isEqualToString:@"B"] || values[name] || counter < 0) return nil;
        values[name] = @(counter);
    }
    return values.count == names.count ? values : nil;
}

static long positiveInteger(const char *text) {
    char *end = NULL;
    errno = 0;
    long result = strtol(text, &end, 10);
    return !errno && end != text && !*end && result > 0 ? result : 0;
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    long count = argc == 3 ? positiveInteger(argv[1]) : 0;
    long interval = argc == 3 ? positiveInteger(argv[2]) : 0;
    if (count < 2 || !interval) {
        fprintf(stderr, "Usage: monitor-bandwidth SAMPLE_COUNT INTERVAL_MILLISECONDS (at least 2 samples)\n");
        return 2;
    }
    NSDictionary *group = CFBridgingRelease(IOReportCopyChannelsInGroup(CFSTR("AMC Stats"), NULL, 0, 0, 0));
    if (!group) { fprintf(stderr, "AMC Stats unavailable\n"); return 1; }
    NSMutableDictionary *channels = [group mutableCopy];
    CFMutableDictionaryRef selected = NULL;
    CFTypeRef sub = IOReportCreateSubscription(NULL, (__bridge CFMutableDictionaryRef)channels, &selected, 0, NULL);
    if (!sub || !selected) { fprintf(stderr, "AMC subscription unavailable\n"); return 1; }
    int status = 0;
    NSDictionary *last = nil;
    for (long i = 0; i < count; i++) { @autoreleasepool {
        double start = NSProcessInfo.processInfo.systemUptime;
        NSDictionary *current = readCounters(sub, selected);
        double finish = NSProcessInfo.processInfo.systemUptime;
        if (!current) { fprintf(stderr, "Missing or ambiguous AMC byte counters\n"); status = 1; break; }
        for (NSString *name in last) {
            if ([current[name] longLongValue] < [last[name] longLongValue]) {
                fprintf(stderr, "AMC byte counter reset\n"); status = 1; break;
            }
        }
        if (status) break;
        NSMutableDictionary *row = [current mutableCopy];
        row[@"uptime"] = @((start + finish) / 2);
        NSData *line = [NSJSONSerialization dataWithJSONObject:row options:0 error:NULL];
        if (!line || fwrite(line.bytes, 1, line.length, stdout) != line.length || putchar('\n') == EOF || fflush(stdout)) {
            status = 1; break;
        }
        last = current;
        if (i + 1 < count) [NSThread sleepForTimeInterval:interval / 1000.0];
    }}
    CFRelease(sub);
    CFRelease(selected);
    return status;
}}
