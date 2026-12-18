// Use precisely the same byte channels as the external time series.
#define main unusedMonitorMain
#include "../../Scripts/monitor-bandwidth.m"
#undef main
static CFTypeRef ticket;
static CFMutableDictionaryRef counters;
int openBytes(void) {
    if (ticket || counters)
        return 0;
    ticket = subscribe(@"AMC Stats", nil, &counters);
    return ticket && counters && readCounters(ticket, counters).count == 8;
}
int measureBytes(long long *fields) {
    @autoreleasepool {
        NSDictionary *v = readCounters(ticket, counters);
        if (v.count != 8)
            return 0;
        NSArray *names = @[
            @"DCS RD", @"DCS WR", @"GFX DCS RD", @"GFX DCS WR", @"PCPU DCS RD", @"PCPU DCS WR",
            @"ECPU DCS RD", @"ECPU DCS WR"
        ];
        int i = 0;
        for (NSString *key in names) {
            if (!v[key])
                return 0;
            fields[i++] = [v[key] longLongValue];
        }
        return 1;
    }
}
void closeBytes(void) {
    if (ticket)
        CFRelease(ticket);
    if (counters)
        CFRelease(counters);
    ticket = NULL;
    counters = NULL;
}
