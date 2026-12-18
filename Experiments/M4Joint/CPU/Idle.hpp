// M4 supports FEAT_WFxT. The reservation is a wait hint only. Publication
// and consumption still pair C++ release stores with acquire loads. A store
// before the exclusive load is detected by the second test. A later store can
// wake this CPU. Bound the wait even if that notification is lost.
#include <sys/sysctl.h>

// Set once, before any worker is started. Other schedules keep their
// original spin loop. Only the opt-in schedule needs FEAT_WFxT.
static bool timedWait;
extern "C" bool configureWorkerWait(bool enable) {
    if (enable) {
        int supported = 0;
        size_t length = sizeof(supported);
        if (sysctlbyname("hw.optional.arm.FEAT_WFxT", &supported, &length, nullptr, 0) ||
            length != sizeof(supported) || !supported)
            return false;
    }
    timedWait = enable;
    return true;
}
static uint64_t waitTicks;
static void configureWait() {
    static_assert(atomic<int>::is_always_lock_free && sizeof(atomic<int>) == sizeof(int));
    uint64_t hz;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    waitTicks = max<uint64_t>(1, hz / 500000); // at most two microseconds
}
template<bool equal> static inline void rest(const atomic<int> &flag, int value) {
    if (!timedWait) {
        __asm__ volatile("yield");
        return;
    }
    int snapshot;
    __asm__ volatile("ldxr %w0, [%1]" : "=&r"(snapshot) : "r"(&flag) : "memory");
    if ((snapshot == value) == equal) {
        uint64_t clock;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(clock) : : "memory");
        __asm__ volatile("wfet %0" : : "r"(clock + waitTicks) : "memory");
    }
    __asm__ volatile("clrex" ::: "memory");
}
