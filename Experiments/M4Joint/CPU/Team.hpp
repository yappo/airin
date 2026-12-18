#pragma once
#include "../Joint.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <pthread.h>
#include <thread>

using std::atomic;
using std::max;
using std::memory_order_acq_rel;
using std::memory_order_acquire;
using std::memory_order_relaxed;
using std::memory_order_release;
using std::min;
using std::thread;

static constexpr int workers = 8;

// A single producer publishes a closure for each parallel loop, then waits
// until all workers have finished reading its stack-backed arguments.
// Generation -2 parks the team between stages. Generation -1 joins it.
struct alignas(128) Flag {
    atomic<int> value{0};
};
static Flag done[workers], generation;
static void (*job)(void *, int);
static void *payload;
static int epoch;
static atomic<int> cursor;
static thread_local int workerID;
#include "prefix.hpp"
#include "Idle.hpp"

// Each slot starts at zero. In work-stealing mode a positive value
// is a completed generation and -e means a participant owns generation e.
// The coordinator may take a slot only while its value is still e-1.
// A worker delayed for one or more publications cannot dereference a
// stale stack closure, since the previous generation can never recur.
static bool workStealing;
static long long reclaimed;
void configureWorkerClaims(bool enabled) {
    workStealing = enabled; // Called before launching the team for a reply.
    reclaimed = 0;
}
long long reclaimedPartitions() {
    return reclaimed; // Only the coordinator writes or reads this count.
}
static inline bool claimPartition(int k, int e) {
    int previous = e - 1;
    return done[k].value.compare_exchange_strong(previous, -e, memory_order_acq_rel,
                                                  memory_order_acquire);
}

template <class OnWake> static void worker(int k, OnWake onWake) {
    workerID = k;
    int last = 0;
    for (;;) {
        int e;
        while ((e = generation.value.load(memory_order_acquire)) == last)
            rest<true>(generation.value, last);
        if (e == -2) {
            generation.value.wait(-2, memory_order_acquire);
            continue;
        }
        if (e < 0)
            return;
        last = e;
        onWake(k, e);
        if (workStealing && !claimPartition(k, e))
            continue;
        job(payload, k);
        done[k].value.store(e, memory_order_release);
    }
}
template <class F> static inline void parallel(int n, F f, int tile = 32) {
    if (n < workers && (!tile || n < 2)) {
        // Some projection jobs may only consume a single expert tile.
        // Keep their call boundaries even when there is no worker thread.
        if (tile) {
            for (int start = 0; start < n; start += tile)
                f(start, min(start + tile, n));
        } else
            f(0, n);
        return;
    }
    Prefix prefix(n, tile);
    bool split = prefix.contiguous > 0;
    auto task = [&](int k) {
        if (!tile) {
            f(n * k / workers, n * (k + 1) / workers);
            return;
        }
        if (split) {
            prefix.apply(k, n, tile, f);
            return;
        }
        for (int lo = k * tile; lo < n; lo = cursor.fetch_add(tile, memory_order_relaxed))
            f(lo, min(n, lo + tile));
    };
    cursor.store(tile * (split ? prefix.contiguous : workers), memory_order_relaxed);
    payload = &task;
    job = [](void *p, int k) { (*static_cast<decltype(task) *>(p))(k); };
    if (generation.value.exchange(++epoch, memory_order_acq_rel) == -2)
        generation.value.notify_all();
    task(0);
    if (workStealing) {
        // Do not block on one busy worker while a different slot could
        // still be picked up. The existing tile and row order is unchanged.
        for (int k = 1; k < workers; ++k) {
            if (done[k].value.load(memory_order_acquire) == epoch - 1 && claimPartition(k, epoch)) {
                task(k);
                done[k].value.store(epoch, memory_order_release);
                ++reclaimed;
            }
        }
    }
    for (int k = 1; k < workers; k++) {
        while (done[k].value.load(memory_order_acquire) != epoch)
            rest<false>(done[k].value, epoch);
    }
}

struct Team {
    thread threads[workers];
    Team() : Team([](int, int) {}) {}
    // The unit test can delay a worker before it claims its partition.
    template <class OnWake> explicit Team(OnWake onWake) {
        if (timedWait)
            configureWait();
        epoch = 0;
        generation.value = 0;
        for (int k = 1; k < workers; k++) {
            done[k].value = 0;
            threads[k] = thread([k, onWake] {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                worker(k, onWake);
            });
        }
    }
    ~Team() {
        generation.value.store(-1, memory_order_release);
        generation.value.notify_all();
        for (int k = 1; k < workers; k++)
            threads[k].join();
    }
};
