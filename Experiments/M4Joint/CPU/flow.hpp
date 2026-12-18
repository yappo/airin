// One producer configures a whole decode pass. Each publication index refers
// to exactly one completed activation. RMW release sequences join all slices.
struct alignas(128) FlowIndex {
    atomic<int> value{0};
};
template <class Publish, class Consume>
static void pipeline(bool stripes, int ng, const int *order, Publish issue, Consume collect) {
    assert(ng > 0 && ng <= 9 * T);
    const int gateRows = stripes ? 128 : 256;
    constexpr int downRows = 512;
    const int gates = 512 / gateRows;
    constexpr int shared = 2048 / downRows;
    FlowIndex issued, published, taken;
    // The only live instances are on the producer's stack. Nothing from an
    // earlier layer survives. A zero sentinel allows the producer to publish
    // groups out of order. The sequence counter alone does not publish data.
    FlowIndex completed[9 * T], ready[9 * T];
    auto take = [&](int index, int slot) {
        const int start = index * 2048 + slot * downRows;
        collect(start, start + downRows);
    };
    auto prepare = [&](int k) {
        const int index = order[stripes ? k % ng : k / gates];
        const int offset = (stripes ? k / ng : k % gates) * gateRows;
        issue(index, offset, gateRows);
        if (completed[index].value.fetch_add(1, memory_order_acq_rel) + 1 == gates) {
            const int pos = published.value.fetch_add(1, memory_order_relaxed);
            ready[pos].value.store(index + 1, memory_order_release);
        }
    };
    auto work = [&](int ticket) {
        int target;
        while (!(target = ready[ticket / shared].value.load(memory_order_acquire)))
            rest<true>(ready[ticket / shared].value, 0);
        take(target - 1, ticket % shared);
    };
    parallel(
        workers,
        [&](int lo, int hi) {
            assert(hi == lo + 1);
            const int remaining = gates * ng;
            for (;;) {
                int begin = issued.value.fetch_add(1, memory_order_relaxed);
                if (begin >= remaining)
                    break;
                prepare(begin);
            }
            // No unclaimed input tile remains. Every incomplete tile has an
            // executing owner that can publish it without waiting for a consumer.
            for (;;) {
                int ticket = taken.value.fetch_add(1, memory_order_relaxed);
                if (ticket >= shared * ng)
                    break;
                work(ticket);
            }
        },
        0);
    assert(published.value.load(memory_order_relaxed) == ng);
    assert(taken.value.load(memory_order_relaxed) == ng * shared + workers);
}
