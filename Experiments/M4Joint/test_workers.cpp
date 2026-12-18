// Exercise the actual CPU team with an unscheduled worker. No model needed.
#include "CPU/Team.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

int main() {
    for (bool useTimedWait : {false, true}) {
        if (!configureWorkerWait(useTimedWait)) {
            assert(useTimedWait);
            continue;
        }
        for (bool steal : {false, true}) {
            for (int repetition = 0; repetition < 3; ++repetition) {
                configureWorkerClaims(steal);
                assert(reclaimedPartitions() == 0);
                Team team([&](int k, int e) {
                    // Arrive after the payload was retired or the team
                    // parked. Attempting to claim an old epoch must fail.
                    if (steal && k == 3)
                        while (generation.value.load(memory_order_acquire) == e)
                            std::this_thread::yield();
                });
                atomic<unsigned> rows[389]{};
                for (unsigned iteration = 1; iteration <= 12000; ++iteration) {
                    int n = 1 + 37 * iteration % 389;
                    int tile = std::array<int, 6>{0, 1, 4, 16, 32, 64}[iteration % 6];
                    parallel(n, [&](int lo, int end) {
                        assert(lo >= 0 && lo < end && end <= n);
                        if (tile)
                            assert(lo % tile == 0 && end == min(n, lo + tile));
                        for (int j = lo; j < end; ++j) {
                            unsigned expected = 0;
                            if (!rows[j].compare_exchange_strong(expected, iteration))
                                std::abort();
                        }
                    }, tile);
                    for (int j = 0; j < n; ++j)
                        if (rows[j].exchange(0) != iteration)
                            std::abort();
                    if (iteration % 83 == 0)
                        generation.value.store(-2, memory_order_release);
                }
                assert(epoch > 10000);
                assert(steal ? reclaimedPartitions() >= epoch : reclaimedPartitions() == 0);
            }
        }
    }
    std::puts("Fixed, reassigned and delayed CPU partitions wrote each row exactly once");
}
