// Link the experiment's Host.o. This test needs neither a model nor Metal.
#include "Joint.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    constexpr int n = 248320;
    std::vector<float> logits(n);
    std::array<int, 64> ids;
    auto verify = [&] {
        const int expected = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        assert(selectBest(logits.data(), n) == expected);
        assert(recentRows(logits.data(), ids.data()) == expected);
        assert(std::find(ids.begin(), ids.end(), expected) != ids.end());
        auto higher = [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        };
        std::vector<int> candidates;
        for (int base = 0; base < n; base += 128) {
            auto first = logits.begin() + base;
            candidates.push_back(int(std::max_element(first, first + 128) - logits.begin()));
        }
        std::sort(candidates.begin(), candidates.end(), higher);
        std::sort(ids.begin(), ids.end(), higher);
        assert(std::equal(ids.begin(), ids.end(), candidates.begin()));
    };
    verify();
    logits.back() = 1;
    verify();
    logits[127] = logits[128] = 1;
    verify();
    std::mt19937 rng(4318);
    for (int limit : {2, 16, 128, 1024, 131072, 1048576}) {
        for (auto &v : logits) v = -float(rng() % limit);
        verify();
    }
    for (int offset : {0, 127, 128, n - 1}) {
        float original = logits[offset];
        for (float bad : {INFINITY, NAN}) {
            logits[offset] = bad;
            assert(recentRows(logits.data(), ids.data()) == -1);
        }
        logits[offset] = original;
    }
    std::puts("Full and block maxima, ties, candidate sets and invalid inputs passed");
}
