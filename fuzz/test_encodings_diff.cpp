#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "cadical.hpp"
#include "v3_engine.hpp"
#include "v3_weighted.hpp"

int main() {
    int fails = 0;

    // 1. Exhaustive LazyTotalizer estimate_clauses vs actual clauses_added (small n, all caps)
    for (size_t n = 1; n <= 40; ++n) {
        for (size_t cap = 1; cap <= n + 1; ++cap) {
            CaDiCaL::Solver s;
            std::vector<int> lits(n);
            for (size_t i = 0; i < n; ++i) lits[i] = static_cast<int>(i + 1);
            s.declare_more_variables(static_cast<int>(n));
            int nv = static_cast<int>(n) + 1;
            glassmax_v3::LazyTotalizer tot;
            if (!tot.build(s, nv, lits, cap, [] { return false; })) {
                std::fprintf(stderr, "LazyTotalizer build failed n=%zu cap=%zu\n", n, cap);
                return 1;
            }
            uint64_t est = glassmax_v3::LazyTotalizer::estimate_clauses(n, cap);
            if (est != tot.clauses_added) {
                std::printf("MISMATCH LazyTot n=%zu cap=%zu est=%llu actual=%zu (diff=%lld)\n",
                            n, cap, static_cast<unsigned long long>(est), tot.clauses_added,
                            static_cast<long long>(est) - static_cast<long long>(tot.clauses_added));
                ++fails;
            }
        }
    }

    // 2. CompactWeightedAdder estimate_clauses vs actual clauses_added across sparse/dense/high-bit
    std::mt19937_64 rng(20270515ULL);
    for (int t = 0; t < 30; ++t) {
        size_t m = 10 + (t % 25) * 4;
        std::vector<std::pair<uint64_t, int>> wlits;
        wlits.reserve(m);
        for (size_t i = 0; i < m; ++i) {
            uint64_t w = (t < 10) ? ((1ULL << (rng() % 50)) | rng()) & ((1ULL << 50) - 1)
                                  : (1ULL + (rng() % 1000ULL));
            if (w == 0) w = 1;
            wlits.push_back({w, static_cast<int>(i + 1)});
        }
        CaDiCaL::Solver s;
        s.declare_more_variables(static_cast<int>(m));
        int nv = static_cast<int>(m) + 1;
        glassmax_v3::CompactWeightedAdder adder;
        uint64_t est = glassmax_v3::CompactWeightedAdder::estimate_clauses(wlits);
        if (!adder.build(s, nv, wlits, 1000000ULL, [] { return false; })) {
            std::fprintf(stderr, "CompactWeightedAdder build failed t=%d\n", t);
            return 1;
        }
        if (est != adder.clauses_added) {
            std::printf("MISMATCH CompactWeightedAdder t=%d m=%zu est=%llu actual=%zu\n",
                        t, m, static_cast<unsigned long long>(est), adder.clauses_added);
            ++fails;
        }
    }

    // 2b. CompactGTE with cap_sum > 262144 (tests large-scale binary-search/compaction branch)
    {
        std::vector<std::pair<uint64_t, int>> wlits;
        const uint64_t scale = 100000ULL;
        for (int i = 0; i < 8; ++i) {
            wlits.push_back({scale * (1ULL + static_cast<uint64_t>(i % 5)), i + 1});
        }
        uint64_t cap = scale * 11ULL;
        CaDiCaL::Solver s;
        s.declare_more_variables(8);
        int nv = 9;
        glassmax_v3::CompactGTE gte;
        if (!gte.build(s, nv, wlits, cap, 500000ULL, [] { return false; })) {
            std::fprintf(stderr, "Large CompactGTE build failed\n");
            return 1;
        }
        int act = nv++;
        gte.add_leq(s, act, cap - 1);
        for (int mask = 0; mask < (1 << 8); ++mask) {
            uint64_t sum = 0;
            s.assume(act);
            for (int i = 0; i < 8; ++i) {
                bool on = (mask >> i) & 1;
                s.assume(on ? (i + 1) : -(i + 1));
                if (on) sum += wlits[i].first;
            }
            int res = s.solve();
            int exp = (sum <= cap - 1) ? 10 : 20;
            if (res != exp) {
                std::fprintf(stderr, "Large CompactGTE mismatch mask=%d\n", mask);
                return 1;
            }
        }
    }

    // 3. CompactGTE exact equivalence vs brute-force across distinct weights & cap_sum
    for (int t = 0; t < 15; ++t) {
        size_t n = 6 + (t % 4);
        std::vector<std::pair<uint64_t, int>> wlits;
        for (size_t i = 0; i < n; ++i) {
            uint64_t w = 1ULL + (rng() % 9ULL);
            wlits.push_back({w, static_cast<int>(i + 1)});
        }
        uint64_t cap = 5ULL + (rng() % 18ULL);
        CaDiCaL::Solver s;
        s.declare_more_variables(static_cast<int>(n));
        int nv = static_cast<int>(n) + 1;
        glassmax_v3::CompactGTE gte;
        if (!gte.build(s, nv, wlits, cap, 500000ULL, [] { return false; })) {
            std::fprintf(stderr, "CompactGTE build failed t=%d\n", t);
            return 1;
        }
        int act = nv++;
        gte.add_leq(s, act, cap - 1);
        for (int mask = 0; mask < (1 << n); ++mask) {
            uint64_t sum = 0;
            s.assume(act);
            for (size_t i = 0; i < n; ++i) {
                bool on = (mask >> i) & 1;
                s.assume(on ? static_cast<int>(i + 1) : -static_cast<int>(i + 1));
                if (on) sum += wlits[i].first;
            }
            int res = s.solve();
            int exp = (sum <= cap - 1) ? 10 : 20;
            if (res != exp) {
                std::fprintf(stderr, "CompactGTE mismatch t=%d mask=%d sum=%llu cap-1=%llu got=%d exp=%d\n",
                             t, mask, static_cast<unsigned long long>(sum),
                             static_cast<unsigned long long>(cap - 1), res, exp);
                return 1;
            }
        }
        s.add(-act);
        s.add(0);
    }

    if (fails > 0) {
        std::fprintf(stderr, "Encoding tests detected %d estimate underpredictions/failures\n", fails);
        return 1;
    }
    std::printf("ALL ENCODING DIFFERENTIAL & ORACLE TESTS PASSED!\n");
    return 0;
}
