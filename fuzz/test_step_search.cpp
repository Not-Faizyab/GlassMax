// StepSearch and GlueEngine on small random formulas: the engine against CaDiCaL, the walk
// down against full enumeration.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "v3_step_search.hpp"

static int fail(const char* what, int seed) {
    std::printf("FAIL %s (seed %d)\n", what, seed);
    return 1;
}

static int engine_round(int seed) {
    std::mt19937 rng(static_cast<unsigned>(seed));
    const int k = 3 + static_cast<int>(rng() % 2), n = 20 + static_cast<int>(rng() % (k == 3 ? 100 : 40));
    const double ratio = k == 3 ? 3.6 + (rng() % 90) / 100.0 : 8.6 + (rng() % 130) / 100.0;
    CaDiCaL::Solver check;
    const CaDiCaL::Solver none;
    glassmax_v3::GlueEngine engine(none);
    std::vector<std::vector<int>> formula;
    auto add = [&](const std::vector<int>& c) {
        formula.push_back(c);
        for (int l : c) {
            check.add(l);
            engine.add(l);
        }
        check.add(0);
        engine.add(0);
    };
    for (int i = 0; i < static_cast<int>(n * ratio); ++i) {
        std::vector<int> c;
        for (int j = rng() % 10 == 0 ? 1 : 0; j < k; ++j) {
            const int v = 1 + static_cast<int>(rng() % static_cast<unsigned>(n));
            c.push_back(rng() & 1 ? v : -v);
        }
        add(c);
    }
    for (int v = 1; v <= n; ++v)
        if (rng() & 1) engine.prefer(rng() & 1 ? v : -v);
    for (int round = 0; round < 5; ++round) {
        const int want = check.solve();
        int got = 0;
        while (got == 0) got = engine.solve(300, [] { return false; });
        if (got != want) return fail("engine answer", seed);
        if (got == 20) return 0;
        const auto m = engine.model(n);
        for (const auto& c : formula) {
            bool holds = false;
            for (int l : c) holds = holds || (l > 0) == (m[static_cast<size_t>(std::abs(l))] != 0);
            if (!holds) return fail("engine solution", seed);
        }
        std::vector<int> block;
        for (int j = 0; j < 8; ++j) {
            const int v = 1 + static_cast<int>(rng() % static_cast<unsigned>(n));
            block.push_back(m[static_cast<size_t>(v)] ? -v : v);
        }
        add(block);
    }
    return 0;
}

static int walk_round(int seed) {
    std::mt19937 rng(static_cast<unsigned>(seed) * 77u + 5u);
    const int n = 4 + static_cast<int>(rng() % 9);
    const uint64_t scale = rng() % 3 == 0 ? 5 : 1, heaviest = rng() % 2 == 0 ? 1 : 1 + rng() % 40;
    glassmax::WCNF f;
    f.orig_vars = n;
    f.base_cost = rng() % 4;
    auto random_clause = [&](int size) {
        std::vector<int> c;
        for (int j = 0; j < size; ++j) {
            const int v = 1 + static_cast<int>(rng() % static_cast<unsigned>(n));
            c.push_back(rng() & 1 ? v : -v);
        }
        return c;
    };
    for (int i = static_cast<int>(rng() % static_cast<unsigned>(3 * n)); i > 0; --i) f.add_hard(random_clause(3));
    for (int i = 1 + static_cast<int>(rng() % 30); i > 0; --i) f.add_soft(scale * (1 + rng() % heaviest), random_clause(1 + static_cast<int>(rng() % 3)));
    bool any = false;
    __uint128_t best = 0, worst = 0;
    std::vector<int8_t> start;
    for (int bits = 0; bits < 1 << n; ++bits) {
        std::vector<int8_t> m(static_cast<size_t>(n) + 1, 0);
        for (int v = 1; v <= n; ++v) m[static_cast<size_t>(v)] = (bits >> (v - 1)) & 1;
        __uint128_t cost = 0;
        if (!f.verify_and_eval(m, cost)) continue;
        if (!any || cost < best) best = cost;
        if (!any || cost > worst) {
            worst = cost;
            start = m;
        }
        any = true;
    }
    if (!any) return 0;
    glassmax_v3::StepSearch search;
    search.hold_counter(rng() % 2 == 0);
    if (!search.build(f, worst, 1000000, [] { return false; }, rng() % 2 == 0)) return worst > f.base_cost ? fail("build", seed) : 0;
    __uint128_t ub = worst;
    bool wrong = false;
    // In several turns with a change in between, or in one.
    const bool pieces = rng() % 2 == 0;
    for (int turn = 0; turn < 10000 && !wrong && !search.finished(); ++turn) {
        search.run(start, ub, [&] { return pieces && rng() % 3 == 0; }, [&](std::vector<int8_t>&& m) -> __uint128_t {
            __uint128_t cost = 0;
            if (!f.verify_and_eval(m, cost) || cost >= ub) {
                wrong = true;
                return ub;
            }
            start = m;
            return ub = cost;
        });
        search.hold_counter(!search.holds_counter());
        // Starting again with the other counter must not lose anything.
        if (pieces && !search.finished() && rng() % 4 == 0 && !search.build(f, ub, 1000000, [] { return false; }, !search.by_sums()))
            return ub > best ? fail("rebuild", seed) : 0;
    }
    if (wrong) return fail("walk solution", seed);
    if (!search.finished() || ub != best) return fail("walk end", seed);
    return 0;
}

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 400, first = argc > 2 ? std::atoi(argv[2]) : 1;
    for (int s = first; s < first + rounds; ++s)
        if (engine_round(s) != 0 || walk_round(s) != 0 || walk_round(-s) != 0) return 1;
    std::printf("step search: %d rounds ok\n", rounds);
    return 0;
}
