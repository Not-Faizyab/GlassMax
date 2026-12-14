#include <cstdio>
#include <memory>

#include "v3_weighted.hpp"

// Test the actual encoding directly. On tiny inputs earlier search stages can
// find the optimum before the two-class remainder engine is ever activated.
struct Incumbent {
    __uint128_t ub;
    bool has_model = true;
    bool optimal_by_bounds() const { return false; }
};

static bool check_frontier(uint64_t low, uint64_t scale) {
    using Engine = glassmax_v3::SingleWarmWeightedEngine;
    const uint64_t high = low + 1;
    const std::vector<std::pair<__uint128_t, int>> objective = {
        {high * scale, 1}, {high * scale, 2}, {low * scale, 3}, {low * scale, 4}
    };
    glassmax::WCNF formula;
    formula.orig_vars = 4;
    formula.base_cost = 7;

    CaDiCaL::Solver solver;
    solver.declare_more_variables(4);
    Engine engine;
    int next_var = 5;
    bool halted = false, proven = false;
    Incumbent coord{formula.base_cost + 2 * high * scale};
    if (!engine.try_activate_exact_rem(solver, next_var, formula, coord, objective,
                                       0, 1, 10000, true, halted, [] { return false; }, proven)
        || proven || engine.exact_mode != Engine::EXACT_FRONTIER2) {
        std::fprintf(stderr, "Expected a two-class exact remainder\n");
        return false;
    }

    // At each tightening, a fixed assignment must extend to a SAT model
    // exactly when its true cost is strictly below the incumbent.
    for (uint64_t gap : {2 * high * scale, 2 * low * scale + 1, 2 * low * scale,
                         high * scale, low * scale, uint64_t{1}}) {
        coord.ub = formula.base_cost + gap;
        engine.sync_exact_rem_bound(solver, formula, coord, 1);
        for (int mask = 0; mask < 16; ++mask) {
            uint64_t cost = formula.base_cost;
            for (int v = 1; v <= 4; ++v) {
                const bool penalty = (mask >> (v - 1)) & 1;
                solver.assume(penalty ? v : -v);
                if (penalty) cost += objective[v - 1].first;
            }
            const int result = solver.solve();
            if (result != (cost < coord.ub ? 10 : 20)) {
                std::fprintf(stderr, "Frontier mismatch: mask=%d cost=%llu ub=%llu result=%d\n",
                             mask, static_cast<unsigned long long>(cost),
                             static_cast<unsigned long long>(coord.ub), result);
                return false;
            }
        }
    }
    return true;
}

int main() {
    for (uint64_t low : {10ULL, 1000001ULL, 1000000001ULL, 999999999999999999ULL}) {
        if (!check_frontier(low, 1)) return 1;
    }
    if (!check_frontier(1000000001ULL, 3)) return 1;
    std::puts("Two-class exact remainder checks passed");
}
