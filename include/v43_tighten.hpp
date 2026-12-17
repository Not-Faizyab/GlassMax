#pragma once

#include "v3_engine.hpp"
#include <climits>

namespace glassmax_v3 {

struct StrictBound {
    enum State { Ready, Closed, Invalid } state = Invalid;
    size_t k = 0;
};

inline StrictBound strict_bound(__uint128_t base, __uint128_t offset, uint64_t gcd,
                                __uint128_t ub, size_t n) {
    if (!gcd || offset > (~__uint128_t(0) - base) / gcd) return {};
    const auto floor = base + offset * gcd;
    if (ub < floor) return {};
    if (ub == floor) return {StrictBound::Closed, 0};
    const auto k = (ub - floor - 1) / gcd;
    if (k >= n) return {};
    return {StrictBound::Ready, static_cast<size_t>(k)};
}

inline bool admit_strict(size_t n, size_t cap, size_t live, int next) {
    if (!cap || cap > n || next <= 0 || n > INT_MAX) return false;
    const auto clauses = LazyTotalizer::estimate_clauses(n, cap);
    // Each internal output is covered by at least one pass-through or
    // order clause. The clause estimate safely overcounts fresh variables.
    const auto budget = std::clamp<size_t>(std::min<size_t>(live, 1750000) * 2, 600000, 3500000);
    return clauses <= budget && clauses <= static_cast<unsigned>(INT_MAX - next) &&
           glassmax::rss_budget_ok(((clauses * 64 + n * sizeof(int)) >> 20) + 16);
}

struct Tightening {
    const char* reason = "invariant_failure";
    size_t calls = 0, gains = 0;
    double setup = 0;
    bool admitted = false;
};

// Terminal experiment. The caller never resumes ordinary SAT after construction.
// Only 'solve' installs an assumption, immediately consumed by its solve call.
template<class Coord, class Stop, class Solve, class Extract>
Tightening tighten(CaDiCaL::Solver& solver, int& next, Coord& coord,
                   const std::vector<std::pair<__uint128_t, int>>& objective,
                   __uint128_t base, __uint128_t offset, uint64_t gcd, size_t live,
                   Stop stop, Solve solve, Extract extract) {
    const auto start = std::chrono::steady_clock::now();
    Tightening result;
    auto finish = [&](const char* reason) {
        if (!result.admitted) result.setup = elapsed_s(start);
        result.reason = reason;
        return result;
    };
    if (!coord.has_model || next <= solver.vars()) return result;
    auto bound = [&] { return strict_bound(base, offset, gcd, coord.ub, objective.size()); };
    auto b = bound();
    if (b.state == StrictBound::Invalid) return result;
    if (b.state == StrictBound::Closed) return finish("closed");
    if (!admit_strict(objective.size(), b.k + 1, live, next)) return finish("budget");
    std::vector<int> blockers;
    blockers.reserve(objective.size());
    for (auto [w, lit] : objective) {
        if ((blockers.size() & 4095) == 0 && stop()) return finish("stop");
        if (w != 1 || !lit || lit <= -next || lit >= next) return result;
        blockers.push_back(lit);
    }
    LazyTotalizer totalizer;
    if (!totalizer.build(solver, next, blockers, b.k + 1, stop))
        return finish(stop() ? "stop" : "build_refusal");
    result.setup = elapsed_s(start);
    result.admitted = true;
    while (!stop()) {
        b = bound();
        if (b.state == StrictBound::Closed) return finish("closed");
        if (b.state != StrictBound::Ready || !totalizer.built || b.k >= totalizer.root_size())
            return result;
        const auto before = coord.ub;
        ++result.calls;
        const int status = solve(totalizer.at_most_lit(b.k));
        if (!status) return finish("unknown");
        if (status == 20) return finish("exhausted");
        if (status != 10 || !coord.try_model(extract(solver)) || coord.ub >= before) return result;
        ++result.gains;
    }
    return finish("stop");
}

} // namespace glassmax_v3
