#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "cadical.hpp"
#include "glassbox.hpp"

// Restrict each SAT call using assumptions only. Every unlocked blocker can
// cost one unit. Even paying for all of them must strictly improve the UB.
// A restricted UNSAT result is local and must never reach the proof path.
template<class Stop>
static int repair_locked(CaDiCaL::Solver& solver, std::vector<int>& locks,
                         size_t slack, int budget, uint64_t& calls, Stop stop) {
    const auto start = CaDiCaL::GlassBox::conflicts(solver);
    for (unsigned round = 0; round < 8 && !locks.empty(); ++round) {
        const auto spent = CaDiCaL::GlassBox::conflicts(solver) - start;
        if (spent >= static_cast<uint64_t>(budget) || stop()) break;
        for (size_t i = 0; i < locks.size(); ++i) {
            if ((i & 1023U) == 0 && stop()) {
                solver.reset_assumptions();
                solver.limit("conflicts", -1);
                return 0;
            }
            solver.assume(-locks[i]);
        }
        solver.limit("conflicts", budget - static_cast<int>(spent));
        int res = solver.solve();
        ++calls;
        if (res == 10) {
            solver.limit("conflicts", -1);
            return 10;
        }
        if (res != 20 || !slack || stop()) break;
        // Capture a failed assumption before changing the solver state.
        auto it = std::find_if(locks.begin(), locks.end(), [&](int b) { return solver.failed(-b); });
        if (it == locks.end()) break;
        locks.erase(it);
        --slack;
    }
    solver.limit("conflicts", -1);
    return 0;
}
