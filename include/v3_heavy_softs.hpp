#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "cadical.hpp"
#include "wcnf.hpp"

namespace glassmax_v3 {

// A soft clause that weighs more than all lighter ones together is only violated if it
// has to be. Go through such groups from the heaviest down. As long as a group can be
// satisfied together with the hard clauses and the groups above it, every optimal
// solution satisfies it, so its clauses become hard. Returns the number moved.
inline size_t promote_heavy_softs(glassmax::WCNF& wcnf, CaDiCaL::Terminator& terminator) {
    const size_t ns = wcnf.num_soft();
    if (ns < 2 || wcnf.unsat_hard) return 0;
    std::vector<size_t> order(ns);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return wcnf.soft_weights[a] > wcnf.soft_weights[b]; });

    std::vector<size_t> group_ends;
    unsigned __int128 lighter = 0;
    for (size_t i = ns; i-- > 1;) {
        lighter += wcnf.soft_weights[order[i]];
        if (wcnf.soft_weights[order[i - 1]] > lighter) group_ends.push_back(i);
    }
    if (group_ends.empty()) return 0;
    std::reverse(group_ends.begin(), group_ends.end());

    CaDiCaL::Solver solver;
    solver.set("factor", 0);  // later groups may bring variables it would clash with
    solver.connect_terminator(&terminator);
    for (size_t i = 0; i < wcnf.num_hard(); ++i) {
        for (uint64_t k = wcnf.hard_offsets[i]; k < wcnf.hard_offsets[i + 1]; ++k) solver.add(wcnf.hard_lits[k]);
        solver.add(0);
    }
    size_t moved = 0;
    for (size_t end : group_ends) {
        for (size_t i = moved; i < end; ++i) {
            const size_t c = order[i];
            for (uint64_t k = wcnf.soft_offsets[c]; k < wcnf.soft_offsets[c + 1]; ++k) solver.add(wcnf.soft_lits[k]);
            solver.add(0);
        }
        if (solver.solve() != 10) break;
        moved = end;
    }
    solver.disconnect_terminator();
    if (moved == 0) return 0;

    std::vector<char> heavy(ns, 0);
    for (size_t i = 0; i < moved; ++i) heavy[order[i]] = 1;
    std::vector<int> clause;
    size_t kept = 0;
    uint64_t kept_lits = 0;
    for (size_t c = 0; c < ns; ++c) {
        const uint64_t begin = wcnf.soft_offsets[c], end = wcnf.soft_offsets[c + 1];
        if (heavy[c]) {
            clause.assign(wcnf.soft_lits.begin() + static_cast<int64_t>(begin),
                          wcnf.soft_lits.begin() + static_cast<int64_t>(end));
            wcnf.add_hard(clause);
            wcnf.total_soft_bound -= wcnf.soft_weights[c];
            continue;
        }
        // Offsets of later clauses are still unread, so compacting in place is safe.
        for (uint64_t k = begin; k < end; ++k) wcnf.soft_lits[kept_lits++] = wcnf.soft_lits[k];
        wcnf.soft_weights[kept++] = wcnf.soft_weights[c];
        wcnf.soft_offsets[kept] = kept_lits;
    }
    wcnf.soft_lits.resize(kept_lits);
    wcnf.soft_offsets.resize(kept + 1);
    wcnf.soft_weights.resize(kept);
    return moved;
}

}  // namespace glassmax_v3
