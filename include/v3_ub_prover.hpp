#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "v3_weighted.hpp"

namespace glassmax_v3 {

// Upper-bound search on its own solver: allow only costs below the best known one and
// solve. A model is a better solution, a refutation proves the best one optimal. The
// cost limit is a fact here, not an assumption, no other step disturbs the solver, and
// it keeps CaDiCaL's usual simplification, which long proofs depend on.
class UpperBoundProver {
public:
    // 'formula' holds the hard clauses and defines the penalty literals.
    UpperBoundProver(const CaDiCaL::Solver& formula, std::vector<std::pair<__uint128_t, int>> penalties)
        : solver_(std::make_unique<CaDiCaL::Solver>()), penalties_(std::move(penalties)) {
        solver_->set("factor", 0);  // the counter below adds variables of its own
        CaDiCaL::GlassBox::copy_formula(formula, *solver_);
        next_var_ = solver_->vars() + 1;
        for (const auto& [w, b] : penalties_) next_var_ = std::max(next_var_, std::abs(b) + 1);
    }

    // Build the counter for sums up to 'limit' (inclusive). Fails if it gets too large.
    template <typename Stop>
    bool build(__uint128_t limit, uint64_t max_clauses, Stop&& stop) {
        std::vector<std::pair<uint64_t, int>> items;
        __uint128_t total = 0;
        for (const auto& [w, b] : penalties_) {
            if (w > limit) {  // too expensive to pay even once
                forbid(b);
                continue;
            }
            if (w > std::numeric_limits<uint64_t>::max()) return false;
            items.emplace_back(static_cast<uint64_t>(w), b);
            total += w;
        }
        if (total <= limit) return built_ = true;
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first < b.first : a.second < b.second;
        });
        if (limit < std::numeric_limits<uint64_t>::max() / 2 &&
            gte_.build(*solver_, next_var_, items, static_cast<uint64_t>(limit) + 1, max_clauses, stop)) {
            return built_ = true;
        }
        if (stop() || !adder_.build(*solver_, next_var_, items, max_clauses, stop)) return false;
        return built_ = true;
    }

    // Only solutions with a penalty sum of at most 'limit' remain.
    void tighten(__uint128_t limit) {
        if (!built_ || limit >= limit_) return;
        limit_ = limit;
        if (gte_.built) gte_.add_leq(*solver_, 0, limit);
        else if (adder_.built) adder_.add_leq(*solver_, 0, limit);
    }

    // The literal is false in every solution that is still wanted.
    void forbid(int penalty) {
        if (solver_->fixed(penalty) == -1) return;
        solver_->add(-penalty);
        solver_->add(0);
    }

    CaDiCaL::Solver& solver() { return *solver_; }
    size_t counter_clauses() const { return gte_.built ? gte_.clauses_added : adder_.clauses_added; }

private:
    std::unique_ptr<CaDiCaL::Solver> solver_;
    std::vector<std::pair<__uint128_t, int>> penalties_;
    CompactGTE gte_;
    CompactWeightedAdder adder_;
    __uint128_t limit_ = ~static_cast<__uint128_t>(0);
    int next_var_ = 1;
    bool built_ = false;
};

}  // namespace glassmax_v3
