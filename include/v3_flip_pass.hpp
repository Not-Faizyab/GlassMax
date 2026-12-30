#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"

namespace glassmax_v3 {

// Takes one penalty the best solution pays at a time and asks for a solution that avoids it.
// Nothing else is demanded, but the search stays as close to the best solution as it can. So
// nearly every call finds something, and some of it is cheaper overall. A round goes through
// all paid penalties and continues where the previous turn stopped. (Mutations in the style of
// Polosat, Nadel 2020, with enough effort per penalty for larger repairs.)
class FlipPass {
public:
    using Cost = __uint128_t;

    uint64_t rounds = 0, calls = 0, solved = 0, refuted = 0, unknown = 0, gains = 0;
    uint64_t refused = 0;    // cheaper by the penalties, yet not accepted: must stay 0
    uint64_t cut_short = 0;  // calls that ran out of time before their effort was used

    // On such a formula a round takes too long.
    bool too_slow() const { return calls >= 8 && cut_short * 2 > calls; }
    // A whole round found nothing. Only another best solution can change that.
    template <typename CoordT>
    bool idle(const CoordT& coord) const { return dry_ && coord.ub == dry_at_; }

    template <typename CoordT, typename ExtractFn, typename AvoidedFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    uint64_t run(CaDiCaL::Solver& solver, CoordT& coord, int orig_vars,
                 const std::vector<std::pair<Cost, int>>& penalties, uint64_t& sat_calls,
                 double seconds, ExtractFn&& extract_model, AvoidedFn&& avoided,
                 StopFn&& stop, TermFactory&& make_term, OnImproveFn&& on_improve) {
        const auto start = std::chrono::steady_clock::now();
        auto left = [&]() {
            return seconds - std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        auto guide = [&]() {
            CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, orig_vars);
            CaDiCaL::GlassBox::force_model_phases(solver, coord.best_model, orig_vars);
        };
        uint64_t found = 0;
        guide();
        while (coord.has_model && !coord.optimal_by_bounds() && !stop() && left() > 0.02) {
            if (next_ == order_.size()) {
                if (!order_.empty() && coord.ub == began_at_) {
                    dry_ = true;
                    dry_at_ = coord.ub;
                }
                order_.clear();
                next_ = 0;
                if (idle(coord)) break;
                begin_round(solver, coord, penalties, avoided);
                if (order_.empty()) break;
            }
            const auto [weight, lit] = order_[next_];
            if (avoided(lit, coord.best_model)) {
                ++next_;
                continue;
            }
            const double remaining = left();
            auto term = make_term(std::min(kPatience, remaining));
            solver.connect_terminator(term.get());
            solver.assume(-lit);
            const uint64_t before = CaDiCaL::GlassBox::conflicts(solver);
            solver.limit("conflicts", kEffort);
            const int result = solver.solve();
            const bool hurried = result == 0 && CaDiCaL::GlassBox::conflicts(solver) - before < kEffort;
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
            ++sat_calls;
            ++calls;
            if (hurried && remaining < kPatience) break;  // out of time: the next turn repeats this call
            cut_short += hurried;
            ++next_;
            auto& failures = failures_[static_cast<size_t>(std::abs(lit))];
            if (result != 10) {
                ++(result == 20 ? refuted : unknown);
                failures += result == 20 ? 4 : 1;
                continue;
            }
            ++solved;
            const bool promising = cheaper(solver, coord, penalties, avoided);
            const bool better = promising && coord.try_model(extract_model(solver));
            refused += promising && !better && values_known_;
            if (better) {
                ++found;
                ++gains;
                failures = 0;
                on_improve();
                guide();
            } else {
                ++failures;
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(solver, orig_vars);
        if (coord.has_model) CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, orig_vars);
        CaDiCaL::GlassBox::forget_target_phases(solver);
        return found;
    }

private:
    static constexpr uint64_t kEffort = 1000;  // conflicts per penalty
    static constexpr double kPatience = 0.35;  // seconds per penalty

    // Most solutions are not better. Seeing that from the penalties alone saves completing them.
    template <typename CoordT, typename AvoidedFn>
    bool cheaper(const CaDiCaL::Solver& solver, const CoordT& coord,
                 const std::vector<std::pair<Cost, int>>& penalties, AvoidedFn& avoided) {
        if (!paid_known_ || paid_at_ != coord.ub) {
            paid_ = 0;
            for (const auto& [w, b] : penalties)
                if (!avoided(b, coord.best_model)) paid_ += w;
            paid_at_ = coord.ub;
            paid_known_ = true;
        }
        Cost cost = 0;
        values_known_ = false;
        for (const auto& [w, b] : penalties) {
            const int value = CaDiCaL::GlassBox::raw_value(solver, b);
            if (value == 0) return true;
            if (value > 0) cost += w;
        }
        values_known_ = true;
        return cost < paid_;
    }

    // Heavier penalties tend to come first, those that failed before tend to come last.
    template <typename CoordT, typename AvoidedFn>
    void begin_round(CaDiCaL::Solver& solver, const CoordT& coord,
                     const std::vector<std::pair<Cost, int>>& penalties, AvoidedFn& avoided) {
        size_t max_var = 0;
        for (const auto& p : penalties) max_var = std::max(max_var, static_cast<size_t>(std::abs(p.second)));
        failures_.resize(std::max(failures_.size(), max_var + 1));
        std::vector<std::pair<double, size_t>> keys;
        std::uniform_real_distribution<double> uniform(1e-12, 1.0);
        for (size_t i = 0; i < penalties.size(); ++i) {
            const auto& [w, b] = penalties[i];
            if (avoided(b, coord.best_model) || solver.fixed(b) > 0) continue;
            const double f = 1.0 + failures_[static_cast<size_t>(std::abs(b))];
            keys.emplace_back(-std::log(uniform(rng_)) * f / static_cast<double>(w), i);
        }
        std::sort(keys.begin(), keys.end());
        for (const auto& [key, i] : keys) order_.push_back(penalties[i]);
        began_at_ = coord.ub;
        dry_ = false;
        ++rounds;
    }

    std::vector<std::pair<Cost, int>> order_;
    std::vector<uint32_t> failures_;  // of a penalty, since it last led to a better solution
    std::mt19937_64 rng_{0xD1B54A32D192ED03ULL};
    size_t next_ = 0;
    Cost began_at_ = 0;
    Cost dry_at_ = 0;
    Cost paid_ = 0, paid_at_ = 0;  // penalties the best solution pays, and its cost
    bool paid_known_ = false;
    bool values_known_ = false;  // of the last solution
    bool dry_ = false;
};

}  // namespace glassmax_v3
