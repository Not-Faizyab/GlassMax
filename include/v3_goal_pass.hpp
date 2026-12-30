#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"

namespace glassmax_v3 {

// Goes through the penalties one by one and tries to rule each of them out for good, given
// everything decided before. A penalty that cannot be ruled out within a small effort is
// accepted, and the pass ends once the accepted cost reaches the best known cost. The order
// changes from pass to pass. A pass is much longer than one turn, so it continues where the
// previous turn stopped. (Bit-vector optimisation in the style of Mrs. Beaver, Nadel 2019.)
class GoalPass {
public:
    using Cost = __uint128_t;

    uint64_t passes = 0, finished = 0, calls = 0, met = 0, missed = 0, unknown = 0;
    uint64_t cut_short = 0;  // calls that ran out of time before their effort was used
    bool frugal = false;     // with few penalties: stop once two whole passes found nothing

    // On such a formula a pass gets nowhere.
    bool too_slow() const { return calls >= 4 && cut_short * 2 > calls; }

    // Another pass is only worth it after another best solution.
    template <typename CoordT>
    bool idle(const CoordT& coord) const { return frugal && dry_passes_ >= 2 && coord.ub == dry_at_; }

    template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    uint64_t run(CaDiCaL::Solver& solver, CoordT& coord, int orig_vars,
                 const std::vector<std::pair<Cost, int>>& penalties, uint64_t& sat_calls,
                 double seconds, ExtractFn&& extract_model, SatLitFn&& avoided,
                 StopFn&& stop, TermFactory&& make_term, OnImproveFn&& on_improve) {
        const auto start = std::chrono::steady_clock::now();
        auto left = [&]() {
            return seconds - std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        uint64_t gains = 0;
        // The search stays close to the solution of this pass, so most goals are met by a
        // small change. Saved phases alone drift away from it with every conflict.
        auto guide = [&]() {
            CaDiCaL::GlassBox::set_saved_model_phases(solver, model_, orig_vars);
            CaDiCaL::GlassBox::force_model_phases(solver, model_, orig_vars);
        };
        CaDiCaL::GlassBox::set_reuse_assumptions(solver, true);
        // Another search found something better. Start over from there: the goals it meets
        // come first, so little is lost.
        if (!weighted_ && !order_.empty() && coord.ub < left_at_) order_.clear();
        if (!order_.empty()) guide();
        while (coord.has_model && !coord.optimal_by_bounds() && !stop() && left() > 0.02) {
            if (order_.empty()) {
                if (idle(coord)) break;
                begin_pass(solver, penalties);
                if (order_.empty()) break;
                began_at_ = coord.ub;
                model_ = coord.best_model;
                guide();
            }
            // Penalties the current solution avoids need no solver call.
            while (next_ < order_.size() && avoided(order_[next_].second, model_)) decided_.push_back(-order_[next_++].second);
            if (next_ == order_.size() || accepted_ >= best_cost(coord, penalties, avoided)) {
                finished += next_ == order_.size();
                stuck_ = front_loaded_ && coord.ub == began_at_;
                end_pass(coord.ub);
                continue;
            }
            // Several goals at once after a success, fewer after a failure.
            size_t end = next_, open = 0;
            for (; end < order_.size() && open < step_; ++end) {
                if (order_[end].first != order_[next_].first) break;
                open += !avoided(order_[end].second, model_);
            }
            const int goal = -order_[next_].second;
            for (int lit : decided_) solver.assume(lit);
            for (size_t i = next_; i < end; ++i) solver.assume(-order_[i].second);
            // On a slow formula the effort is limited by time instead of conflicts.
            const double remaining = left();
            auto term = make_term(std::min(kPatience, remaining));
            solver.connect_terminator(term.get());
            CaDiCaL::GlassBox::set_torc_enabled(solver, true);
            const uint64_t before = CaDiCaL::GlassBox::conflicts(solver);
            solver.limit("conflicts", kEffort);
            const int result = solver.solve();
            const bool hurried = result == 0 && CaDiCaL::GlassBox::conflicts(solver) - before < kEffort;
            const bool gave_up = hurried && remaining < kPatience;
            cut_short += hurried && !gave_up;
            bool dead_end = result == 20;
            for (size_t i = next_; dead_end && i < end; ++i) dead_end = !solver.failed(-order_[i].second);
            solver.limit("conflicts", -1);
            CaDiCaL::GlassBox::set_torc_enabled(solver, false);
            solver.disconnect_terminator();
            ++sat_calls;
            ++calls;
            if (gave_up) break;  // out of time: the next turn repeats this call
            if (dead_end) {      // nothing better is left behind the earlier decisions
                end_pass(coord.ub);
                continue;
            }
            if (result != 10 && open > 1) {
                step_ = open / 2;
                continue;
            }
            if (result != 10) {
                ++(result == 20 ? missed : unknown);
                ++failures_[static_cast<size_t>(std::abs(goal))];
                accepted_ += order_[next_].first;
                decided_.push_back(-goal);
                ++next_;
                continue;
            }
            ++met;
            while (next_ < end) decided_.push_back(-order_[next_++].second);
            step_ = open * 2;
            model_ = extract_model(solver);
            if (coord.try_model(model_)) {
                CaDiCaL::GlassBox::update_torc_cons_from_solver(solver);
                ++gains;
                on_improve();
            }
            guide();
            if (front_loaded_)
                std::stable_partition(order_.begin() + static_cast<std::ptrdiff_t>(next_), order_.end(),
                                      [&](const auto& p) { return avoided(p.second, model_); });
        }
        CaDiCaL::GlassBox::set_reuse_assumptions(solver, false);
        CaDiCaL::GlassBox::clear_forced_phases(solver, orig_vars);
        // Other searches start from the best solution, not from where the pass is now.
        if (coord.has_model) CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, orig_vars);
        CaDiCaL::GlassBox::forget_target_phases(solver);
        left_at_ = coord.ub;
        return gains;
    }

private:
    static constexpr uint64_t kEffort = 1000;  // conflicts per penalty
    static constexpr double kPatience = 0.35;  // seconds per penalty

    template <typename CoordT, typename SatLitFn>
    Cost best_cost(const CoordT& coord, const std::vector<std::pair<Cost, int>>& penalties, SatLitFn& avoided) {
        if (best_known_ == coord.ub && best_passes_ == passes) return best_cost_;
        best_known_ = coord.ub;
        best_passes_ = passes;
        best_cost_ = 0;
        for (const auto& [w, b] : penalties)
            if (skipped_.empty() || !skipped_[static_cast<size_t>(std::abs(b))])
                if (!avoided(b, coord.best_model)) best_cost_ += w;
        return best_cost_;
    }

    void end_pass(Cost ub) {
        dry_passes_ = ub != began_at_ ? 0 : dry_passes_ && ub == dry_at_ ? dry_passes_ + 1 : 1;
        dry_at_ = ub;
        order_.clear();
    }

    void begin_pass(CaDiCaL::Solver& solver, const std::vector<std::pair<Cost, int>>& penalties) {
        if (base_.empty()) {
            base_ = penalties;
            std::stable_sort(base_.begin(), base_.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            weighted_ = !base_.empty() && base_.front().first != base_.back().first;
        } else if (passes % 4 == 0) {
            shuffle();
        } else {
            // Reverse penalties of equal weight.
            for (auto first = base_.begin(); first != base_.end();) {
                auto last = first;
                while (last != base_.end() && last->first == first->first) ++last;
                std::reverse(first, last);
                first = last;
            }
        }
        // Penalties that the solution avoids stay avoided, so every goal met is a gain. Only
        // when that leads nowhere does a pass move away from the solution.
        front_loaded_ = !weighted_ && !stuck_;
        stuck_ = false;
        int max_var = 0;
        for (const auto& [w, b] : base_) max_var = std::max(max_var, std::abs(b));
        skipped_.assign(static_cast<size_t>(max_var) + 1, 0);
        order_.clear();
        for (const auto& p : base_) {
            if (solver.fixed(p.second) == 0) order_.push_back(p);
            else skipped_[static_cast<size_t>(std::abs(p.second))] = 1;
        }
        failures_.resize(std::max(failures_.size(), static_cast<size_t>(max_var) + 1));
        if (front_loaded_)
            std::stable_sort(order_.begin(), order_.end(), [&](const auto& a, const auto& b) {
                return failures_[static_cast<size_t>(std::abs(a.second))] < failures_[static_cast<size_t>(std::abs(b.second))];
            });
        decided_.clear();
        next_ = 0;
        accepted_ = 0;
        ++passes;
    }

    // Random order in which heavier penalties tend to come first.
    void shuffle() {
        std::vector<std::pair<double, size_t>> keys(base_.size());
        std::uniform_real_distribution<double> uniform(1e-12, 1.0);
        for (size_t i = 0; i < base_.size(); ++i)
            keys[i] = {-std::log(uniform(rng_)) / static_cast<double>(base_[i].first), i};
        std::sort(keys.begin(), keys.end());
        std::vector<std::pair<Cost, int>> mixed;
        mixed.reserve(base_.size());
        for (const auto& [key, i] : keys) mixed.push_back(base_[i]);
        base_ = std::move(mixed);
    }

    std::vector<std::pair<Cost, int>> base_;   // order of this pass before any changes
    std::vector<std::pair<Cost, int>> order_;  // empty between passes
    std::vector<uint8_t> skipped_;             // fixed before the pass began
    std::vector<uint32_t> failures_;           // of a penalty, over all passes
    std::vector<int> decided_;                 // assumptions, in order
    std::vector<int8_t> model_;
    std::mt19937_64 rng_{0x9E3779B97F4A7C15ULL};
    size_t next_ = 0;
    size_t step_ = 1;
    Cost accepted_ = 0;
    Cost best_cost_ = 0;
    Cost best_known_ = 0;
    Cost left_at_ = 0;   // best cost at the end of the last turn
    Cost began_at_ = 0;  // best cost at the start of this pass
    Cost dry_at_ = 0;    // best cost when the last pass ended
    uint64_t dry_passes_ = 0;  // passes in a row that found nothing
    uint64_t best_passes_ = 0;
    bool weighted_ = false;
    bool front_loaded_ = false;
    bool stuck_ = false;  // the last such pass changed nothing
};

}  // namespace glassmax_v3
