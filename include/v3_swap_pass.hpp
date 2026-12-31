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

// Local search over the penalties, where the SAT solver works out every move. A move avoids
// one penalty the current solution pays and keeps those it avoids, except for a few that
// together cost no more than the move saves. So no move makes the solution worse. Where a
// move is impossible, the solver names avoided penalties that cannot all be kept, and the
// cheapest of them becomes one of the exceptions. The others are picked at random, mostly
// from earlier conflicts, because more freedom makes it easier to find a solution. Moves
// between solutions of equal cost lead away from where single changes no longer help, and a
// short memory keeps them from going back.
class SwapPass {
public:
    using Cost = __uint128_t;

    uint64_t moves = 0;      // attempts
    uint64_t calls = 0, better = 0, equal = 0, blocked = 0, unknown = 0;
    uint64_t refused = 0;    // cheaper by the penalties, yet not accepted: must stay 0
    uint64_t cut_short = 0;  // attempts that ran out of time before their effort was used

    // On such a formula a move takes too long.
    bool too_slow() const { return moves >= 8 && cut_short * 2 > moves; }
    // No penalty of this solution could be avoided. Only another best solution can change that.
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
        const size_t n = penalties.size();
        tabu_.resize(n, 0);
        failures_.resize(n, 0);
        hopeless_.resize(n, 0);
        given_up_.assign(n, 0);

        // Start from the best solution.
        auto from_best = [&]() {
            CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, orig_vars);
            CaDiCaL::GlassBox::force_model_phases(solver, coord.best_model, orig_vars);
            pays_.assign(n, 0);
            cost_ = 0;
            for (size_t i = 0; i < n; ++i) {
                if (avoided(penalties[i].second, coord.best_model)) continue;
                pays_[i] = 1;
                cost_ += penalties[i].first;
            }
            best_ = cost_;
            best_at_ = coord.ub;
            order_.clear();
        };
        uint64_t found = 0;
        bool moved = true;  // since the list was drawn up
        CaDiCaL::GlassBox::set_reuse_assumptions(solver, true);
        from_best();
        while (coord.has_model && !coord.optimal_by_bounds() && !stop() && left() > 0.02) {
            if (coord.ub != best_at_) from_best();
            if (order_.empty()) {
                // Most moves are easy or impossible. So the effort starts low and grows when a
                // whole round got nowhere.
                if (!moved && unknown > unknown_before_ && effort_ < kMostEffort) {
                    effort_ *= 4;
                    moved = true;
                }
                unknown_before_ = unknown;
                if (!moved && skipped_ == 0) {
                    dry_ = true;
                    dry_at_ = coord.ub;
                    break;
                }
                // Before giving up, also try what was only just changed.
                if (!moved) std::fill(tabu_.begin(), tabu_.end(), 0);
                line_up(penalties);
                if (order_.empty() && skipped_ > 0) {
                    std::fill(tabu_.begin(), tabu_.end(), 0);
                    line_up(penalties);
                }
                if (order_.empty()) {
                    dry_ = true;
                    dry_at_ = coord.ub;
                    break;
                }
                moved = false;
            }
            const size_t i = order_.back();
            order_.pop_back();
            if (!pays_[i] || hopeless_[i]) continue;
            const Result result = attempt(solver, penalties, i, std::min(patience(), left()), sat_calls, make_term);
            ++moves;
            if (result == Result::kLate) {
                if (left() < 0.02) break;
                ++cut_short;
            }
            if (result != Result::kSolved) {
                ++failures_[i];
                continue;
            }

            // What the solution found pays.
            next_.assign(n, 0);
            Cost cost = 0;
            bool known = true;
            for (size_t k = 0; k < n && known; ++k) {
                const int value = CaDiCaL::GlassBox::raw_value(solver, penalties[k].second);
                known = value != 0;
                next_[k] = value > 0;
                if (value > 0) cost += penalties[k].first;
            }
            std::vector<int8_t> model;
            if (!known) {
                model = extract_model(solver);
                cost = 0;
                for (size_t k = 0; k < n; ++k) {
                    next_[k] = !avoided(penalties[k].second, model);
                    if (next_[k]) cost += penalties[k].first;
                }
            }
            if (cost > cost_) {  // only where a penalty is counted twice
                ++failures_[i];
                continue;
            }
            CaDiCaL::GlassBox::hold_solution(solver, penalties, orig_vars);
            moved = true;
            failures_[i] = 0;
            const uint64_t memory = moves + 5 + rng_() % 10;
            for (size_t k = 0; k < n; ++k)
                if (pays_[k] != next_[k]) tabu_[k] = memory;
            pays_.swap(next_);
            const bool gain = cost < best_;
            cost_ = cost;
            if (!gain) {
                ++equal;
                continue;
            }
            if (model.empty()) model = extract_model(solver);
            if (coord.try_model(std::move(model))) {
                best_ = cost;
                best_at_ = coord.ub;
                ++found;
                ++better;
                on_improve();
            } else {
                ++refused;
                from_best();
            }
        }
        CaDiCaL::GlassBox::set_reuse_assumptions(solver, false);
        CaDiCaL::GlassBox::clear_forced_phases(solver, orig_vars);
        if (coord.has_model) CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, orig_vars);
        CaDiCaL::GlassBox::forget_target_phases(solver);
        return found;
    }

private:
    static constexpr int kMostEffort = 6400;   // conflicts per move
    static constexpr int kSteps = 100;         // solver calls per move
    static constexpr size_t kSample = 200;     // penalties considered as exceptions at random
    enum class Result { kSolved, kBlocked, kUnknown, kLate };

    // Seconds per move.
    double patience() const { return std::clamp(0.35 * effort_ / 1000.0, 0.35, 1.5); }

    template <typename TermFactory>
    Result attempt(CaDiCaL::Solver& solver, const std::vector<std::pair<Cost, int>>& penalties, size_t i,
                   double seconds, uint64_t& sat_calls, TermFactory& make_term) {
        const Cost saved = penalties[i].first;
        const int wanted = penalties[i].second;
        auto term = make_term(seconds);
        solver.connect_terminator(term.get());
        needed_.clear();
        Cost needed_cost = 0, spare_cost = 0;
        pick_spare(penalties, saved, spare_cost);
        Result outcome = Result::kUnknown;
        const uint64_t before = CaDiCaL::GlassBox::conflicts(solver);
        for (int step = 0; step < kSteps; ++step) {
            const uint64_t used = CaDiCaL::GlassBox::conflicts(solver) - before;
            if (used >= static_cast<uint64_t>(effort_)) break;
            for (size_t k = 0; k < penalties.size(); ++k)
                if (!pays_[k] && !given_up_[k]) solver.assume(-penalties[k].second);
            solver.assume(-wanted);
            solver.limit("conflicts", effort_ - static_cast<int>(used));
            const int result = solver.solve();
            ++sat_calls;
            ++calls;
            if (result == 10) {
                outcome = Result::kSolved;
                break;
            }
            if (result != 20) {
                if (CaDiCaL::GlassBox::conflicts(solver) - before < static_cast<uint64_t>(effort_)) outcome = Result::kLate;
                break;
            }
            // Give up the cheapest penalty of the conflict, but none that was only just avoided.
            size_t cheapest = penalties.size();
            bool any = false;
            uint64_t ties = 0;
            for (size_t k = 0; k < penalties.size(); ++k) {
                if (pays_[k] || given_up_[k] || !solver.failed(-penalties[k].second)) continue;
                any = true;
                if (tabu_[k] > moves) continue;
                recent_[recent_next_++ % recent_.size()] = k;
                if (cheapest == penalties.size() || penalties[k].first < penalties[cheapest].first) {
                    cheapest = k;
                    ties = 1;
                } else if (penalties[k].first == penalties[cheapest].first && rng_() % ++ties == 0) {
                    cheapest = k;
                }
            }
            outcome = Result::kBlocked;
            if (!any) hopeless_[i] = 1;  // it can never be avoided
            if (cheapest == penalties.size() || needed_cost + penalties[cheapest].first > saved) break;
            needed_cost += penalties[cheapest].first;
            given_up_[cheapest] = 1;
            needed_.push_back(cheapest);
            while (needed_cost + spare_cost > saved) {
                spare_cost -= penalties[spare_.back()].first;
                given_up_[spare_.back()] = 0;
                spare_.pop_back();
            }
            outcome = Result::kUnknown;
        }
        solver.limit("conflicts", -1);
        solver.disconnect_terminator();
        for (size_t k : needed_) given_up_[k] = 0;
        for (size_t k : spare_) given_up_[k] = 0;
        blocked += outcome == Result::kBlocked;
        unknown += outcome == Result::kUnknown || outcome == Result::kLate;
        return outcome;
    }

    // Exceptions the move can afford before any conflict asks for one.
    void pick_spare(const std::vector<std::pair<Cost, int>>& penalties, Cost most, Cost& cost) {
        spare_.clear();
        candidates_.clear();
        const size_t n = penalties.size();
        const size_t known = std::min<size_t>(recent_next_, recent_.size());
        for (size_t c = 0; c < known; ++c) candidates_.push_back(recent_[c]);
        for (size_t c = 0; c < std::min(n, kSample); ++c) candidates_.push_back(rng_() % n);
        std::shuffle(candidates_.begin(), candidates_.end(), rng_);
        for (size_t k : candidates_) {
            if (pays_[k] || given_up_[k] || tabu_[k] > moves || cost + penalties[k].first > most) continue;
            cost += penalties[k].first;
            given_up_[k] = 1;
            spare_.push_back(k);
        }
    }

    // Heavier penalties tend to come first, those that failed before tend to come last.
    void line_up(const std::vector<std::pair<Cost, int>>& penalties) {
        std::vector<std::pair<double, size_t>> keys;
        std::uniform_real_distribution<double> uniform(1e-12, 1.0);
        skipped_ = 0;
        for (size_t i = 0; i < penalties.size(); ++i) {
            if (!pays_[i] || hopeless_[i]) continue;
            if (tabu_[i] > moves) {
                ++skipped_;
                continue;
            }
            keys.emplace_back(-std::log(uniform(rng_)) * (1.0 + failures_[i]) / static_cast<double>(penalties[i].first), i);
        }
        std::sort(keys.begin(), keys.end());
        order_.clear();
        for (auto it = keys.rbegin(); it != keys.rend(); ++it) order_.push_back(it->second);
    }

    std::vector<size_t> order_;       // paid penalties still to try, the next one last
    std::vector<size_t> needed_;      // exceptions of this move that a conflict asked for
    std::vector<size_t> spare_;       // its other exceptions
    std::vector<size_t> recent_ = std::vector<size_t>(kSample);  // penalties of the latest conflicts
    std::vector<size_t> candidates_;
    size_t recent_next_ = 0;
    int effort_ = 100;                // conflicts per move at present
    uint64_t unknown_before_ = 0;
    std::vector<uint8_t> pays_, next_, given_up_, hopeless_;
    std::vector<uint64_t> tabu_;      // not to be changed back before this move
    std::vector<uint32_t> failures_;  // since the last success
    std::mt19937_64 rng_{0x9E3779B97F4A7C15ULL};
    Cost cost_ = 0, best_ = 0;        // penalties paid by the current and the best solution
    Cost best_at_ = 0;                // cost of the best solution when 'best_' was set
    Cost dry_at_ = 0;
    size_t skipped_ = 0;              // paid penalties left out of 'order_' for now
    bool dry_ = false;
};

}  // namespace glassmax_v3
