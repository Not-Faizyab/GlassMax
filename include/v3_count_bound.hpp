#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"

namespace glassmax_v3 {

// Keeps the number of true penalties at or below a limit without adding a single clause.
// A counter made of clauses costs up to (penalties x limit) of them, which chokes the SAT
// solver or does not fit at all. Here the solver only reports assignments, and reasons are
// built when conflict analysis asks for them.
//
// The limit may only go down. Everything learned under a limit then stays valid.
class CountBound : public CaDiCaL::ExternalPropagator {
public:
    CountBound() {
        are_reasons_forgettable = true;
        propagates_in_batches = true;
    }
    ~CountBound() override {
        if (solver_) solver_->disconnect_external_propagator();
    }
    CountBound(const CountBound&) = delete;
    CountBound& operator=(const CountBound&) = delete;

    // The penalties must be unassigned at the root and must not share variables.
    bool connect(CaDiCaL::Solver& solver, const std::vector<int>& penalties, uint64_t limit) {
        int max_var = 0;
        for (int lit : penalties) max_var = std::max(max_var, std::abs(lit));
        index_.assign(static_cast<size_t>(max_var) + 1, -1);
        for (size_t i = 0; i < penalties.size(); ++i) {
            int32_t& slot = index_[static_cast<size_t>(std::abs(penalties[i]))];
            if (slot >= 0) return false;
            slot = static_cast<int32_t>(i);
        }
        lits_ = penalties;
        value_.assign(lits_.size(), 0);
        limit_ = limit;
        // Reasons follow the order of the trail, so levels must not be reused out of order.
        CaDiCaL::GlassBox::set_chrono(solver, false);
        solver.connect_external_propagator(this);
        solver_ = &solver;
        for (int lit : lits_) solver.add_observed_var(std::abs(lit));
        return true;
    }

    bool active() const { return solver_ != nullptr; }
    size_t size() const { return lits_.size(); }
    uint64_t conflicts() const { return conflicts_; }
    uint64_t reasons() const { return reasons_; }

    void set_limit(uint64_t limit) {
        if (limit < limit_) limit_ = limit;
        scan_ = 0;
    }

    void notify_assignment(const std::vector<int>& lits) override {
        for (int lit : lits) {
            const int32_t found = index_of(lit);
            if (found < 0) continue;
            const size_t i = static_cast<size_t>(found);
            if (value_[i]) continue;
            const bool on = lit == lits_[i];
            value_[i] = on ? 1 : -1;
            trail_.push_back(static_cast<uint32_t>(i));
            if (on) true_.push_back(lit);
        }
    }

    void notify_new_decision_level() override { levels_.push_back(trail_.size()); }

    void notify_backtrack(size_t level) override {
        if (level < levels_.size()) {
            const size_t keep = levels_[level];
            levels_.resize(level);
            while (trail_.size() > keep) {
                const size_t i = trail_.back();
                if (value_[i] > 0) true_.pop_back();
                value_[i] = 0;
                trail_.pop_back();
            }
        }
        scan_ = 0;
        clause_.clear();
    }

    int cb_propagate() override {
        if (true_.size() != limit_) return 0;
        for (; scan_ < lits_.size(); ++scan_)
            if (!value_[scan_]) return -lits_[scan_++];
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated) override {
        if (!in_reason_) {
            in_reason_ = true;
            next_ = 0;
            ++reasons_;
            return propagated;
        }
        // The penalty was ruled out when exactly `limit_` others were true. They are
        // still the first ones on the trail.
        if (next_ < limit_) return -true_[next_++];
        in_reason_ = false;
        return 0;
    }

    bool cb_has_external_clause(bool& forgettable) override {
        forgettable = true;
        if (true_.size() <= limit_) return false;
        start_conflict(true_);
        return true;
    }

    int cb_add_external_clause_lit() override {
        if (next_ < clause_.size()) return clause_[next_++];
        clause_.clear();
        next_ = 0;
        return 0;
    }

    bool cb_check_found_model(const std::vector<int>& model) override {
        std::vector<int> on;
        for (int lit : model) {
            const int32_t i = index_of(lit);
            if (i >= 0 && lit == lits_[static_cast<size_t>(i)]) on.push_back(lit);
        }
        if (on.size() <= limit_) return true;
        start_conflict(on);
        return false;
    }

private:
    int32_t index_of(int lit) const {
        const size_t v = static_cast<size_t>(std::abs(lit));
        return v < index_.size() ? index_[v] : -1;
    }

    void start_conflict(const std::vector<int>& on) {
        ++conflicts_;
        clause_.clear();
        for (size_t i = 0; i <= limit_; ++i) clause_.push_back(-on[i]);
        next_ = 0;
    }

    CaDiCaL::Solver* solver_ = nullptr;
    std::vector<int> lits_;
    std::vector<int32_t> index_;  // variable -> position in lits_
    std::vector<int8_t> value_;
    std::vector<uint32_t> trail_;
    std::vector<int> true_;       // in trail order
    std::vector<size_t> levels_;
    std::vector<int> clause_;
    uint64_t limit_ = 0;
    size_t scan_ = 0;
    size_t next_ = 0;
    bool in_reason_ = false;
    uint64_t conflicts_ = 0;
    uint64_t reasons_ = 0;
};

}  // namespace glassmax_v3
