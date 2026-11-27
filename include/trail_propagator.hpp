#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "cadical.hpp"

namespace glassmax {

class TrailCostPropagator : public CaDiCaL::ExternalPropagator {
public:
    TrailCostPropagator(CaDiCaL::Solver& solver,
                        int max_var,
                        uint64_t base_scaled,
                        uint64_t budget_scaled,
                        const std::unordered_map<int, uint64_t>& active_w)
        : solver_(solver),
          max_var_(max_var),
          base_scaled_(base_scaled),
          budget_scaled_(budget_scaled),
          cur_cost_(base_scaled),
          var_val_(static_cast<size_t>(max_var) + 1, 0),
          lit_w_(static_cast<size_t>(max_var) * 2 + 4, 0) {
        is_lazy = false;
        are_reasons_forgettable = true;

        std::vector<uint8_t> observed(static_cast<size_t>(max_var_) + 1, 0);
        weighted_lits_.reserve(active_w.size());
        for (const auto& kv : active_w) {
            int lit = kv.first;
            uint64_t w = kv.second;
            int v = std::abs(lit);
            if (v <= 0 || v > max_var_ || w == 0) continue;
            lit_w_[lit_idx(lit)] += w;
            weighted_lits_.push_back({w, lit});
            if (!observed[v]) {
                observed[v] = 1;
                solver_.add_observed_var(v);
            }
        }
        std::sort(weighted_lits_.begin(), weighted_lits_.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    void set_budget(uint64_t new_budget_scaled) {
        budget_scaled_ = new_budget_scaled;
    }

    void notify_assignment(const std::vector<int>& lits) override {
        for (int lit : lits) {
            int v = std::abs(lit);
            if (v <= 0 || v > max_var_) continue;
            int8_t sgn = (lit > 0) ? 1 : -1;
            if (var_val_[v] == sgn) continue;
            var_val_[v] = sgn;
            trail_.push_back(lit);
            cur_cost_ += lit_w_[lit_idx(lit)];
        }
    }

    void notify_new_decision_level() override {
        level_starts_.push_back(trail_.size());
    }

    void notify_backtrack(size_t new_level) override {
        if (new_level < level_starts_.size()) {
            size_t target = level_starts_[new_level];
            while (trail_.size() > target) {
                int lit = trail_.back();
                trail_.pop_back();
                cur_cost_ -= lit_w_[lit_idx(lit)];
                var_val_[std::abs(lit)] = 0;
            }
            level_starts_.resize(new_level);
        }
        pending_clause_.clear();
        pending_idx_ = 0;
        reason_clause_.clear();
        reason_idx_ = 0;
        reason_lit_ = 0;
    }

    bool cb_check_found_model(const std::vector<int>& model) override {
        uint64_t total = base_scaled_;
        std::vector<std::pair<uint64_t, int>> active_true;
        for (int lit : model) {
            int v = std::abs(lit);
            if (v <= 0 || v > max_var_) continue;
            uint64_t w = lit_w_[lit_idx(lit)];
            if (w > 0) {
                total += w;
                active_true.push_back({w, lit});
            }
        }
        if (total <= budget_scaled_) return true;

        std::sort(active_true.begin(), active_true.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        pending_clause_.clear();
        uint64_t acc = base_scaled_;
        for (const auto& [w, lit] : active_true) {
            pending_clause_.push_back(-lit);
            acc += w;
            if (acc > budget_scaled_) break;
        }
        pending_clause_.push_back(0);
        pending_idx_ = 0;
        return false;
    }

    int cb_propagate() override {
        if (!pending_clause_.empty() || cur_cost_ > budget_scaled_) return 0;
        uint64_t slack = budget_scaled_ - cur_cost_;

        for (const auto& [w, b] : weighted_lits_) {
            if (w <= slack) break;  // sorted descending: no remaining literal can exceed slack
            int v = std::abs(b);
            if (var_val_[v] == 0) {
                // Propagate -b because setting b=true would exceed budget_scaled_
                std::vector<std::pair<uint64_t, int>> true_viol;
                for (int tlit : trail_) {
                    uint64_t tw = lit_w_[lit_idx(tlit)];
                    if (tw > 0) true_viol.push_back({tw, tlit});
                }
                std::sort(true_viol.begin(), true_viol.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

                reason_clause_.clear();
                reason_clause_.push_back(-b);
                uint64_t acc = base_scaled_ + w;
                for (const auto& [tw, tlit] : true_viol) {
                    if (acc > budget_scaled_) break;
                    reason_clause_.push_back(-tlit);
                    acc += tw;
                }
                reason_clause_.push_back(0);
                reason_idx_ = 0;
                reason_lit_ = -b;
                return -b;
            }
        }
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated_lit) override {
        if (propagated_lit != reason_lit_ || reason_idx_ >= reason_clause_.size()) {
            reason_clause_.clear();
            reason_idx_ = 0;
            reason_lit_ = 0;
            return 0;
        }
        int lit = reason_clause_[reason_idx_++];
        if (lit == 0) {
            reason_clause_.clear();
            reason_idx_ = 0;
            reason_lit_ = 0;
        }
        return lit;
    }

    bool cb_has_external_clause(bool& is_forgettable) override {
        if (!pending_clause_.empty()) {
            is_forgettable = true;
            return true;
        }
        if (cur_cost_ <= budget_scaled_) return false;

        std::vector<std::pair<uint64_t, int>> true_viol;
        for (int tlit : trail_) {
            uint64_t tw = lit_w_[lit_idx(tlit)];
            if (tw > 0) true_viol.push_back({tw, tlit});
        }
        std::sort(true_viol.begin(), true_viol.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        pending_clause_.clear();
        uint64_t acc = base_scaled_;
        for (const auto& [tw, tlit] : true_viol) {
            pending_clause_.push_back(-tlit);
            acc += tw;
            if (acc > budget_scaled_) break;
        }
        pending_clause_.push_back(0);
        pending_idx_ = 0;
        is_forgettable = true;
        return true;
    }

    int cb_add_external_clause_lit() override {
        if (pending_idx_ >= pending_clause_.size()) {
            pending_clause_.clear();
            pending_idx_ = 0;
            return 0;
        }
        int lit = pending_clause_[pending_idx_++];
        if (lit == 0) {
            pending_clause_.clear();
            pending_idx_ = 0;
        }
        return lit;
    }

private:
    size_t lit_idx(int lit) const {
        return static_cast<size_t>(std::abs(lit)) * 2 + (lit > 0 ? 1 : 0);
    }

    CaDiCaL::Solver& solver_;
    int max_var_;
    uint64_t base_scaled_;
    uint64_t budget_scaled_;
    uint64_t cur_cost_;

    std::vector<int8_t> var_val_;
    std::vector<uint64_t> lit_w_;
    std::vector<std::pair<uint64_t, int>> weighted_lits_;

    std::vector<int> trail_;
    std::vector<size_t> level_starts_;

    std::vector<int> pending_clause_;
    size_t pending_idx_ = 0;

    std::vector<int> reason_clause_;
    size_t reason_idx_ = 0;
    int reason_lit_ = 0;
};

}  // namespace glassmax
