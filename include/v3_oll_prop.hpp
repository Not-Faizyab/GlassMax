#pragma once

#ifndef CADICAL_PROP_V2
#define CADICAL_PROP_V2 1
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "totalizer.hpp"

namespace glassmax {

struct TotRef {
    size_t tot_id = 0;
    int bound_1idx = 0;
};

struct DualCore {
    std::vector<int> lits;  // All in init_obj (U-valid cores!)
    __uint128_t y = 0;      // Dual multiplier y_j >= 0
};

// Strict I5 range-checked Totalizer output wrapper
static inline int checked_tot_output(Totalizer& tot, CaDiCaL::Solver& s, int& next_var, int k) {
    if (k < 1 || k > tot.size()) {
        std::fprintf(stderr, "FATAL [I5]: Totalizer out-of-range output request k=%d size=%d\n", k, tot.size());
        std::exit(2);
    }
    return tot.get_output(s, next_var, k);
}

struct OllResidualBook {
    static bool preflight_tot_advance(
        int b,
        const CaDiCaL::Solver& dual_solver,
        int dual_next_var,
        const std::vector<Totalizer>& tots,
        const std::unordered_map<int, TotRef>& tot_owner,
        const std::unordered_map<int, __uint128_t>& active_w,
        const std::unordered_set<int>& hardened_lits,
        const std::unordered_set<int>& primal_fixed_obj,
        std::unordered_set<int>* batch_dests = nullptr) {
        if (hardened_lits.count(b) || dual_solver.fixed(b) == -1) return false;
        auto it = tot_owner.find(b);
        if (it == tot_owner.end()) {
            // Reduced-cost fixes constrain only the primal strict-improvement
            // search. A live original term remains chargeable in the dual.
            const auto weight = active_w.find(b);
            return weight != active_w.end() && weight->second != 0;
        }
        if (primal_fixed_obj.count(b)) return false;
        const size_t tid = it->second.tot_id;
        const int cur_b = it->second.bound_1idx;
        if (tid >= tots.size() || cur_b < 1 || cur_b > tots[tid].size()) return false;
        if (tots[tid].peek_output(cur_b) != b) return false;
        const int next_bound = cur_b + 1;
        if (next_bound > tots[tid].size()) return true;
        const int peek = tots[tid].peek_output(next_bound);
        if (peek != 0) {
            if (peek <= 0 || peek >= dual_next_var) return false;
            if (hardened_lits.count(peek) || primal_fixed_obj.count(peek) || dual_solver.fixed(peek) == -1) return false;
            auto it_n = tot_owner.find(peek);
            if (it_n != tot_owner.end()) {
                if (it_n->second.tot_id != tid || it_n->second.bound_1idx != next_bound) return false;
                auto ait = active_w.find(peek);
                if (ait == active_w.end() || ait->second == 0) return false;
            } else {
                if (active_w.count(peek)) return false;
            }
            if (batch_dests && !batch_dests->insert(peek).second) return false;
        }
        return true;
    }

    static bool advance_if_totalizer(
        int b,
        __uint128_t delta,
        CaDiCaL::Solver& dual_solver,
        int& dual_next_var,
        std::vector<Totalizer>& tots,
        std::unordered_map<int, TotRef>& tot_owner,
        std::unordered_map<int, __uint128_t>& active_w,
        const std::unordered_set<int>& hardened_lits,
        const std::unordered_set<int>& primal_fixed_obj) {
        auto it = tot_owner.find(b);
        if (it == tot_owner.end()) return true;
        const size_t tid = it->second.tot_id;
        const int cur_b = it->second.bound_1idx;
        if (tid >= tots.size() || cur_b < 1 || cur_b > tots[tid].size()) return false;
        if (tots[tid].peek_output(cur_b) != b) return false;
        const int next_bound = cur_b + 1;
        if (next_bound <= tots[tid].size()) {
            const int next_lit = checked_tot_output(tots[tid], dual_solver, dual_next_var, next_bound);
            if (next_lit <= 0 || next_lit >= dual_next_var) return false;
            if (tots[tid].peek_output(next_bound) != next_lit) return false;
            if (hardened_lits.count(next_lit) || primal_fixed_obj.count(next_lit) || dual_solver.fixed(next_lit) == -1) {
                return false;
            }
            auto it_n = tot_owner.find(next_lit);
            if (it_n != tot_owner.end()) {
                if (it_n->second.tot_id != tid || it_n->second.bound_1idx != next_bound) return false;
                auto ait = active_w.find(next_lit);
                if (ait == active_w.end() || ait->second == 0) return false;
                ait->second += delta;
            } else {
                if (active_w.count(next_lit)) return false;
                active_w[next_lit] = delta;
                tot_owner[next_lit] = {tid, next_bound};
            }
        }
        return true;
    }
};

// Core-Boosted, Multi-Reason-Safe, O(1)-Incremental Native Bound Propagator for primal_solver
class NativeBoundPropagator : public CaDiCaL::ExternalPropagator {
public:
    struct ObjEntry {
        __uint128_t w;
        __uint128_t res_w;
        int lit;
    };

    std::vector<ObjEntry> obj;        // Sorted descending by original weight w
    std::vector<int32_t> var_idx;     // Flat O(1) lookup: abs(lit) -> index in obj (-1 if unobserved)
    std::vector<int8_t> val_state;    // 0=unassigned, +1=penalty true, -1=penalty false
    std::vector<std::vector<uint32_t>> lit_cores;

    struct CoreState {
        __uint128_t y = 0;
        uint32_t true_cnt = 0;
    };
    std::vector<CoreState> cores;
    std::vector<uint32_t> tmp_core_cnt;
    std::vector<uint32_t> tmp_core_gen;
    uint32_t cur_gen = 1;

    std::vector<DualCore> staged_dcores;
    bool has_staged_dcores = false;
    uint64_t core_sync_count = 0;

    __uint128_t dual_lb_sum = 0;
    __uint128_t raw_trail_cost = 0;
    __uint128_t res_trail_cost = 0;
    __uint128_t core_extra_lb = 0;
    __uint128_t budget = (~static_cast<__uint128_t>(0)) >> 2;

    std::vector<std::pair<uint32_t, int8_t>> trail;
    std::vector<size_t> level_starts;

    std::unordered_map<int, std::vector<int>> reason_map;
    std::unordered_map<int, size_t> reason_cursor;
    std::vector<int> in_flight_props;
    int props_this_level = 0;
    size_t scan_cursor = 0;

    std::vector<int> pending_clause;
    size_t pending_cursor = 0;
    bool has_pending_clause = false;

    void init(CaDiCaL::Solver& s, const std::vector<std::pair<__uint128_t, int>>& init_obj_desc) {
        // Disable chronological backtracking so trail levels stay strictly monotonic (reason_map safety!)
        CaDiCaL::GlassBox::set_chrono(s, false);
        int max_v = 0;
        obj.reserve(init_obj_desc.size());
        for (const auto& [w, lit] : init_obj_desc) {
            obj.push_back({w, w, lit});
            max_v = std::max(max_v, std::abs(lit));
        }
        std::sort(obj.begin(), obj.end(), [](const ObjEntry& a, const ObjEntry& b) {
            if (a.w != b.w) return a.w > b.w;
            return a.lit < b.lit;
        });
        var_idx.assign(static_cast<size_t>(max_v) + 1, -1);
        for (uint32_t i = 0; i < obj.size(); ++i) {
            var_idx[std::abs(obj[i].lit)] = static_cast<int32_t>(i);
        }
        val_state.assign(obj.size(), 0);
        lit_cores.assign(obj.size(), {});
        s.connect_external_propagator(this);
        for (const auto& e : obj) {
            s.add_observed_var(std::abs(e.lit));
        }
    }

    inline int32_t lookup_idx(int lit) const {
        int v = std::abs(lit);
        return (v > 0 && static_cast<size_t>(v) < var_idx.size()) ? var_idx[v] : -1;
    }

    void tighten_budget(__uint128_t new_K) {
        if (new_K < budget) {
            budget = new_K;
            has_pending_clause = false;
            pending_clause.clear();
            pending_cursor = 0;
        }
    }

    void apply_staged_cores() {
        if (!has_staged_dcores || !level_starts.empty()) return;
        has_staged_dcores = false;
        ++core_sync_count;
        cores.clear();
        for (auto& lc : lit_cores) lc.clear();
        for (auto& e : obj) e.res_w = e.w;
        dual_lb_sum = 0;

        has_pending_clause = false;
        pending_clause.clear();
        pending_cursor = 0;
        scan_cursor = 0;
        for (const auto& dc : staged_dcores) {
            if (dc.y == 0 || dc.lits.empty()) continue;
            std::vector<uint32_t> idxs;
            idxs.reserve(dc.lits.size());
            bool all_ok = true;
            for (int b : dc.lits) {
                int32_t idx = lookup_idx(b);
                if (idx < 0 || obj[idx].lit != b) { all_ok = false; break; }
                idxs.push_back(static_cast<uint32_t>(idx));
            }
            if (!all_ok || idxs.empty()) continue;
            std::sort(idxs.begin(), idxs.end());
            idxs.erase(std::unique(idxs.begin(), idxs.end()), idxs.end());
            __uint128_t ok_y = dc.y;
            for (uint32_t idx : idxs) {
                if (obj[idx].res_w < ok_y) ok_y = obj[idx].res_w;
            }
            if (ok_y == 0) continue;
            uint32_t cid = static_cast<uint32_t>(cores.size());
            cores.push_back({ok_y, 0U});
            dual_lb_sum += static_cast<__uint128_t>(ok_y);
            for (uint32_t idx : idxs) {
                obj[idx].res_w -= ok_y;
                lit_cores[idx].push_back(cid);
            }
        }
        tmp_core_cnt.assign(cores.size(), 0U);
        tmp_core_gen.assign(cores.size(), 0U);

        raw_trail_cost = 0;
        res_trail_cost = 0;
        core_extra_lb = 0;
        for (const auto& [idx, sgn] : trail) {
            if (sgn == 1) {
                raw_trail_cost += obj[idx].w;
                res_trail_cost += obj[idx].res_w;
                for (uint32_t cid : lit_cores[idx]) {
                    if (++cores[cid].true_cnt >= 2U) core_extra_lb += cores[cid].y;
                }
            }
        }
    }

    // Stage dual cores; apply immediately if at level 0, else automatically on next notify_backtrack(0)!
    void sync_dual_cores(const std::vector<DualCore>& dcores) {
        staged_dcores = dcores;
        has_staged_dcores = true;
        if (level_starts.empty()) apply_staged_cores();
    }

    inline __uint128_t current_lb() const {
        return dual_lb_sum + res_trail_cost + core_extra_lb;
    }

    void assign_one(int lit) {
        int32_t idx = lookup_idx(lit);
        if (idx < 0 || val_state[idx] != 0) return;
        int8_t sgn = (lit == obj[idx].lit) ? 1 : -1;
        val_state[idx] = sgn;
        trail.push_back({static_cast<uint32_t>(idx), sgn});
        if (sgn == 1) {
            raw_trail_cost += obj[idx].w;
            res_trail_cost += obj[idx].res_w;
            for (uint32_t cid : lit_cores[idx]) {
                if (++cores[cid].true_cnt >= 2U) core_extra_lb += cores[cid].y;
            }
        }
    }

#if CADICAL_PROP_V2
    void notify_assignment(const std::vector<int>& lits) override {
        for (int lit : lits) assign_one(lit);
    }
#else
    void notify_assignment(int lit, bool /*is_fixed*/) override {
        assign_one(lit);
    }
#endif

    void notify_new_decision_level() override {
        level_starts.push_back(trail.size());
        props_this_level = 0;
    }

    void notify_backtrack(size_t new_level) override {
        if (new_level < level_starts.size()) {
            size_t target = level_starts[new_level];
            level_starts.resize(new_level);
            while (trail.size() > target) {
                auto [idx, sgn] = trail.back();
                trail.pop_back();
                val_state[idx] = 0;
                if (sgn == 1) {
                    raw_trail_cost -= obj[idx].w;
                    res_trail_cost -= obj[idx].res_w;
                    for (uint32_t cid : lit_cores[idx]) {
                        if (cores[cid].true_cnt >= 2U) core_extra_lb -= cores[cid].y;
                        --cores[cid].true_cnt;
                    }
                } else {
                    int plit = -obj[idx].lit;
                    reason_map.erase(plit);
                    reason_cursor.erase(plit);
                }
            }
        }
        for (int plit : in_flight_props) {
            int32_t idx = lookup_idx(plit);
            if (idx < 0 || val_state[idx] == 0) {
                reason_map.erase(plit);
                reason_cursor.erase(plit);
            }
        }
        in_flight_props.clear();
        props_this_level = 0;
        has_pending_clause = false;
        pending_clause.clear();
        pending_cursor = 0;
        if (new_level == 0 && has_staged_dcores) {
            apply_staged_cores();
        }
    }

    // Build minimal sound subset S of true trail literals (plus optional seed_idx) whose LB exceeds budget!
    void fill_minimal_explanation(int32_t seed_idx, std::vector<int>& out_lits) {
        out_lits.clear();
        if (seed_idx >= 0) out_lits.push_back(-obj[seed_idx].lit);

        std::vector<uint32_t> trues;
        trues.reserve(trail.size());
        for (const auto& [tidx, sgn] : trail) {
            if (sgn == 1) trues.push_back(tidx);
        }
        // Sort ascending by idx == descending by original weight w
        std::sort(trues.begin(), trues.end());

        if (cores.empty()) {
            __uint128_t acc = (seed_idx >= 0) ? static_cast<__uint128_t>(obj[seed_idx].w) : 0;
            for (uint32_t tidx : trues) {
                out_lits.push_back(-obj[tidx].lit);
                acc += obj[tidx].w;
                if (acc > budget) break;
            }
            return;
        }

        if (++cur_gen == 0) {
            std::fill(tmp_core_gen.begin(), tmp_core_gen.end(), 0U);
            cur_gen = 1;
        }
        __uint128_t acc = dual_lb_sum;
        auto add_idx = [&](uint32_t idx) {
            acc += obj[idx].res_w;
            for (uint32_t cid : lit_cores[idx]) {
                if (tmp_core_gen[cid] != cur_gen) {
                    tmp_core_gen[cid] = cur_gen;
                    tmp_core_cnt[cid] = 1U;
                } else {
                    if (++tmp_core_cnt[cid] >= 2U) acc += cores[cid].y;
                }
            }
        };
        if (seed_idx >= 0) add_idx(static_cast<uint32_t>(seed_idx));
        for (uint32_t tidx : trues) {
            out_lits.push_back(-obj[tidx].lit);
            add_idx(tidx);
            if (acc > budget) break;
        }
    }

    bool cb_check_found_model(const std::vector<int>& model) override {
        __uint128_t cost = 0;
        std::vector<uint32_t> true_idxs;
        for (int lit : model) {
            int32_t idx = lookup_idx(lit);
            if (idx >= 0 && lit == obj[idx].lit) {
                cost += obj[idx].w;
                true_idxs.push_back(static_cast<uint32_t>(idx));
            }
        }
        if (cost <= budget) return true;
        std::sort(true_idxs.begin(), true_idxs.end());
        pending_clause.clear();
        __uint128_t acc = 0;
        for (uint32_t idx : true_idxs) {
            pending_clause.push_back(-obj[idx].lit);
            acc += obj[idx].w;
            if (acc > budget) break;
        }
        pending_cursor = 0;
        has_pending_clause = true;
        return false;
    }

#if CADICAL_PROP_V2
    bool cb_has_external_clause(bool& is_forgettable) override {
        is_forgettable = false;
        if (!has_pending_clause && current_lb() > budget) {
            build_trail_conflict();
        }
        return has_pending_clause;
    }
#else
    bool cb_has_external_clause() override {
        if (!has_pending_clause && current_lb() > budget) {
            build_trail_conflict();
        }
        return has_pending_clause;
    }
#endif

    void build_trail_conflict() {
        fill_minimal_explanation(-1, pending_clause);
        pending_cursor = 0;
        has_pending_clause = true;
    }

    int cb_add_external_clause_lit() override {
        if (!has_pending_clause || pending_cursor >= pending_clause.size()) {
            has_pending_clause = false;
            pending_cursor = 0;
            return 0;
        }
        return pending_clause[pending_cursor++];
    }

    int cb_propagate() override {
        if (has_pending_clause) return 0;
        __uint128_t lb = current_lb();
        if (lb > budget) {
            build_trail_conflict();
            return 0;
        }
        if (props_this_level >= 192 || obj.empty()) return 0;

        __uint128_t slack = budget - lb;
        if (static_cast<__uint128_t>(obj[0].w) <= slack) return 0;

        const size_t N = obj.size();
        const size_t max_scan = std::min<size_t>(N, 2048);
        size_t start = (slack == 0 && N > 2048) ? (scan_cursor % N) : 0;

        for (size_t step = 0; step < max_scan; ++step) {
            size_t i = (start + step < N) ? (start + step) : (start + step - N);
            if (static_cast<__uint128_t>(obj[i].w) <= slack) {
                if (start == 0) break;
                continue;
            }
            if (val_state[i] != 0) continue;

            __uint128_t delta = obj[i].res_w;
            for (uint32_t cid : lit_cores[i]) {
                if (cores[cid].true_cnt >= 1U) delta += cores[cid].y;
            }
            if (delta > slack) {
                int prop_lit = -obj[i].lit;
                if (reason_map.count(prop_lit)) continue;
                auto& rvec = reason_map[prop_lit];
                fill_minimal_explanation(static_cast<int32_t>(i), rvec);
                reason_cursor[prop_lit] = 0;
                in_flight_props.push_back(prop_lit);
                ++props_this_level;
                scan_cursor = (i + 1) % N;
                return prop_lit;
            }
        }
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated_lit) override {
        auto it = reason_map.find(propagated_lit);
        if (it == reason_map.end()) {
            std::fprintf(stderr, "FATAL [NativeProp]: missing reason clause for lit=%d\n", propagated_lit);
            std::exit(2);
        }
        size_t& cur = reason_cursor[propagated_lit];
        if (cur >= it->second.size()) {
            cur = 0;
            return 0;
        }
        return it->second[cur++];
    }
};

}  // namespace glassmax
