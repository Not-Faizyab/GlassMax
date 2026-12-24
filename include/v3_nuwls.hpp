#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "wcnf.hpp"

namespace glassmax_v3 {

// ============================================================================
// NuWLSEngine v4 (NuWLS / NuWeighting — Chu, Cai & Luo AAAI 2023):
//   - Hard-priority decimation init (with clean fallback to incumbent model)
//   - Exact linear mean-normalized soft weights (s_real_w / avg_sw), no distortion
//   - Partial MaxSAT O(1) uniform soft scaling (s_mult * base_s_score):
//       h_w[hard] = 1.0, s_mult = 0.0 (weighted) / 1.0 (unweighted)
//       On local optima: unsat_h += h_inc, and when unsat_h.empty(),
//       s_mult = soft_inc_ratio * (s_mult + 1.0) preserving exact obj ratios
//   - Goodvar = {v : unit_fixed[v] == 0 && tot_score(v) > 0} + BMS (k=11 W / 48 UW)
//   - On-demand 2-level hard+soft subscore (make2 - break2) + age tie-breaking
//   - NuWeighting UCB clause bandit over sampled unsat soft clauses
//   - Batched verification for giant formulas (>400k hards) & near-feasible capture
//   - 100% SIGTERM-safe & zero-desync guaranteed
// ============================================================================
struct NuWLSEngine {
    const glassmax::WCNF& wcnf;
    uint64_t w_gcd = 1;
    bool (*stop_fn)() = nullptr;

    int n = 0;
    size_t nh_raw = 0;
    size_t ns_raw = 0;
    bool is_weighted = false;
    enum class BuildState {
        UNBUILT = 0,
        BUILT,
        REFUSED_BUDGET,
        REFUSED_EMPTY,
        INTERRUPTED
    };
    bool built = false;
    bool ready = false;
    BuildState build_state = BuildState::UNBUILT;
    bool state_init = false;

    uint32_t nh = 0;
    uint32_t ns = 0;
    std::vector<uint32_t> h_cl_off, s_cl_off;
    std::vector<int32_t> h_cl_lits, s_cl_lits;
    std::vector<uint64_t> s_real_w;
    std::vector<double> tuned_soft_w;
    std::vector<int> soft_vars;

    std::vector<uint32_t> h_pos_off, h_neg_off, s_pos_off, s_neg_off;
    std::vector<uint32_t> h_pos_cl, h_neg_cl, s_pos_cl, s_neg_cl;
    std::vector<int8_t> unit_fixed;

    // Persistent dynamic local search state
    std::vector<int8_t> val;
    std::vector<int32_t> h_sat, s_sat;
    std::vector<int32_t> h_xor, s_xor;
    std::vector<double> h_w;
    std::vector<double> s_w_np;     // Used only when nh == 0 (non-partial)
    std::vector<double> h_score;
    std::vector<double> base_s_score;
    double s_mult = 0.0;
    double max_s_w_np = 1.0;
    std::vector<uint64_t> last_flip;

    std::vector<uint32_t> unsat_h, unsat_s;
    std::vector<int32_t> pos_h, pos_s;

    std::vector<int32_t> good_vars;
    std::vector<int32_t> pos_good;

    // NuWeighting UCB clause bandit state for unsat_s selection
    std::vector<double> cl_score;
    std::vector<uint32_t> cl_sel_times;
    uint32_t local_times = 0;
    static constexpr int BACKWARD_STEP = 54;
    uint32_t sel_hist[BACKWARD_STEP]{};
    __uint128_t pre_unsat_cost = 0;

    __uint128_t cur_cost = 0;
    uint64_t total_flips = 0;
    uint64_t move_flips_total = 0;
    uint64_t sync_flips_total = 0;
    uint64_t import_flips_total = 0;
    uint64_t last_call_moves = 0;
    uint64_t last_call_syncs = 0;
    bool bandit_discontinuity = false;
    const char* exit_reason = "idle";
    unsigned near_hard = 0;
    bool has_last_seen_ub = false;
    __uint128_t last_seen_ub = 0;
    bool last_call_infeas_stall = false;
    bool did_decim_diversify = false;
    uint32_t consec_no_imp_calls = 0;
    uint32_t shadow_consec_no_imp = 0;
    bool pending_restart_disagree = false;
    bool pending_disagree_from_polish = false;

    struct DiversificationStats {
        uint64_t pending = 0, redundant = 0;
        uint64_t ties = 0, overrides = 0, evaluations = 0, occurrences = 0;
        uint64_t wall = 0, futile = 0, patience = 0, stalled = 0;
        uint64_t calls = 0, productive_calls = 0, later_calls = 0, later_productive_calls = 0;
        uint64_t restarts = 0, productive_restarts = 0, blocked_restarts = 0;
        uint64_t restart_recovered = 0, restart_syncs = 0;
        uint64_t restart_changed = 0, restart_sampled = 0;
        uint64_t incumbent_changed = 0, incumbent_sampled = 0, incumbent_pairs = 0;
        uint64_t repeated_soft_samples = 0;
        double later_seconds = 0.0, restart_seconds = 0.0, repair_seconds = 0.0;
        // Stage 0 diagnostic counters (zero behavioral effect)
        uint64_t move_flips = 0, sync_flips = 0, import_flips = 0;
        uint64_t cross_handoff_ucb = 0;
        double decimation_sec = 0.0, sync_sec = 0.0, flush_sec = 0.0;
        uint64_t restart_disagreements = 0;
        uint64_t restart_disagree_polish = 0;
        uint64_t restart_disagree_full = 0;
        uint64_t restart_disagree_consumed = 0;
        uint64_t restart_disagree_deferred_sync = 0;
        uint64_t restart_disagree_blocked = 0;
        uint64_t restart_disagree_same_decision = 0;
        uint64_t polish_calls = 0, polish_productive = 0;
    };
    DiversificationStats* diversification_stats = nullptr;

    // Best near-feasible assignment for SLS-to-CDCL micro-repair handoff
    bool has_near_feas = false;
    __uint128_t near_feas_cost = 0;
    std::vector<int8_t> near_feas_model;

    struct EliteEntry {
        __uint128_t cost;
        std::vector<int8_t> model;
    };
    std::vector<EliteEntry> elite_pool;
    std::mt19937_64 rng{20272101ULL};

    NuWLSEngine(const glassmax::WCNF& w, uint64_t gcd, bool (*sfn)() = nullptr)
        : wcnf(w), w_gcd(gcd ? gcd : 1), stop_fn(sfn) {
        n = wcnf.orig_vars;
        nh_raw = wcnf.num_hard();
        ns_raw = wcnf.num_soft();
        for (size_t i = 0; i < ns_raw; ++i) {
            if (wcnf.soft_weights[i] / w_gcd != 1) { is_weighted = true; break; }
        }
    }

    inline bool stopped() const {
        return stop_fn != nullptr && stop_fn();
    }

    bool can_build() const {
        if (n <= 0 || ns_raw == 0) return false;
        const size_t hl = wcnf.hard_lits.size();
        const size_t sl = wcnf.soft_lits.size();
        if (hl + sl > 2000000000ULL) return false;  // Positions are 32-bit numbers.
        const __uint128_t est_bytes =
            static_cast<__uint128_t>(hl + sl) * 8ULL +               // The clauses and where each literal occurs.
            static_cast<__uint128_t>(nh_raw + ns_raw) * 32ULL +
            static_cast<__uint128_t>(n) * 96ULL;
        const __uint128_t est_mb128 = ((est_bytes + ((1ULL << 20) - 1ULL)) >> 20) + 16ULL;
        const size_t est_mb = (est_mb128 > static_cast<__uint128_t>(std::numeric_limits<size_t>::max()))
                                  ? std::numeric_limits<size_t>::max()
                                  : static_cast<size_t>(est_mb128);
        if (glassmax::rss_budget_ok(est_mb)) return true;
        // On large formulas this search finds most of the improvements. It may take more
        // of a small machine than other structures, but not enough to end the run.
        const size_t rss = glassmax::current_rss_mb();
        size_t total_mb = 0, avail_mb = 0;
        glassmax::system_ram_mb(total_mb, avail_mb, rss);
        return total_mb > 0 && rss + est_mb < total_mb * 7 / 10 && est_mb + 1024 < avail_mb;
    }

    bool is_ready() const {
        return built && build_state == BuildState::BUILT && ready && ns > 0;
    }

    bool open_with_softs = false;  // How the very first assignment is made.

    // Give the memory back. The search cannot be used afterwards.
    void release() {
        reset_partial_build();
        for (auto* v : {&h_sat, &s_sat, &h_xor, &s_xor, &pos_h, &pos_s, &good_vars, &pos_good}) std::vector<int32_t>().swap(*v);
        for (auto* v : {&h_w, &s_w_np, &h_score, &base_s_score, &cl_score}) std::vector<double>().swap(*v);
        for (auto* v : {&unsat_h, &unsat_s, &cl_sel_times}) std::vector<uint32_t>().swap(*v);
        std::vector<uint64_t>().swap(last_flip);
        state_init = false;
        built = true;
        build_state = BuildState::REFUSED_BUDGET;
    }

    bool eligible() const {
        if (n <= 0 || ns_raw == 0) return false;
        if (built) return is_ready();
        return can_build();
    }

    inline double tot_score(int v) const {
        return h_score[v] + ((nh > 0) ? (s_mult * base_s_score[v]) : base_s_score[v]);
    }

    void record_elite(__uint128_t cost, const std::vector<int8_t>& m) {
        if (static_cast<int>(m.size()) <= n) return;
        for (const auto& e : elite_pool) {
            if (e.cost == cost) {
                int diff = 0;
                int stride = std::max(1, n / 256);
                for (int v = 1; v <= n; v += stride) {
                    if (e.model[v] != m[v]) ++diff;
                }
                if (diff < 2) return;
            }
        }
        elite_pool.push_back({cost, m});
        std::sort(elite_pool.begin(), elite_pool.end(),
                  [](const EliteEntry& a, const EliteEntry& b) { return a.cost < b.cost; });
        if (elite_pool.size() > 6) elite_pool.pop_back();
    }

    void reset_partial_build() {
        ready = false;
        nh = 0;
        ns = 0;
        std::vector<uint32_t>().swap(h_cl_off);
        std::vector<uint32_t>().swap(s_cl_off);
        std::vector<int32_t>().swap(h_cl_lits);
        std::vector<int32_t>().swap(s_cl_lits);
        std::vector<uint64_t>().swap(s_real_w);
        std::vector<double>().swap(tuned_soft_w);
        std::vector<int>().swap(soft_vars);
        std::vector<uint32_t>().swap(h_pos_off);
        std::vector<uint32_t>().swap(h_neg_off);
        std::vector<uint32_t>().swap(s_pos_off);
        std::vector<uint32_t>().swap(s_neg_off);
        std::vector<uint32_t>().swap(h_pos_cl);
        std::vector<uint32_t>().swap(h_neg_cl);
        std::vector<uint32_t>().swap(s_pos_cl);
        std::vector<uint32_t>().swap(s_neg_cl);
        std::vector<int8_t>().swap(unit_fixed);
    }

    void ensure_built() {
        if (built) return;
        ready = false;
        if (!can_build()) {
            built = true;
            build_state = (n <= 0 || ns_raw == 0) ? BuildState::REFUSED_EMPTY : BuildState::REFUSED_BUDGET;
            return;
        }
        built = true;
        build_state = BuildState::UNBUILT;

        unit_fixed.assign(static_cast<size_t>(n) + 1, 0);
        std::vector<int8_t> seen(static_cast<size_t>(n) + 1, 0);
        std::vector<int32_t> tmp;
        tmp.reserve(64);

        std::vector<uint32_t> hp_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> hn_cnt(static_cast<size_t>(n) + 1, 0);
        h_cl_off.reserve(nh_raw + 1);
        h_cl_lits.reserve(wcnf.hard_lits.size());
        h_cl_off.push_back(0);

        for (size_t i = 0; i < nh_raw; ++i) {
            if ((i & 4095U) == 0 && stopped()) {
                build_state = BuildState::INTERRUPTED;
                reset_partial_build();
                return;
            }
            bool taut = false;
            tmp.clear();
            uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            for (uint64_t idx = beg; idx < end; ++idx) {
                int l = wcnf.hard_lits[idx];
                int v = std::abs(l);
                if (v <= 0 || v > n) continue;
                int8_t sgn = (l > 0) ? 1 : -1;
                if (seen[v] == -sgn) { taut = true; break; }
                if (seen[v] == 0) { seen[v] = sgn; tmp.push_back(l); }
            }
            for (int l : tmp) seen[std::abs(l)] = 0;
            if (taut || tmp.empty()) continue;
            if (tmp.size() == 1) {
                int l = tmp[0];
                unit_fixed[std::abs(l)] = (l > 0) ? 1 : -1;
            }
            for (int l : tmp) {
                h_cl_lits.push_back(l);
                if (l > 0) ++hp_cnt[l]; else ++hn_cnt[-l];
            }
            h_cl_off.push_back(static_cast<uint32_t>(h_cl_lits.size()));
        }
        nh = static_cast<uint32_t>(h_cl_off.size() - 1);

        std::vector<uint32_t> sp_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> sn_cnt(static_cast<size_t>(n) + 1, 0);
        s_cl_off.reserve(ns_raw + 1);
        s_real_w.reserve(ns_raw);
        s_cl_off.push_back(0);

        uint64_t min_sw = std::numeric_limits<uint64_t>::max();
        uint64_t max_sw = 0;
        long double sum_sw = 0.0L;
        std::vector<uint8_t> in_sv(static_cast<size_t>(n) + 1, 0);

        for (size_t i = 0; i < ns_raw; ++i) {
            if ((i & 4095U) == 0 && stopped()) {
                build_state = BuildState::INTERRUPTED;
                reset_partial_build();
                return;
            }
            const uint64_t sw_orig = wcnf.soft_weights[i];
            if (sw_orig == 0) continue;
            bool taut = false;
            tmp.clear();
            const uint64_t sbeg = wcnf.soft_offsets[i], send = wcnf.soft_offsets[i + 1];
            for (uint64_t idx = sbeg; idx < send; ++idx) {
                int l = wcnf.soft_lits[idx];
                int v = std::abs(l);
                if (v <= 0 || v > n) continue;
                int8_t sgn = (l > 0) ? 1 : -1;
                if (seen[v] == -sgn) { taut = true; break; }
                if (seen[v] == 0) { seen[v] = sgn; tmp.push_back(l); }
            }
            for (int l : tmp) seen[std::abs(l)] = 0;
            if (taut || tmp.empty()) continue;

            for (int l : tmp) {
                s_cl_lits.push_back(l);
                int v = std::abs(l);
                if (l > 0) ++sp_cnt[v]; else ++sn_cnt[v];
                if (!in_sv[v]) { in_sv[v] = 1; soft_vars.push_back(v); }
            }
            s_cl_off.push_back(static_cast<uint32_t>(s_cl_lits.size()));
            s_real_w.push_back(sw_orig);
            uint64_t sw = std::max<uint64_t>(1ULL, sw_orig / w_gcd);
            if (sw < min_sw) min_sw = sw;
            if (sw > max_sw) max_sw = sw;
            sum_sw += static_cast<long double>(sw);
        }
        ns = static_cast<uint32_t>(s_cl_off.size() - 1);
        if (ns == 0) {
            build_state = BuildState::REFUSED_EMPTY;
            reset_partial_build();
            return;
        }
        if (max_sw <= min_sw && max_sw <= 1) is_weighted = false;

        tuned_soft_w.resize(ns, 1.0);
        double avg_sw = static_cast<double>(sum_sw / static_cast<long double>(ns));
        if (avg_sw <= 0.0) avg_sw = 1.0;
        for (uint32_t ci = 0; ci < ns; ++ci) {
            uint64_t sw = std::max<uint64_t>(1ULL, s_real_w[ci] / w_gcd);
            tuned_soft_w[ci] = is_weighted ? (static_cast<double>(sw) / avg_sw) : 1.0;
        }

        auto build_csr = [&](const std::vector<uint32_t>& cnt, std::vector<uint32_t>& off, std::vector<uint32_t>& arr) {
            off.resize(static_cast<size_t>(n) + 2, 0);
            for (int v = 1; v <= n; ++v) off[v + 1] = off[v] + cnt[v];
            arr.resize(off[n + 1], 0);
        };
        build_csr(hp_cnt, h_pos_off, h_pos_cl);
        build_csr(hn_cnt, h_neg_off, h_neg_cl);
        build_csr(sp_cnt, s_pos_off, s_pos_cl);
        build_csr(sn_cnt, s_neg_off, s_neg_cl);

        std::vector<uint32_t> hp_f = h_pos_off, hn_f = h_neg_off;
        for (uint32_t ci = 0; ci < nh; ++ci) {
            if ((ci & 4095U) == 0 && stopped()) {
                build_state = BuildState::INTERRUPTED;
                reset_partial_build();
                return;
            }
            for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                int l = h_cl_lits[idx];
                if (l > 0) h_pos_cl[hp_f[l]++] = ci;
                else h_neg_cl[hn_f[-l]++] = ci;
            }
        }
        std::vector<uint32_t> sp_f = s_pos_off, sn_f = s_neg_off;
        for (uint32_t ci = 0; ci < ns; ++ci) {
            if ((ci & 4095U) == 0 && stopped()) {
                build_state = BuildState::INTERRUPTED;
                reset_partial_build();
                return;
            }
            for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                int l = s_cl_lits[idx];
                if (l > 0) s_pos_cl[sp_f[l]++] = ci;
                else s_neg_cl[sn_f[-l]++] = ci;
            }
        }

        val.assign(static_cast<size_t>(n) + 1, 0);
        h_sat.assign(nh, 0);
        s_sat.assign(ns, 0);
        h_xor.assign(nh, 0);
        s_xor.assign(ns, 0);
        h_w.assign(nh, 1.0);
        s_mult = (nh > 0 && is_weighted) ? 0.0 : 1.0;
        if (nh == 0) {
            s_w_np.assign(ns, 1.0);
            max_s_w_np = 1.0;
            for (uint32_t ci = 0; ci < ns; ++ci) {
                s_w_np[ci] = is_weighted ? std::clamp(tuned_soft_w[ci], 0.05, 64.0) : 1.0;
                if (s_w_np[ci] > max_s_w_np) max_s_w_np = s_w_np[ci];
            }
        }
        h_score.assign(static_cast<size_t>(n) + 1, 0.0);
        base_s_score.assign(static_cast<size_t>(n) + 1, 0.0);
        last_flip.assign(static_cast<size_t>(n) + 1, 0);
        pos_h.assign(nh, -1);
        pos_s.assign(ns, -1);
        pos_good.assign(static_cast<size_t>(n) + 1, -1);
        cl_score.assign(ns, 1.0);
        cl_sel_times.assign(ns, 0);
        build_state = BuildState::BUILT;
        ready = true;
    }

    void import_fixed_lit(int lit) {
        if (!ready) return;
        int v = std::abs(lit);
        if (v <= 0 || v > n) return;
        int8_t sgn = (lit > 0) ? 1 : -1;
        if (unit_fixed[v] != 0) return;
        unit_fixed[v] = sgn;
        if (state_init) {
            int8_t want = (sgn > 0) ? 1 : 0;
            if (val[v] != want) {
                flip_var_exact(v);
                ++import_flips_total;
                if (diversification_stats) ++diversification_stats->import_flips;
            }
            sync_good(v);
        }
    }

    inline void add_unsat_h(uint32_t ci) {
        if (pos_h[ci] < 0) {
            pos_h[ci] = static_cast<int32_t>(unsat_h.size());
            unsat_h.push_back(ci);
        }
    }
    inline void del_unsat_h(uint32_t ci) {
        int32_t p = pos_h[ci];
        if (p >= 0) {
            uint32_t last = unsat_h.back();
            unsat_h[p] = last;
            pos_h[last] = p;
            unsat_h.pop_back();
            pos_h[ci] = -1;
        }
    }
    inline void add_unsat_s(uint32_t ci) {
        if (pos_s[ci] < 0) {
            pos_s[ci] = static_cast<int32_t>(unsat_s.size());
            unsat_s.push_back(ci);
        }
    }
    inline void del_unsat_s(uint32_t ci) {
        int32_t p = pos_s[ci];
        if (p >= 0) {
            uint32_t last = unsat_s.back();
            unsat_s[p] = last;
            pos_s[last] = p;
            unsat_s.pop_back();
            pos_s[ci] = -1;
        }
    }

    inline void sync_good(int v) {
        if (v <= 0 || v > n) return;
        bool is_g = (unit_fixed[v] == 0) && (tot_score(v) > 1e-9);
        int32_t pg = pos_good[v];
        if (is_g && pg < 0) {
            pos_good[v] = static_cast<int32_t>(good_vars.size());
            good_vars.push_back(v);
        } else if (!is_g && pg >= 0) {
            int32_t last = good_vars.back();
            good_vars[pg] = last;
            pos_good[last] = pg;
            good_vars.pop_back();
            pos_good[v] = -1;
        }
    }

    bool prefer_tied(int v, int current, bool& cached, double& best_sub) const {
        const bool older = last_flip[v] < last_flip[current];
        if (diversification_stats) ++diversification_stats->ties;
        if (!cached) {
            best_sub = compute_subscore(current);
            cached = true;
        }
        const double sub = compute_subscore(v);
        const bool better = sub > best_sub + 1e-12 || (std::abs(sub - best_sub) <= 1e-12 && older);
        if (diversification_stats && better != older) ++diversification_stats->overrides;
        if (better) best_sub = sub;
        return better;
    }

    // Exact on-demand 2-level hard+soft subscore (make2 - break2) for tie-breaking
    double compute_subscore(int v) const {
        uint32_t h_deg = (h_pos_off[v + 1] - h_pos_off[v]) + (h_neg_off[v + 1] - h_neg_off[v]);
        uint32_t s_deg = (s_pos_off[v + 1] - s_pos_off[v]) + (s_neg_off[v + 1] - s_neg_off[v]);
        if (diversification_stats) ++diversification_stats->evaluations;
        if (h_deg + s_deg > 48U) return 0.0;
        if (diversification_stats) diversification_stats->occurrences += h_deg + s_deg;
        double sub = 0.0;
        if (h_deg > 0) {
            if (val[v] == 1) {
                for (uint32_t k = h_pos_off[v]; k < h_pos_off[v + 1]; ++k)
                    if (h_sat[h_pos_cl[k]] == 2) sub -= h_w[h_pos_cl[k]];
                for (uint32_t k = h_neg_off[v]; k < h_neg_off[v + 1]; ++k)
                    if (h_sat[h_neg_cl[k]] == 1) sub += h_w[h_neg_cl[k]];
            } else {
                for (uint32_t k = h_neg_off[v]; k < h_neg_off[v + 1]; ++k)
                    if (h_sat[h_neg_cl[k]] == 2) sub -= h_w[h_neg_cl[k]];
                for (uint32_t k = h_pos_off[v]; k < h_pos_off[v + 1]; ++k)
                    if (h_sat[h_pos_cl[k]] == 1) sub += h_w[h_pos_cl[k]];
            }
        }
        double mult = (nh > 0) ? s_mult : 1.0;
        if (s_deg > 0 && mult > 0.0) {
            double s_sub = 0.0;
            const auto& swv = (nh > 0) ? tuned_soft_w : s_w_np;
            if (val[v] == 1) {
                for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k)
                    if (s_sat[s_pos_cl[k]] == 2) s_sub -= swv[s_pos_cl[k]];
                for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k)
                    if (s_sat[s_neg_cl[k]] == 1) s_sub += swv[s_neg_cl[k]];
            } else {
                for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k)
                    if (s_sat[s_neg_cl[k]] == 2) s_sub -= swv[s_neg_cl[k]];
                for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k)
                    if (s_sat[s_pos_cl[k]] == 1) s_sub += swv[s_pos_cl[k]];
            }
            sub += mult * s_sub;
        }
        return sub;
    }

    void flip_var_exact(int v) {
        int8_t old_v = val[v];
        val[v] = 1 - old_v;
        ++total_flips;
        last_flip[v] = total_flips;

        // 1. Hard clauses gaining a TRUE literal
        {
            const uint32_t b = (old_v == 0) ? h_pos_off[v] : h_neg_off[v];
            const uint32_t e = (old_v == 0) ? h_pos_off[v + 1] : h_neg_off[v + 1];
            const auto& arr = (old_v == 0) ? h_pos_cl : h_neg_cl;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t old_s = h_sat[ci];
                h_sat[ci] = old_s + 1;
                h_xor[ci] ^= v;
                double w = h_w[ci];
                if (old_s == 0) {
                    del_unsat_h(ci);
                    for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(h_cl_lits[idx]);
                        if (u != v) { h_score[u] -= w; sync_good(u); }
                    }
                    h_score[v] -= 2.0 * w;
                } else if (old_s == 1) {
                    int sole = h_xor[ci] ^ v;
                    if (sole > 0 && sole <= n) { h_score[sole] += w; sync_good(sole); }
                }
            }
        }

        // 2. Hard clauses losing a TRUE literal
        {
            const uint32_t b = (old_v == 1) ? h_pos_off[v] : h_neg_off[v];
            const uint32_t e = (old_v == 1) ? h_pos_off[v + 1] : h_neg_off[v + 1];
            const auto& arr = (old_v == 1) ? h_pos_cl : h_neg_cl;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t new_s = --h_sat[ci];
                h_xor[ci] ^= v;
                double w = h_w[ci];
                if (new_s == 0) {
                    add_unsat_h(ci);
                    for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(h_cl_lits[idx]);
                        if (u != v) { h_score[u] += w; sync_good(u); }
                    }
                    h_score[v] += 2.0 * w;
                } else if (new_s == 1) {
                    int sole = h_xor[ci];
                    if (sole > 0 && sole <= n) { h_score[sole] -= w; sync_good(sole); }
                }
            }
        }

        // 3. Soft clauses gaining a TRUE literal
        {
            const uint32_t b = (old_v == 0) ? s_pos_off[v] : s_neg_off[v];
            const uint32_t e = (old_v == 0) ? s_pos_off[v + 1] : s_neg_off[v + 1];
            const auto& arr = (old_v == 0) ? s_pos_cl : s_neg_cl;
            const auto& swv = (nh > 0) ? tuned_soft_w : s_w_np;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t old_s = s_sat[ci];
                s_sat[ci] = old_s + 1;
                s_xor[ci] ^= v;
                double w = swv[ci];
                if (old_s == 0) {
                    del_unsat_s(ci);
                    cur_cost -= s_real_w[ci];
                    for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(s_cl_lits[idx]);
                        if (u != v) { base_s_score[u] -= w; sync_good(u); }
                    }
                    base_s_score[v] -= 2.0 * w;
                } else if (old_s == 1) {
                    int sole = s_xor[ci] ^ v;
                    if (sole > 0 && sole <= n) { base_s_score[sole] += w; sync_good(sole); }
                }
            }
        }

        // 4. Soft clauses losing a TRUE literal
        {
            const uint32_t b = (old_v == 1) ? s_pos_off[v] : s_neg_off[v];
            const uint32_t e = (old_v == 1) ? s_pos_off[v + 1] : s_neg_off[v + 1];
            const auto& arr = (old_v == 1) ? s_pos_cl : s_neg_cl;
            const auto& swv = (nh > 0) ? tuned_soft_w : s_w_np;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t new_s = --s_sat[ci];
                s_xor[ci] ^= v;
                double w = swv[ci];
                if (new_s == 0) {
                    add_unsat_s(ci);
                    cur_cost += s_real_w[ci];
                    for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(s_cl_lits[idx]);
                        if (u != v) { base_s_score[u] += w; sync_good(u); }
                    }
                    base_s_score[v] += 2.0 * w;
                } else if (new_s == 1) {
                    int sole = s_xor[ci];
                    if (sole > 0 && sole <= n) { base_s_score[sole] -= w; sync_good(sole); }
                }
            }
        }

        sync_good(v);
    }

    void rebuild_eval_keeping_weights() {
        state_init = false;
        std::fill(h_score.begin(), h_score.end(), 0.0);
        std::fill(base_s_score.begin(), base_s_score.end(), 0.0);
        std::fill(pos_h.begin(), pos_h.end(), -1);
        std::fill(pos_s.begin(), pos_s.end(), -1);
        std::fill(pos_good.begin(), pos_good.end(), -1);
        unsat_h.clear();
        unsat_s.clear();
        good_vars.clear();
        cur_cost = wcnf.base_cost;

        for (uint32_t ci = 0; ci < nh; ++ci) {
            if ((ci & 16383U) == 0 && stopped()) return;
            int32_t scnt = 0, sxor = 0;
            uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
                int l = h_cl_lits[idx];
                int v = std::abs(l);
                if ((l > 0) ? (val[v] == 1) : (val[v] == 0)) { ++scnt; sxor ^= v; }
            }
            h_sat[ci] = scnt;
            h_xor[ci] = sxor;
            double w = h_w[ci];
            if (scnt == 0) {
                add_unsat_h(ci);
                for (uint32_t idx = beg; idx < end; ++idx) h_score[std::abs(h_cl_lits[idx])] += w;
            } else if (scnt == 1 && sxor > 0 && sxor <= n) {
                h_score[sxor] -= w;
            }
        }

        const auto& swv = (nh > 0) ? tuned_soft_w : s_w_np;
        for (uint32_t ci = 0; ci < ns; ++ci) {
            if ((ci & 16383U) == 0 && stopped()) return;
            int32_t scnt = 0, sxor = 0;
            uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
                int l = s_cl_lits[idx];
                int v = std::abs(l);
                if ((l > 0) ? (val[v] == 1) : (val[v] == 0)) { ++scnt; sxor ^= v; }
            }
            s_sat[ci] = scnt;
            s_xor[ci] = sxor;
            double w = swv[ci];
            if (scnt == 0) {
                add_unsat_s(ci);
                cur_cost += s_real_w[ci];
                for (uint32_t idx = beg; idx < end; ++idx) base_s_score[std::abs(s_cl_lits[idx])] += w;
            } else if (scnt == 1 && sxor > 0 && sxor <= n) {
                base_s_score[sxor] -= w;
            }
        }

        for (int v = 1; v <= n; ++v) sync_good(v);
        state_init = true;
    }

    // NuWLS Hard-Unit Decimation Initialization
    // With 'follow_softs', open variables take the value their soft unit clauses want, heavy
    // ones first. Hard clauses still decide wherever they leave no choice.
    void decimation_fill(const std::vector<uint8_t>* keep_mask = nullptr, bool follow_softs = false) {
        if (!ready) return;
        std::vector<int8_t> dval(static_cast<size_t>(n) + 1, -1);
        std::vector<uint32_t> h_rem(nh, 0);
        std::vector<uint8_t> h_done(nh, 0);
        std::vector<int> h_unit_q;
        h_unit_q.reserve(1024);

        for (uint32_t ci = 0; ci < nh; ++ci) {
            if ((ci & 8191U) == 0 && stopped()) return;
            uint32_t len = h_cl_off[ci + 1] - h_cl_off[ci];
            h_rem[ci] = len;
            if (len == 1U) h_unit_q.push_back(h_cl_lits[h_cl_off[ci]]);
        }

        auto assign_var = [&](int v, int8_t bit) {
            if (v <= 0 || v > n || dval[v] != -1) return;
            dval[v] = bit;
            const uint32_t sb = (bit == 1) ? h_pos_off[v] : h_neg_off[v];
            const uint32_t se = (bit == 1) ? h_pos_off[v + 1] : h_neg_off[v + 1];
            const auto& sarr = (bit == 1) ? h_pos_cl : h_neg_cl;
            for (uint32_t k = sb; k < se; ++k) h_done[sarr[k]] = 1;

            const uint32_t fb = (bit == 0) ? h_pos_off[v] : h_neg_off[v];
            const uint32_t fe = (bit == 0) ? h_pos_off[v + 1] : h_neg_off[v + 1];
            const auto& farr = (bit == 0) ? h_pos_cl : h_neg_cl;
            for (uint32_t k = fb; k < fe; ++k) {
                uint32_t ci = farr[k];
                if (h_done[ci]) continue;
                if (h_rem[ci] > 0 && --h_rem[ci] == 1) {
                    for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                        int l = h_cl_lits[idx];
                        if (dval[std::abs(l)] == -1) { h_unit_q.push_back(l); break; }
                    }
                }
            }
        };

        for (int v = 1; v <= n; ++v) {
            if (unit_fixed[v] != 0) assign_var(v, (unit_fixed[v] > 0) ? 1 : 0);
            else if (keep_mask && (*keep_mask)[v]) assign_var(v, val[v]);
        }

        std::vector<int> unass;
        unass.reserve(n);
        for (int v = 1; v <= n; ++v) if (dval[v] == -1) unass.push_back(v);
        std::shuffle(unass.begin(), unass.end(), rng);
        std::vector<double> wish;
        if (follow_softs) {
            wish.assign(static_cast<size_t>(n) + 1, 0.0);
            for (uint32_t ci = 0; ci < ns; ++ci) {
                if (s_cl_off[ci + 1] - s_cl_off[ci] != 1U) continue;
                const int l = s_cl_lits[s_cl_off[ci]];
                wish[std::abs(l)] += (l > 0) ? tuned_soft_w[ci] : -tuned_soft_w[ci];
            }
            std::stable_sort(unass.begin(), unass.end(), [&](int a, int b) { return std::abs(wish[a]) > std::abs(wish[b]); });
        }
        size_t u_ptr = 0, hq = 0;
        uint64_t ops = 0;

        while (u_ptr < unass.size()) {
            if ((++ops & 4095U) == 0 && stopped()) break;
            bool acted = false;
            while (hq < h_unit_q.size()) {
                int l = h_unit_q[hq++];
                int v = std::abs(l);
                if (v > 0 && v <= n && dval[v] == -1) {
                    assign_var(v, (l > 0) ? 1 : 0);
                    acted = true;
                    break;
                }
            }
            if (acted) continue;
            while (u_ptr < unass.size() && dval[unass[u_ptr]] != -1) ++u_ptr;
            if (u_ptr >= unass.size()) break;
            int v = unass[u_ptr++];
            const int8_t coin = static_cast<int8_t>(rng() & 1ULL);
            assign_var(v, wish.empty() || wish[v] == 0.0 ? coin : static_cast<int8_t>(wish[v] > 0.0));
        }
        if (stopped()) return;

        for (int v = 1; v <= n; ++v) val[v] = (dval[v] >= 0) ? dval[v] : 0;
        rebuild_eval_keeping_weights();
        if (local_times > 0) bandit_discontinuity = true;
    }

    void sync_model_delta(const std::vector<int8_t>& target_m) {
        if (!state_init || static_cast<int>(target_m.size()) <= n) return;
        const auto sync_t0 = diversification_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<int> diffs;
        diffs.reserve(256);
        int lim = std::max(64, n / 12);
        bool too_many = false;
        for (int v = 1; v <= n; ++v) {
            int8_t want = (unit_fixed[v] != 0) ? (unit_fixed[v] > 0 ? 1 : 0) : target_m[v];
            if (val[v] != want) {
                if (static_cast<int>(diffs.size()) < lim) diffs.push_back(v);
                else { too_many = true; break; }
            }
        }
        if (!too_many) {
            for (int v : diffs) {
                flip_var_exact(v);
                ++sync_flips_total;
                if (diversification_stats) ++diversification_stats->sync_flips;
            }
            if (local_times > 0 && !diffs.empty()) bandit_discontinuity = true;
            if (diversification_stats) {
                diversification_stats->sync_sec += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - sync_t0).count();
            }
            return;
        }
        val = target_m;
        for (int v = 1; v <= n; ++v)
            if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
        if (s_mult > 50.0) {
            std::fill(h_w.begin(), h_w.end(), 1.0);
            s_mult = (nh > 0 && is_weighted) ? 0.0 : 1.0;
        }
        rebuild_eval_keeping_weights();
        if (local_times > 0) bandit_discontinuity = true;
        if (diversification_stats) {
            diversification_stats->sync_sec += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - sync_t0).count();
        }
    }

    struct InitialSearchStats {
        bool seeded = false;
        bool seed_rejected = false;
        bool initially_feasible = false;
        bool decimation_improved = false;
        bool delayed_sync = false;
        uint64_t feasible_flips = 0;
        uint64_t weight_update_opportunities = 0;
        uint64_t weight_extra_updates = 0;
        uint64_t weight_skipped_updates = 0;
        uint64_t soft_weight_updates = 0;
        double soft_weight_refresh_seconds = 0.0;
    };

    bool compatible_model(const std::vector<int8_t>& model) const {
        if (!ready || model.size() <= static_cast<size_t>(n)) return false;
        for (int v = 1; v <= n; ++v) {
            const int8_t bit = model[v];
            if ((bit != 0 && bit != 1) ||
                (unit_fixed[v] != 0 && bit != (unit_fixed[v] > 0))) return false;
            if ((v & 16383) == 0 && stopped()) return false;
        }
        return !stopped();
    }

    bool seed_from_incumbent(const std::vector<int8_t>& model, __uint128_t cost) {
        if (state_init || !compatible_model(model)) return false;
        std::copy_n(model.begin(), static_cast<size_t>(n) + 1, val.begin());
        rebuild_eval_keeping_weights();
        if (state_init && unsat_h.empty() && cur_cost == cost) return true;
        // An interrupted or inconsistent rebuild must never be searched as initialized.
        state_init = false;
        return false;
    }

    template <typename CoordT>
    uint64_t search(CoordT& coord, uint64_t max_flips, double safety_wall_sec, bool polish_only,
                    double futility_sec = 0.0, double patience_sec = 0.0,
                    bool incumbent_first = false, InitialSearchStats* initial_stats = nullptr) {
        exit_reason = "setup";
        ensure_built();
        if (!ready || stopped()) return 0;

        auto t0 = std::chrono::steady_clock::now();
        auto elapsed_s = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        auto* diag = (!polish_only && nh > 0 && !is_weighted) ? diversification_stats : nullptr;
        auto* shadow_diag = (nh > 0 && !is_weighted) ? diversification_stats : nullptr;
        const bool later_call = state_init;
        const bool can_diversify = !polish_only && consec_no_imp_calls >= 1 && !last_call_infeas_stall && nh > 0;
        const uint64_t moves_start = move_flips_total;
        const uint64_t syncs_start = sync_flips_total;
        last_call_moves = 0;
        last_call_syncs = 0;
        if (shadow_diag && !polish_only && pending_restart_disagree) {
            pending_restart_disagree = false;
            if (!state_init) {
                ++shadow_diag->restart_disagree_same_decision;
            } else if (coord.has_model && (!has_last_seen_ub || coord.ub < last_seen_ub)) {
                ++shadow_diag->restart_disagree_deferred_sync;
            } else if (can_diversify && !did_decim_diversify) {
                ++shadow_diag->restart_disagree_consumed;
            } else if (did_decim_diversify || last_call_infeas_stall) {
                ++shadow_diag->restart_disagree_blocked;
            } else {
                ++shadow_diag->restart_disagree_same_decision;
            }
        }
        using AssignmentSample = std::array<int8_t, 256>;
        // Evenly spaced variable IDs keep the diagnostic bounded on large formulas.
        const int sample_size = std::min(n, 256);
        auto sample_var = [&](int i) {
            return 1 + static_cast<int>(static_cast<int64_t>(i) * n / sample_size);
        };
        auto sample_assignment = [&](const std::vector<int8_t>& model) {
            AssignmentSample sample{};
            for (int i = 0; i < sample_size; ++i) sample[i] = model[sample_var(i)];
            return sample;
        };
        auto add_sample_distance = [&](const AssignmentSample& sample, const std::vector<int8_t>& model,
                                       uint64_t& changed, uint64_t& sampled) {
            for (int i = 0; i < sample_size; ++i) {
                int v = sample_var(i);
                if (unit_fixed[v] != 0) continue;
                ++sampled;
                changed += sample[i] != model[v];
            }
        };
        auto sample_soft_violations = [&](const std::vector<int8_t>& model) {
            std::array<uint64_t, 2> result{};
            const uint32_t count = std::min(ns, 128U);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t ci = static_cast<uint32_t>(static_cast<uint64_t>(i) * ns / count);
                bool sat = false;
                for (uint32_t j = s_cl_off[ci]; j < s_cl_off[ci + 1]; ++j) {
                    int l = s_cl_lits[j];
                    if ((l > 0) == (model[std::abs(l)] != 0)) { sat = true; break; }
                }
                if (!sat) result[i / 64] |= uint64_t{1} << (i % 64);
            }
            return result;
        };
        const bool sample_incumbent = diag && later_call && coord.has_model &&
                                      coord.best_model.size() > static_cast<size_t>(n);
        AssignmentSample incumbent_at_entry;
        std::array<uint64_t, 2> soft_at_entry;
        if (sample_incumbent) {
            incumbent_at_entry = sample_assignment(coord.best_model);
            soft_at_entry = sample_soft_violations(coord.best_model);
        }
        bool restarted = false;
        bool watch_repair = false;
        double restart_finished = 0.0;
        uint64_t flips_start = total_flips;
        last_call_infeas_stall = false;
        const __uint128_t NO_UB = glassmax::WCNF::MAX_TOTAL_COST + 1U;
        __uint128_t entry_ub = coord.has_model ? coord.ub : NO_UB;
        __uint128_t best_in_call = entry_ub;
        double last_imp_t = 0.0;
        auto rand01 = [&]() -> double {
            return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        };

        if (coord.has_model) record_elite(coord.ub, coord.best_model);

        bool need_sync_later = false;
        bool seeded = false;
        if (!state_init) {
            if (!polish_only && nh > 0) {
                const bool try_seed = incumbent_first && coord.has_model;
                seeded = try_seed && seed_from_incumbent(coord.best_model, coord.ub);
                if (!seeded) {
                    if (stopped()) return 0;
                    decimation_fill(nullptr, open_with_softs);
                    if (!state_init || stopped()) return 0;
                    if (unsat_h.empty() && coord.try_model(val)) {
                        record_elite(coord.ub, coord.best_model);
                        if (initial_stats) initial_stats->decimation_improved = true;
                    }
                    if (coord.has_model && static_cast<int>(coord.best_model.size()) > n &&
                        (!unsat_h.empty() || cur_cost >= coord.ub)) need_sync_later = true;
                }
                if (initial_stats) {
                    initial_stats->seeded = seeded;
                    initial_stats->seed_rejected = try_seed && !seeded;
                    initial_stats->initially_feasible = unsat_h.empty();
                }
            } else if (coord.has_model && static_cast<int>(coord.best_model.size()) > n) {
                val = coord.best_model;
                for (int v = 1; v <= n; ++v)
                    if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                rebuild_eval_keeping_weights();
            } else {
                decimation_fill(nullptr);
            }
            if (!state_init || stopped()) return 0;
            if (coord.has_model) { has_last_seen_ub = true; last_seen_ub = coord.ub; }
        } else if (coord.has_model && (!has_last_seen_ub || coord.ub < last_seen_ub)) {
            sync_model_delta(coord.best_model);
            has_last_seen_ub = true;
            last_seen_ub = coord.ub;
        } else if (can_diversify && !did_decim_diversify) {
            const auto before_restart = diag ? sample_assignment(val) : AssignmentSample{};
            const double restart_started = diag ? elapsed_s() : 0.0;
            did_decim_diversify = true;
            std::fill(h_w.begin(), h_w.end(), 1.0);
            s_mult = is_weighted ? 0.0 : 1.0;
            std::vector<uint8_t> keep_mask;
            if (elite_pool.size() >= 2U) {
                keep_mask.assign(static_cast<size_t>(n) + 1ULL, 0U);
                size_t k_el = std::min<size_t>(elite_pool.size(), 4U);
                for (int v = 1; v <= n; ++v) {
                    if (unit_fixed[v] != 0) continue;
                    int8_t bit0 = elite_pool[0].model[v];
                    bool agree = true;
                    for (size_t ei = 1; ei < k_el; ++ei) {
                        if (elite_pool[ei].model[v] != bit0) { agree = false; break; }
                    }
                    if (agree && (rng() & 3ULL) != 0ULL) {  // keep ~75% strong backbone consensus, perturb 25%
                        val[v] = bit0;
                        keep_mask[v] = 1U;
                    }
                }
            }
            decimation_fill(keep_mask.empty() ? nullptr : &keep_mask);
            if (!state_init || stopped()) return 0;
            if (diag) {
                restarted = true;
                ++diag->restarts;
                restart_finished = elapsed_s();
                diag->restart_seconds += restart_finished - restart_started;
                diag->decimation_sec += restart_finished - restart_started;
                add_sample_distance(before_restart, val, diag->restart_changed, diag->restart_sampled);
                watch_repair = !unsat_h.empty();
                if (!watch_repair) ++diag->restart_recovered;
            }
            if (unsat_h.empty() && coord.try_model(val))
                record_elite(coord.ub, coord.best_model);
            if (coord.has_model && static_cast<int>(coord.best_model.size()) > n &&
                (!unsat_h.empty() || cur_cost >= coord.ub)) {
                need_sync_later = true;
            }
            if (coord.has_model) { has_last_seen_ub = true; last_seen_ub = coord.ub; }
        } else if (diag && can_diversify && did_decim_diversify) {
            ++diag->blocked_restarts;
        }

        if (!seeded && unsat_h.empty() && coord.try_model(val)) {
            record_elite(coord.ub, coord.best_model);
            has_last_seen_ub = true;
            last_seen_ub = coord.ub;
        }

        const double h_inc = is_weighted ? 1.0 : 2.0;
        const size_t bms_k = is_weighted ? 11 : 48;
        const double rdprob = is_weighted ? 0.148 : 0.089;
        const double rwprob = is_weighted ? 0.492 : 0.091;
        const double s_ratio = is_weighted ? 1.00144 : 1.00003;

        // Accepting a model reads every clause, hard and soft. On a large formula
        // keep the best candidate and hand it over about once per second.
        const bool batch_verify = static_cast<uint64_t>(nh) + coord.wcnf.num_soft() > 400000ULL;
        bool has_pending_best = false;
        __uint128_t pending_best_cost = coord.has_model ? coord.ub : NO_UB;
        std::vector<int8_t> pending_best_model;
        double last_flush_t = 0.0;

        auto flush_pending = [&]() {
            if (!has_pending_best) return;
            const auto ft0 = diversification_stats ? std::chrono::steady_clock::now() : t0;
            has_pending_best = false;
            last_flush_t = elapsed_s();
            if (coord.try_model(pending_best_model)) {
                record_elite(coord.ub, coord.best_model);
                has_last_seen_ub = true;
                last_seen_ub = coord.ub;
            }
            // A rejected proposal must not become the reference for the next batch.
            pending_best_cost = coord.has_model ? coord.ub : NO_UB;
            if (diversification_stats) {
                diversification_stats->flush_sec += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - ft0).count();
            }
        };

        auto rescale_weights_if_needed = [&]() {
            if (nh == 0 || s_mult < 1e9) return;
            double inv = 1.0 / s_mult;
            s_mult = 1.0;
            bool any_clamped = false;
            for (uint32_t ci = 0; ci < nh; ++ci) {
                double nw = h_w[ci] * inv;
                if (nw < 1e-6) {
                    nw = 1e-6;
                    any_clamped = true;
                }
                h_w[ci] = nw;
            }
            if (any_clamped) {
                std::fill(h_score.begin(), h_score.end(), 0.0);
                for (uint32_t ci : unsat_h) {
                    double w = h_w[ci];
                    for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                        h_score[std::abs(h_cl_lits[idx])] += w;
                    }
                }
                for (uint32_t ci = 0; ci < nh; ++ci) {
                    if (h_sat[ci] == 1 && h_xor[ci] > 0 && h_xor[ci] <= n) {
                        h_score[h_xor[ci]] -= h_w[ci];
                    }
                }
            } else {
                for (int v = 1; v <= n; ++v) h_score[v] *= inv;
            }
            for (int v = 1; v <= n; ++v) sync_good(v);
        };

        uint64_t steps_since_imp = 0;
        uint64_t last_soft_update = 0;
        uint64_t win_flips = 0;
        uint64_t win_feas = 0;
        double h_boost = 1.0;

        exit_reason = "no_move";
        for (uint64_t step = 1; step <= max_flips; ++step) {
            if ((step & 255ULL) == 0 && stopped()) { exit_reason = "stop"; break; }
            if ((step & 1023ULL) == 0) {
                double dt_now = elapsed_s();
                if (has_pending_best && (dt_now - last_flush_t >= 1.0)) flush_pending();
                if (stopped() || dt_now > safety_wall_sec) {
                    exit_reason = dt_now > safety_wall_sec ? "wall" : "stop";
                    if (diag) ++diag->wall;
                    break;
                }

                __uint128_t cur_b = coord.has_model ? std::min(pending_best_cost, coord.ub) : pending_best_cost;
                if (cur_b < best_in_call) {
                    best_in_call = cur_b;
                    last_imp_t = dt_now;
                    steps_since_imp = 0;
                }
                double sync_t = (futility_sec > 0.0)
                    ? std::min(0.45 * futility_sec, 0.90)
                    : std::min(1.00, 0.45 * safety_wall_sec);
                if (need_sync_later && (best_in_call < entry_ub || dt_now >= sync_t)) {
                    need_sync_later = false;
                    if (best_in_call >= entry_ub && coord.has_model && static_cast<int>(coord.best_model.size()) > n) {
                        if (restarted) {
                            ++diag->restart_syncs;
                            watch_repair = false;
                        }
                        sync_model_delta(coord.best_model);
                        has_last_seen_ub = true;
                        last_seen_ub = coord.ub;
                        if (initial_stats) {
                            initial_stats->delayed_sync = true;
                            initial_stats->feasible_flips += win_feas;
                        }
                        win_flips = 0;
                        win_feas = 0;
                        h_boost = 1.0;
                    }
                }
                if (futility_sec > 0.0 && best_in_call >= entry_ub && dt_now >= futility_sec) {
                    exit_reason = "futile";
                    if (diag) ++diag->futile;
                    break;
                }
                if (patience_sec > 0.0 && best_in_call < entry_ub) {
                    double pat = std::min(6.0, std::max(patience_sec, 0.50 * last_imp_t));
                    if (dt_now - last_imp_t >= pat || steps_since_imp >= 4000000ULL) {
                        exit_reason = "patience";
                        if (diag) ++diag->patience;
                        break;
                    }
                }
                if (!polish_only && nh > 0 && win_flips >= 125000ULL) {
                    double fr = static_cast<double>(win_feas) / static_cast<double>(win_flips);
                    if (fr < 0.01 && best_in_call >= entry_ub) {
                        if (h_boost >= 8.0 && dt_now >= 0.40) {
                            last_call_infeas_stall = true;
                            exit_reason = "stalled";
                            if (diag) ++diag->stalled;
                            break;
                        }
                        if (s_mult > 0.25) {
                            s_mult *= 0.5;
                            for (int v : soft_vars) sync_good(v);
                        }
                        h_boost = std::min(16.0, h_boost * 2.0);
                    } else if (fr >= 0.05) {
                        h_boost = std::max(1.0, h_boost * 0.75);
                    }
                    if (initial_stats) initial_stats->feasible_flips += win_feas;
                    win_flips = 0;
                    win_feas = 0;
                }
                if (coord.optimal_by_bounds()) { exit_reason = "bounds"; break; }
            }

            if (unsat_h.empty() && unsat_s.empty()) break;

            int flipvar = -1;
            if (!good_vars.empty()) {
                if (!polish_only && rand01() < rdprob) {
                    flipvar = good_vars[rng() % good_vars.size()];
                } else {
                    size_t psz = good_vars.size();
                    size_t samp = std::min(psz, bms_k);
                    double best_sc = -1e300;
                    double best_sub = -1e300;
                    bool has_best_sub = false;
                    for (size_t i = 0; i < samp; ++i) {
                        int v = (psz <= bms_k) ? good_vars[i] : good_vars[rng() % psz];
                        double sc = tot_score(v);
                        if (sc > best_sc + 1e-12) {
                            flipvar = v;
                            best_sc = sc;
                            has_best_sub = false;
                        } else if (std::abs(sc - best_sc) <= 1e-12) {
                            if (prefer_tied(v, flipvar, has_best_sub, best_sub)) {
                                flipvar = v;
                                best_sc = sc;
                            }
                        }
                    }
                }
            } else {
                if (polish_only && unsat_h.empty()) { flush_pending(); break; }

                // Update clause weights on local optimum (NuWLS / NuWeighting)
                if (nh > 0) {
                    double cur_h_inc = h_inc * h_boost;
                    for (uint32_t ci : unsat_h) {
                        h_w[ci] += cur_h_inc;
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(h_cl_lits[idx]);
                            h_score[u] += cur_h_inc;
                            sync_good(u);
                        }
                    }
                    // A new soft weight means looking at every soft variable again. With very
                    // many of them, wait until the moves in between have cost about as much.
                    const bool weight_due = soft_vars.size() <= 200000 || (step - last_soft_update) * 256 >= soft_vars.size();
                    const bool update_soft = ns > 0 && unsat_h.empty() && weight_due;
                    if (update_soft) last_soft_update = step;
                    if (initial_stats && !is_weighted && !polish_only && coord.has_model && ns > 0) {
                        ++initial_stats->weight_update_opportunities;
                        const bool old_rule = unsat_h.empty();
                        const bool target_rule = cur_cost >= coord.ub;
                        if (target_rule && !old_rule) ++initial_stats->weight_extra_updates;
                        if (!target_rule && old_rule) ++initial_stats->weight_skipped_updates;
                    }
                    if (update_soft) {
                        const auto refresh_start = initial_stats ? std::chrono::steady_clock::now() : t0;
                        s_mult = s_ratio * (s_mult + 1.0);
                        for (int v : soft_vars) sync_good(v);
                        rescale_weights_if_needed();
                        if (initial_stats) {
                            ++initial_stats->soft_weight_updates;
                            initial_stats->soft_weight_refresh_seconds += std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - refresh_start).count();
                        }
                    }
                } else if (!unsat_s.empty()) {
                    size_t lim = std::min<size_t>(256, unsat_s.size());
                    for (size_t k = 0; k < lim; ++k) {
                        uint32_t ci = (unsat_s.size() <= 256) ? unsat_s[k] : unsat_s[rng() % unsat_s.size()];
                        double inc = is_weighted ? std::clamp(tuned_soft_w[ci], 0.05, 8.0) : 1.0;
                        s_w_np[ci] += inc;
                        if (s_w_np[ci] > max_s_w_np) max_s_w_np = s_w_np[ci];
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            base_s_score[u] += inc;
                            sync_good(u);
                        }
                    }
                    if (max_s_w_np > 500.0) {
                        max_s_w_np = 1.0;
                        for (uint32_t ci = 0; ci < ns; ++ci) {
                            double fl = is_weighted ? std::clamp(tuned_soft_w[ci], 0.05, 64.0) : 1.0;
                            s_w_np[ci] = std::max(fl, s_w_np[ci] * 0.8);
                            if (s_w_np[ci] > max_s_w_np) max_s_w_np = s_w_np[ci];
                        }
                        std::fill(base_s_score.begin(), base_s_score.end(), 0.0);
                        for (uint32_t ci : unsat_s) {
                            double w = s_w_np[ci];
                            for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx)
                                base_s_score[std::abs(s_cl_lits[idx])] += w;
                        }
                        for (uint32_t ci = 0; ci < ns; ++ci)
                            if (s_sat[ci] == 1 && s_xor[ci] > 0 && s_xor[ci] <= n)
                                base_s_score[s_xor[ci]] -= s_w_np[ci];
                        for (int v : soft_vars) sync_good(v);
                    }
                }

                auto clause_has_unfixed = [&](const std::vector<uint32_t>& off,
                                            const std::vector<int32_t>& lits,
                                            uint32_t ci) -> bool {
                    for (uint32_t idx = off[ci]; idx < off[ci + 1]; ++idx) {
                        if (unit_fixed[std::abs(lits[idx])] == 0) return true;
                    }
                    return false;
                };
                auto pick_unfixed_clause = [&](const std::vector<uint32_t>& pool,
                                               const std::vector<uint32_t>& off,
                                               const std::vector<int32_t>& lits,
                                               uint32_t& out_c) -> bool {
                    if (pool.empty()) return false;
                    uint32_t cand = pool[rng() % pool.size()];
                    if (clause_has_unfixed(off, lits, cand)) { out_c = cand; return true; }
                    size_t tries = std::min<size_t>(32ULL, pool.size());
                    for (size_t t = 0; t < tries; ++t) {
                        cand = pool[rng() % pool.size()];
                        if (clause_has_unfixed(off, lits, cand)) { out_c = cand; return true; }
                    }
                    for (uint32_t c : pool) {
                        if (clause_has_unfixed(off, lits, c)) { out_c = c; return true; }
                    }
                    return false;
                };

                if (!unsat_h.empty()) {
                    uint32_t ci = 0;
                    if (!pick_unfixed_clause(unsat_h, h_cl_off, h_cl_lits, ci)) break;
                    uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
                    uint32_t len = end - beg;
                    if (len == 0) break;
                    if (rand01() < rwprob) {
                        for (int tries = 0; tries < 6; ++tries) {
                            int cand = std::abs(h_cl_lits[beg + (rng() % len)]);
                            if (unit_fixed[cand] == 0) { flipvar = cand; break; }
                        }
                    }
                    if (flipvar <= 0) {
                        double best_sc = -1e300, best_sub = -1e300;
                        bool has_sub = false;
                        uint32_t l_samp = std::min<uint32_t>(len, 64U);
                        for (uint32_t k = 0; k < l_samp; ++k) {
                            uint32_t off = (len <= 64U) ? k : static_cast<uint32_t>(rng() % len);
                            int v = std::abs(h_cl_lits[beg + off]);
                            if (unit_fixed[v] != 0) continue;
                            double sc = tot_score(v);
                            if (sc > best_sc + 1e-12) {
                                flipvar = v; best_sc = sc; has_sub = false;
                            } else if (std::abs(sc - best_sc) <= 1e-12 && flipvar > 0) {
                                if (prefer_tied(v, flipvar, has_sub, best_sub)) {
                                    flipvar = v; best_sc = sc;
                                }
                            }
                        }
                        if (flipvar <= 0 && len > 64U) {
                            for (uint32_t idx = beg; idx < end; ++idx) {
                                if (((idx - beg) & 4095U) == 0 && stopped()) break;
                                int v = std::abs(h_cl_lits[idx]);
                                if (unit_fixed[v] == 0) { flipvar = v; break; }
                            }
                        }
                    }
                } else if (!unsat_s.empty()) {
                    // NuWeighting UCB bandit over sampled unfixed unsat_s clauses
                    uint32_t sel_c = 0;
                    if (!pick_unfixed_clause(unsat_s, s_cl_off, s_cl_lits, sel_c)) break;
                    if (unsat_s.size() > 1) {
                        uint32_t samp[12];
                        int scnt = 0;
                        double cmin = 1e300, cmax = -1e300;
                        for (int i = 0; i < 24 && scnt < 12; ++i) {
                            uint32_t c = unsat_s[rng() % unsat_s.size()];
                            if (!clause_has_unfixed(s_cl_off, s_cl_lits, c)) continue;
                            samp[scnt++] = c;
                            cmin = std::min(cmin, cl_score[c]);
                            cmax = std::max(cmax, cl_score[c]);
                        }
                        if (scnt > 0) {
                            if (cmax == cmin) {
                                sel_c = samp[0];
                                for (int i = 1; i < scnt; ++i) {
                                    if (cl_sel_times[samp[i]] < cl_sel_times[sel_c] ||
                                        (cl_sel_times[samp[i]] == cl_sel_times[sel_c] && tuned_soft_w[samp[i]] > tuned_soft_w[sel_c]))
                                        sel_c = samp[i];
                                }
                            } else {
                                double best_u = -1e300;
                                double lnt = std::log(static_cast<double>(local_times + 1U));
                                for (int i = 0; i < scnt; ++i) {
                                    double u = cl_score[samp[i]] + 0.15 * std::sqrt(lnt / static_cast<double>(cl_sel_times[samp[i]] + 1U));
                                    if (u > best_u) { best_u = u; sel_c = samp[i]; }
                                }
                            }
                        }
                        sel_hist[local_times % BACKWARD_STEP] = sel_c;
                        cl_sel_times[sel_c]++;
                        if (local_times > 0) {
                            if (bandit_discontinuity) {
                                bandit_discontinuity = false;
                                if (diversification_stats) ++diversification_stats->cross_handoff_ucb;
                            }
                            __int128 diff = static_cast<__int128>(pre_unsat_cost) - static_cast<__int128>(cur_cost);
                            __uint128_t opt = coord.has_model ? std::min(coord.ub, cur_cost) : cur_cost;
                            __int128 denom_raw = static_cast<__int128>(pre_unsat_cost) - static_cast<__int128>(opt) + 1;
                            __int128 denom = (denom_raw > 1) ? denom_raw : 1;
                            double stemp = static_cast<double>(diff) / static_cast<double>(denom);
                            bool exc = false;
                            int lim = std::min<int>(local_times, BACKWARD_STEP);
                            int head = local_times % BACKWARD_STEP;
                            for (int i = 0; i < lim; ++i) {
                                if (local_times >= BACKWARD_STEP && i == head) continue;
                                int age_i = (local_times < BACKWARD_STEP) ? (local_times - 1 - i)
                                          : ((i < head) ? (head - 1 - i) : (head + BACKWARD_STEP - 1 - i));
                                uint32_t hc = sel_hist[i];
                                cl_score[hc] += std::pow(0.72, age_i) * stemp;
                                if (std::abs(cl_score[hc]) > 1620.0) exc = true;
                            }
                            if (exc) for (double& x : cl_score) x *= 0.5;
                        }
                        pre_unsat_cost = cur_cost;
                        ++local_times;
                    }

                    uint32_t beg = s_cl_off[sel_c], end = s_cl_off[sel_c + 1];
                    uint32_t len = end - beg;
                    if (len == 0) continue;
                    if (rand01() < rwprob) {
                        for (int tries = 0; tries < 6; ++tries) {
                            int cand = std::abs(s_cl_lits[beg + (rng() % len)]);
                            if (unit_fixed[cand] == 0) { flipvar = cand; break; }
                        }
                    }
                    if (flipvar <= 0) {
                        double best_sc = -1e300, best_sub = -1e300;
                        bool has_sub = false;
                        uint32_t l_samp = std::min<uint32_t>(len, 64U);
                        for (uint32_t k = 0; k < l_samp; ++k) {
                            uint32_t off = (len <= 64U) ? k : static_cast<uint32_t>(rng() % len);
                            int v = std::abs(s_cl_lits[beg + off]);
                            if (unit_fixed[v] != 0) continue;
                            double sc = tot_score(v);
                            if (sc > best_sc + 1e-12) {
                                flipvar = v; best_sc = sc; has_sub = false;
                            } else if (std::abs(sc - best_sc) <= 1e-12 && flipvar > 0) {
                                if (prefer_tied(v, flipvar, has_sub, best_sub)) {
                                    flipvar = v; best_sc = sc;
                                }
                            }
                        }
                        if (flipvar <= 0 && len > 64U) {
                            for (uint32_t idx = beg; idx < end; ++idx) {
                                if (((idx - beg) & 4095U) == 0 && stopped()) break;
                                int v = std::abs(s_cl_lits[idx]);
                                if (unit_fixed[v] == 0) { flipvar = v; break; }
                            }
                        }
                    }
                }
            }

            if (flipvar <= 0 || unit_fixed[flipvar] != 0) break;
            flip_var_exact(flipvar);
            ++move_flips_total;
            if (diversification_stats) ++diversification_stats->move_flips;
            ++win_flips;
            if (unsat_h.empty()) ++win_feas;
            ++steps_since_imp;

            if (unsat_h.empty()) {
                if (watch_repair) {
                    ++diag->restart_recovered;
                    diag->repair_seconds += elapsed_s() - restart_finished;
                    watch_repair = false;
                }
                if (!batch_verify) {
                    if (!coord.has_model || cur_cost < coord.ub) {
                        if (coord.try_model(val)) {
                            record_elite(coord.ub, coord.best_model);
                            has_last_seen_ub = true;
                            last_seen_ub = coord.ub;
                            steps_since_imp = 0;
                        }
                    }
                } else if (!has_pending_best || cur_cost < pending_best_cost) {
                    if (diag) {
                        ++diag->pending;
                        if (coord.has_model && cur_cost >= coord.ub) ++diag->redundant;
                    }
                    pending_best_cost = cur_cost;
                    pending_best_model = val;
                    has_pending_best = true;
                    steps_since_imp = 0;
                }
            } else if (!polish_only && unsat_h.size() <= 4U && (!coord.has_model || cur_cost < coord.ub) &&
                       (!has_near_feas || cur_cost < near_feas_cost)) {
                near_hard = unsat_h.size();
                near_feas_cost = cur_cost;
                near_feas_model = val;
                has_near_feas = true;
            }
        }

        flush_pending();
        if (diag) {
            const bool improved = coord.has_model && coord.ub < entry_ub;
            ++diag->calls;
            diag->productive_calls += improved;
            if (later_call) {
                ++diag->later_calls;
                diag->later_productive_calls += improved;
                diag->later_seconds += elapsed_s();
            }
            if (restarted) diag->productive_restarts += improved;
            if (improved && sample_incumbent && coord.best_model.size() > static_cast<size_t>(n)) {
                ++diag->incumbent_pairs;
                add_sample_distance(incumbent_at_entry, coord.best_model, diag->incumbent_changed, diag->incumbent_sampled);
                diag->repeated_soft_samples += sample_soft_violations(coord.best_model) == soft_at_entry;
            }
        }
        if (initial_stats) initial_stats->feasible_flips += win_feas;
        if (coord.has_model && best_in_call < entry_ub) consec_no_imp_calls = 0;
        else if (!polish_only) ++consec_no_imp_calls;
        if (shadow_diag) {
            const bool post_flush_imp = coord.has_model && coord.ub < entry_ub;
            if (polish_only) {
                ++shadow_diag->polish_calls;
                shadow_diag->polish_productive += post_flush_imp;
            }
            if (post_flush_imp) shadow_consec_no_imp = 0;
            else if (!polish_only) ++shadow_consec_no_imp;
            if (consec_no_imp_calls != shadow_consec_no_imp) {
                ++shadow_diag->restart_disagreements;
                if (polish_only) ++shadow_diag->restart_disagree_polish;
                else ++shadow_diag->restart_disagree_full;
                if (consec_no_imp_calls >= 1 && shadow_consec_no_imp == 0 && !pending_restart_disagree) {
                    pending_restart_disagree = true;
                    pending_disagree_from_polish = polish_only;
                }
            }
        }
        last_call_moves = move_flips_total - moves_start;
        last_call_syncs = sync_flips_total - syncs_start;
        if (total_flips - flips_start == max_flips) exit_reason = "limit";
        return total_flips - flips_start;
    }
};

} // namespace glassmax_v3
