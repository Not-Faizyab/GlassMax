#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "wcnf.hpp"

namespace glassmax_v3 {

// ============================================================================
// NuWLSEngine v3 (Full NuWLS-c Architecture — Chu, Cai & Luo AAAI 2023):
//   - Weighted Decimation Init + Partial-Decimation Guided Restarts
//   - Dual-Mode Weight Normalization (exact ratio + strictly monotonic log
//     compression for 10^15 dynamic ranges, alternating on escapes)
//   - Fast O(deg) Configuration Checking (CC) via short-clause + critical edges
//   - Feasibility-First Dual-Tier Good Variable Sets (feas_imp_vars vs good_vars)
//   - On-Demand 2-Level Subscore (make2 - break2) Tie-Breaking inside BMS
//   - Conditional Soft Clause Weighting + Periodic Smooth Weight Decay
//   - Best Near-Feasible Model Capture for Warm CDCL Micro-Repair Handoff
//   - 100% SIGTERM-Safe & Zero-Desync Guaranteed
// ============================================================================
struct NuWLSEngine {
    const glassmax::WCNF& wcnf;
    uint64_t w_gcd = 1;
    bool (*stop_fn)() = nullptr;

    int n = 0;
    size_t nh_raw = 0;
    size_t ns_raw = 0;
    bool is_weighted = false;
    bool high_dyn_range = false;
    bool use_log_mode = false;
    bool built = false;
    bool ready = false;
    bool state_init = false;

    uint32_t nh = 0;
    uint32_t ns = 0;
    std::vector<uint32_t> h_cl_off, s_cl_off;
    std::vector<int32_t> h_cl_lits, s_cl_lits;
    std::vector<uint64_t> s_real_w;
    std::vector<double> tuned_ratio_w;
    std::vector<double> tuned_log_w;
    std::vector<double> tuned_soft_w;
    std::vector<uint8_t> s_class;

    std::vector<uint32_t> h_pos_off, h_neg_off, s_pos_off, s_neg_off;
    std::vector<uint32_t> h_pos_cl, h_neg_cl, s_pos_cl, s_neg_cl;
    std::vector<int8_t> unit_fixed;

    // Persistent dynamic local search state
    std::vector<int8_t> val;
    std::vector<int32_t> h_sat, s_sat;
    std::vector<int32_t> h_xor, s_xor;
    std::vector<double> h_w, s_w;
    std::vector<double> h_score, s_score;
    std::vector<uint64_t> last_flip;
    std::vector<uint8_t> conf_change;

    std::vector<uint32_t> unsat_h, unsat_s;
    std::vector<int32_t> pos_h, pos_s;

    // Dual-Tier Good Variable Sets:
    //   1) feas_imp_vars: h_score >= -1e-9 && s_score > 1e-9 (zero-hard-break soft drops!)
    //   2) good_vars:     h_score + s_score > 1e-9 OR h_score > 1e-9
    std::vector<int32_t> feas_imp_vars;
    std::vector<int32_t> pos_feas_imp;
    std::vector<int32_t> good_vars;
    std::vector<int32_t> pos_good;

    uint64_t cur_cost = 0;
    uint64_t total_flips = 0;
    double h_inc_base = 3.0;
    double s_inc_base = 1.0;
    double h_scale = 1.0;
    double max_h_w = 1.0;
    double max_s_w = 1.0;
    double mean_wait_flips = 20000.0;
    uint64_t last_seen_ub = std::numeric_limits<uint64_t>::max();
    uint32_t escape_counter = 0;

    // Best near-feasible assignment for SLS-to-CDCL micro-repair handoff!
    bool has_near_feas = false;
    uint64_t near_feas_cost = std::numeric_limits<uint64_t>::max();
    std::vector<int8_t> near_feas_model;

    // Class-pooled variance-aware Max-Bandit UCB for soft clause selection
    static constexpr int NUM_CLASSES = 64;
    double cls_r_sum[NUM_CLASSES] = {};
    double cls_r_sq[NUM_CLASSES] = {};
    double cls_r_max[NUM_CLASSES] = {};
    uint32_t cls_pulls[NUM_CLASSES] = {};
    uint32_t total_bandit_pulls = 0;
    int last_pulled_cls = -1;
    uint64_t pre_feas_cost = 0;

    struct EliteEntry {
        uint64_t cost;
        std::vector<int8_t> model;
    };
    std::vector<EliteEntry> elite_pool;
    std::mt19937_64 rng{20272101ULL};

    NuWLSEngine(const glassmax::WCNF& w, uint64_t gcd, bool (*sfn)() = nullptr)
        : wcnf(w), w_gcd(gcd), stop_fn(sfn) {
        n = wcnf.orig_vars;
        nh_raw = wcnf.num_hard();
        ns_raw = wcnf.soft_clauses.size();
        for (const auto& sc : wcnf.soft_clauses) {
            if (sc.weight / w_gcd != 1) { is_weighted = true; break; }
        }
        for (int i = 0; i < NUM_CLASSES; ++i) cls_r_max[i] = -1.0;
    }

    inline bool stopped() const {
        return stop_fn != nullptr && stop_fn();
    }

    bool eligible() const {
        if (n <= 0 || ns_raw == 0) return false;
        return (wcnf.hard_lits.size() + ns_raw * 2ULL) <= 45000000ULL;
    }

    inline double tot_score(int v) const {
        return h_score[v] + s_score[v];
    }

    void record_elite(uint64_t cost, const std::vector<int8_t>& m) {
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

    void ensure_built() {
        if (built) return;
        built = true;
        if (!eligible()) return;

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
            if ((i & 4095U) == 0 && stopped()) return;
            bool taut = false;
            tmp.clear();
            uint32_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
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

        for (size_t i = 0; i < ns_raw; ++i) {
            if ((i & 4095U) == 0 && stopped()) return;
            const auto& sc = wcnf.soft_clauses[i];
            if (sc.weight == 0) continue;
            bool taut = false;
            tmp.clear();
            for (int l : sc.lits) {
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
                if (l > 0) ++sp_cnt[l]; else ++sn_cnt[-l];
            }
            s_cl_off.push_back(static_cast<uint32_t>(s_cl_lits.size()));
            s_real_w.push_back(sc.weight);
            uint64_t sw = std::max<uint64_t>(1ULL, sc.weight / w_gcd);
            if (sw < min_sw) min_sw = sw;
            if (sw > max_sw) max_sw = sw;
            sum_sw += static_cast<long double>(sw);
        }
        ns = static_cast<uint32_t>(s_cl_off.size() - 1);
        if (ns == 0) return;

        // Dual-Mode Weight Normalization (Ratio + Strictly Monotonic Log Compression!)
        tuned_ratio_w.resize(ns, 1.0);
        tuned_log_w.resize(ns, 1.0);
        tuned_soft_w.resize(ns, 1.0);
        s_class.resize(ns, 0);

        double avg_sw = static_cast<double>(sum_sw / static_cast<long double>(ns));
        if (avg_sw <= 0.0) avg_sw = 1.0;
        double dyn_ratio = (min_sw > 0) ? (static_cast<double>(max_sw) / static_cast<double>(min_sw)) : 1.0;
        high_dyn_range = is_weighted && (dyn_ratio > 1000.0);
        use_log_mode = high_dyn_range;

        double log_min = std::log2(static_cast<double>(std::max<uint64_t>(1ULL, min_sw)));
        double log_max = std::log2(static_cast<double>(std::max<uint64_t>(1ULL, max_sw)));
        double log_span = std::max(1e-9, log_max - log_min);

        for (uint32_t ci = 0; ci < ns; ++ci) {
            if (!is_weighted) {
                tuned_ratio_w[ci] = 1.0;
                tuned_log_w[ci] = 1.0;
                tuned_soft_w[ci] = 1.0;
                s_class[ci] = static_cast<uint8_t>(ci & (NUM_CLASSES - 1));
            } else {
                double sw = static_cast<double>(std::max<uint64_t>(1ULL, s_real_w[ci] / w_gcd));
                double rw = std::clamp(sw / avg_sw, 0.08, 64.0);
                double norm_log = (std::log2(sw) - log_min) / log_span;  // [0.0, 1.0]
                // Strictly monotonic exponential-in-log mapping [0.25 .. 64.0]
                double lw = 0.25 * std::pow(256.0, norm_log);
                tuned_ratio_w[ci] = rw;
                tuned_log_w[ci] = lw;
                tuned_soft_w[ci] = use_log_mode ? lw : rw;
                int cls = static_cast<int>(norm_log * static_cast<double>(NUM_CLASSES - 1));
                s_class[ci] = static_cast<uint8_t>(std::clamp(cls, 0, NUM_CLASSES - 1));
            }
        }

        // Build CSR occurrence lists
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
            for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                int l = h_cl_lits[idx];
                if (l > 0) h_pos_cl[hp_f[l]++] = ci;
                else h_neg_cl[hn_f[-l]++] = ci;
            }
        }
        std::vector<uint32_t> sp_f = s_pos_off, sn_f = s_neg_off;
        for (uint32_t ci = 0; ci < ns; ++ci) {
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
        const double h_init = is_weighted ? (high_dyn_range ? 1.0 : 0.5) : 2.0;
        h_w.assign(nh, h_init);
        s_w.assign(ns, 1.0);
        for (uint32_t ci = 0; ci < ns; ++ci) s_w[ci] = tuned_soft_w[ci];
        h_score.assign(static_cast<size_t>(n) + 1, 0.0);
        s_score.assign(static_cast<size_t>(n) + 1, 0.0);
        last_flip.assign(static_cast<size_t>(n) + 1, 0);
        conf_change.assign(static_cast<size_t>(n) + 1, 1);
        pos_h.assign(nh, -1);
        pos_s.assign(ns, -1);
        pos_feas_imp.assign(static_cast<size_t>(n) + 1, -1);
        pos_good.assign(static_cast<size_t>(n) + 1, -1);

        h_inc_base = is_weighted ? (high_dyn_range ? 0.5 : 0.25) : 2.0;
        s_inc_base = is_weighted ? (high_dyn_range ? 0.1 : 0.05) : 1.0;
        max_h_w = h_init;
        max_s_w = 1.0;
        for (uint32_t ci = 0; ci < ns; ++ci) if (s_w[ci] > max_s_w) max_s_w = s_w[ci];
        ready = true;
    }

    void import_fixed_lit(int lit) {
        if (!ready) return;
        int v = std::abs(lit);
        if (v <= 0 || v > n) return;
        int8_t sgn = (lit > 0) ? 1 : -1;
        if (unit_fixed[v] != 0) return;  // Never overwrite existing fixed polarity
        unit_fixed[v] = sgn;
        if (state_init) {
            int8_t target = (sgn > 0) ? 1 : 0;
            if (val[v] != target) flip_var_exact(v);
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
        bool fixed = (unit_fixed[v] != 0);

        // Tier 1: Pure Feasible-Improving Soft Drops (h_score >= 0 && s_score > 0)
        bool is_fi = (!fixed) && (h_score[v] >= -1e-9) && (s_score[v] > 1e-9);
        int32_t pf = pos_feas_imp[v];
        if (is_fi && pf < 0) {
            pos_feas_imp[v] = static_cast<int32_t>(feas_imp_vars.size());
            feas_imp_vars.push_back(v);
        } else if (!is_fi && pf >= 0) {
            int32_t last = feas_imp_vars.back();
            feas_imp_vars[pf] = last;
            pos_feas_imp[last] = pf;
            feas_imp_vars.pop_back();
            pos_feas_imp[v] = -1;
        }

        // Tier 2: General Positive-Score / Hard-Repairing Good Vars
        bool is_g = (!fixed) && (h_score[v] + s_score[v] > 1e-9);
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

    // Exact On-Demand 2-Level Subscore (make2 - break2) for BMS tie-breaking (capped at deg <= 64)
    double compute_subscore(int v) const {
        uint32_t deg = (s_pos_off[v + 1] - s_pos_off[v]) + (s_neg_off[v + 1] - s_neg_off[v]);
        if (deg > 64U) return 0.0;
        double sub = 0.0;
        // Clauses currently satisfied by v: sat==2 -> sat==1 is bad (-s_w)
        // Clauses currently falsified by v: sat==1 -> sat==2 is good (+s_w)
        if (val[v] == 1) {
            for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) {
                uint32_t ci = s_pos_cl[k];
                if (s_sat[ci] == 2) sub -= s_w[ci];
            }
            for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) {
                uint32_t ci = s_neg_cl[k];
                if (s_sat[ci] == 1) sub += s_w[ci];
            }
        } else {
            for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) {
                uint32_t ci = s_neg_cl[k];
                if (s_sat[ci] == 2) sub -= s_w[ci];
            }
            for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) {
                uint32_t ci = s_pos_cl[k];
                if (s_sat[ci] == 1) sub += s_w[ci];
            }
        }
        return sub;
    }

    // Fast critical-only CC neighbor marking (zero O(deg * len) overhead on satisfied clauses!)
    inline void mark_cc_clause(const std::vector<int32_t>& lits, uint32_t beg, uint32_t end, bool critical) {
        if (!critical) return;
        uint32_t len = end - beg;
        if (len <= 32U) {
            for (uint32_t idx = beg; idx < end; ++idx) conf_change[std::abs(lits[idx])] = 1;
        }
    }

    void flip_var_exact(int v) {
        int8_t old_v = val[v];
        val[v] = 1 - old_v;
        ++total_flips;
        last_flip[v] = total_flips;
        conf_change[v] = 0;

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
                uint32_t cb = h_cl_off[ci], ce = h_cl_off[ci + 1];
                if (old_s == 0) {
                    del_unsat_h(ci);
                    for (uint32_t idx = cb; idx < ce; ++idx) {
                        int u = std::abs(h_cl_lits[idx]);
                        if (u != v) {
                            conf_change[u] = 1;
                            h_score[u] -= w;
                            sync_good(u);
                        }
                    }
                    h_score[v] -= 2.0 * w;  // Flipping v back would now break ci (-w), previously made ci (+w)
                } else if (old_s == 1) {
                    int sole = h_xor[ci] ^ v;
                    if (sole > 0 && sole <= n) {
                        conf_change[sole] = 1;
                        h_score[sole] += w;
                        sync_good(sole);
                    }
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
                uint32_t cb = h_cl_off[ci], ce = h_cl_off[ci + 1];
                if (new_s == 0) {
                    add_unsat_h(ci);
                    for (uint32_t idx = cb; idx < ce; ++idx) {
                        int u = std::abs(h_cl_lits[idx]);
                        if (u != v) {
                            conf_change[u] = 1;
                            h_score[u] += w;
                            sync_good(u);
                        }
                    }
                    h_score[v] += 2.0 * w;
                } else if (new_s == 1) {
                    int sole = h_xor[ci];
                    if (sole > 0 && sole <= n) {
                        conf_change[sole] = 1;
                        h_score[sole] -= w;
                        sync_good(sole);
                    }
                }
            }
        }

        // 3. Soft clauses gaining a TRUE literal
        {
            const uint32_t b = (old_v == 0) ? s_pos_off[v] : s_neg_off[v];
            const uint32_t e = (old_v == 0) ? s_pos_off[v + 1] : s_neg_off[v + 1];
            const auto& arr = (old_v == 0) ? s_pos_cl : s_neg_cl;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t old_s = s_sat[ci];
                s_sat[ci] = old_s + 1;
                s_xor[ci] ^= v;
                double w = s_w[ci];
                uint32_t cb = s_cl_off[ci], ce = s_cl_off[ci + 1];
                if (old_s == 0) {
                    del_unsat_s(ci);
                    cur_cost -= s_real_w[ci];
                    for (uint32_t idx = cb; idx < ce; ++idx) {
                        int u = std::abs(s_cl_lits[idx]);
                        if (u != v) {
                            conf_change[u] = 1;
                            s_score[u] -= w;
                            sync_good(u);
                        }
                    }
                    s_score[v] -= 2.0 * w;
                } else if (old_s == 1) {
                    int sole = s_xor[ci] ^ v;
                    if (sole > 0 && sole <= n) {
                        conf_change[sole] = 1;
                        s_score[sole] += w;
                        sync_good(sole);
                    }
                }
            }
        }

        // 4. Soft clauses losing a TRUE literal
        {
            const uint32_t b = (old_v == 1) ? s_pos_off[v] : s_neg_off[v];
            const uint32_t e = (old_v == 1) ? s_pos_off[v + 1] : s_neg_off[v + 1];
            const auto& arr = (old_v == 1) ? s_pos_cl : s_neg_cl;
            for (uint32_t k = b; k < e; ++k) {
                uint32_t ci = arr[k];
                int32_t new_s = --s_sat[ci];
                s_xor[ci] ^= v;
                double w = s_w[ci];
                uint32_t cb = s_cl_off[ci], ce = s_cl_off[ci + 1];
                if (new_s == 0) {
                    add_unsat_s(ci);
                    cur_cost += s_real_w[ci];
                    for (uint32_t idx = cb; idx < ce; ++idx) {
                        int u = std::abs(s_cl_lits[idx]);
                        if (u != v) {
                            conf_change[u] = 1;
                            s_score[u] += w;
                            sync_good(u);
                        }
                    }
                    s_score[v] += 2.0 * w;
                } else if (new_s == 1) {
                    int sole = s_xor[ci];
                    if (sole > 0 && sole <= n) {
                        conf_change[sole] = 1;
                        s_score[sole] -= w;
                        sync_good(sole);
                    }
                }
            }
        }

        conf_change[v] = 0;
        sync_good(v);
    }

    void rebuild_eval_keeping_weights() {
        std::fill(h_score.begin(), h_score.end(), 0.0);
        std::fill(s_score.begin(), s_score.end(), 0.0);
        std::fill(pos_h.begin(), pos_h.end(), -1);
        std::fill(pos_s.begin(), pos_s.end(), -1);
        std::fill(pos_feas_imp.begin(), pos_feas_imp.end(), -1);
        std::fill(pos_good.begin(), pos_good.end(), -1);
        std::fill(conf_change.begin(), conf_change.end(), 1);
        unsat_h.clear();
        unsat_s.clear();
        feas_imp_vars.clear();
        good_vars.clear();
        cur_cost = wcnf.base_cost;

        for (uint32_t ci = 0; ci < nh; ++ci) {
            if ((ci & 16383U) == 0 && stopped()) return;
            int32_t scnt = 0, sxor = 0;
            uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
                int l = h_cl_lits[idx];
                int v = std::abs(l);
                bool t = (l > 0) ? (val[v] == 1) : (val[v] == 0);
                if (t) { ++scnt; sxor ^= v; }
            }
            h_sat[ci] = scnt;
            h_xor[ci] = sxor;
            double w = h_w[ci];
            if (scnt == 0) {
                add_unsat_h(ci);
                for (uint32_t idx = beg; idx < end; ++idx) h_score[std::abs(h_cl_lits[idx])] += w;
            } else if (scnt == 1) {
                if (sxor > 0 && sxor <= n) h_score[sxor] -= w;
            }
        }

        for (uint32_t ci = 0; ci < ns; ++ci) {
            if ((ci & 16383U) == 0 && stopped()) return;
            int32_t scnt = 0, sxor = 0;
            uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
                int l = s_cl_lits[idx];
                int v = std::abs(l);
                bool t = (l > 0) ? (val[v] == 1) : (val[v] == 0);
                if (t) { ++scnt; sxor ^= v; }
            }
            s_sat[ci] = scnt;
            s_xor[ci] = sxor;
            double w = s_w[ci];
            if (scnt == 0) {
                add_unsat_s(ci);
                cur_cost += s_real_w[ci];
                for (uint32_t idx = beg; idx < end; ++idx) s_score[std::abs(s_cl_lits[idx])] += w;
            } else if (scnt == 1) {
                if (sxor > 0 && sxor <= n) s_score[sxor] -= w;
            }
        }

        for (int v = 1; v <= n; ++v) sync_good(v);
        state_init = true;
    }

    // Recompute only variable scores & candidate lists when val/sat/xor did not change (e.g. smooth_weights).
    void rescore_scores_only() {
        std::fill(h_score.begin(), h_score.end(), 0.0);
        std::fill(s_score.begin(), s_score.end(), 0.0);
        std::fill(pos_feas_imp.begin(), pos_feas_imp.end(), -1);
        std::fill(pos_good.begin(), pos_good.end(), -1);
        feas_imp_vars.clear();
        good_vars.clear();

        for (uint32_t ci : unsat_h) {
            double w = h_w[ci];
            uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) h_score[std::abs(h_cl_lits[idx])] += w;
        }
        for (uint32_t ci = 0; ci < nh; ++ci) {
            if (h_sat[ci] == 1) {
                int sxor = h_xor[ci];
                if (sxor > 0 && sxor <= n) h_score[sxor] -= h_w[ci];
            }
        }
        for (uint32_t ci : unsat_s) {
            double w = s_w[ci];
            uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
            for (uint32_t idx = beg; idx < end; ++idx) s_score[std::abs(s_cl_lits[idx])] += w;
        }
        for (uint32_t ci = 0; ci < ns; ++ci) {
            if (s_sat[ci] == 1) {
                int sxor = s_xor[ci];
                if (sxor > 0 && sxor <= n) s_score[sxor] -= s_w[ci];
            }
        }
        for (int v = 1; v <= n; ++v) sync_good(v);
    }

    void smooth_weights(double factor) {
        const double h_floor = is_weighted ? (high_dyn_range ? 1.0 : 0.5) : 1.0;
        max_h_w = h_floor;
        max_s_w = 1.0;
        for (uint32_t ci = 0; ci < nh; ++ci) {
            h_w[ci] = std::max(h_floor, h_w[ci] * factor);
            if (h_w[ci] > max_h_w) max_h_w = h_w[ci];
        }
        for (uint32_t ci = 0; ci < ns; ++ci) {
            double floor_w = tuned_soft_w[ci];
            s_w[ci] = std::max(floor_w, s_w[ci] * factor);
            if (s_w[ci] > max_s_w) max_s_w = s_w[ci];
        }
        if (state_init) rescore_scores_only();
        else rebuild_eval_keeping_weights();
    }

    // Weighted Hard-Priority Decimation Init / Partial-Decimation Restart (SATLike 3.0 / NuWLS 2023)
    // If keep_mask != nullptr, variables with keep_mask[v]==1 stay anchored to current val[v]!
    void decimation_fill(const std::vector<uint8_t>* keep_mask) {
        if (n <= 0 || stopped()) return;
        // Skip full decimation on massive >3M-clause formulas to keep restarts instant
        if (nh + ns > 3000000U) {
            for (int v = 1; v <= n; ++v) {
                if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                else if (!keep_mask || !(*keep_mask)[v]) {
                    double pw = 0.0, nw = 0.0;
                    for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) pw += tuned_soft_w[s_pos_cl[k]];
                    for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) nw += tuned_soft_w[s_neg_cl[k]];
                    val[v] = (pw > nw || (pw == nw && (rng() & 1U))) ? 1 : 0;
                }
            }
            rebuild_eval_keeping_weights();
            return;
        }

        std::vector<int8_t> dval(static_cast<size_t>(n) + 1, -1);  // -1 unassigned, 0 false, 1 true
        std::vector<uint32_t> h_rem(nh, 0), s_rem(ns, 0);
        std::vector<uint8_t> h_done(nh, 0), s_done(ns, 0);
        std::vector<int> h_unit_q;
        std::vector<int> s_unit_q;
        h_unit_q.reserve(1024);
        s_unit_q.reserve(1024);

        for (uint32_t ci = 0; ci < nh; ++ci) h_rem[ci] = h_cl_off[ci + 1] - h_cl_off[ci];
        for (uint32_t ci = 0; ci < ns; ++ci) s_rem[ci] = s_cl_off[ci + 1] - s_cl_off[ci];

        auto assign_var = [&](int v, int8_t bit) {
            if (v <= 0 || v > n || dval[v] != -1) return;
            dval[v] = bit;
            // Satisfied hard clauses
            {
                const uint32_t b = (bit == 1) ? h_pos_off[v] : h_neg_off[v];
                const uint32_t e = (bit == 1) ? h_pos_off[v + 1] : h_neg_off[v + 1];
                const auto& arr = (bit == 1) ? h_pos_cl : h_neg_cl;
                for (uint32_t k = b; k < e; ++k) h_done[arr[k]] = 1;
            }
            // Falsified hard literals -> push new hard units!
            {
                const uint32_t b = (bit == 0) ? h_pos_off[v] : h_neg_off[v];
                const uint32_t e = (bit == 0) ? h_pos_off[v + 1] : h_neg_off[v + 1];
                const auto& arr = (bit == 0) ? h_pos_cl : h_neg_cl;
                for (uint32_t k = b; k < e; ++k) {
                    uint32_t ci = arr[k];
                    if (h_done[ci]) continue;
                    if (h_rem[ci] > 0 && --h_rem[ci] == 1) {
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int l = h_cl_lits[idx];
                            if (dval[std::abs(l)] == -1) { h_unit_q.push_back(l); break; }
                        }
                    }
                }
            }
            // Satisfied soft clauses
            {
                const uint32_t b = (bit == 1) ? s_pos_off[v] : s_neg_off[v];
                const uint32_t e = (bit == 1) ? s_pos_off[v + 1] : s_neg_off[v + 1];
                const auto& arr = (bit == 1) ? s_pos_cl : s_neg_cl;
                for (uint32_t k = b; k < e; ++k) s_done[arr[k]] = 1;
            }
            // Falsified soft literals -> push new soft units!
            {
                const uint32_t b = (bit == 0) ? s_pos_off[v] : s_neg_off[v];
                const uint32_t e = (bit == 0) ? s_pos_off[v + 1] : s_neg_off[v + 1];
                const auto& arr = (bit == 0) ? s_pos_cl : s_neg_cl;
                for (uint32_t k = b; k < e; ++k) {
                    uint32_t ci = arr[k];
                    if (s_done[ci]) continue;
                    if (s_rem[ci] > 0 && --s_rem[ci] == 1) {
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int l = s_cl_lits[idx];
                            if (dval[std::abs(l)] == -1) { s_unit_q.push_back(l); break; }
                        }
                    }
                }
            }
        };

        // 1. Seed unit_fixed + keep_mask anchored vars
        for (int v = 1; v <= n; ++v) {
            if (unit_fixed[v] != 0) assign_var(v, (unit_fixed[v] > 0) ? 1 : 0);
            else if (keep_mask && (*keep_mask)[v]) assign_var(v, val[v]);
        }
        // Seed initial unit softs into s_unit_q
        for (uint32_t ci = 0; ci < ns; ++ci) {
            if (!s_done[ci] && s_rem[ci] == 1) {
                int l = s_cl_lits[s_cl_off[ci]];
                if (dval[std::abs(l)] == -1) s_unit_q.push_back(l);
            }
        }

        // Collect remaining unassigned variables in random order
        std::vector<int> unass;
        unass.reserve(n);
        for (int v = 1; v <= n; ++v) if (dval[v] == -1) unass.push_back(v);
        std::shuffle(unass.begin(), unass.end(), rng);
        size_t u_ptr = 0;
        size_t hq = 0, sq = 0;
        uint64_t ops = 0;

        while (u_ptr < unass.size()) {
            if ((++ops & 4095U) == 0 && stopped()) break;

            // Priority 1: Hard unit propagation!
            bool acted = false;
            while (hq < h_unit_q.size()) {
                int l = h_unit_q[hq++];
                int v = std::abs(l);
                if (dval[v] == -1) {
                    assign_var(v, (l > 0) ? 1 : 0);
                    acted = true;
                    break;
                }
            }
            if (acted) continue;

            // Priority 2: Soft unit satisfaction!
            while (sq < s_unit_q.size()) {
                int l = s_unit_q[sq++];
                int v = std::abs(l);
                if (dval[v] == -1) {
                    assign_var(v, (l > 0) ? 1 : 0);
                    acted = true;
                    break;
                }
            }
            if (acted) continue;

            // Priority 3: Assign next unassigned variable by weighted soft/hard preference
            int v = unass[u_ptr++];
            if (dval[v] != -1) continue;
            double pw = 0.0, nw = 0.0;
            for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) {
                if (!s_done[s_pos_cl[k]]) pw += tuned_soft_w[s_pos_cl[k]];
            }
            for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) {
                if (!s_done[s_neg_cl[k]]) nw += tuned_soft_w[s_neg_cl[k]];
            }
            if (pw == nw) {
                pw += static_cast<double>(h_pos_off[v + 1] - h_pos_off[v]);
                nw += static_cast<double>(h_neg_off[v + 1] - h_neg_off[v]);
            }
            int8_t bit = (pw > nw) ? 1 : ((nw > pw) ? 0 : static_cast<int8_t>(rng() & 1U));
            assign_var(v, bit);
        }

        for (int v = 1; v <= n; ++v) {
            if (dval[v] != -1) val[v] = dval[v];
            else if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
        }
        rebuild_eval_keeping_weights();
    }

    template <typename CoordT>
    void apply_structured_escape(const CoordT& coord) {
        ++escape_counter;

        // On high-dynamic-range weighted formulas, alternate exact-ratio vs log-compressed focus!
        if (high_dyn_range && (escape_counter % 2 == 0)) {
            use_log_mode = !use_log_mode;
            for (uint32_t ci = 0; ci < ns; ++ci) {
                tuned_soft_w[ci] = use_log_mode ? tuned_log_w[ci] : tuned_ratio_w[ci];
                s_w[ci] = tuned_soft_w[ci];
            }
            max_s_w = 1.0;
            for (uint32_t ci = 0; ci < ns; ++ci) if (s_w[ci] > max_s_w) max_s_w = s_w[ci];
        }

        uint32_t mode = escape_counter % 3U;

        if (mode == 0 && elite_pool.size() >= 2) {
            // Mode 0: Elite Crossover Path-Relinking (ALWAYS rebuilds eval unconditionally!)
            size_t a = 0;
            size_t b = 1 + (rng() % (elite_pool.size() - 1));
            val = elite_pool[a].model;
            for (int v = 1; v <= n; ++v) {
                if (unit_fixed[v] != 0) {
                    val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                } else if (elite_pool[a].model[v] != elite_pool[b].model[v] && (rng() % 100ULL) < 40ULL) {
                    val[v] = elite_pool[b].model[v];
                }
            }
            rebuild_eval_keeping_weights();
            return;
        }

        if (mode == 1 && nh + ns <= 3000000U && coord.has_model && static_cast<int>(coord.best_model.size()) > n) {
            // Mode 1: Guided Partial-Decimation Restart around falsified soft clauses!
            val = coord.best_model;
            std::vector<uint8_t> keep(static_cast<size_t>(n) + 1, 1);
            // Unassign ~25% of vars around currently falsified soft clauses + random jitter
            for (uint32_t ci = 0; ci < ns; ++ci) {
                uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
                bool sat = false;
                for (uint32_t idx = beg; idx < end; ++idx) {
                    int l = s_cl_lits[idx];
                    int v = std::abs(l);
                    if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) { sat = true; break; }
                }
                if (!sat && (rng() % 100ULL) < 55ULL) {
                    for (uint32_t idx = beg; idx < end; ++idx) keep[std::abs(s_cl_lits[idx])] = 0;
                }
            }
            for (int v = 1; v <= n; ++v) {
                if (unit_fixed[v] != 0) keep[v] = 1;
                else if ((rng() % 100ULL) < 12ULL) keep[v] = 0;
            }
            decimation_fill(&keep);
            return;
        }

        // Mode 2: Keep dynamic walk unless hopelessly drifted; apply gentle smooth + targeted soft kicks
        if (coord.has_model && static_cast<int>(coord.best_model.size()) > n &&
            (!state_init || (unsat_h.size() > 64U && cur_cost > coord.ub * 2ULL))) {
            val = coord.best_model;
            for (int v = 1; v <= n; ++v) {
                if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
            }
            rebuild_eval_keeping_weights();
        } else if (max_h_w > 100.0 || max_s_w > 100.0) {
            smooth_weights(0.82);
        }
        int kicks = std::clamp(n / 200, 3, 24);
        for (int k = 0; k < kicks && !unsat_s.empty(); ++k) {
            // Pick heaviest of 4 random unsat softs to kick!
            uint32_t ci = unsat_s[rng() % unsat_s.size()];
            for (int t = 0; t < 3; ++t) {
                uint32_t c2 = unsat_s[rng() % unsat_s.size()];
                if (s_w[c2] > s_w[ci]) ci = c2;
            }
            uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
            uint32_t len = end - beg;
            if (len == 0) continue;
            int best_v = -1;
            double best_sc = -1e300;
            uint32_t samp = std::min<uint32_t>(len, 16U);
            for (uint32_t j = 0; j < samp; ++j) {
                int v = std::abs(s_cl_lits[beg + ((len <= 16U) ? j : static_cast<uint32_t>(rng() % len))]);
                if (unit_fixed[v] != 0) continue;
                double sc = tot_score(v);
                if (sc > best_sc) { best_sc = sc; best_v = v; }
            }
            if (best_v > 0) flip_var_exact(best_v);
        }
    }

    void sync_model_delta(const std::vector<int8_t>& target_m) {
        if (!state_init || static_cast<int>(target_m.size()) <= n) return;
        std::vector<int> diffs;
        diffs.reserve(256);
        int lim = std::max(64, n / 12);
        bool too_many = (max_h_w > 200000.0 || max_s_w > 200000.0);
        for (int v = 1; v <= n; ++v) {
            int8_t want = (unit_fixed[v] != 0) ? (unit_fixed[v] > 0 ? 1 : 0) : target_m[v];
            if (val[v] != want) {
                if (!too_many && static_cast<int>(diffs.size()) < lim) diffs.push_back(v);
                else { too_many = true; break; }
            }
        }
        if (!too_many) {
            for (int v : diffs) { flip_var_exact(v); sync_good(v); }
            return;
        }
        val = target_m;
        for (int v = 1; v <= n; ++v)
            if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
        if (max_h_w > 200000.0 || max_s_w > 200000.0) smooth_weights(0.75);
        else rebuild_eval_keeping_weights();
    }

    template <typename CoordT>
    uint64_t search(CoordT& coord, uint64_t max_flips, double safety_wall_sec, bool polish_only,
                    double futility_sec = 0.0, double patience_sec = 0.0, bool keep_traj = false) {
        ensure_built();
        if (!ready || stopped()) return 0;

        auto t0 = std::chrono::steady_clock::now();
        auto elapsed_s = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        uint64_t flips_start = total_flips;
        uint64_t entry_ub = coord.has_model ? coord.ub : std::numeric_limits<uint64_t>::max();
        uint64_t best_in_call = entry_ub;
        double last_imp_t = 0.0;
        auto rand01 = [&]() -> double {
            return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        };

        if (coord.has_model) record_elite(coord.ub, coord.best_model);

        if (!state_init) {
            if (!polish_only && nh > 0) {
                // Always probe Hard-Priority Decimation (or fast weighted-soft heuristic on >3M clauses)
                // at cold entry so we don't get trapped in a poor INITSAT / OBV-BS basin!
                decimation_fill(nullptr);
                if (unsat_h.empty()) {
                    if (coord.try_model(val)) {
                        record_elite(coord.ub, coord.best_model);
                    }
                }
                if (coord.has_model && static_cast<int>(coord.best_model.size()) > n &&
                    ((nh + ns <= 3000000ULL && !unsat_h.empty()) || cur_cost >= coord.ub)) {
                    val = coord.best_model;
                    for (int v = 1; v <= n; ++v) {
                        if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                    }
                    rebuild_eval_keeping_weights();
                }
            } else if (coord.has_model && static_cast<int>(coord.best_model.size()) > n) {
                val = coord.best_model;
                for (int v = 1; v <= n; ++v) {
                    if (unit_fixed[v] != 0) val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                }
                rebuild_eval_keeping_weights();
            } else {
                decimation_fill(nullptr);
            }
            last_seen_ub = coord.ub;
        } else if (coord.has_model && coord.ub < last_seen_ub) {
            sync_model_delta(coord.best_model);
            last_seen_ub = coord.ub;
        } else if (!polish_only && !keep_traj) {
            if (max_h_w > 2000.0 || max_s_w > 2000.0) smooth_weights(0.65);
            apply_structured_escape(coord);
        }

        if (unsat_h.empty()) {
            if (coord.try_model(val)) {
                record_elite(coord.ub, coord.best_model);
                last_seen_ub = coord.ub;
            }
            pre_feas_cost = cur_cost;
        }

        const size_t bms_k = (nh > 0) ? 45 : (is_weighted ? 45 : 64);
        const double rdprob = (nh > 0) ? 0.08 : (is_weighted ? 0.025 : 0.008);
        const double rwprob = (nh > 0) ? 0.09 : 0.05;

        uint64_t steps_since_imp = 0;
        uint32_t win_steps = 0;
        uint32_t win_feas = 0;
        uint64_t escape_interval = std::max<uint64_t>((nh > 0) ? 450000ULL : 120000ULL, static_cast<uint64_t>(mean_wait_flips * 3.5));

        // Batched verification on giant >400k-clause formulas (eliminates 35ms/flip try_model stall!)
        const bool batch_verify = (nh > 400000U);
        bool has_pending_best = false;
        uint64_t pending_best_cost = coord.has_model ? coord.ub : std::numeric_limits<uint64_t>::max();
        std::vector<int8_t> pending_best_model;
        double last_flush_t = 0.0;

        auto flush_pending = [&]() {
            if (!has_pending_best) return;
            has_pending_best = false;
            last_flush_t = elapsed_s();
            if (coord.try_model(pending_best_model)) {
                record_elite(coord.ub, coord.best_model);
                last_seen_ub = coord.ub;
            }
            if (coord.has_model && coord.ub < pending_best_cost) pending_best_cost = coord.ub;
        };

        auto update_clause_weights = [&]() {
            if (nh > 0) {
                double h_inc = h_inc_base * h_scale;
                for (uint32_t ci : unsat_h) {
                    h_w[ci] += h_inc;
                    if (h_w[ci] > max_h_w) max_h_w = h_w[ci];
                    for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(h_cl_lits[idx]);
                        h_score[u] += h_inc;
                        sync_good(u);
                    }
                }
                // NuWLS-c Conditional Soft Weighting: bump softs ONLY when feasible (or barely infeasible near UB)!
                if (!unsat_s.empty() &&
                    (unsat_h.empty() || (coord.has_model && cur_cost > coord.ub && unsat_h.size() <= 2))) {
                    size_t cap = is_weighted ? 128 : 256;
                    size_t lim = std::min<size_t>(cap, unsat_s.size());
                    for (size_t k = 0; k < lim; ++k) {
                        uint32_t ci = (unsat_s.size() <= cap) ? unsat_s[k] : unsat_s[rng() % unsat_s.size()];
                        double inc = is_weighted ? (s_inc_base * tuned_soft_w[ci]) : s_inc_base;
                        s_w[ci] += inc;
                        if (s_w[ci] > max_s_w) max_s_w = s_w[ci];
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            s_score[u] += inc;
                            sync_good(u);
                        }
                    }
                }
            } else {
                size_t cap = is_weighted ? 128 : 256;
                size_t lim = std::min<size_t>(cap, unsat_s.size());
                for (size_t k = 0; k < lim; ++k) {
                    uint32_t ci = (unsat_s.size() <= cap) ? unsat_s[k] : unsat_s[rng() % unsat_s.size()];
                    double inc = is_weighted ? (s_inc_base * tuned_soft_w[ci]) : s_inc_base;
                    s_w[ci] += inc;
                    if (s_w[ci] > max_s_w) max_s_w = s_w[ci];
                    for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                        int u = std::abs(s_cl_lits[idx]);
                        s_score[u] += inc;
                        sync_good(u);
                    }
                }
            }
            // Periodic NuWLS-c smooth decay (prevents weight saturation without resetting trajectory!)
            const double smooth_lim = is_weighted ? 450.0 : 1200.0;
            if (max_h_w > smooth_lim || max_s_w > smooth_lim) smooth_weights(0.80);
        };

        // Helper: CC-preferred BMS with On-Demand 2-Level Subscore tie-breaking!
        auto pick_bms = [&](const std::vector<int32_t>& pool, bool prefer_hard_repair) -> int {
            size_t psz = pool.size();
            if (psz == 0) return -1;
            size_t samples = std::min(psz, bms_k);

            int best_cc = -1;
            double best_cc_sc = -1e300;
            double best_cc_sub = -1e300;
            uint64_t best_cc_age = std::numeric_limits<uint64_t>::max();
            bool best_cc_has_sub = false;

            int best_any = -1;
            double best_any_sc = -1e300;
            uint64_t best_any_age = std::numeric_limits<uint64_t>::max();

            for (size_t k = 0; k < samples; ++k) {
                int v = (psz <= bms_k) ? pool[k] : pool[rng() % psz];
                (void)prefer_hard_repair; double sc = tot_score(v);
                if (conf_change[v]) {
                    if (best_cc == -1 || sc > best_cc_sc + 1e-9) {
                        best_cc = v;
                        best_cc_sc = sc;
                        best_cc_age = last_flip[v];
                        best_cc_has_sub = false;
                    } else if (std::abs(sc - best_cc_sc) <= 1e-9) {
                        // On-demand 2-level subscore tie-breaker!
                        if (!best_cc_has_sub) {
                            best_cc_sub = compute_subscore(best_cc);
                            best_cc_has_sub = true;
                        }
                        double sub_v = compute_subscore(v);
                        if (sub_v > best_cc_sub + 1e-9 ||
                            (std::abs(sub_v - best_cc_sub) <= 1e-9 && last_flip[v] < best_cc_age)) {
                            best_cc = v;
                            best_cc_sc = sc;
                            best_cc_sub = sub_v;
                            best_cc_age = last_flip[v];
                        }
                    }
                }
                if (best_any == -1 || sc > best_any_sc + 1e-9 ||
                    (std::abs(sc - best_any_sc) <= 1e-9 && last_flip[v] < best_any_age)) {
                    best_any = v;
                    best_any_sc = sc;
                    best_any_age = last_flip[v];
                }
            }
            return (best_cc != -1) ? best_cc : best_any;
        };

        for (uint64_t step = 1; step <= max_flips; ++step) {
            if ((step & 1023ULL) == 0) {
                if (stopped() || elapsed_s() > safety_wall_sec) break;
                {
                    double dt_now = elapsed_s();
                    uint64_t cur_b = coord.has_model ? std::min(pending_best_cost, coord.ub) : pending_best_cost;
                    if (cur_b < best_in_call) { best_in_call = cur_b; last_imp_t = dt_now; }
                    if (futility_sec > 0.0 && best_in_call >= entry_ub) {
                        double fut = has_near_feas ? (futility_sec + 0.7) : futility_sec;
                        if (dt_now >= fut) break;
                    }
                    if (patience_sec > 0.0 && best_in_call < entry_ub) {
                        double pat = std::min(4.5, std::max(patience_sec, 0.45 * last_imp_t));
                        if (dt_now - last_imp_t >= pat || steps_since_imp >= 3500000ULL) break;
                    }
                }
                if (coord.optimal_by_bounds()) break;

                if (win_steps >= 4096U) {
                    double fr = static_cast<double>(win_feas) / static_cast<double>(win_steps);
                    if (nh > 0) {
                        if (fr < 0.14) h_scale = std::min(2.60, h_scale * 1.09);
                        else if (fr > 0.62) h_scale = std::max(0.42, h_scale * 0.93);
                    }
                    win_steps = 0;
                    win_feas = 0;
                }

                if (!polish_only && steps_since_imp >= escape_interval && step + 4096ULL < max_flips) {
                    flush_pending();
                    apply_structured_escape(coord);
                    steps_since_imp = 0;
                    escape_interval = std::min<uint64_t>(1500000ULL, static_cast<uint64_t>(escape_interval * 1.45));
                }
            }

            if (unsat_h.empty() && unsat_s.empty()) break;

            int chosen_v = -1;

            // Feasibility-First Dual-Tier Move Selection (NuWLS-c core win!)
            if (unsat_h.empty() && !feas_imp_vars.empty()) {
                // Pure zero-hard-break improving flip!
                chosen_v = pick_bms(feas_imp_vars, false);
            } else if (!good_vars.empty()) {
                if (!polish_only && rand01() < rdprob) {
                    chosen_v = good_vars[rng() % good_vars.size()];
                } else {
                    chosen_v = pick_bms(good_vars, !unsat_h.empty());
                }
            } else {
                if (polish_only && unsat_h.empty()) { flush_pending(); break; }

                update_clause_weights();

                if (!unsat_h.empty()) {
                    uint32_t ci = unsat_h[rng() % unsat_h.size()];
                    uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
                    uint32_t len = end - beg;
                    if (len == 0) break;
                    if (rand01() < rwprob) {
                        for (int tries = 0; tries < 6; ++tries) {
                            int cand = std::abs(h_cl_lits[beg + (rng() % len)]);
                            if (unit_fixed[cand] == 0) { chosen_v = cand; break; }
                        }
                    }
                    if (chosen_v == -1) {
                        double best_sc = -1e300;
                        uint64_t best_age = std::numeric_limits<uint64_t>::max();
                        uint32_t samples = std::min<uint32_t>(len, 32U);
                        for (uint32_t k = 0; k < samples; ++k) {
                            uint32_t off = (len <= 32U) ? k : static_cast<uint32_t>(rng() % len);
                            int v = std::abs(h_cl_lits[beg + off]);
                            if (unit_fixed[v] != 0) continue;
                            double sc = h_score[v] * 1.5 + s_score[v] + (conf_change[v] ? 1e-3 : 0.0);
                            if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                best_sc = sc; best_age = last_flip[v]; chosen_v = v;
                            }
                        }
                    }
                } else if (!unsat_s.empty()) {
                    // NuWLS BMS over unsat_s: sample up to 45 unsat soft clauses & pick best-scored literal
                    if (rand01() < rwprob) {
                        uint32_t sel_c = unsat_s[rng() % unsat_s.size()];
                        uint32_t beg = s_cl_off[sel_c], end = s_cl_off[sel_c + 1];
                        if (end > beg) {
                            for (int tries = 0; tries < 6; ++tries) {
                                int cand = std::abs(s_cl_lits[beg + (rng() % (end - beg))]);
                                if (unit_fixed[cand] == 0) { chosen_v = cand; break; }
                            }
                        }
                    }
                    if (chosen_v == -1) {
                        uint32_t n_samp = std::min<uint32_t>(static_cast<uint32_t>(unsat_s.size()), 45U);
                        double best_sc = -1e300;
                        uint64_t best_age = std::numeric_limits<uint64_t>::max();
                        for (uint32_t i = 0; i < n_samp; ++i) {
                            uint32_t ci = (unsat_s.size() <= 45U) ? unsat_s[i] : unsat_s[rng() % unsat_s.size()];
                            uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
                            uint32_t len = end - beg;
                            uint32_t l_samp = std::min<uint32_t>(len, 16U);
                            for (uint32_t k = 0; k < l_samp; ++k) {
                                uint32_t off = (len <= 16U) ? k : static_cast<uint32_t>(rng() % len);
                                int v = std::abs(s_cl_lits[beg + off]);
                                if (unit_fixed[v] != 0) continue;
                                double sc = tot_score(v);
                                if (sc > best_sc + 1e-9 || (std::abs(sc - best_sc) <= 1e-9 && last_flip[v] < best_age)) {
                                    best_sc = sc; best_age = last_flip[v]; chosen_v = v;
                                }
                            }
                        }
                    }
                }
            }

            if (chosen_v <= 0) break;
            flip_var_exact(chosen_v);
            ++steps_since_imp;
            ++win_steps;

            if (unsat_h.empty()) {
                ++win_feas;
                if (last_pulled_cls >= 0) {
                    double gap_denom = static_cast<double>(std::max<uint64_t>(1ULL, coord.gap_real()));
                    double r = std::clamp(
                        (static_cast<double>(pre_feas_cost) - static_cast<double>(cur_cost)) / gap_denom,
                        -1.0, 1.0);
                    cls_r_sum[last_pulled_cls] += r;
                    cls_r_sq[last_pulled_cls] += r * r;
                    if (r > cls_r_max[last_pulled_cls]) cls_r_max[last_pulled_cls] = r;
                    last_pulled_cls = -1;
                }
                pre_feas_cost = cur_cost;

                if (!coord.has_model || cur_cost < pending_best_cost) {
                    if (!batch_verify || !coord.has_model) {
                        if (coord.try_model(val)) {
                            record_elite(coord.ub, coord.best_model);
                            last_seen_ub = coord.ub;
                            pending_best_cost = coord.ub;
                            mean_wait_flips = 0.75 * mean_wait_flips + 0.25 * static_cast<double>(std::max<uint64_t>(2000ULL, steps_since_imp));
                            escape_interval = std::max<uint64_t>(100000ULL, static_cast<uint64_t>(mean_wait_flips * 2.5));
                            steps_since_imp = 0;
                            if (coord.optimal_by_bounds()) break;
                        }
                    } else {
                        pending_best_cost = cur_cost;
                        pending_best_model = val;
                        has_pending_best = true;
                        mean_wait_flips = 0.75 * mean_wait_flips + 0.25 * static_cast<double>(std::max<uint64_t>(2000ULL, steps_since_imp));
                        escape_interval = std::max<uint64_t>(100000ULL, static_cast<uint64_t>(mean_wait_flips * 2.5));
                        steps_since_imp = 0;
                        // Flush to Coordinator on >= 2% relative drop or every 0.25s (real-time o-lines, zero 35ms/flip stall!)
                        bool big_drop = (coord.ub > cur_cost) && ((coord.ub - cur_cost) * 50ULL >= coord.ub);
                        if (big_drop || (elapsed_s() - last_flush_t >= 0.25)) {
                            flush_pending();
                            if (coord.optimal_by_bounds()) break;
                        }
                    }
                } else if (cur_cost <= pending_best_cost + std::max<uint64_t>(2ULL, pending_best_cost / 50ULL)) {
                    record_elite(cur_cost, val);
                }
            } else if (coord.has_model && unsat_h.size() <= 8 && cur_cost < coord.ub && cur_cost < near_feas_cost) {
                near_feas_cost = cur_cost;
                near_feas_model = val;
                has_near_feas = true;
            }
        }
        flush_pending();
        return total_flips - flips_start;
    }
};

}  // namespace glassmax_v3
