#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "v3_engine.hpp"
#include "wcnf.hpp"

namespace glassmax_v3 {

// ============================================================================
// 1. ScopedTorcPhases (Nadel 2019 — Optimal-Objective Polarity)
//    Forces CaDiCaL decision polarity to -b (0-penalty) ONLY on active
//    objective literals during LSU calls, leaving non-objective variables
//    free to re-solve hard constraints out of the old incumbent basin!
// ============================================================================
struct TorcController {
    bool initialized = false;
    bool initial_tsb_done = false;
    uint64_t last_seeded_ub = std::numeric_limits<uint64_t>::max();

    void init(CaDiCaL::Solver& s, const std::vector<std::pair<uint64_t, int>>& init_obj, int orig_vars) {
        std::vector<int> lits;
        lits.reserve(init_obj.size());
        for (const auto& [w, b] : init_obj) lits.push_back(b);
        double density = static_cast<double>(init_obj.size()) / static_cast<double>(std::max(1, orig_vars));
        CaDiCaL::GlassBox::set_torc_targets(s, lits, density > 0.50);
        initialized = true;
    }

    template <typename SatLitFn>
    void on_new_incumbent(CaDiCaL::Solver& s, uint64_t cur_ub, int orig_vars,
                          const std::vector<std::pair<uint64_t, int>>& obj,
                          const std::vector<int8_t>& best_model, SatLitFn&& lit_sat) {
        if (!initialized || best_model.empty() || cur_ub >= last_seeded_ub) return;
        last_seeded_ub = cur_ub;
        CaDiCaL::GlassBox::update_torc_cons_from_model(s, best_model, orig_vars);

        if (!initial_tsb_done) {
            initial_tsb_done = true;
            std::vector<std::pair<uint64_t, int>> fals;
            fals.reserve(std::min<size_t>(obj.size(), 4096));
            uint64_t min_w = std::numeric_limits<uint64_t>::max(), max_w = 0;
            for (size_t i = obj.size(); i-- > 0;) {
                int b = obj[i].second;
                if (!lit_sat(b, best_model)) {
                    uint64_t w = obj[i].first;
                    fals.push_back({w, b});
                    if (w < min_w) min_w = w;
                    if (w > max_w) max_w = w;
                }
            }
            if (!fals.empty() && max_w > min_w) {
                size_t st = (fals.size() > 2048) ? (fals.size() - 2048) : 0;
                std::vector<int> flits;
                std::vector<double> wn;
                flits.reserve(fals.size() - st);
                wn.reserve(fals.size() - st);
                double span = static_cast<double>(max_w - min_w);
                for (size_t i = st; i < fals.size(); ++i) {
                    flits.push_back(fals[i].second);
                    double r = static_cast<double>(fals[i].first - min_w) / span;
                    wn.push_back(0.2 + 0.8 * r);
                }
                // Apply weighted TSB once post-INITSAT without wiping live saved/target phases
                CaDiCaL::GlassBox::apply_tsb(s, flits, wn, 1.5);
            }
        }
        CaDiCaL::GlassBox::prepare_torc_call(s, 0ULL);
    }
};

class ScopedTorcPhases {
public:
    CaDiCaL::Solver& s;
    ScopedTorcPhases(CaDiCaL::Solver& solver, const std::vector<int>&, size_t = 0) : s(solver) {
        CaDiCaL::GlassBox::set_torc_enabled(s, true);
    }
    ~ScopedTorcPhases() { CaDiCaL::GlassBox::set_torc_enabled(s, false); }
};

// ============================================================================
// 2. CompactWeightedAdder: Balanced FIFO Half-Sided Binary Adder Tree
//    - 100% monotonically sound (2c + s >= a + b + d) & complete
//    - __uint128_t bounds (zero overflow on 10^16 weights!)
//    - Zero aux variables per add_leq(), handles empty bit columns cleanly
// ============================================================================
class CompactWeightedAdder {
public:
    std::vector<int> out_bits;       // out_bits[i] == 0 means bit i is identically false
    __uint128_t max_sum = 0;
    size_t clauses_added = 0;
    bool built = false;

    static uint64_t estimate_clauses(const std::vector<std::pair<uint64_t, int>>& wlits) {
        if (wlits.empty()) return 0;
        uint64_t total_bits = 0;
        for (const auto& [w, b] : wlits) {
            total_bits += static_cast<uint64_t>(__builtin_popcountll(w));
        }
        // Each full adder consumes 1 net bit and adds 7 clauses; upper bound ~ 4.2 * total_bits
        return total_bits * 5ULL + 128ULL;
    }

    template <typename StopFn>
    bool build(CaDiCaL::Solver& s, int& next_var,
               const std::vector<std::pair<uint64_t, int>>& wlits,
               uint64_t max_clauses, StopFn&& stop_fn) {
        out_bits.clear();
        max_sum = 0;
        clauses_added = 0;
        built = false;
        if (wlits.empty()) return false;

        std::vector<std::vector<int>> cols;
        cols.reserve(128);
        for (const auto& [w, b] : wlits) {
            if (w == 0) continue;
            max_sum += static_cast<__uint128_t>(w);
            uint64_t tmp = w;
            while (tmp) {
                int bit = __builtin_ctzll(tmp);
                tmp &= (tmp - 1ULL);
                if (static_cast<size_t>(bit) >= cols.size()) cols.resize(static_cast<size_t>(bit) + 1);
                cols[static_cast<size_t>(bit)].push_back(b);
            }
        }
        if (cols.empty()) return false;

        out_bits.reserve(cols.size() + 16);
        for (size_t b = 0; b < cols.size(); ++b) {
            size_t head = 0;
            while (cols[b].size() - head >= 3) {
                if ((clauses_added & 4095U) == 0 && (stop_fn() || clauses_added > max_clauses)) return false;
                int x = cols[b][head++];
                int y = cols[b][head++];
                int z = cols[b][head++];
                int sum_v = next_var++;
                int car_v = next_var++;
                // Half-sided Full Adder (7 monotonic clauses: 2*car_v + sum_v >= x + y + z)
                s.add(-x); s.add(car_v); s.add(sum_v); s.add(0);
                s.add(-y); s.add(car_v); s.add(sum_v); s.add(0);
                s.add(-z); s.add(car_v); s.add(sum_v); s.add(0);
                s.add(-x); s.add(-y); s.add(car_v); s.add(0);
                s.add(-x); s.add(-z); s.add(car_v); s.add(0);
                s.add(-y); s.add(-z); s.add(car_v); s.add(0);
                s.add(-x); s.add(-y); s.add(-z); s.add(sum_v); s.add(0);
                clauses_added += 7;
                cols[b].push_back(sum_v);
                if (b + 1 >= cols.size()) cols.emplace_back();
                cols[b + 1].push_back(car_v);
            }
            if (cols[b].size() - head == 2) {
                if ((clauses_added & 4095U) == 0 && (stop_fn() || clauses_added > max_clauses)) return false;
                int x = cols[b][head++];
                int y = cols[b][head++];
                int sum_v = next_var++;
                int car_v = next_var++;
                // Half-sided Half Adder (3 monotonic clauses: 2*car_v + sum_v >= x + y)
                s.add(-x); s.add(car_v); s.add(sum_v); s.add(0);
                s.add(-y); s.add(car_v); s.add(sum_v); s.add(0);
                s.add(-x); s.add(-y); s.add(car_v); s.add(0);
                clauses_added += 3;
                cols[b].push_back(sum_v);
                if (b + 1 >= cols.size()) cols.emplace_back();
                cols[b + 1].push_back(car_v);
            }
            out_bits.push_back((cols[b].size() - head == 1) ? cols[b][head] : 0);
        }
        built = true;
        return true;
    }

    // Enforce (sum <= K). If act == 0, commits permanently at Level 0; else gated by (-act v ...).
    void add_leq(CaDiCaL::Solver& s, int act, __uint128_t K) const {
        if (!built || K >= max_sum) return;
        std::vector<int> prefix_ones;
        prefix_ones.reserve(out_bits.size());

        for (size_t idx = out_bits.size(); idx-- > 0;) {
            bool k_one = (idx < 128) && (((K >> idx) & static_cast<__uint128_t>(1)) != 0);
            int bit_lit = out_bits[idx];
            if (k_one) {
                if (bit_lit == 0) {
                    // out[idx] == 0 < 1 == K[idx] unconditionally -> all lower bits are free!
                    break;
                }
                prefix_ones.push_back(-bit_lit);
            } else {
                if (bit_lit == 0) continue;
                if (act != 0) s.add(-act);
                s.add(-bit_lit);
                for (int pl : prefix_ones) s.add(pl);
                s.add(0);
            }
        }
    }
};

// ============================================================================
// 2B. CompactGTE: Exact Arc-Consistent Generalized Totalizer (Joshi et al.)
//     Dry-run simulates the full balanced merge tree in memory FIRST so CaDiCaL
//     never sees a single clause unless total clauses <= max_clauses!
// ============================================================================
class CompactGTE {
public:
    std::vector<std::pair<uint64_t, int>> outputs;  // sorted strictly ascending: out[i] TRUE iff sum >= w
    size_t clauses_added = 0;
    bool built = false;

    template <typename StopFn>
    bool build(CaDiCaL::Solver& s, int& next_var,
               const std::vector<std::pair<uint64_t, int>>& wlits,
               uint64_t cap_sum, uint64_t max_clauses, StopFn&& stop_fn) {
        outputs.clear();
        clauses_added = 0;
        built = false;
        if (wlits.empty() || cap_sum == 0) return false;

        std::vector<std::pair<uint64_t, int>> items;
        items.reserve(wlits.size());
        for (const auto& [w, b] : wlits) {
            if (w > 0) items.push_back({std::min<uint64_t>(w, cap_sum), b});
        }
        if (items.empty()) return false;
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        // Group into distinct weight classes (each identical-weight class uses a bounded LazyTotalizer!)
        struct WClass {
            uint64_t w;
            size_t co;
            std::vector<int> lits;
        };
        std::vector<WClass> classes;
        for (size_t i = 0; i < items.size(); ) {
            uint64_t wc = items[i].first;
            size_t j = i + 1;
            while (j < items.size() && items[j].first == wc) ++j;
            uint64_t need_k = (cap_sum + wc - 1ULL) / wc;
            size_t co = static_cast<size_t>(std::min<uint64_t>(j - i, std::max<uint64_t>(1ULL, need_k)));
            std::vector<int> clits;
            clits.reserve(j - i);
            for (size_t k = i; k < j; ++k) clits.push_back(items[k].second);
            classes.push_back({wc, co, std::move(clits)});
            i = j;
        }

        // Exact clause count of LazyTotalizer::build(m, co) without mutating solver
        std::function<uint64_t(size_t, size_t)> sim_tot = [&](size_t m, size_t c) -> uint64_t {
            if (m <= 1) return 0;
            size_t m1 = m / 2, m2 = m - m1;
            size_t l = std::min(m1, c), r = std::min(m2, c);
            uint64_t cl = sim_tot(m1, c) + sim_tot(m2, c);
            size_t co = std::min(c, l + r);
            cl += (co > 1 ? co - 1 : 0) + std::min(l, co) + std::min(r, co);
            for (size_t i = 0; i < l && i + 1 < co; ++i) {
                cl += std::min(r, co - 1 - i);
            }
            return cl;
        };

        // Phase 1: Dry-run Class-Totalizer + Order-Pruned GTE merge with ZERO solver mutation
        uint64_t sim_clauses = 0;
        std::vector<std::vector<uint64_t>> q_sim;
        q_sim.reserve(classes.size() * 2 + 2);
        for (const auto& cls : classes) {
            if (stop_fn()) return false;
            sim_clauses += sim_tot(cls.lits.size(), cls.co);
            if (sim_clauses > max_clauses) return false;
            std::vector<uint64_t> wts;
            wts.reserve(cls.co);
            for (size_t k = 1; k <= cls.co; ++k) {
                wts.push_back(std::min<uint64_t>(cap_sum, cls.w * static_cast<uint64_t>(k)));
            }
            q_sim.push_back(std::move(wts));
        }

        size_t sim_head = 0;
        while (q_sim.size() - sim_head > 1) {
            if (stop_fn()) return false;
            const auto& L = q_sim[sim_head++];
            const auto& R = q_sim[sim_head++];

            std::vector<uint64_t> wts;
            wts.reserve(std::min<size_t>(cap_sum + 1, L.size() + R.size() + L.size() * R.size()));
            for (uint64_t w1 : L) wts.push_back(w1);
            for (uint64_t w2 : R) wts.push_back(w2);

            uint64_t cross_cl = 0;
            for (uint64_t w1 : L) {
                if (w1 >= cap_sum) break;
                for (uint64_t w2 : R) {
                    if (w2 >= cap_sum) break;
                    ++cross_cl;
                    if (w1 + w2 >= cap_sum) {
                        wts.push_back(cap_sum);
                        break;  // Order chain on R subsumes all larger w2!
                    }
                    wts.push_back(w1 + w2);
                }
            }
            std::sort(wts.begin(), wts.end());
            wts.erase(std::unique(wts.begin(), wts.end()), wts.end());

            uint64_t node_cl = static_cast<uint64_t>(L.size()) + static_cast<uint64_t>(R.size()) +
                               cross_cl + (wts.size() > 1 ? static_cast<uint64_t>(wts.size() - 1) : 0ULL);
            if (sim_clauses + node_cl > max_clauses) return false;
            sim_clauses += node_cl;
            q_sim.push_back(std::move(wts));
        }

        // Phase 2: Emit Class LazyTotalizers + Order-Pruned GTE bottom-up (guaranteed <= max_clauses)
        using NodeOut = std::vector<std::pair<uint64_t, int>>;
        std::vector<NodeOut> q_emit;
        q_emit.reserve(classes.size() * 2 + 2);
        for (const auto& cls : classes) {
            if (stop_fn()) return false;
            NodeOut node;
            if (cls.lits.size() == 1) {
                node.push_back({std::min<uint64_t>(cap_sum, cls.w), cls.lits[0]});
            } else {
                LazyTotalizer tot;
                if (!tot.build(s, next_var, cls.lits, cls.co, stop_fn)) return false;
                clauses_added += tot.clauses_added;
                node.reserve(tot.root_out.size());
                for (size_t k = 0; k < tot.root_out.size(); ++k) {
                    node.push_back({std::min<uint64_t>(cap_sum, cls.w * static_cast<uint64_t>(k + 1)), tot.root_out[k]});
                }
            }
            q_emit.push_back(std::move(node));
        }

        size_t emit_head = 0;
        while (q_emit.size() - emit_head > 1) {
            if (stop_fn()) return false;
            const auto& L = q_emit[emit_head++];
            const auto& R = q_emit[emit_head++];

            std::vector<uint64_t> sums;
            sums.reserve(L.size() + R.size() + 64);
            for (const auto& p : L) sums.push_back(p.first);
            for (const auto& p : R) sums.push_back(p.first);
            for (const auto& p1 : L) {
                if (p1.first >= cap_sum) break;
                for (const auto& p2 : R) {
                    if (p2.first >= cap_sum) break;
                    if (p1.first + p2.first >= cap_sum) {
                        sums.push_back(cap_sum);
                        break;
                    }
                    sums.push_back(p1.first + p2.first);
                }
            }
            std::sort(sums.begin(), sums.end());
            sums.erase(std::unique(sums.begin(), sums.end()), sums.end());

            NodeOut out;
            out.reserve(sums.size());
            std::unordered_map<uint64_t, int> sum_var;
            sum_var.reserve(sums.size() * 2 + 4);
            for (uint64_t sv : sums) {
                int v = next_var++;
                out.push_back({sv, v});
                sum_var[sv] = v;
            }
            for (const auto& [w1, l1] : L) {
                s.add(-l1); s.add(sum_var[w1]); s.add(0);
                ++clauses_added;
            }
            for (const auto& [w2, l2] : R) {
                s.add(-l2); s.add(sum_var[w2]); s.add(0);
                ++clauses_added;
            }
            for (const auto& [w1, l1] : L) {
                if (w1 >= cap_sum) break;
                if ((clauses_added & 4095U) == 0 && stop_fn()) return false;
                for (const auto& [w2, l2] : R) {
                    if (w2 >= cap_sum) break;
                    uint64_t ws = (w1 <= cap_sum - w2) ? (w1 + w2) : cap_sum;
                    s.add(-l1); s.add(-l2); s.add(sum_var[ws]); s.add(0);
                    ++clauses_added;
                    if (ws >= cap_sum) break;
                }
            }
            // Monotonic order chain on every internal node so parent pruning & BCP remain exact!
            for (size_t j = 0; j + 1 < out.size(); ++j) {
                s.add(-out[j + 1].second);
                s.add(out[j].second);
                s.add(0);
                ++clauses_added;
            }
            q_emit.push_back(std::move(out));
        }

        outputs = std::move(q_emit[emit_head]);
        built = true;
        return true;
    }

    // Enforce weighted sum <= K (when act == 0, unit at Level 0; else gated by act)
    void add_leq(CaDiCaL::Solver& s, int act, __uint128_t K) const {
        if (!built || outputs.empty()) return;
        for (const auto& [w, lit] : outputs) {
            if (static_cast<__uint128_t>(w) > K) {
                if (act != 0) s.add(-act);
                s.add(-lit);
                s.add(0);
                return;
            }
        }
    }
};

// ============================================================================
// 3. SingleWarmWeightedEngine: Unified Single-Warm Weighted Anytime Engine
//    Combines on ONE warm CaDiCaL solver (ZERO cold primal_solver!):
//      (A) Disjoint Global UB Hardening (O(1) amortized on sorted init_obj)
//      (B) Exact __uint128_t Strict BMO Tier Peeling (LazyTotalizer / Adder)
//      (C) Exact Single-Warm CompactWeightedAdder (with Torc + Level-0 BCP)
//      (D) Progressive Weight-Clustered LSU (4..12-bit Soft-BMO waves) +
//          Heavy-Window Exact LNS Adder for massive N / 10^15 weight ranges!
// ============================================================================
class SingleWarmWeightedEngine {
public:
    TorcController* torc_ctrl = nullptr;
    // Peeling cursor on init_obj (which is sorted descending by scaled weight w_sc)
    size_t peeled_end = 0;               // [0 .. peeled_end) are proven-optimal BMO tiers!
    __uint128_t bmo_locked_lb_sc = 0;    // Exact scaled LB locked from completed BMO tiers
    size_t hardened_count = 0;
    size_t bmo_tiers_peeled = 0;

    // Active (in-progress) BMO tier state so we can pause & resume across scheduler slices!
    struct ActiveBMOTier {
        bool active = false;
        size_t beg = 0;
        size_t end = 0;
        uint64_t tier_gcd = 1;
        bool uniform = false;
        bool is_last = false;
        __uint128_t fixed_lb_sc = 0;
        __uint128_t committed_cost = (~static_cast<__uint128_t>(0)) >> 2;
        std::vector<std::pair<uint64_t, int>> lits;  // scaled by tier_gcd
        LazyTotalizer tot;
        CompactWeightedAdder adder;
    } cur_bmo;

    bool bmo_exhausted = false;          // True once top of remainder is non-BMO or too large

    // Exact Single-Warm Remainder Encoding (LazyTotalizer / 2-Class Frontier / CompactGTE / CompactWeightedAdder)
    enum ExactMode { EXACT_NONE = 0, EXACT_ADDER = 1, EXACT_TOT1 = 2, EXACT_FRONTIER2 = 3, EXACT_GTE = 4 };
    ExactMode exact_mode = EXACT_NONE;
    CompactWeightedAdder exact_rem_adder;
    CompactGTE exact_rem_gte;
    LazyTotalizer exact_rem_tot1;
    LazyTotalizer exact_rem_tot2;
    uint64_t exact_w1 = 0, exact_w2 = 0;
    size_t exact_frontier_cl = 0;
    bool exact_rem_active = false;
    bool exact_rem_level0_committed = false;
    uint64_t exact_rem_gcd = 1;
    __uint128_t exact_rem_base_lb_sc = 0;
    __uint128_t exact_rem_committed_K = (~static_cast<__uint128_t>(0)) >> 2;
    std::vector<std::pair<uint64_t, int>> exact_rem_lits;
    std::vector<int> exact_rem_obj_lits;
    int exact_lsu_step = 0;
    int bmo_lsu_step = 0;

    size_t exact_rem_clauses() const {
        if (exact_mode == EXACT_TOT1) return exact_rem_tot1.clauses_added;
        if (exact_mode == EXACT_FRONTIER2) return exact_rem_tot1.clauses_added + exact_rem_tot2.clauses_added + exact_frontier_cl;
        if (exact_mode == EXACT_GTE) return exact_rem_gte.clauses_added;
        return exact_rem_adder.clauses_added;
    }

    // Progressive Clustered-LSU state (when exact remainder doesn't fit)
    int cluster_bits = 6;                // 4 -> 6 -> 8 -> 10 -> 12 -> cycles with shifted band
    int cluster_band_shift = 0;
    uint64_t cluster_waves = 0;
    uint64_t window_waves = 0;

    // Disjoint Global Hardening: commits -b at Level 0 whenever w_real(b) > ub - disjoint_lb!
    // 100% sound (disjoint from OLL cores; only uses base_cost + init_lb + completed BMO + Level-0 fixed).
    template <typename CoordT>
    size_t harden_disjoint(
        CaDiCaL::Solver& s,
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t init_lb_scaled,
        uint64_t w_gcd,
        bool& dual_halted_safely) {

        if (!coord.has_model || peeled_end >= init_obj.size()) return 0;

        __uint128_t fixed_lb_sc = static_cast<__uint128_t>(init_lb_scaled) + bmo_locked_lb_sc;
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            if (s.fixed(init_obj[i].second) == 1) {
                fixed_lb_sc += static_cast<__uint128_t>(init_obj[i].first);
            }
        }
        __uint128_t lb_real = static_cast<__uint128_t>(wcnf.base_cost) +
                              fixed_lb_sc * static_cast<__uint128_t>(w_gcd);
        if (static_cast<__uint128_t>(coord.ub) <= lb_real) return 0;
        __uint128_t gap_sc = (static_cast<__uint128_t>(coord.ub) - lb_real) / static_cast<__uint128_t>(w_gcd);

        size_t newly = 0;
        // init_obj is sorted descending by weight -> break the instant w_sc <= gap_sc!
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            if (static_cast<__uint128_t>(init_obj[i].first) <= gap_sc) break;
            int b = init_obj[i].second;
            if (s.fixed(b) == 0) {
                s.add(-b);
                s.add(0);
                ++newly;
                ++hardened_count;
                dual_halted_safely = true;
            }
        }
        return newly;
    }

    // Try to detect & open the next strict BMO tier starting at peeled_end.
    // Strict theorem: gcd(w[beg..end-1]) > sum(w[end..N-1]) in __uint128_t!
    template <typename CoordT, typename SatLitFn, typename StopFn>
    bool open_next_bmo_tier(
        CaDiCaL::Solver& s,
        int& next_var,
        const CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t max_cl_budget,
        bool& dual_halted_safely,
        SatLitFn&& lit_sat,
        StopFn&& stop_fn,
        bool& out_proven_global_opt) {

        out_proven_global_opt = false;
        while (!cur_bmo.active && peeled_end < init_obj.size()) {
            if (stop_fn() || coord.optimal_by_bounds()) return false;

            // Skip already-fixed literals at the top of peeled_end!
            while (peeled_end < init_obj.size()) {
                int fx = s.fixed(init_obj[peeled_end].second);
                if (fx == 0) break;
                if (fx == 1) bmo_locked_lb_sc += static_cast<__uint128_t>(init_obj[peeled_end].first);
                ++peeled_end;
            }
            if (peeled_end >= init_obj.size()) {
                out_proven_global_opt = true;
                return false;
            }

            // Compute suffix sums over unfixed literals from peeled_end..N-1
            const size_t N = init_obj.size();
            __uint128_t total_rem = 0;
            for (size_t i = peeled_end; i < N; ++i) {
                if ((i & 4095U) == 0 && stop_fn()) return false;
                if (s.fixed(init_obj[i].second) == 0) {
                    total_rem += static_cast<__uint128_t>(init_obj[i].first);
                }
            }

            // Find minimal strict BMO prefix [peeled_end .. r] (preferring uniform-weight block first!)
            size_t found_end = 0;
            uint64_t found_gcd = 0;
            bool found_uniform = true;
            __uint128_t pref_sum = 0;
            uint64_t run_gcd = 0;
            uint64_t first_w = init_obj[peeled_end].first;
            bool all_eq = true;
            size_t unfixed_in_tier = 0;

            for (size_t i = peeled_end; i < N; ++i) {
                if ((i & 4095U) == 0 && stop_fn()) return false;
                if (s.fixed(init_obj[i].second) == 0) {
                    uint64_t wi = init_obj[i].first;
                    pref_sum += static_cast<__uint128_t>(wi);
                    run_gcd = (run_gcd == 0) ? wi : std::gcd(run_gcd, wi);
                    if (wi != first_w) all_eq = false;
                    ++unfixed_in_tier;
                }
                // Check strict BMO cut at boundary where next unfixed weight is strictly smaller (or end of array)
                bool at_weight_boundary = (i + 1 == N) || (init_obj[i + 1].first < init_obj[i].first);
                if (at_weight_boundary && run_gcd > 0) {
                    __uint128_t suf_sum = total_rem - pref_sum;
                    if (static_cast<__uint128_t>(run_gcd) > suf_sum) {
                        // Only peel as a BMO tier if either it's a strict proper prefix (suf_sum > 0)
                        // OR it's a uniform final tier! (Multi-weight final tier goes to ExactRemAdder.)
                        if (suf_sum > 0 || all_eq) {
                            found_end = i + 1;
                            found_gcd = run_gcd;
                            found_uniform = all_eq;
                            break;
                        }
                    }
                    // Don't scan past 4096 unfixed literals for a non-uniform BMO cut
                    if (!all_eq && unfixed_in_tier >= 4096) break;
                }
            }

            if (found_end == 0) {
                bmo_exhausted = true;
                return false;
            }

            // Collect unfixed literals in [peeled_end .. found_end) & current incumbent tier cost
            std::vector<std::pair<uint64_t, int>> tlits;
            std::vector<int> raw_lits;
            __uint128_t cur_t_cost = 0;
            __uint128_t tier_fixed_sc = 0;
            for (size_t i = peeled_end; i < found_end; ++i) {
                int b = init_obj[i].second;
                int fx = s.fixed(b);
                if (fx == 1) {
                    tier_fixed_sc += static_cast<__uint128_t>(init_obj[i].first);
                    continue;
                }
                if (fx == -1) continue;
                uint64_t sw = init_obj[i].first / found_gcd;
                tlits.push_back({sw, b});
                raw_lits.push_back(b);
                if (!lit_sat(b, coord.best_model)) cur_t_cost += static_cast<__uint128_t>(sw);
            }

            // Instant 0-SAT-call peel if cur_t_cost == 0!
            if (cur_t_cost == 0) {
                for (int b : raw_lits) {
                    s.add(-b);
                    s.add(0);
                }
                bmo_locked_lb_sc += tier_fixed_sc;
                dual_halted_safely = true;
                peeled_end = found_end;
                ++bmo_tiers_peeled;
                if (peeled_end >= N) {
                    out_proven_global_opt = true;
                    return false;
                }
                continue;  // Immediately try next BMO tier!
            }

            // Build exact LazyTotalizer (uniform) or CompactWeightedAdder (multi-weight) on warm dual_solver
            bool is_last_tier = (found_end >= N);
            if (!is_last_tier) {
                // Verify whether any unfixed literal remains after found_end
                bool any_after = false;
                for (size_t i = found_end; i < N; ++i) {
                    if (s.fixed(init_obj[i].second) == 0) { any_after = true; break; }
                }
                if (!any_after) is_last_tier = true;
            }

            int bmo_aux_beg = next_var;
            if (found_uniform) {
                size_t cap = static_cast<size_t>(std::min<__uint128_t>(tlits.size(), cur_t_cost + 1));
                uint64_t est = LazyTotalizer::estimate_clauses(raw_lits.size(), cap);
                if (est > max_cl_budget) {
                    bmo_exhausted = true;
                    return false;
                }
                if (!cur_bmo.tot.build(s, next_var, raw_lits, cap, stop_fn)) {
                    bmo_exhausted = true;
                    return false;
                }
            } else {
                uint64_t est = CompactWeightedAdder::estimate_clauses(tlits);
                if (est > max_cl_budget) {
                    bmo_exhausted = true;
                    return false;
                }
                if (!cur_bmo.adder.build(s, next_var, tlits, max_cl_budget, stop_fn)) {
                    bmo_exhausted = true;
                    return false;
                }
            }
            if (next_var > bmo_aux_beg) {
                CaDiCaL::GlassBox::set_optimistic_aux_phases(s, bmo_aux_beg, next_var - 1, true);
            }

            cur_bmo.active = true;
            cur_bmo.beg = peeled_end;
            cur_bmo.end = found_end;
            cur_bmo.tier_gcd = found_gcd;
            cur_bmo.uniform = found_uniform;
            cur_bmo.is_last = is_last_tier;
            cur_bmo.fixed_lb_sc = tier_fixed_sc;
            cur_bmo.lits = std::move(tlits);
            cur_bmo.committed_cost = cur_t_cost;
            dual_halted_safely = true;

            // Commit 100% B(ub)-valid Level-0 upper bound (sum(T) <= cur_t_cost)!
            if (cur_bmo.uniform) {
                if (cur_t_cost < cur_bmo.tot.root_size()) {
                    cur_bmo.tot.commit_unit_at_most(s, static_cast<uint64_t>(cur_t_cost));
                }
            } else {
                cur_bmo.adder.add_leq(s, 0, cur_t_cost);
            }
            return true;
        }
        return cur_bmo.active;
    }

    // Run a conflict/wall-budgeted BMO tier peeling slice (returns true iff GLOBAL OPTIMUM proven!)
    template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    bool run_bmo_slice(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t max_cl_budget,
        bool& dual_halted_safely,
        uint64_t& sat_calls,
        int conf_budget_total,
        double safety_wall,
        ExtractFn&& extract_model,
        SatLitFn&& lit_sat,
        StopFn&& stop_fn,
        TermFactory&& make_term,
        OnImproveFn&& on_improve) {

        if (bmo_exhausted || !coord.has_model || coord.optimal_by_bounds()) return coord.optimal_by_bounds();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);
        if (bmo_lsu_step == 0) {
            CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
        }

        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            bool global_opt = false;
            if (!cur_bmo.active) {
                if (!open_next_bmo_tier(s, next_var, coord, init_obj, max_cl_budget,
                                        dual_halted_safely, lit_sat, stop_fn, global_opt)) {
                    if (global_opt) return true;
                    break;
                }
            }

            // Recompute exact tier cost from current best_model
            __uint128_t t_cost = 0;
            std::vector<int> tier_obj_lits;
            tier_obj_lits.reserve(cur_bmo.lits.size());
            for (const auto& [sw, b] : cur_bmo.lits) {
                tier_obj_lits.push_back(b);
                if (!lit_sat(b, coord.best_model)) t_cost += static_cast<__uint128_t>(sw);
            }
            if (t_cost < cur_bmo.committed_cost) {
                cur_bmo.committed_cost = t_cost;
                if (cur_bmo.uniform) {
                    if (t_cost < cur_bmo.tot.root_size()) {
                        cur_bmo.tot.commit_unit_at_most(s, static_cast<uint64_t>(t_cost));
                    }
                } else {
                    cur_bmo.adder.add_leq(s, 0, t_cost);
                }
            }

            // If tier reached 0, peel immediately!
            if (t_cost == 0) {
                for (int b : tier_obj_lits) { s.add(-b); s.add(0); }
                bmo_locked_lb_sc += cur_bmo.fixed_lb_sc;
                peeled_end = cur_bmo.end;
                ++bmo_tiers_peeled;
                bmo_lsu_step = 0;
                bool was_last = cur_bmo.is_last;
                cur_bmo.active = false;
                if (was_last) {
                    CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
                    s.set("stabilizeonly", 0);
                    return true;
                }
                continue;
            }

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            auto term = make_term(rem);

            bool use_torc = ((bmo_lsu_step & 1) == 0);
            s.set("stabilizeonly", use_torc ? 1 : 0);
            if (use_torc) {
                if (torc_ctrl) torc_ctrl->on_new_incumbent(s, coord.ub, wcnf.orig_vars, cur_bmo.lits, coord.best_model, lit_sat);
                CaDiCaL::GlassBox::apply_aperture_torc(s, tier_obj_lits, coord.best_model, wcnf.orig_vars);
            } else {
                CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
            }

            int r = 0;
            uint64_t chunk_confs = 0;
            int chunk_lim = std::clamp(conf_budget_total - used, 400, 16000);
            if (cur_bmo.uniform) {
                uint64_t target_k = static_cast<uint64_t>(t_cost - 1);
                if (target_k >= cur_bmo.tot.root_size()) { bmo_exhausted = true; break; }
                std::unique_ptr<ScopedTorcPhases> torc;
                if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s, tier_obj_lits);
                s.connect_terminator(term.get());
                s.assume(cur_bmo.tot.at_most_lit(target_k));
                s.limit("conflicts", chunk_lim);
                uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                r = s.solve();
                chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                s.limit("conflicts", -1);
                s.disconnect_terminator();
                ++sat_calls;
            } else {
                int act = next_var++;
                cur_bmo.adder.add_leq(s, act, t_cost - 1);
                {
                    std::unique_ptr<ScopedTorcPhases> torc;
                    if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s, tier_obj_lits);
                    s.connect_terminator(term.get());
                    s.assume(act);
                    s.limit("conflicts", chunk_lim);
                    uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                    r = s.solve();
                    chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                    ++sat_calls;
                }
                // Deactivate temporary strict-improvement assumption clause cleanly!
                s.add(-act);
                s.add(0);
            }

            if (r == 10) {
                auto m = extract_model(s);
                if (coord.try_model(std::move(m))) {
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                    on_improve();
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                    bmo_lsu_step = 0;
                } else {
                    // Should not happen under strict BMO, guard against stall
                    break;
                }
            } else if (r == 20) {
                // Exact optimal cost of tier T proven == t_cost!
                // sum(T) <= t_cost is ALREADY locked at Level 0!
                bmo_locked_lb_sc += cur_bmo.fixed_lb_sc + t_cost * static_cast<__uint128_t>(cur_bmo.tier_gcd);
                peeled_end = cur_bmo.end;
                ++bmo_tiers_peeled;
                bmo_lsu_step = 0;
                bool was_last = cur_bmo.is_last;
                cur_bmo.active = false;
                if (was_last) {
                    CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
                    s.set("stabilizeonly", 0);
                    return true;  // All tiers peeled -> PROVEN GLOBAL OPTIMUM!
                }
            } else {
                if (chunk_confs >= 8000ULL) bmo_lsu_step ^= 1;
                int used_now = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
                if (used_now >= conf_budget_total || elapsed_s(t0) + 0.05 >= safety_wall || stop_fn()) {
                    break;  // Budget hit — pause tier cleanly, resume next slice!
                }
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
        s.set("stabilizeonly", 0);
        return coord.optimal_by_bounds();
    }

    // Try activating Exact Single-Warm CompactWeightedAdder on remaining unpeeled softs
    template <typename CoordT, typename StopFn>
    bool try_activate_exact_rem(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t init_lb_scaled,
        uint64_t w_gcd,
        uint64_t max_cl_budget,
        bool commit_level0,
        bool& dual_halted_safely,
        StopFn&& stop_fn,
        bool& out_proven_opt,
        bool allow_adder_fallback = true,
        bool allow_gte_full = true) {

        out_proven_opt = false;
        if (exact_rem_active) return true;
        if (cur_bmo.active || !coord.has_model || coord.optimal_by_bounds()) return false;

        std::vector<std::pair<uint64_t, int>> rem;
        rem.reserve(init_obj.size() - peeled_end);
        __uint128_t base_sc = static_cast<__uint128_t>(init_lb_scaled) + bmo_locked_lb_sc;
        uint64_t g = 0;

        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            int fx = s.fixed(b);
            if (fx == -1) continue;
            if (fx == 1) { base_sc += static_cast<__uint128_t>(init_obj[i].first); continue; }
            rem.push_back(init_obj[i]);
            g = (g == 0) ? init_obj[i].first : std::gcd(g, init_obj[i].first);
        }

        __uint128_t base_real = static_cast<__uint128_t>(wcnf.base_cost) +
                                base_sc * static_cast<__uint128_t>(w_gcd);
        if (static_cast<__uint128_t>(coord.ub) <= base_real) {
            out_proven_opt = true;
            return false;
        }
        if (rem.empty() || g == 0) {
            out_proven_opt = true;
            return false;
        }
        if (rem.size() > 18000) return false;

        for (auto& kv : rem) kv.first /= g;

        __uint128_t step = static_cast<__uint128_t>(w_gcd) * static_cast<__uint128_t>(g);
        __uint128_t rem_units = (static_cast<__uint128_t>(coord.ub) - base_real) / step;
        if (rem_units == 0) {
            out_proven_opt = true;
            return false;
        }
        uint64_t cap_u64 = (rem_units > 1000000ULL) ? 1000000ULL : static_cast<uint64_t>(rem_units);

        // Inspect distinct weight structure for Wave 3 cardinality / GTE routing
        std::vector<uint64_t> distinct_ws;
        distinct_ws.reserve(32);
        uint64_t max_rem_w = 0;
        for (const auto& [w, b] : rem) {
            if (w > max_rem_w) max_rem_w = w;
            if (distinct_ws.size() <= 24) {
                if (std::find(distinct_ws.begin(), distinct_ws.end(), w) == distinct_ws.end()) {
                    distinct_ws.push_back(w);
                }
            }
        }
        std::sort(distinct_ws.begin(), distinct_ws.end(), std::greater<uint64_t>());

        exact_mode = EXACT_NONE;
        exact_frontier_cl = 0;
        const int rem_aux_beg = next_var;

        // 1) Uniform remainder -> exact LazyTotalizer
        if (distinct_ws.size() == 1) {
            uint64_t w0 = distinct_ws[0];
            size_t tot_cap = static_cast<size_t>(std::min<uint64_t>(rem.size(), cap_u64 / w0 + 1ULL));
            uint64_t est_tot = LazyTotalizer::estimate_clauses(rem.size(), tot_cap);
            if (est_tot <= max_cl_budget) {
                std::vector<int> raw;
                raw.reserve(rem.size());
                for (const auto& [w, b] : rem) raw.push_back(b);
                if (exact_rem_tot1.build(s, next_var, raw, tot_cap, stop_fn)) {
                    exact_mode = EXACT_TOT1;
                }
            }
        }
        // 2) Two distinct weights (e.g. near-uniform w=[4,5]) -> exact 2-class Totalizer Frontier (zero aux carry!)
        else if (distinct_ws.size() == 2) {
            uint64_t w1 = distinct_ws[0], w2 = distinct_ws[1];
            std::vector<int> l1, l2;
            l1.reserve(rem.size());
            l2.reserve(rem.size());
            for (const auto& [w, b] : rem) {
                if (w == w1) l1.push_back(b);
                else l2.push_back(b);
            }
            size_t c1 = static_cast<size_t>(std::min<uint64_t>(l1.size(), cap_u64 / w1 + 1ULL));
            size_t c2 = static_cast<size_t>(std::min<uint64_t>(l2.size(), cap_u64 / w2 + 1ULL));
            uint64_t est12 = LazyTotalizer::estimate_clauses(l1.size(), c1) +
                             LazyTotalizer::estimate_clauses(l2.size(), c2) + c1 + 4ULL;
            if (!l1.empty() && !l2.empty() && est12 <= max_cl_budget &&
                exact_rem_tot1.build(s, next_var, l1, c1, stop_fn) &&
                exact_rem_tot2.build(s, next_var, l2, c2, stop_fn)) {
                exact_w1 = w1;
                exact_w2 = w2;
                exact_mode = EXACT_FRONTIER2;
            }
        }

        // 3) Small distinct weights / small gap -> dry-run exact ClassTot + Order-Pruned GTE (solver clause headroom!)
        if (exact_mode == EXACT_NONE && distinct_ws.size() <= 24 && cap_u64 <= 4096ULL && rem.size() <= 4000) {
            uint64_t formula_cl = static_cast<uint64_t>(wcnf.num_hard() + wcnf.soft_clauses.size());
            uint64_t headroom = (formula_cl < 1800000ULL) ? (1800000ULL - formula_cl) : 250000ULL;
            uint64_t gte_budget = allow_gte_full
                ? std::max<uint64_t>(max_cl_budget, headroom)
                : std::min<uint64_t>(max_cl_budget, std::max<uint64_t>(60000ULL, formula_cl * 2ULL));
            if (exact_rem_gte.build(s, next_var, rem, cap_u64, gte_budget, stop_fn)) {
                exact_mode = EXACT_GTE;
            }
        }

        // 4) General fallback -> balanced CompactWeightedAdder (never lock upfront when GTE-eligible!)
        if (exact_mode == EXACT_NONE) {
            bool gte_eligible = (distinct_ws.size() <= 24 && rem.size() <= 4000 && cap_u64 <= 4096ULL);
            if (!allow_adder_fallback && gte_eligible) return false;
            uint64_t est = CompactWeightedAdder::estimate_clauses(rem);
            if (est > max_cl_budget) return false;
            if (!exact_rem_adder.build(s, next_var, rem, max_cl_budget, stop_fn)) return false;
            exact_mode = EXACT_ADDER;
        }
        if (next_var > rem_aux_beg) {
            CaDiCaL::GlassBox::set_optimistic_aux_phases(s, rem_aux_beg, next_var - 1, true);
        }

        exact_rem_active = true;
        exact_rem_gcd = g;
        exact_rem_base_lb_sc = base_sc;
        exact_rem_lits = std::move(rem);
        exact_rem_obj_lits.clear();
        exact_rem_obj_lits.reserve(exact_rem_lits.size());
        for (const auto& [w, b] : exact_rem_lits) exact_rem_obj_lits.push_back(b);
        exact_rem_committed_K = (~static_cast<__uint128_t>(0)) >> 2;

        if (commit_level0) {
            exact_rem_level0_committed = true;
            dual_halted_safely = true;
            sync_exact_rem_bound(s, wcnf, coord, w_gcd);
        }
        return true;
    }

    void add_exact_rem_leq(CaDiCaL::Solver& s, int act, __uint128_t K) {
        if (!exact_rem_active) return;
        if (exact_mode == EXACT_TOT1) {
            if (K < static_cast<__uint128_t>(exact_rem_tot1.root_size())) {
                int olit = exact_rem_tot1.at_most_lit(static_cast<uint64_t>(K));
                if (act != 0) s.add(-act);
                s.add(olit);
                s.add(0);
            }
        } else if (exact_mode == EXACT_FRONTIER2) {
            uint64_t k64 = (K > 1000000000ULL) ? 1000000000ULL : static_cast<uint64_t>(K);
            uint64_t a_forbid = k64 / exact_w1 + 1ULL;
            if (a_forbid >= 1ULL && a_forbid <= exact_rem_tot1.root_size()) {
                if (act != 0) s.add(-act);
                s.add(-exact_rem_tot1.root_out[a_forbid - 1]);
                s.add(0);
                ++exact_frontier_cl;
            }
            uint64_t b_forbid = k64 / exact_w2 + 1ULL;
            if (b_forbid >= 1ULL && b_forbid <= exact_rem_tot2.root_size()) {
                if (act != 0) s.add(-act);
                s.add(-exact_rem_tot2.root_out[b_forbid - 1]);
                s.add(0);
                ++exact_frontier_cl;
            }
            uint64_t max_a = std::min<uint64_t>(exact_rem_tot1.root_size(), k64 / exact_w1);
            for (uint64_t a = 1; a <= max_a; ++a) {
                uint64_t bf = (k64 - exact_w1 * a) / exact_w2 + 1ULL;
                if (bf >= 1ULL && bf <= exact_rem_tot2.root_size()) {
                    if (act != 0) s.add(-act);
                    s.add(-exact_rem_tot1.root_out[a - 1]);
                    s.add(-exact_rem_tot2.root_out[bf - 1]);
                    s.add(0);
                    ++exact_frontier_cl;
                }
            }
        } else if (exact_mode == EXACT_GTE) {
            exact_rem_gte.add_leq(s, act, K);
        } else {
            exact_rem_adder.add_leq(s, act, K);
        }
    }

    template <typename CoordT>
    bool compute_exact_rem_K(
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        uint64_t w_gcd,
        __uint128_t& out_K) const {
        if (!coord.has_model) return false;
        __uint128_t base_real = static_cast<__uint128_t>(wcnf.base_cost) +
                                exact_rem_base_lb_sc * static_cast<__uint128_t>(w_gcd);
        if (static_cast<__uint128_t>(coord.ub) <= base_real) return false;
        __uint128_t step = static_cast<__uint128_t>(w_gcd) * static_cast<__uint128_t>(exact_rem_gcd);
        __uint128_t diff = static_cast<__uint128_t>(coord.ub) - base_real;
        __uint128_t rem_units = diff / step;
        if (rem_units == 0) return false;
        out_K = rem_units - 1;
        return true;
    }

    template <typename CoordT>
    void sync_exact_rem_bound(
        CaDiCaL::Solver& s,
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        uint64_t w_gcd) {
        if (!exact_rem_active || !exact_rem_level0_committed) return;
        __uint128_t K = 0;
        if (!compute_exact_rem_K(wcnf, coord, w_gcd, K)) return;
        if (K < exact_rem_committed_K) {
            add_exact_rem_leq(s, 0, K);
            exact_rem_committed_K = K;
        }
    }

    // Exact Single-Warm Weighted Adder LSU with Alternating Torc / Incumbent Polarity!
    template <typename CoordT, typename ExtractFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    bool run_exact_rem_lsu(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        CoordT& coord,
        uint64_t w_gcd,
        uint64_t& sat_calls,
        int conf_budget_total,
        double safety_wall,
        ExtractFn&& extract_model,
        StopFn&& stop_fn,
        TermFactory&& make_term,
        OnImproveFn&& on_improve) {

        if (!exact_rem_active || !coord.has_model || coord.optimal_by_bounds()) return coord.optimal_by_bounds();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);

        if (exact_lsu_step == 0) {
            CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
        }
        s.set("stabilizeonly", 1);
        sync_exact_rem_bound(s, wcnf, coord, w_gcd);

        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            __uint128_t K = 0;
            if (!compute_exact_rem_K(wcnf, coord, w_gcd, K)) {
                CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
                s.set("stabilizeonly", 0);
                return true;
            }

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            auto term = make_term(rem);

            bool use_torc = ((exact_lsu_step++ & 1) == 0);
            if (use_torc && torc_ctrl) torc_ctrl->on_new_incumbent(s, coord.ub, wcnf.orig_vars, exact_rem_lits, coord.best_model, [&](int b, const std::vector<int8_t>& m){ int v=std::abs(b); int8_t mv=(v<(int)m.size())?m[v]:0; return (b>0)?(mv==0):(mv==1); });
            if (use_torc) {
                CaDiCaL::GlassBox::apply_aperture_torc(s, exact_rem_obj_lits, coord.best_model, wcnf.orig_vars);
            } else {
                CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
            }
            int r = 0;
            if (exact_rem_level0_committed) {
                sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                if (use_torc) {
                    ScopedTorcPhases torc(s, exact_rem_obj_lits);
                    s.connect_terminator(term.get());
                    s.limit("conflicts", std::max(500, conf_budget_total - used));
                    r = s.solve();
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                } else {
                    // Keep live CaDiCaL saved/target phases intact across stalled resumes!
                    s.connect_terminator(term.get());
                    s.limit("conflicts", std::max(500, conf_budget_total - used));
                    r = s.solve();
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                }
            } else {
                int act = next_var++;
                add_exact_rem_leq(s, act, K);
                {
                    std::unique_ptr<ScopedTorcPhases> torc;
                    if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s, exact_rem_obj_lits);
                    
                    s.connect_terminator(term.get());
                    s.assume(act);
                    s.limit("conflicts", std::max(500, conf_budget_total - used));
                    r = s.solve();
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                }
                s.add(-act);
                s.add(0);
            }
            ++sat_calls;

            if (r == 10) {
                auto m = extract_model(s);
                if (coord.try_model(std::move(m))) {
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                    sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                    on_improve();
                    sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                    exact_lsu_step = 0;  // Keep riding Torc downward momentum!
                } else {
                    break;
                }
            } else if (r == 20) {
                CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
                s.set("stabilizeonly", 0);
                return true;  // PROVEN GLOBAL OPTIMUM!
            } else {
                break;
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(s, wcnf.orig_vars);
        s.set("stabilizeonly", 0);
        return coord.optimal_by_bounds();
    }

    // Progressive Weight-Clustered LSU (for large N or 10^15 dynamic-range non-BMO remainders!)
    // Gated by fresh act (permanently killed via -act at wave end -> ZERO residual pollution!)
    template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    uint64_t run_clustered_wave(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t& sat_calls,
        int conf_budget_total,
        double safety_wall,
        ExtractFn&& extract_model,
        SatLitFn&& lit_sat,
        StopFn&& stop_fn,
        TermFactory&& make_term,
        OnImproveFn&& on_improve) {

        if (!coord.has_model || coord.optimal_by_bounds() || peeled_end >= init_obj.size()) return 0;
        auto t0 = std::chrono::steady_clock::now();
        uint64_t drops = 0;
        ++cluster_waves;

        // Gather unfixed remaining softs + max weights
        uint64_t max_rem_w = 0;
        uint64_t max_fals_w = 0;
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            if (s.fixed(b) != 0) continue;
            uint64_t w = init_obj[i].first;
            if (w > max_rem_w) max_rem_w = w;
            if (!lit_sat(b, coord.best_model) && w > max_fals_w) max_fals_w = w;
        }
        if (max_fals_w == 0 || max_rem_w == 0) return 0;

        uint64_t R = (1ULL << std::clamp(cluster_bits, 4, 14)) - 1ULL;
        // Anchor top of quantized window to max_fals_w (shifted down if zooming into lower bands!)
        uint64_t top_w = max_fals_w;
        for (int sh = 0; sh < cluster_band_shift && top_w > R; ++sh) top_w >>= 3;
        uint64_t q_scale = std::max<uint64_t>(1ULL, (top_w + R - 1ULL) / R);

        // Soft-BMO lock: any currently SATISFIED soft with w > top_w is assumed -b during this wave
        // so zooming into a lower band NEVER breaks a 10^15 heavy soft!
        std::vector<int> heavy_locks;
        std::vector<std::pair<uint64_t, int>> q_wlits;
        std::vector<int> q_obj_lits;
        q_wlits.reserve(8192);
        q_obj_lits.reserve(8192);

        __uint128_t cur_q_cost = 0;
        const size_t max_lits = (cluster_bits <= 6) ? 16384 : ((cluster_bits <= 10) ? 8192 : 4096);

        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            if (s.fixed(b) != 0) continue;
            uint64_t w = init_obj[i].first;
            bool sat_now = lit_sat(b, coord.best_model);
            if (w > top_w && sat_now) {
                if (heavy_locks.size() < 200000) heavy_locks.push_back(b);
                continue;
            }
            if (w < q_scale) break;  // init_obj is sorted descending!
            uint64_t qw = std::min<uint64_t>(R, (w + q_scale / 2ULL) / q_scale);
            if (qw == 0) qw = 1ULL;
            if (q_wlits.size() < max_lits) {
                q_wlits.push_back({qw, b});
                q_obj_lits.push_back(b);
                if (!sat_now) cur_q_cost += static_cast<__uint128_t>(qw);
            } else if (sat_now && heavy_locks.size() < 200000) {
                heavy_locks.push_back(b);
            }
        }

        if (q_wlits.size() < 2 || cur_q_cost == 0) {
            cluster_bits = (cluster_bits < 12) ? (cluster_bits + 2) : 4;
            cluster_band_shift = (cluster_band_shift + 1) % 4;
            return 0;
        }

        CompactWeightedAdder q_adder;
        if (!q_adder.build(s, next_var, q_wlits, 600000ULL, stop_fn)) {
            cluster_bits = 4;
            return 0;
        }

        int act = next_var++;
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);
        int non_imp_sats = 0;

        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall && cur_q_cost > 0) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            q_adder.add_leq(s, act, cur_q_cost - 1);

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            auto term = make_term(rem);

            int r = 0;
            {
                ScopedTorcPhases torc(s, q_obj_lits);
                s.connect_terminator(term.get());
                s.assume(act);
                bool aborted = false;
                for (size_t li = 0; li < heavy_locks.size(); ++li) {
                    if ((li & 8191U) == 0 && stop_fn()) { aborted = true; break; }
                    s.assume(-heavy_locks[li]);
                }
                if (aborted) {
                    s.reset_assumptions();
                    s.disconnect_terminator();
                    break;
                }
                s.limit("conflicts", std::max(400, conf_budget_total - used));
                r = s.solve();
                s.limit("conflicts", -1);
                s.disconnect_terminator();
                ++sat_calls;
            }

            if (r == 10) {
                auto m = extract_model(s);
                uint64_t m_cost = 0;
                if (wcnf.verify_and_eval(m, m_cost) && m_cost < coord.ub && coord.try_model(m)) {
                    ++drops;
                    non_imp_sats = 0;
                    on_improve();
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                    __uint128_t new_q = 0;
                    for (const auto& [qw, b] : q_wlits) {
                        if (!lit_sat(b, coord.best_model)) new_q += static_cast<__uint128_t>(qw);
                    }
                    cur_q_cost = (new_q < cur_q_cost) ? new_q : (cur_q_cost - 1);
                } else {
                    // Approximate model didn't beat true UB -> tighten & refine resolution soon
                    if (++non_imp_sats >= 3) {
                        cluster_bits = std::min(14, cluster_bits + 2);
                        break;
                    }
                    cur_q_cost -= 1;
                }
            } else if (r == 20) {
                // Current quantized resolution/band exhausted -> refine resolution & shift band next wave!
                if (cluster_bits < 12) {
                    cluster_bits += 2;
                } else {
                    cluster_bits = 6;
                    cluster_band_shift = (cluster_band_shift + 1) % 5;
                }
                break;
            } else {
                break;
            }
        }

        // Permanently deactivate gated clustered adder clauses!
        s.add(-act);
        s.add(0);
        return drops;
    }

    // Heavy-Window Exact LNS Adder: locks all satisfied softs outside a <=512-lit heavy window
    // so EVERY improvement inside the window is guaranteed to improve true global WCNF cost!
    template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
              typename TermFactory, typename OnImproveFn>
    uint64_t run_heavy_window_lns(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        CoordT& coord,
        const std::vector<std::pair<uint64_t, int>>& init_obj,
        uint64_t& sat_calls,
        int conf_budget_total,
        double safety_wall,
        uint64_t seed_salt,
        ExtractFn&& extract_model,
        SatLitFn&& lit_sat,
        StopFn&& stop_fn,
        TermFactory&& make_term,
        OnImproveFn&& on_improve,
        const std::vector<std::vector<int>>* var_adj_obj = nullptr,
        const std::vector<int>* hot_core_lits = nullptr) {

        if (!coord.has_model || coord.optimal_by_bounds() || peeled_end >= init_obj.size()) return 0;
        if (init_obj.size() - peeled_end > 250000) return 0;
        auto t0 = std::chrono::steady_clock::now();
        std::mt19937_64 rng(0xA5A5A5A512345678ULL ^ seed_salt);
        uint64_t drops = 0;
        ++window_waves;

        std::vector<std::pair<uint64_t, int>> fals, sats;
        std::unordered_map<int, uint64_t> sat_w_map, fals_w_map;
        fals.reserve(2048);
        sats.reserve(init_obj.size() - peeled_end);
        sat_w_map.reserve((init_obj.size() - peeled_end) * 2 + 16);
        fals_w_map.reserve(4096);
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            if (s.fixed(b) != 0) continue;
            if (!lit_sat(b, coord.best_model)) {
                fals.push_back(init_obj[i]);
                fals_w_map[b] = init_obj[i].first;
            } else {
                sats.push_back(init_obj[i]);
                sat_w_map[b] = init_obj[i].first;
            }
        }
        if (fals.empty()) return 0;

        // Alternate heavy-first vs randomized seeds so repeated waves explore the entire graph!
        if ((window_waves & 1ULL) == 0ULL) {
            std::shuffle(fals.begin(), fals.end(), rng);
        } else {
            size_t split = std::min<size_t>(fals.size(), 64);
            std::shuffle(fals.begin(), fals.begin() + static_cast<ptrdiff_t>(split), rng);
            if (fals.size() > split) std::shuffle(fals.begin() + static_cast<ptrdiff_t>(split), fals.end(), rng);
        }

        std::vector<std::pair<uint64_t, int>> core_fals;
        if (hot_core_lits && !hot_core_lits->empty()) {
            for (int hb : *hot_core_lits) {
                auto itf = fals_w_map.find(hb);
                if (itf != fals_w_map.end()) core_fals.push_back({itf->second, hb});
            }
            std::shuffle(core_fals.begin(), core_fals.end(), rng);
        }

        std::vector<std::pair<uint64_t, int>> win;
        std::unordered_set<int> in_win;
        win.reserve(320);

        uint64_t max_win_w = fals[0].first;
        if (var_adj_obj != nullptr && !var_adj_obj->empty()) {
            // BFS-connected cluster growth (unlocks multi-hop swaps & 2-for-1 cross-weight trades!)
            std::vector<std::pair<uint64_t, int>> seeds;
            seeds.reserve(16);
            for (size_t i = 0; i < core_fals.size() && seeds.size() < 4; ++i) seeds.push_back(core_fals[i]);
            for (size_t i = 0; i < fals.size() && seeds.size() < 12; ++i) seeds.push_back(fals[i]);
            size_t q_head = 0;
            for (const auto& sd : seeds) {
                if (win.size() >= 112) break;
                if (in_win.insert(sd.second).second) {
                    win.push_back(sd);
                    if (sd.first > max_win_w) max_win_w = sd.first;
                }
                while (q_head < win.size() && win.size() < 112) {
                    int v = std::abs(win[q_head++].second);
                    if (v <= 0 || static_cast<size_t>(v) >= var_adj_obj->size()) continue;
                    for (int nb : (*var_adj_obj)[v]) {
                        if (win.size() >= 112) break;
                        auto itf = fals_w_map.find(nb);
                        if (itf != fals_w_map.end() && in_win.insert(nb).second) {
                            win.push_back({itf->second, nb});
                            if (itf->second > max_win_w) max_win_w = itf->second;
                            continue;
                        }
                        auto itw = sat_w_map.find(nb);
                        uint64_t allow_w = (max_win_w <= std::numeric_limits<uint64_t>::max() / 2ULL) ? (max_win_w * 2ULL) : max_win_w;
                        if (itw != sat_w_map.end() && itw->second <= allow_w && in_win.insert(nb).second) {
                            win.push_back({itw->second, nb});
                        }
                    }
                }
            }
        }

        size_t f_added = 0;
        for (size_t i = 0; i < core_fals.size() && win.size() < 80 && f_added < 48; ++i) {
            if (in_win.insert(core_fals[i].second).second) {
                win.push_back(core_fals[i]);
                if (core_fals[i].first > max_win_w) max_win_w = core_fals[i].first;
                ++f_added;
            }
        }
        for (size_t i = 0; i < fals.size() && win.size() < 80 && f_added < 64; ++i) {
            if (in_win.insert(fals[i].second).second) {
                win.push_back(fals[i]);
                if (fals[i].first > max_win_w) max_win_w = fals[i].first;
                ++f_added;
            }
        }

        const size_t w_cap = 160;
        uint64_t allow_w = (max_win_w <= std::numeric_limits<uint64_t>::max() / 2ULL) ? (max_win_w * 2ULL) : max_win_w;
        if (var_adj_obj != nullptr && !var_adj_obj->empty()) {
            for (size_t i = 0; i < win.size() && win.size() < w_cap; ++i) {
                int v = std::abs(win[i].second);
                if (v > 0 && static_cast<size_t>(v) < var_adj_obj->size()) {
                    for (int nb : (*var_adj_obj)[v]) {
                        if (win.size() >= w_cap) break;
                        auto itw = sat_w_map.find(nb);
                        if (itw != sat_w_map.end() && itw->second <= allow_w && in_win.insert(nb).second) {
                            win.push_back({itw->second, nb});
                        }
                    }
                }
            }
        }
        // Fill remaining slots with satisfied softs with weight <= allow_w
        std::vector<std::pair<uint64_t, int>> cand_sats;
        cand_sats.reserve(sats.size());
        for (const auto& kv : sats) {
            if (kv.first <= allow_w) cand_sats.push_back(kv);
        }
        std::shuffle(cand_sats.begin(), cand_sats.end(), rng);
        for (size_t i = 0; i < cand_sats.size() && win.size() < w_cap; ++i) {
            if (in_win.insert(cand_sats[i].second).second) win.push_back(cand_sats[i]);
        }
        if (win.size() < 2) return 0;

        uint64_t wg = 0;
        for (const auto& [w, b] : win) wg = (wg == 0) ? w : std::gcd(wg, w);
        if (wg == 0) wg = 1;
        __uint128_t cur_win_cost = 0;
        std::vector<int> win_obj_lits;
        win_obj_lits.reserve(win.size());
        for (auto& [w, b] : win) {
            w /= wg;
            win_obj_lits.push_back(b);
            if (!lit_sat(b, coord.best_model)) cur_win_cost += static_cast<__uint128_t>(w);
        }
        if (cur_win_cost == 0) return 0;

        // Lock ALL other satisfied softs outside window via assumptions!
        std::vector<int> outside_locks;
        outside_locks.reserve(sats.size());
        for (const auto& [w, b] : sats) {
            if (!in_win.count(b)) outside_locks.push_back(b);
        }

        CompactWeightedAdder w_adder;
        if (!w_adder.build(s, next_var, win, 250000ULL, stop_fn)) return 0;
        int act = next_var++;

        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);
        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall && cur_win_cost > 0) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            w_adder.add_leq(s, act, cur_win_cost - 1);

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            auto term = make_term(rem);

            int r = 0;
            {
                ScopedTorcPhases torc(s, win_obj_lits);
                s.connect_terminator(term.get());
                s.assume(act);
                bool aborted = false;
                for (size_t li = 0; li < outside_locks.size(); ++li) {
                    if ((li & 8191U) == 0 && stop_fn()) { aborted = true; break; }
                    s.assume(-outside_locks[li]);
                }
                if (aborted) {
                    s.reset_assumptions();
                    s.disconnect_terminator();
                    break;
                }
                s.limit("conflicts", std::max(400, conf_budget_total - used));
                r = s.solve();
                s.limit("conflicts", -1);
                s.disconnect_terminator();
                ++sat_calls;
            }

            if (r == 10) {
                auto m = extract_model(s);
                if (coord.try_model(std::move(m))) {
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                    ++drops;
                    on_improve();
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                }
                __uint128_t nw = 0;
                for (const auto& [w, b] : win) {
                    if (!lit_sat(b, coord.best_model)) nw += static_cast<__uint128_t>(w);
                }
                cur_win_cost = (nw < cur_win_cost) ? nw : (cur_win_cost - 1);
            } else {
                break;
            }
        }

        s.add(-act);
        s.add(0);
        return drops;
    }
};

}  // namespace glassmax_v3
