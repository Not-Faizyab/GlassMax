#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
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
    bool has_seeded = false;
    __uint128_t last_seeded_ub = 0;

    void init(CaDiCaL::Solver& s, const std::vector<int>& lits) {
        CaDiCaL::GlassBox::set_torc_targets(s, lits);
        initialized = true;
    }

    template <typename SatLitFn, typename WType>
    void on_new_incumbent(CaDiCaL::Solver& s, __uint128_t cur_ub, int orig_vars,
                          const std::vector<std::pair<WType, int>>& obj,
                          const std::vector<int8_t>& best_model, SatLitFn&& lit_sat) {
        if (!initialized || best_model.empty() || (has_seeded && cur_ub >= last_seeded_ub)) return;
        has_seeded = true;
        last_seeded_ub = cur_ub;
        CaDiCaL::GlassBox::update_torc_cons_from_model(s, best_model, orig_vars);

        if (!initial_tsb_done) {
            initial_tsb_done = true;
            std::vector<std::pair<__uint128_t, int>> fals;
            fals.reserve(std::min<size_t>(obj.size(), 4096));
            __uint128_t min_w = std::numeric_limits<__uint128_t>::max(), max_w = 0;
            for (size_t i = obj.size(); i-- > 0;) {
                int b = obj[i].second;
                if (!lit_sat(b, best_model)) {
                    __uint128_t w = static_cast<__uint128_t>(obj[i].first);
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
    }
};

class ScopedTorcPhases {
public:
    CaDiCaL::Solver& s;
    explicit ScopedTorcPhases(CaDiCaL::Solver& solver) : s(solver) {
        CaDiCaL::GlassBox::set_torc_enabled(s, true);
    }
    ~ScopedTorcPhases() { CaDiCaL::GlassBox::set_torc_enabled(s, false); }
};

class ScopedForcedPhases {
public:
    CaDiCaL::Solver& s;
    CaDiCaL::ForcedPhaseSnapshot snap;
    bool active = false;
    ScopedForcedPhases(const ScopedForcedPhases&) = delete;
    ScopedForcedPhases& operator=(const ScopedForcedPhases&) = delete;
    ScopedForcedPhases(CaDiCaL::Solver& solver, const std::vector<int>& obj_lits,
                       const std::vector<int8_t>& model, int orig_vars)
        : s(solver), active(true) {
        CaDiCaL::GlassBox::push_aperture_torc(s, obj_lits, model, orig_vars, snap);
    }
    void release() {
        if (active) {
            CaDiCaL::GlassBox::pop_forced_phases(s, snap);
            active = false;
        }
    }
    ~ScopedForcedPhases() { release(); }
};

struct ActRetireGuard {
    CaDiCaL::Solver& s;
    int act;
    bool retired = false;
    ActRetireGuard(CaDiCaL::Solver& solver, int a) : s(solver), act(a) {}
    void retire() {
        if (!retired) {
            retired = true;
            s.add(-act);
            s.add(0);
        }
    }
    ~ActRetireGuard() { retire(); }
};

struct ScopedStabilizeReset {
    CaDiCaL::Solver& s;
    explicit ScopedStabilizeReset(CaDiCaL::Solver& solver) : s(solver) {}
    ~ScopedStabilizeReset() { CaDiCaL::GlassBox::set_stabilize_only(s, false); }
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
        uint64_t cnt[128] = {};
        size_t max_b = 0;
        bool any = false;
        for (const auto& [w, b] : wlits) {
            if (w == 0) continue;
            uint64_t tmp = w;
            while (tmp) {
                size_t bit = static_cast<size_t>(__builtin_ctzll(tmp));
                tmp &= (tmp - 1ULL);
                cnt[bit]++;
                if (bit > max_b) max_b = bit;
                any = true;
            }
        }
        if (!any) return 0;
        uint64_t clauses = 0;
        for (size_t b = 0; b <= max_b; ++b) {
            if (cnt[b] >= 3) {
                uint64_t fa = (cnt[b] - 1ULL) / 2ULL;
                clauses += 7ULL * fa;
                cnt[b] -= 2ULL * fa;
                if (b + 1 < 128) {
                    cnt[b + 1] += fa;
                    if (b + 1 > max_b) max_b = b + 1;
                }
            }
            if (cnt[b] == 2) {
                clauses += 3ULL;
                cnt[b] = 1ULL;
                if (b + 1 < 128) {
                    cnt[b + 1] += 1ULL;
                    if (b + 1 > max_b) max_b = b + 1;
                }
            }
        }
        return clauses;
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
        uint64_t est_cl = estimate_clauses(wlits);
        if (est_cl > max_clauses) return false;
        if (est_cl > 50000ULL && !glassmax::rss_budget_ok(((est_cl * 80ULL) >> 20) + 32ULL)) {
            return false;
        }

        uint64_t next_poll = 4096ULL;
        out_bits.reserve(cols.size() + 16);
        for (size_t b = 0; b < cols.size(); ++b) {
            size_t head = 0;
            while (cols[b].size() - head >= 3) {
                if (clauses_added >= next_poll) {
                    next_poll = clauses_added + 4096ULL;
                    if (stop_fn() || clauses_added > max_clauses) return false;
                }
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
                if (clauses_added >= next_poll) {
                    next_poll = clauses_added + 4096ULL;
                    if (stop_fn() || clauses_added > max_clauses) return false;
                }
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
            uint64_t need_k = ((cap_sum - 1ULL) / wc) + 1ULL;
            size_t co = static_cast<size_t>(std::min<uint64_t>(j - i, std::max<uint64_t>(1ULL, need_k)));
            std::vector<int> clits;
            clits.reserve(j - i);
            for (size_t k = i; k < j; ++k) clits.push_back(items[k].second);
            classes.push_back({wc, co, std::move(clits)});
            i = j;
        }

        // Phase 1: Dry-run Class-Totalizer + Order-Pruned GTE merge with ZERO solver mutation
        uint64_t sim_clauses = 0;
        std::vector<std::vector<uint64_t>> q_sim;
        q_sim.reserve(classes.size() * 2 + 2);
        for (const auto& cls : classes) {
            if (stop_fn()) return false;
            sim_clauses += LazyTotalizer::estimate_clauses(cls.lits.size(), cls.co);
            if (sim_clauses > max_clauses) return false;
            std::vector<uint64_t> wts;
            wts.reserve(cls.co);
            for (size_t k = 1; k <= cls.co; ++k) {
                __uint128_t prod = static_cast<__uint128_t>(cls.w) * static_cast<__uint128_t>(k);
                wts.push_back(static_cast<uint64_t>(std::min<__uint128_t>(cap_sum, prod)));
            }
            q_sim.push_back(std::move(wts));
        }

        const bool use_direct_stamp = (cap_sum <= 262144ULL);
        std::vector<uint32_t> stamp;
        uint32_t epoch = 0;
        if (use_direct_stamp) stamp.assign(static_cast<size_t>(cap_sum) + 1ULL, 0U);

        auto push_dedup_sum = [&](std::vector<uint64_t>& dst, uint64_t s_val, size_t& compact_thresh) {
            if (use_direct_stamp) {
                if (stamp[static_cast<size_t>(s_val)] != epoch) {
                    stamp[static_cast<size_t>(s_val)] = epoch;
                    dst.push_back(s_val);
                }
            } else {
                dst.push_back(s_val);
                if (dst.size() >= compact_thresh) {
                    std::sort(dst.begin(), dst.end());
                    dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
                    compact_thresh = std::max(compact_thresh * 2ULL, dst.size() * 2ULL);
                }
            }
        };

        size_t sim_head = 0;
        while (q_sim.size() - sim_head > 1) {
            if (stop_fn()) return false;
            const auto& L = q_sim[sim_head++];
            const auto& R = q_sim[sim_head++];

            std::vector<uint64_t> wts;
            size_t base_reserve = L.size() + R.size() + 64;
            if (use_direct_stamp) {
                ++epoch;
                if (epoch == 0) {
                    std::fill(stamp.begin(), stamp.end(), 0U);
                    epoch = 1;
                }
                base_reserve = std::min<size_t>(static_cast<size_t>(cap_sum) + 1ULL, base_reserve);
            }
            wts.reserve(base_reserve);
            size_t compact_thresh = std::max<size_t>(4096ULL, (L.size() + R.size()) * 4ULL);
            for (uint64_t w1 : L) push_dedup_sum(wts, w1, compact_thresh);
            for (uint64_t w2 : R) push_dedup_sum(wts, w2, compact_thresh);

            uint64_t cross_cl = 0;
            uint64_t base_node_cl = static_cast<uint64_t>(L.size()) + static_cast<uint64_t>(R.size());
            for (uint64_t w1 : L) {
                if (w1 >= cap_sum) break;
                for (uint64_t w2 : R) {
                    if (w2 >= cap_sum) break;
                    ++cross_cl;
                    if (sim_clauses + base_node_cl + cross_cl > max_clauses) return false;
                    if (w1 >= cap_sum - w2) {
                        push_dedup_sum(wts, cap_sum, compact_thresh);
                        break;  // Order chain on R subsumes all larger w2!
                    }
                    push_dedup_sum(wts, w1 + w2, compact_thresh);
                }
            }
            std::sort(wts.begin(), wts.end());
            if (!use_direct_stamp) {
                wts.erase(std::unique(wts.begin(), wts.end()), wts.end());
            }

            uint64_t node_cl = base_node_cl + cross_cl +
                               (wts.size() > 1 ? static_cast<uint64_t>(wts.size() - 1) : 0ULL);
            if (sim_clauses + node_cl > max_clauses) return false;
            sim_clauses += node_cl;
            q_sim.push_back(std::move(wts));
        }

        if (sim_clauses > 50000ULL && !glassmax::rss_budget_ok(((sim_clauses * 80ULL) >> 20) + 32ULL)) {
            return false;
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
                    __uint128_t prod = static_cast<__uint128_t>(cls.w) * static_cast<__uint128_t>(k + 1);
                    node.push_back({static_cast<uint64_t>(std::min<__uint128_t>(cap_sum, prod)), tot.root_out[k]});
                }
            }
            q_emit.push_back(std::move(node));
        }

        std::vector<int> sum_to_var;
        if (use_direct_stamp) sum_to_var.assign(static_cast<size_t>(cap_sum) + 1ULL, 0);
        uint64_t next_poll = clauses_added + 4096ULL;

        size_t emit_head = 0;
        while (q_emit.size() - emit_head > 1) {
            if (stop_fn()) return false;
            const auto& L = q_emit[emit_head++];
            const auto& R = q_emit[emit_head++];

            std::vector<uint64_t> sums;
            sums.reserve(L.size() + R.size() + 64);
            if (use_direct_stamp) {
                ++epoch;
                if (epoch == 0) {
                    std::fill(stamp.begin(), stamp.end(), 0U);
                    epoch = 1;
                }
            }
            size_t compact_thresh = std::max<size_t>(4096ULL, (L.size() + R.size()) * 4ULL);
            for (const auto& p : L) push_dedup_sum(sums, p.first, compact_thresh);
            for (const auto& p : R) push_dedup_sum(sums, p.first, compact_thresh);
            for (const auto& p1 : L) {
                if (p1.first >= cap_sum) break;
                for (const auto& p2 : R) {
                    if (p2.first >= cap_sum) break;
                    if (p1.first >= cap_sum - p2.first) {
                        push_dedup_sum(sums, cap_sum, compact_thresh);
                        break;
                    }
                    push_dedup_sum(sums, p1.first + p2.first, compact_thresh);
                }
            }
            std::sort(sums.begin(), sums.end());
            if (!use_direct_stamp) {
                sums.erase(std::unique(sums.begin(), sums.end()), sums.end());
            }

            NodeOut out;
            out.reserve(sums.size());
            for (uint64_t sv : sums) {
                int v = next_var++;
                out.push_back({sv, v});
                if (use_direct_stamp) sum_to_var[static_cast<size_t>(sv)] = v;
            }
            auto lookup_out = [&](uint64_t ws) -> int {
                if (use_direct_stamp) return sum_to_var[static_cast<size_t>(ws)];
                auto it = std::lower_bound(out.begin(), out.end(), ws,
                                           [](const auto& a, uint64_t v) { return a.first < v; });
                return it->second;
            };

            for (const auto& [w1, l1] : L) {
                s.add(-l1); s.add(lookup_out(w1)); s.add(0);
                ++clauses_added;
            }
            for (const auto& [w2, l2] : R) {
                s.add(-l2); s.add(lookup_out(w2)); s.add(0);
                ++clauses_added;
            }
            for (const auto& [w1, l1] : L) {
                if (w1 >= cap_sum) break;
                if (clauses_added >= next_poll) {
                    next_poll = clauses_added + 4096ULL;
                    if (stop_fn()) return false;
                }
                for (const auto& [w2, l2] : R) {
                    if (w2 >= cap_sum) break;
                    uint64_t ws = (w1 <= cap_sum - w2) ? (w1 + w2) : cap_sum;
                    s.add(-l1); s.add(-l2); s.add(lookup_out(ws)); s.add(0);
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

    // After a stalled chunk: search one region with the given bound literal
    // (0 if the bound is already permanent). Returns true if the cost improved.
    std::function<bool(const std::vector<int>&, int, double)> region_hook;

    bool region_always = false;  // Tests only: also search before every chunk.

    // Mode of each step in a cycle of three (see run_warm_tot_lsu).
    const int* lsu_cycle = nullptr;
    // Peeling cursor on init_obj (which is sorted descending by scaled weight w_sc)
    size_t peeled_end = 0;               // [0 .. peeled_end) are proven-optimal BMO tiers!
    __uint128_t bmo_locked_lb_sc = 0;    // Exact scaled LB locked from completed BMO tiers
    size_t bmo_tiers_peeled = 0;

    // Active (in-progress) BMO tier state so we can pause & resume across scheduler slices!
    struct ActiveBMOTier {
        bool active = false;
        size_t beg = 0;
        size_t end = 0;
        __uint128_t tier_gcd = 1;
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
    __uint128_t exact_w1 = 0, exact_w2 = 0;
    size_t exact_frontier_cl = 0;
    bool exact_rem_active = false;
    bool exact_rem_level0_committed = false;
    __uint128_t exact_rem_gcd = 1;
    __uint128_t exact_rem_base_lb_sc = 0;
    __uint128_t exact_rem_committed_K = (~static_cast<__uint128_t>(0)) >> 2;
    std::vector<std::pair<__uint128_t, int>> exact_rem_lits;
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
    uint64_t window_waves = 0;

    // Disjoint Global Hardening: commits -b at Level 0 whenever w_real(b) > ub - disjoint_lb!
    // 100% sound (disjoint from OLL cores; only uses base_cost + init_lb + completed BMO + Level-0 fixed).
    template <typename CoordT>
    size_t harden_disjoint(
        CaDiCaL::Solver& s,
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
        __uint128_t init_lb_scaled,
        uint64_t w_gcd,
        bool& dual_halted_safely) {

        if (!coord.has_model || peeled_end >= init_obj.size()) return 0;

        __uint128_t fixed_lb_sc = init_lb_scaled + bmo_locked_lb_sc;
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            if (s.fixed(init_obj[i].second) == 1) {
                fixed_lb_sc += init_obj[i].first;
            }
        }
        __uint128_t lb_real = wcnf.base_cost +
                              fixed_lb_sc * static_cast<__uint128_t>(w_gcd);
        if (coord.ub <= lb_real) return 0;
        __uint128_t gap_sc = (coord.ub - lb_real) / static_cast<__uint128_t>(w_gcd);

        size_t newly = 0;
        // init_obj is sorted descending by weight -> break the instant w_sc <= gap_sc!
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            if (init_obj[i].first <= gap_sc) break;
            int b = init_obj[i].second;
            if (s.fixed(b) == 0) {
                s.add(-b);
                s.add(0);
                ++newly;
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
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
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
                if (fx == 1) bmo_locked_lb_sc += init_obj[peeled_end].first;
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
                    total_rem += init_obj[i].first;
                }
            }

            // Find minimal strict BMO prefix [peeled_end .. r] (preferring uniform-weight block first!)
            size_t found_end = 0;
            __uint128_t found_gcd = 0;
            bool found_uniform = true;
            __uint128_t pref_sum = 0;
            __uint128_t run_gcd = 0;
            __uint128_t first_w = init_obj[peeled_end].first;
            bool all_eq = true;
            size_t unfixed_in_tier = 0;

            for (size_t i = peeled_end; i < N; ++i) {
                if ((i & 4095U) == 0 && stop_fn()) return false;
                if (s.fixed(init_obj[i].second) == 0) {
                    __uint128_t wi = init_obj[i].first;
                    pref_sum += wi;
                    run_gcd = (run_gcd == 0) ? wi : glassmax::u128_gcd(run_gcd, wi);
                    if (wi != first_w) all_eq = false;
                    ++unfixed_in_tier;
                }
                // Check strict BMO cut at boundary where next unfixed weight is strictly smaller (or end of array)
                bool at_weight_boundary = (i + 1 == N) || (init_obj[i + 1].first < init_obj[i].first);
                if (at_weight_boundary && run_gcd > 0) {
                    __uint128_t suf_sum = total_rem - pref_sum;
                    if (run_gcd > suf_sum) {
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
                    tier_fixed_sc += init_obj[i].first;
                    continue;
                }
                if (fx == -1) continue;
                __uint128_t sw128 = init_obj[i].first / found_gcd;
                if (!found_uniform && sw128 > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
                    bmo_exhausted = true;
                    return false;
                }
                uint64_t sw = found_uniform ? 1ULL : static_cast<uint64_t>(sw128);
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
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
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
        ScopedStabilizeReset stab_reset(s);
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
                    CaDiCaL::GlassBox::clear_forced_phases(s);
                    return true;
                }
                continue;
            }

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            const auto try_region = [&]() -> bool {
                if (!region_hook || (cur_bmo.uniform && t_cost > cur_bmo.tot.root_size())) return false;
                int bound = 0;
                if (cur_bmo.uniform) {
                    bound = cur_bmo.tot.at_most_lit(static_cast<uint64_t>(t_cost - 1));
                } else {
                    bound = next_var++;
                    cur_bmo.adder.add_leq(s, bound, t_cost - 1);
                }
                const bool improved = region_hook(tier_obj_lits, bound, safety_wall - elapsed_s(t0));
                if (!cur_bmo.uniform) { s.add(-bound); s.add(0); }
                if (!improved) return false;
                on_improve();
                CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                bmo_lsu_step = 0;
                return true;
            };
            if (region_always && try_region()) continue;
            auto term = make_term(rem);

            const int mode = lsu_cycle[bmo_lsu_step];
            const bool use_torc = (mode != 2);
            CaDiCaL::GlassBox::set_stabilize_only(s, mode == 0);
            std::unique_ptr<ScopedForcedPhases> forced_guard;
            if (use_torc) {
                if (torc_ctrl) torc_ctrl->on_new_incumbent(s, coord.ub, wcnf.orig_vars, cur_bmo.lits, coord.best_model, lit_sat);
                forced_guard = std::make_unique<ScopedForcedPhases>(s, tier_obj_lits, coord.best_model, wcnf.orig_vars);
            } else {
                CaDiCaL::GlassBox::clear_forced_phases(s);
            }

            int r = 0;
            uint64_t chunk_confs = 0;
            int chunk_lim = std::clamp(conf_budget_total - used, 400, 16000);
            std::vector<int8_t> extracted_m;
            if (cur_bmo.uniform) {
                uint64_t target_k = static_cast<uint64_t>(t_cost - 1);
                if (target_k >= cur_bmo.tot.root_size()) { bmo_exhausted = true; break; }
                std::unique_ptr<ScopedTorcPhases> torc;
                if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s);
                s.connect_terminator(term.get());
                s.assume(cur_bmo.tot.at_most_lit(target_k));
                s.limit("conflicts", chunk_lim);
                uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                r = s.solve();
                chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                s.limit("conflicts", -1);
                s.disconnect_terminator();
                ++sat_calls;
                if (r == 10) {
                    extracted_m = extract_model(s);
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                }
            } else {
                int act = next_var++;
                ActRetireGuard act_guard(s, act);
                cur_bmo.adder.add_leq(s, act, t_cost - 1);
                {
                    std::unique_ptr<ScopedTorcPhases> torc;
                    if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s);
                    s.connect_terminator(term.get());
                    s.assume(act);
                    s.limit("conflicts", chunk_lim);
                    uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                    r = s.solve();
                    chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                    ++sat_calls;
                    if (r == 10) {
                        // Extract model & TORC state BEFORE retiring -act invalidates SATISFIED state!
                        extracted_m = extract_model(s);
                        CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                    }
                }
                act_guard.retire();
            }
            if (forced_guard) forced_guard->release();

            if (r == 10) {
                if (coord.try_model(std::move(extracted_m))) {
                    on_improve();
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                } else {
                    break;
                }
            } else if (r == 20) {
                bmo_locked_lb_sc += cur_bmo.fixed_lb_sc + t_cost * cur_bmo.tier_gcd;
                peeled_end = cur_bmo.end;
                ++bmo_tiers_peeled;
                bmo_lsu_step = 0;
                bool was_last = cur_bmo.is_last;
                cur_bmo.active = false;
                if (was_last) {
                    CaDiCaL::GlassBox::clear_forced_phases(s);
                    return true;
                }
            } else {
                if (chunk_confs >= 8000ULL) {
                    bmo_lsu_step = (bmo_lsu_step + 1) % 3;
                    try_region();
                }
                int used_now = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
                if (used_now >= conf_budget_total || elapsed_s(t0) + 0.05 >= safety_wall || stop_fn()) {
                    break;
                }
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(s);
        return coord.optimal_by_bounds();
    }

    // Try activating Exact Single-Warm CompactWeightedAdder on remaining unpeeled softs
    template <typename CoordT, typename StopFn>
    bool try_activate_exact_rem(
        CaDiCaL::Solver& s,
        int& next_var,
        const glassmax::WCNF& wcnf,
        const CoordT& coord,
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
        __uint128_t init_lb_scaled,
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

        std::vector<std::pair<__uint128_t, int>> rem;
        rem.reserve(init_obj.size() - peeled_end);
        __uint128_t base_sc = init_lb_scaled + bmo_locked_lb_sc;
        __uint128_t g = 0;

        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            int fx = s.fixed(b);
            if (fx == -1) continue;
            if (fx == 1) { base_sc += init_obj[i].first; continue; }
            rem.push_back(init_obj[i]);
            g = (g == 0) ? init_obj[i].first : glassmax::u128_gcd(g, init_obj[i].first);
        }

        __uint128_t base_real = wcnf.base_cost +
                                base_sc * static_cast<__uint128_t>(w_gcd);
        if (coord.ub <= base_real) {
            out_proven_opt = true;
            return false;
        }
        if (rem.empty() || g == 0) {
            out_proven_opt = true;
            return false;
        }
        if (rem.size() > 18000) return false;

        for (auto& kv : rem) kv.first /= g;

        const __uint128_t step = static_cast<__uint128_t>(w_gcd) * g;
        const __uint128_t initial_K = (coord.ub - base_real - 1) / step;
        // Each class needs its first forbidden count, even for very large weights.
        // Later bounds only tighten, so this also covers every subsequent frontier.
        auto class_cap = [initial_K](size_t count, __uint128_t weight) {
            return static_cast<size_t>(std::min<__uint128_t>(count, initial_K / weight + 1));
        };

        // Inspect distinct weight structure for Wave 3 cardinality / GTE routing
        std::vector<__uint128_t> distinct_ws;
        distinct_ws.reserve(32);
        for (const auto& [w, b] : rem) {
            if (distinct_ws.size() <= 24) {
                if (std::find(distinct_ws.begin(), distinct_ws.end(), w) == distinct_ws.end()) {
                    distinct_ws.push_back(w);
                }
            }
        }
        std::sort(distinct_ws.begin(), distinct_ws.end(), std::greater<__uint128_t>());

        exact_mode = EXACT_NONE;
        exact_frontier_cl = 0;
        const int rem_aux_beg = next_var;

        // 1) Uniform remainder -> exact LazyTotalizer
        if (distinct_ws.size() == 1) {
            __uint128_t w0 = distinct_ws[0];
            size_t tot_cap = class_cap(rem.size(), w0);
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
            __uint128_t w1 = distinct_ws[0], w2 = distinct_ws[1];
            std::vector<int> l1, l2;
            l1.reserve(rem.size());
            l2.reserve(rem.size());
            for (const auto& [w, b] : rem) {
                if (w == w1) l1.push_back(b);
                else l2.push_back(b);
            }
            size_t c1 = class_cap(l1.size(), w1);
            size_t c2 = class_cap(l2.size(), w2);
            uint64_t est12 = LazyTotalizer::estimate_clauses(l1.size(), c1) +
                             LazyTotalizer::estimate_clauses(l2.size(), c2) + c1 + 4ULL;
            if (!l1.empty() && !l2.empty() && est12 <= max_cl_budget &&
                exact_rem_tot1.build(s, next_var, l1, c1, stop_fn) &&
                exact_rem_tot2.build(s, next_var, l2, c2, stop_fn)) {
                exact_w1 = w1;
                exact_w2 = w2;
                exact_mode = EXACT_FRONTIER2;
            } else {
                exact_rem_tot1.root_out.clear();
                exact_rem_tot1.built = false;
                exact_rem_tot2.root_out.clear();
                exact_rem_tot2.built = false;
            }
        }

        // 3) Small distinct weights / small gap -> dry-run exact ClassTot + Order-Pruned GTE (solver clause headroom!)
        bool rem_fits_u64 = true;
        for (const auto& [w, b] : rem) {
            if (w > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
                rem_fits_u64 = false;
                break;
            }
        }
        const bool gte_eligible = rem_fits_u64 && distinct_ws.size() <= 24 && initial_K < 4096 && rem.size() <= 4000;
        std::vector<std::pair<uint64_t, int>> rem64;
        if (rem_fits_u64 && exact_mode == EXACT_NONE) {
            rem64.reserve(rem.size());
            for (const auto& [w, b] : rem) rem64.emplace_back(static_cast<uint64_t>(w), b);
        }
        if (exact_mode == EXACT_NONE && gte_eligible) {
            uint64_t formula_cl = static_cast<uint64_t>(wcnf.num_hard() + wcnf.num_soft());
            uint64_t headroom = (formula_cl < 1800000ULL) ? (1800000ULL - formula_cl) : 250000ULL;
            uint64_t gte_budget = allow_gte_full
                ? std::max<uint64_t>(max_cl_budget, headroom)
                : std::min<uint64_t>(max_cl_budget, std::max<uint64_t>(60000ULL, formula_cl * 2ULL));
            if (exact_rem_gte.build(s, next_var, rem64, static_cast<uint64_t>(initial_K + 1), gte_budget, stop_fn)) {
                exact_mode = EXACT_GTE;
            }
        }

        // 4) General fallback -> balanced CompactWeightedAdder (never lock upfront when GTE-eligible!)
        if (exact_mode == EXACT_NONE) {
            if (!rem_fits_u64) return false;
            if (!allow_adder_fallback && gte_eligible) return false;
            uint64_t est = CompactWeightedAdder::estimate_clauses(rem64);
            if (est > max_cl_budget) return false;
            if (!exact_rem_adder.build(s, next_var, rem64, max_cl_budget, stop_fn)) return false;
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
            // root_out[i] means at least i+1 penalties. Keep the cost bound
            // exact and narrow only indices known to fit their output vectors.
            const auto& left = exact_rem_tot1.root_out;
            const auto& right = exact_rem_tot2.root_out;
            const __uint128_t a_limit = K / exact_w1;
            if (a_limit < left.size()) {
                if (act != 0) s.add(-act);
                s.add(-left[static_cast<size_t>(a_limit)]);
                s.add(0);
                ++exact_frontier_cl;
            }
            // For each attainable left count a, forbid the first right count
            // with a*w1 + b*w2 > K. At a=0 this is a right-only bound.
            const size_t max_a = static_cast<size_t>(std::min<__uint128_t>(left.size(), a_limit));
            for (size_t a = 0; a <= max_a; ++a) {
                const __uint128_t b_limit = (K - static_cast<__uint128_t>(a) * exact_w1) / exact_w2;
                if (b_limit >= right.size()) continue;
                if (act != 0) s.add(-act);
                if (a > 0) s.add(-left[a - 1]);
                s.add(-right[static_cast<size_t>(b_limit)]);
                s.add(0);
                ++exact_frontier_cl;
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
        __uint128_t step = static_cast<__uint128_t>(w_gcd) * exact_rem_gcd;
        // base_real + step * sum < ub, including gaps not divisible by step.
        out_K = (coord.ub - base_real - 1) / step;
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
    template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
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
        SatLitFn&& lit_sat,
        StopFn&& stop_fn,
        TermFactory&& make_term,
        OnImproveFn&& on_improve) {

        if (!exact_rem_active || !coord.has_model || coord.optimal_by_bounds()) return coord.optimal_by_bounds();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);
        ScopedStabilizeReset stab_reset(s);

        if (exact_lsu_step == 0) {
            CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
        }
        sync_exact_rem_bound(s, wcnf, coord, w_gcd);

        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            __uint128_t K = 0;
            if (!compute_exact_rem_K(wcnf, coord, w_gcd, K)) {
                CaDiCaL::GlassBox::clear_forced_phases(s);
                return true;
            }

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            const auto try_region = [&]() -> bool {
                if (!region_hook) return false;
                int bound = 0;
                if (!exact_rem_level0_committed) {
                    bound = next_var++;
                    add_exact_rem_leq(s, bound, K);
                }
                const bool improved = region_hook(exact_rem_obj_lits, bound, safety_wall - elapsed_s(t0));
                if (bound) { s.add(-bound); s.add(0); }
                if (!improved) return false;
                sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                on_improve();
                sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                exact_lsu_step = 0;
                return true;
            };
            if (region_always && try_region()) continue;
            auto term = make_term(rem);

            const int mode = lsu_cycle[exact_lsu_step];
            const bool use_torc = (mode != 2);
            CaDiCaL::GlassBox::set_stabilize_only(s, mode == 0);
            std::unique_ptr<ScopedForcedPhases> forced_guard;
            if (use_torc) {
                if (torc_ctrl) torc_ctrl->on_new_incumbent(s, coord.ub, wcnf.orig_vars, exact_rem_lits, coord.best_model, lit_sat);
                forced_guard = std::make_unique<ScopedForcedPhases>(s, exact_rem_obj_lits, coord.best_model, wcnf.orig_vars);
            } else {
                CaDiCaL::GlassBox::clear_forced_phases(s);
            }
            int r = 0;
            uint64_t chunk_confs = 0;
            std::vector<int8_t> extracted_m;
            if (exact_rem_level0_committed) {
                sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                std::unique_ptr<ScopedTorcPhases> torc;
                if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s);
                s.connect_terminator(term.get());
                s.limit("conflicts", std::clamp(conf_budget_total - used, 500, 16000));
                uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                r = s.solve();
                chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                s.limit("conflicts", -1);
                s.disconnect_terminator();
                if (r == 10) {
                    extracted_m = extract_model(s);
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                }
            } else {
                int act = next_var++;
                ActRetireGuard act_guard(s, act);
                add_exact_rem_leq(s, act, K);
                {
                    std::unique_ptr<ScopedTorcPhases> torc;
                    if (use_torc) torc = std::make_unique<ScopedTorcPhases>(s);

                    s.connect_terminator(term.get());
                    s.assume(act);
                    s.limit("conflicts", std::clamp(conf_budget_total - used, 500, 16000));
                    uint64_t c0 = CaDiCaL::GlassBox::conflicts(s);
                    r = s.solve();
                    chunk_confs = CaDiCaL::GlassBox::conflicts(s) - c0;
                    s.limit("conflicts", -1);
                    s.disconnect_terminator();
                    if (r == 10) {
                        // Extract model & TORC state BEFORE retiring -act invalidates SATISFIED state!
                        extracted_m = extract_model(s);
                        CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                    }
                }
                act_guard.retire();
            }
            if (forced_guard) forced_guard->release();
            ++sat_calls;

            if (r == 10) {
                if (coord.try_model(std::move(extracted_m))) {
                    sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                    on_improve();
                    sync_exact_rem_bound(s, wcnf, coord, w_gcd);
                    CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                    // Stay on this step: keep riding whichever mode broke through.
                } else {
                    break;
                }
            } else if (r == 20) {
                CaDiCaL::GlassBox::clear_forced_phases(s);
                return true;  // PROVEN GLOBAL OPTIMUM!
            } else {
                if (chunk_confs >= 8000ULL) {
                    exact_lsu_step = (exact_lsu_step + 1) % 3;  // Advance only after a real conflict stall
                    try_region();
                }
                int used_now = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
                if (used_now >= conf_budget_total || elapsed_s(t0) + 0.05 >= safety_wall || stop_fn()) {
                    break;
                }
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(s);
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
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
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

        // Gather unfixed remaining softs + max weights
        __uint128_t max_rem_w = 0;
        __uint128_t max_fals_w = 0;
        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            if (s.fixed(b) != 0) continue;
            __uint128_t w = init_obj[i].first;
            if (w > max_rem_w) max_rem_w = w;
            if (!lit_sat(b, coord.best_model) && w > max_fals_w) max_fals_w = w;
        }
        if (max_fals_w == 0 || max_rem_w == 0) return 0;

        __uint128_t R = (static_cast<__uint128_t>(1) << std::clamp(cluster_bits, 4, 14)) - 1;
        // Anchor top of quantized window to max_fals_w (shifted down if zooming into lower bands!)
        __uint128_t top_w = max_fals_w;
        for (int sh = 0; sh < cluster_band_shift && top_w > R; ++sh) top_w >>= 3;
        __uint128_t q_scale = std::max<__uint128_t>(1, ((top_w - 1) / R) + 1);

        // Soft-BMO lock: any currently SATISFIED soft with w > top_w is assumed -b during this wave
        // so zooming into a lower band NEVER breaks a 10^15 heavy soft!
        std::vector<int> heavy_locks;
        std::vector<std::pair<uint64_t, int>> q_wlits;
        q_wlits.reserve(8192);

        __uint128_t cur_q_cost = 0;
        const size_t max_lits = (cluster_bits <= 6) ? 16384 : ((cluster_bits <= 10) ? 8192 : 4096);

        for (size_t i = peeled_end; i < init_obj.size(); ++i) {
            int b = init_obj[i].second;
            if (s.fixed(b) != 0) continue;
            __uint128_t w = init_obj[i].first;
            bool sat_now = lit_sat(b, coord.best_model);
            if (w > top_w && sat_now) {
                if (heavy_locks.size() < 200000) heavy_locks.push_back(b);
                continue;
            }
            if (w < q_scale) break;  // init_obj is sorted descending!
            uint64_t qw = static_cast<uint64_t>(std::min<__uint128_t>(R, (w + q_scale / 2) / q_scale));
            if (qw == 0) qw = 1ULL;
            if (q_wlits.size() < max_lits) {
                q_wlits.push_back({qw, b});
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
        ActRetireGuard act_guard(s, act);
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
            std::vector<int8_t> extracted_m;
            {
                ScopedTorcPhases torc(s);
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
                if (r == 10) extracted_m = extract_model(s);
            }

            if (r == 10) {
                if (coord.try_model(std::move(extracted_m))) {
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
                    if (++non_imp_sats >= 3) {
                        cluster_bits = std::min(14, cluster_bits + 2);
                        break;
                    }
                    cur_q_cost -= 1;
                }
            } else if (r == 20) {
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

        act_guard.retire();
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
        const std::vector<std::pair<__uint128_t, int>>& init_obj,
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
        const std::vector<int>* hot_core_lits = nullptr,
        WindowLnsStats* stats = nullptr) {

        if (!coord.has_model || coord.optimal_by_bounds() || peeled_end >= init_obj.size()) return 0;
        if (init_obj.size() - peeled_end > 250000) return 0;
        if (!glassmax::rss_budget_ok(32, 900)) return 0;
        auto t0 = std::chrono::steady_clock::now();
        std::mt19937_64 rng(0xA5A5A5A512345678ULL ^ seed_salt);
        uint64_t drops = 0;
        ++window_waves;

        std::vector<std::pair<__uint128_t, int>> fals, sats;
        std::unordered_map<int, __uint128_t> sat_w_map, fals_w_map;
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

        std::vector<std::pair<__uint128_t, int>> core_fals;
        if (hot_core_lits && !hot_core_lits->empty()) {
            for (int hb : *hot_core_lits) {
                auto itf = fals_w_map.find(hb);
                if (itf != fals_w_map.end()) core_fals.push_back({itf->second, hb});
            }
            std::shuffle(core_fals.begin(), core_fals.end(), rng);
        }

        std::vector<std::pair<__uint128_t, int>> win;
        std::unordered_set<int> in_win;
        win.reserve(320);

        __uint128_t max_win_w = fals[0].first;
        const __uint128_t MAX_U128 = ~static_cast<__uint128_t>(0);
        if (var_adj_obj != nullptr && !var_adj_obj->empty()) {
            // Multi-seed simultaneous BFS cluster growth (unlocks multi-hop swaps & 2-for-1 cross-weight trades!)
            std::vector<std::pair<__uint128_t, int>> seeds;
            seeds.reserve(16);
            for (size_t i = 0; i < core_fals.size() && seeds.size() < 4; ++i) seeds.push_back(core_fals[i]);
            for (size_t i = 0; i < fals.size() && seeds.size() < 12; ++i) seeds.push_back(fals[i]);
            for (const auto& sd : seeds) {
                if (win.size() >= 112) break;
                if (in_win.insert(sd.second).second) {
                    win.push_back(sd);
                    if (sd.first > max_win_w) max_win_w = sd.first;
                }
            }
            size_t q_head = 0;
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
                    __uint128_t allow_w = (max_win_w <= MAX_U128 / 2) ? (max_win_w * 2) : max_win_w;
                    if (itw != sat_w_map.end() && itw->second <= allow_w && in_win.insert(nb).second) {
                        win.push_back({itw->second, nb});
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
        __uint128_t allow_w = (max_win_w <= MAX_U128 / 2) ? (max_win_w * 2) : max_win_w;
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
        // Fill remaining slots with stratified satisfied softs (lighter/cheaper trades + up to allow_w)
        std::vector<std::pair<__uint128_t, int>> cand_sats, cheap_sats;
        cand_sats.reserve(sats.size());
        cheap_sats.reserve(std::min<size_t>(sats.size(), 4096));
        for (const auto& kv : sats) {
            if (kv.first < max_win_w) cheap_sats.push_back(kv);
            if (kv.first <= allow_w) cand_sats.push_back(kv);
        }
        std::shuffle(cheap_sats.begin(), cheap_sats.end(), rng);
        size_t cheap_target = std::min<size_t>(w_cap, win.size() + 24);
        for (size_t i = 0; i < cheap_sats.size() && win.size() < cheap_target; ++i) {
            if (in_win.insert(cheap_sats[i].second).second) win.push_back(cheap_sats[i]);
        }
        std::shuffle(cand_sats.begin(), cand_sats.end(), rng);
        for (size_t i = 0; i < cand_sats.size() && win.size() < w_cap; ++i) {
            if (in_win.insert(cand_sats[i].second).second) win.push_back(cand_sats[i]);
        }
        if (win.size() < 2) return 0;

        __uint128_t wg = 0;
        for (const auto& [w, b] : win) wg = (wg == 0) ? w : glassmax::u128_gcd(wg, w);
        if (wg == 0) wg = 1;
        __uint128_t cur_win_cost = 0;
        std::vector<std::pair<uint64_t, int>> win64;
        win64.reserve(win.size());
        for (auto& [w, b] : win) {
            w /= wg;
            if (w > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) return 0;
            win64.emplace_back(static_cast<uint64_t>(w), b);
            if (!lit_sat(b, coord.best_model)) cur_win_cost += w;
        }
        if (cur_win_cost == 0) return 0;

        // Lock ALL other satisfied softs outside window via assumptions!
        std::vector<int> outside_locks;
        outside_locks.reserve(sats.size());
        for (const auto& [w, b] : sats) {
            if (!in_win.count(b)) outside_locks.push_back(b);
        }

        CompactWeightedAdder w_adder;
        const bool built = w_adder.build(s, next_var, win64, 250000ULL, stop_fn);
        if (stats) stats->definition_clauses += w_adder.clauses_added;
        if (!built) return 0;
        if (stats) ++stats->windows;
        int act = next_var++;
        ActRetireGuard act_guard(s, act);

        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(s);
        __uint128_t slack_unlock_scaled = 0;
        bool relaxed_once = false;
        while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall &&
               cur_win_cost > slack_unlock_scaled) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(s) - conf_start);
            if (used >= conf_budget_total) break;

            w_adder.add_leq(s, act, cur_win_cost - 1 - slack_unlock_scaled);

            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.03) break;
            auto term = make_term(rem);

            int r = 0;
            std::vector<int8_t> extracted_m;
            bool do_unlock_retry = false;
            {
                ScopedTorcPhases torc(s);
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
                if (stats) stats->record_query(r);
                if (stats && r == 20 && !relaxed_once && !outside_locks.empty()) {
                    ++stats->unsat_with_locks;
                    unsigned failed = 0;
                    bool incompatible_gcd = false;
                    for (int ol : outside_locks) {
                        if (stop_fn()) break;
                        if (s.failed(-ol)) {
                            incompatible_gcd |= (sat_w_map.at(ol) % wg) != 0;
                            if (++failed == 2) break;
                        }
                    }
                    if (failed > 0) {
                        ++stats->failed_lock_queries;
                        stats->failed_locks_sampled += failed;
                        stats->failed_below_cost_cutoff += cur_win_cost < 2;
                        stats->failed_incompatible_gcd += incompatible_gcd;
                        const uint64_t spent = CaDiCaL::GlassBox::conflicts(s) - conf_start;
                        stats->with_retry_budget += spent < static_cast<uint64_t>(conf_budget_total) &&
                                                    safety_wall - elapsed_s(t0) > 0.03;
                    }
                }
                s.limit("conflicts", -1);
                ++sat_calls;
                if (r == 10) {
                    extracted_m = extract_model(s);
                    CaDiCaL::GlassBox::update_torc_cons_from_solver(s);
                } else if (r == 20 && !relaxed_once && !outside_locks.empty() &&
                           cur_win_cost >= 2 && used + 400 < conf_budget_total) {
                    std::vector<int> kept_locks;
                    kept_locks.reserve(outside_locks.size());
                    __uint128_t drop_w = 0;
                    size_t drop_cnt = 0;
                    for (int ol : outside_locks) {
                        __uint128_t ow = sat_w_map[ol];
                        if (drop_cnt < 2 && (ow % wg) == 0) {
                            __uint128_t o_sc = ow / wg;
                            if (o_sc > 0 && drop_w + o_sc < cur_win_cost && s.failed(-ol)) {
                                drop_w += o_sc;
                                ++drop_cnt;
                                continue;
                            }
                        }
                        kept_locks.push_back(ol);
                    }
                    if (drop_cnt > 0) {
                        if (stats) { ++stats->retried; stats->unlocked += drop_cnt; }
                        outside_locks = std::move(kept_locks);
                        slack_unlock_scaled += drop_w;
                        relaxed_once = true;
                        do_unlock_retry = true;
                    }
                }
                s.disconnect_terminator();
            }

            if (do_unlock_retry) continue;

            if (r == 10) {
                if (!coord.try_model(std::move(extracted_m))) break;
                if (stats) {
                    ++stats->improvements;
                    stats->retry_improvements += slack_unlock_scaled > 0;
                }
                ++drops;
                on_improve();
                CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
                __uint128_t nw = 0;
                for (const auto& [w, b] : win) {
                    if (!lit_sat(b, coord.best_model)) nw += static_cast<__uint128_t>(w);
                }
                if (nw > 0) {
                    // Rebuild from the accepted model, including terms that were
                    // violated when this window started. Failed locks need their
                    // original weight even when they were added by this refresh.
                    outside_locks.clear();
                    for (size_t i = peeled_end; i < init_obj.size(); ++i) {
                        const auto& [w, b] = init_obj[i];
                        if (!in_win.count(b) && s.fixed(b) == 0 && lit_sat(b, coord.best_model)) {
                            outside_locks.push_back(b);
                            sat_w_map.try_emplace(b, w);
                        }
                    }
                }
                slack_unlock_scaled = 0;
                cur_win_cost = nw;
            } else {
                break;
            }
        }

        act_guard.retire();
        return drops;
    }
};

}  // namespace glassmax_v3
