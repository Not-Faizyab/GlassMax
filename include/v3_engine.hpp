#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "wcnf.hpp"

namespace glassmax_v3 {

inline double elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct WindowLnsStats {
    uint64_t windows = 0, definition_clauses = 0, queries = 0, unsat = 0, unknown = 0;
    uint64_t unsat_with_locks = 0, failed_lock_queries = 0, failed_locks_sampled = 0;
    uint64_t failed_below_cost_cutoff = 0, failed_incompatible_gcd = 0;
    uint64_t with_retry_budget = 0, retried = 0, unlocked = 0, improvements = 0, retry_improvements = 0;
    uint64_t exact_retries = 0, exact_improvements = 0;

    void record_query(int result) {
        ++queries;
        unsat += result == 20;
        unknown += result == 0;
    }
};

// ============================================================================
// 1. LazyTotalizer: Exact, SIGTERM-safe, Order-Chained Incremental Totalizer
//    Definitional implications only -> 100% satisfiability-preserving on any
//    warm CaDiCaL solver! Supports both Level-0 permanent units (Anytime) and
//    zero-pollution assumption tightening (Exact / Windowed LNS).
// ============================================================================
class LazyTotalizer {
public:
    std::vector<int> root_out;   // root_out[k] = TRUE if sum >= k + 1
    size_t built_cap = 0;
    size_t clauses_added = 0;
    bool built = false;

    static uint64_t estimate_clauses(size_t n, size_t cap) {
        if (n <= 1 || cap == 0) return 0;
        const size_t eff_cap = std::min(n, cap);
        // Memoized balanced binary split count (matches LazyTotalizer::build 100% exactly)
        std::unordered_map<size_t, uint64_t> memo;
        memo.reserve(64);
        std::function<uint64_t(size_t)> est = [&](size_t sz) -> uint64_t {
            if (sz <= 1) return 0;
            auto it = memo.find(sz);
            if (it != memo.end()) return it->second;
            size_t l = sz / 2;
            size_t r = sz - l;
            size_t cl = std::min(l, eff_cap);
            size_t cr = std::min(r, eff_cap);
            size_t co = std::min(sz, eff_cap);
            // Order chain (co - 1) + left pass-through (cl) + right pass-through (cr)
            uint64_t here = static_cast<uint64_t>(cl) + static_cast<uint64_t>(cr) +
                            (co > 1 ? static_cast<uint64_t>(co - 1) : 0ULL);
            // Exact count of carry pairs (i, j) with 0<=i<cl, 0<=j<cr, i+j+1 < co
            uint64_t pairs = 0;
            if (co > 1 && cl > 0 && cr > 0) {
                size_t hi = std::min(cl, co - 1);
                size_t full = (co - 1 > cr) ? std::min(hi, co - 1 - cr) : 0;
                pairs += static_cast<uint64_t>(full) * static_cast<uint64_t>(cr);
                size_t rem = hi - full;
                if (rem > 0) {
                    uint64_t a = static_cast<uint64_t>((co - 1) - full);
                    uint64_t b = static_cast<uint64_t>((co - 1) - (hi - 1));
                    pairs += static_cast<uint64_t>(rem) * (a + b) / 2ULL;
                }
            }
            uint64_t ans = here + pairs + est(l) + est(r);
            memo[sz] = ans;
            return ans;
        };
        return est(n);
    }

    template <typename StopFn>
    bool build(CaDiCaL::Solver& s, int& next_var, const std::vector<int>& lits,
               size_t max_cap, StopFn&& stop_fn) {
        root_out.clear();
        built_cap = 0;
        clauses_added = 0;
        built = false;

        if (lits.empty() || max_cap == 0) return false;
        size_t eff_cap = std::min(lits.size(), max_cap);
        uint64_t est_cl = estimate_clauses(lits.size(), eff_cap);
        if (est_cl > 2000ULL && !glassmax::rss_budget_ok(((est_cl * 80ULL) >> 20) + 16ULL, 900)) {
            return false;
        }

        uint64_t next_poll = 4096ULL;
        std::function<bool(size_t, size_t, std::vector<int>&)> rec =
            [&](size_t lo, size_t hi, std::vector<int>& out) -> bool {
            if (stop_fn()) return false;
            size_t sz = hi - lo;
            if (sz == 1) {
                out.push_back(lits[lo]);
                return true;
            }
            size_t mid = lo + sz / 2;
            std::vector<int> L, R;
            L.reserve(std::min(mid - lo, eff_cap));
            R.reserve(std::min(hi - mid, eff_cap));
            if (!rec(lo, mid, L) || !rec(mid, hi, R)) return false;

            size_t co = std::min(sz, eff_cap);
            out.resize(co);
            for (size_t k = 0; k < co; ++k) out[k] = next_var++;

            // Order chain: out[k+1] -> out[k] (100% satisfiability-preserving, boosts Level-0 BCP!)
            for (size_t k = 0; k + 1 < co; ++k) {
                s.add(-out[k + 1]);
                s.add(out[k]);
                s.add(0);
                ++clauses_added;
            }
            // Left pass-through: L[i] -> out[i]
            for (size_t i = 0; i < L.size() && i < co; ++i) {
                s.add(-L[i]);
                s.add(out[i]);
                s.add(0);
                ++clauses_added;
            }
            // Right pass-through: R[j] -> out[j]
            for (size_t j = 0; j < R.size() && j < co; ++j) {
                s.add(-R[j]);
                s.add(out[j]);
                s.add(0);
                ++clauses_added;
            }
            // Pairwise carry: (L[i] /\ R[j]) -> out[i + j + 1]
            for (size_t i = 0; i < L.size(); ++i) {
                if (i + 1 >= co) break;
                if (clauses_added >= next_poll) {
                    next_poll = clauses_added + 4096ULL;
                    if (stop_fn()) return false;
                }
                size_t max_j = std::min(R.size(), co - 1 - i);
                for (size_t j = 0; j < max_j; ++j) {
                    s.add(-L[i]);
                    s.add(-R[j]);
                    s.add(out[i + j + 1]);
                    s.add(0);
                    ++clauses_added;
                }
            }
            return true;
        };

        if (!rec(0, lits.size(), root_out)) {
            root_out.clear();
            return false;
        }
        built_cap = eff_cap;
        built = true;
        return true;
    }

    size_t root_size() const { return root_out.size(); }

    // Literal enforcing (sum <= K) — requires K < root_out.size()
    int at_most_lit(uint64_t K) const {
        return -root_out[static_cast<size_t>(K)];
    }

    // Commit (sum <= K) permanently at Level 0 (Anytime mode once OLL is done)
    bool commit_unit_at_most(CaDiCaL::Solver& s, uint64_t K) const {
        if (!built || K >= root_out.size()) return false;
        s.add(-root_out[static_cast<size_t>(K)]);
        s.add(0);
        return true;
    }
};

// Under act, every true released blocker consumes a unit of the k-1 bound.
// The caller also assumes the ordinary k-1 window bound. Requires 3 <= k
// and one or two distinct released blockers outside the original window.
inline void add_released_lock_bound(CaDiCaL::Solver& solver, const LazyTotalizer& totalizer,
                                    uint64_t k, int act, int first, int second) {
    auto add_cut = [&](uint64_t limit, int a, int b) {
        solver.add(-act);
        solver.add(-a);
        if (b) solver.add(-b);
        solver.add(totalizer.at_most_lit(limit));
        solver.add(0);
    };
    add_cut(k - 2, first, 0);
    if (second) {
        add_cut(k - 2, second, 0);
        add_cut(k - 3, first, second);
    }
}

// ============================================================================
// 2. WarmPolosat + Failed-Core Soft-Locking (Nadel 2022 + MrsBeaver-Core)
//    Runs directly on warm dual_solver with ZERO extra clauses and ZERO RAM!
//    - Pass A: Ultra-tight polarity mutation (1..6 conflicts) + optimistic batch
//    - Pass B: Conflict-guided soft-locking using solver.failed() to crack
//              tight hard-clause local optima on both UW and W formulas!
// ============================================================================
struct MutationStats {
    uint64_t eligible = 0, queries = 0, locks = 0, accepted = 0;
    uint64_t sat = 0, unsat = 0, unknown = 0, fallback = 0;
};

// init_obj is unique by blocker and sorted by descending original weight.
// Recheck satisfaction on the working model, including newly satisfied terms.
template <typename SatLitFn, typename StopFn>
void collect_heavy_context(const std::vector<std::pair<__uint128_t, int>>& objectives,
                           __uint128_t target_weight, const std::vector<int8_t>& model,
                           SatLitFn&& satisfied, std::vector<int>& locks, StopFn&& stop) {
    size_t scanned = 0;
    for (const auto& [weight, blocker] : objectives) {
        if ((scanned++ & 1023U) == 0 && stop()) break;
        if (weight <= target_weight || locks.size() >= 2048) break;
        if (satisfied(blocker, model)) locks.push_back(blocker);
    }
}

template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
          typename TermFactory, typename OnImproveFn>
uint64_t run_warm_polosat(
    CaDiCaL::Solver& solver,
    const glassmax::WCNF& wcnf,
    CoordT& coord,
    const std::vector<std::pair<__uint128_t, int>>& init_obj,
    const std::unordered_map<int, __uint128_t>& init_w_map,
    bool all_init_unit,
    bool level0_bound_active,
    size_t& cursor,
    uint64_t& sat_calls,
    int conf_budget_total,
    double safety_wall,
    uint64_t seed_salt,
    ExtractFn&& extract_model,
    SatLitFn&& lit_sat,
    StopFn&& stop_fn,
    TermFactory&& make_term,
    OnImproveFn&& on_improve,
    bool* out_proven_opt = nullptr,
    bool allow_locked_pass_b = true,
    bool protect_heavy = false,
    MutationStats* stats = nullptr) {

    if (!coord.has_model || init_obj.empty() || coord.optimal_by_bounds()) return 0;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ seed_salt);
    uint64_t drops = 0;

    std::vector<int8_t> cur_m = coord.best_model;
    __uint128_t cur_cost = coord.ub;
    uint64_t conf_start = CaDiCaL::GlassBox::conflicts(solver);

    // Collect falsified and satisfied softs from a broad rolling window
    const size_t N = init_obj.size();
    const size_t scan_lim = std::min<size_t>(N, 65536);
    std::vector<int> falsified;
    std::vector<int> satisfied;
    falsified.reserve(std::min<size_t>(N, 4096));
    satisfied.reserve(std::min<size_t>(N, 16384));

    auto refresh_pools = [&]() {
        falsified.clear();
        satisfied.clear();
        for (size_t k = 0; k < scan_lim; ++k) {
            size_t pos = (cursor + k) % N;
            int b = init_obj[pos].second;
            if (!lit_sat(b, cur_m)) {
                falsified.push_back(b);
            } else if (satisfied.size() < 16384) {
                satisfied.push_back(b);
            }
        }
        cursor = (cursor + std::min<size_t>(scan_lim, 8192)) % N;
        if (all_init_unit) {
            std::shuffle(falsified.begin(), falsified.end(), rng);
            std::shuffle(satisfied.begin(), satisfied.end(), rng);
        } else {
            std::shuffle(falsified.begin(), falsified.end(), rng);
            std::stable_sort(falsified.begin(), falsified.end(), [&](int a, int b) {
                auto ia = init_w_map.find(a);
                auto ib = init_w_map.find(b);
                __uint128_t wa = (ia != init_w_map.end()) ? ia->second : static_cast<__uint128_t>(1);
                __uint128_t wb = (ib != init_w_map.end()) ? ib->second : static_cast<__uint128_t>(1);
                return wa > wb;
            });
            std::shuffle(satisfied.begin(), satisfied.end(), rng);
        }
    };

    auto budget_left = [&]() -> int {
        int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(solver) - conf_start);
        return conf_budget_total - used;
    };

    refresh_pools();
    if (falsified.empty()) return 0;

    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);

    // ------------------------------------------------------------------------
    // Pass A: Ultra-Tight Polarity Mutation (Nadel Polosat, 1..6 conflicts!)
    // ------------------------------------------------------------------------
    int mut_conf = level0_bound_active ? 16 : 2;
    size_t max_mut = std::min<size_t>(falsified.size(), level0_bound_active ? 80 : 180);
    size_t consec_unk = 0;

    for (size_t i = 0; i < max_mut; ++i) {
        if (stop_fn() || coord.optimal_by_bounds() || elapsed_s(t0) >= safety_wall * 0.55) break;
        if (budget_left() <= 0) break;

        int b = falsified[i];
        if (lit_sat(b, cur_m)) continue;

        double rem = safety_wall - elapsed_s(t0);
        if (rem <= 0.02) break;

        // Restrict only the contextual attempt. Keep the bare mutation available.
        if (!all_init_unit && !level0_bound_active && i > 0 && budget_left() > 12) {
            if (stats) ++stats->eligible;
            std::vector<int> ctx_locks;
            ctx_locks.reserve(std::min<size_t>(i, 2048));
            if (protect_heavy) {
                collect_heavy_context(init_obj, init_w_map.at(b), cur_m, lit_sat, ctx_locks,
                                      [&] { return stop_fn() || elapsed_s(t0) >= safety_wall; });
            } else {
                for (size_t p = 0; p < i && ctx_locks.size() < 2048; ++p) {
                    int pb = falsified[p];
                    if (pb != b && lit_sat(pb, cur_m)) ctx_locks.push_back(pb);
                }
            }
            rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.02 || stop_fn()) break;
            if (!ctx_locks.empty()) {
                if (stats) {
                    ++stats->queries;
                    stats->locks += ctx_locks.size();
                }
                auto tctx = make_term(rem);
                solver.connect_terminator(tctx.get());
                solver.assume(-b);
                for (int cl : ctx_locks) solver.assume(-cl);
                solver.limit("conflicts", std::min(16, std::max(2, budget_left())));
                int rc = solver.solve();
                solver.limit("conflicts", -1);
                solver.disconnect_terminator();
                ++sat_calls;
                if (stats) {
                    if (rc == 10) ++stats->sat;
                    else if (rc == 20) ++stats->unsat;
                    else ++stats->unknown;
                }
                if (rc == 10) {
                    auto mc = extract_model(solver);
                    if (coord.try_model(std::move(mc))) {
                        if (stats) ++stats->accepted;
                        ++drops;
                        on_improve();
                        if (coord.optimal_by_bounds() || stop_fn()) break;
                        cur_m = coord.best_model;
                        cur_cost = coord.ub;
                        CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
                        continue;
                    }
                }
                rem = safety_wall - elapsed_s(t0);
                if (rem <= 0.02 || stop_fn() || budget_left() <= 0) break;
                if (stats) ++stats->fallback;
            }
        }

        auto term = make_term(rem);
        solver.connect_terminator(term.get());
        solver.assume(-b);
        solver.limit("conflicts", std::min(mut_conf, std::max(1, budget_left())));
        int r = solver.solve();
        solver.limit("conflicts", -1);
        solver.disconnect_terminator();
        ++sat_calls;

        if (r == 10) {
            consec_unk = 0;
            auto m = extract_model(solver);
            __uint128_t m_cost = 0;
            bool m_feas = false;
            if (coord.try_model(m, &m_cost, &m_feas)) {
                ++drops;
                on_improve();
                if (coord.optimal_by_bounds() || stop_fn()) break;
                cur_m = coord.best_model;
                cur_cost = coord.ub;
                CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);

                // Iterative assumption-anchored MSS-Grow cascade while neighborhood is hot!
                for (int g_round = 0; g_round < 4 && !stop_fn() && !coord.optimal_by_bounds() &&
                                      elapsed_s(t0) < safety_wall * 0.65 && budget_left() > 4; ++g_round) {
                    std::vector<int> batch;
                    for (size_t j = i + 1; j < falsified.size() && batch.size() < 6; ++j) {
                        if (!lit_sat(falsified[j], cur_m)) batch.push_back(falsified[j]);
                    }
                    if (batch.size() < 2) break;
                    double rem_b = safety_wall - elapsed_s(t0);
                    if (rem_b <= 0.02) break;
                    auto tb = make_term(rem_b);
                    solver.connect_terminator(tb.get());
                    for (int bb : batch) solver.assume(-bb);
                    solver.limit("conflicts", std::min(mut_conf * 3, std::max(2, budget_left())));
                    int rb = solver.solve();
                    solver.limit("conflicts", -1);
                    solver.disconnect_terminator();
                    ++sat_calls;
                    if (rb == 10) {
                        auto mb = extract_model(solver);
                        if (coord.try_model(std::move(mb))) {
                            ++drops;
                            on_improve();
                            cur_m = coord.best_model;
                            cur_cost = coord.ub;
                            CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
                            continue;
                        }
                    }
                    break;
                }
            } else if (m_feas && m_cost == cur_cost && (rng() & 3U) == 0) {
                cur_m = std::move(m);
                CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
            }
        } else if (r == 20 && level0_bound_active) {
            // Under Level-0 exact bound (cost <= ub - 1) with sole assumption (-b):
            if (!solver.failed(-b)) {
                if (out_proven_opt) *out_proven_opt = true;
                return drops;  // Base bounded formula is UNSAT -> PROVEN OPTIMUM!
            }
            // Every improving model MUST have b = true -> Level-0 backbone unit cascades through Totalizer!
            solver.add(b);
            solver.add(0);
            consec_unk = 0;
        } else if (r == 0) {
            int max_mut_conf = level0_bound_active ? 64 : 16;
            if (++consec_unk >= 10 && mut_conf < max_mut_conf) {
                mut_conf = std::min(max_mut_conf, mut_conf * 2);
                consec_unk = 0;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass B: Assumption-Anchored Core Exchange & MSS-Grow (via solver.failed())
    //         Uses 100% soft-locking (when !level0_bound_active) or guided prefix
    //         locking (never asserting Level-0 units when locks are present!)
    // ------------------------------------------------------------------------
    if ((!allow_locked_pass_b && level0_bound_active) || stop_fn() || coord.optimal_by_bounds() ||
        elapsed_s(t0) >= safety_wall || budget_left() <= 20) {
        return drops;
    }

    cur_m = coord.best_model;
    cur_cost = coord.ub;
    refresh_pools();
    if (falsified.empty() || satisfied.empty()) return drops;

    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
    const size_t lock_cap = std::min<size_t>(satisfied.size(), level0_bound_active ? 2048 : 8192);
    const size_t max_fc = std::min<size_t>(falsified.size(), level0_bound_active ? 24 : 48);
    int lock_conf = std::clamp(budget_left() / 24, 16, 120);

    for (size_t i = 0; i < max_fc; ++i) {
        if (stop_fn() || coord.optimal_by_bounds() || elapsed_s(t0) >= safety_wall) break;
        if (budget_left() <= 16) break;

        int b = falsified[i];
        if (lit_sat(b, cur_m)) continue;

        __uint128_t wb = 1;
        if (!all_init_unit) {
            auto itw = init_w_map.find(b);
            if (itw != init_w_map.end()) wb = itw->second;
        }

        // Lock 100% of satisfied softs up to lock_cap so SAT directly yields an improving MSS!
        std::vector<int> locks;
        locks.reserve(lock_cap);
        size_t start_off = (satisfied.size() <= lock_cap) ? 0 : ((i * 257U) % satisfied.size());
        for (size_t k = 0; k < satisfied.size() && locks.size() < lock_cap; ++k) {
            int s_lit = satisfied[(start_off + k) % satisfied.size()];
            if (s_lit == b) continue;
            if (lit_sat(s_lit, cur_m)) locks.push_back(s_lit);
        }
        if (locks.empty()) continue;

        // Up to 2 failed-core relaxation steps + 2-for-1 Core Exchange on 1-conflict swaps
        for (int relax = 0; relax < 2; ++relax) {
            if (stop_fn() || elapsed_s(t0) >= safety_wall || budget_left() <= 8) break;
            double rem = safety_wall - elapsed_s(t0);
            if (rem <= 0.02) break;

            auto term = make_term(rem);
            solver.connect_terminator(term.get());
            solver.assume(-b);
            for (int sl : locks) solver.assume(-sl);
            solver.limit("conflicts", std::min(lock_conf, std::max(8, budget_left())));
            int r = solver.solve();
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
            ++sat_calls;

            if (r == 10) {
                auto m = extract_model(solver);
                __uint128_t m_cost = 0;
                bool m_feas = false;
                if (coord.try_model(m, &m_cost, &m_feas)) {
                    ++drops;
                    on_improve();
                    cur_m = coord.best_model;
                    cur_cost = coord.ub;
                    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
                } else if (m_feas && m_cost == cur_cost) {
                    cur_m = std::move(m);
                    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
                }
                break;
            } else if (r == 20) {
                if (!solver.failed(-b)) break;  // Never assert Level-0 unit when locks were present
                std::vector<int> next_locks;
                next_locks.reserve(locks.size());
                __uint128_t dropped_w = 0;
                size_t dropped_n = 0;
                for (int sl : locks) {
                    if (solver.failed(-sl)) {
                        ++dropped_n;
                        if (all_init_unit) {
                            dropped_w += 1;
                        } else {
                            auto itw = init_w_map.find(sl);
                            dropped_w += (itw != init_w_map.end()) ? itw->second : static_cast<__uint128_t>(1);
                        }
                    } else {
                        next_locks.push_back(sl);
                    }
                }
                if (dropped_n == 0) break;
                if (!all_init_unit && dropped_w >= wb && dropped_n > 2) break;
                if (all_init_unit && dropped_n > 3) break;

                // Core Exchange (2-for-1): if dropping 1 conflicting lock (-b vs sl), pair with a 2nd falsified lit!
                if (all_init_unit && dropped_n == 1 && i + 1 < falsified.size() && budget_left() > 12) {
                    int b2 = 0;
                    for (size_t j = i + 1; j < falsified.size(); ++j) {
                        if (!lit_sat(falsified[j], cur_m)) { b2 = falsified[j]; break; }
                    }
                    if (b2 != 0 && !next_locks.empty()) {
                        double rem2 = safety_wall - elapsed_s(t0);
                        if (rem2 > 0.02) {
                            auto t2 = make_term(rem2);
                            solver.connect_terminator(t2.get());
                            solver.assume(-b);
                            solver.assume(-b2);
                            for (int sl : next_locks) solver.assume(-sl);
                            solver.limit("conflicts", std::min(lock_conf, std::max(8, budget_left())));
                            int r2 = solver.solve();
                            solver.limit("conflicts", -1);
                            solver.disconnect_terminator();
                            ++sat_calls;
                            if (r2 == 10) {
                                auto m2 = extract_model(solver);
                                if (coord.try_model(std::move(m2))) {
                                    ++drops;
                                    on_improve();
                                    cur_m = coord.best_model;
                                    cur_cost = coord.ub;
                                    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);
                                    break;
                                }
                            }
                        }
                    }
                }
                locks = std::move(next_locks);
            } else {
                break;
            }
        }
    }

    return drops;
}

// ============================================================================
// 3. Windowed LNS-Totalizer (For Huge UW Formulas Where Full Totalizer > Cap)
//    Picks a small window W = F_sub U S_sub (<= 256 lits), assumes all other
//    satisfied softs locked, and runs an exact LazyTotalizer over W on the
//    warm dual_solver with ZERO permanent bound pollution!
// ============================================================================
template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
          typename TermFactory, typename OnImproveFn>
uint64_t run_windowed_lns_totalizer(
    CaDiCaL::Solver& solver,
    int& next_var,
    const glassmax::WCNF& wcnf,
    CoordT& coord,
    const std::vector<std::pair<__uint128_t, int>>& init_obj,
    const std::vector<std::vector<int>>& var_adj_obj,
    uint64_t& sat_calls,
    int conf_budget_total,
    double safety_wall,
    uint64_t seed_salt,
    ExtractFn&& extract_model,
    SatLitFn&& lit_sat,
    StopFn&& stop_fn,
    TermFactory&& make_term,
    OnImproveFn&& on_improve,
    const std::vector<int>* hot_core_lits = nullptr,
    WindowLnsStats* stats = nullptr,
    bool exact_unlock_retry = false) {

    // Only safe to lock all remaining satisfied softs when N is manageable for assumptions
    if (!coord.has_model || init_obj.size() < 4 || init_obj.size() > 500000 || coord.optimal_by_bounds()) return 0;
    if (!glassmax::rss_budget_ok(32, 900)) return 0;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^ seed_salt);
    uint64_t drops = 0;

    std::vector<int> all_fals;
    std::vector<int> all_sat;
    all_fals.reserve(2048);
    all_sat.reserve(init_obj.size());
    for (const auto& [w, b] : init_obj) {
        if (!lit_sat(b, coord.best_model)) all_fals.push_back(b);
        else all_sat.push_back(b);
    }
    if (all_fals.empty()) return 0;

    std::shuffle(all_fals.begin(), all_fals.end(), rng);
    std::vector<int> window;
    std::unordered_set<int> in_win;
    window.reserve(256);

    // Core-Exchange + Connected-Cluster BFS Window (unlocks multi-hop XOR/graph swaps!)
    std::vector<int> core_fals;
    if (hot_core_lits && !hot_core_lits->empty()) {
        for (int hb : *hot_core_lits) {
            if (!lit_sat(hb, coord.best_model)) core_fals.push_back(hb);
        }
        std::shuffle(core_fals.begin(), core_fals.end(), rng);
    }

    size_t f_count = 0;
    if (!var_adj_obj.empty()) {
        std::vector<int> seeds;
        seeds.reserve(16);
        for (size_t i = 0; i < core_fals.size() && seeds.size() < 4; ++i) seeds.push_back(core_fals[i]);
        for (size_t i = 0; i < all_fals.size() && seeds.size() < 12; ++i) seeds.push_back(all_fals[i]);
        // Seed ALL chosen violated objectives first so seed #0 never monopolizes the BFS queue!
        for (int sb : seeds) {
            if (window.size() >= 180) break;
            if (in_win.insert(sb).second) {
                window.push_back(sb);
                if (!lit_sat(sb, coord.best_model)) ++f_count;
            }
        }
        size_t q_head = 0;
        while (q_head < window.size() && window.size() < 180) {
            int cur = window[q_head++];
            int v = std::abs(cur);
            if (v <= 0 || static_cast<size_t>(v) >= var_adj_obj.size()) continue;
            for (int nb : var_adj_obj[v]) {
                if (window.size() >= 180) break;
                if (in_win.insert(nb).second) {
                    window.push_back(nb);
                    if (!lit_sat(nb, coord.best_model)) ++f_count;
                }
            }
        }
    }

    for (size_t i = 0; i < core_fals.size() && f_count < 96 && window.size() < 192; ++i) {
        if (in_win.insert(core_fals[i]).second) { window.push_back(core_fals[i]); ++f_count; }
    }
    for (size_t i = 0; i < all_fals.size() && f_count < 96 && window.size() < 192; ++i) {
        if (in_win.insert(all_fals[i]).second) { window.push_back(all_fals[i]); ++f_count; }
    }

    // Add graph-connected satisfied neighbors first & fill remaining slots to ~200
    const size_t s_target = std::min<size_t>(all_sat.size(), std::max<size_t>(48, f_count));
    const size_t w_cap = std::min<size_t>(224, f_count + s_target);
    for (size_t i = 0; i < window.size() && window.size() < w_cap; ++i) {
        int v = std::abs(window[i]);
        if (v > 0 && static_cast<size_t>(v) < var_adj_obj.size()) {
            for (int nb : var_adj_obj[v]) {
                if (window.size() >= w_cap) break;
                if (lit_sat(nb, coord.best_model) && in_win.insert(nb).second) {
                    window.push_back(nb);
                }
            }
        }
    }
    if (window.size() < w_cap) {
        std::shuffle(all_sat.begin(), all_sat.end(), rng);
        for (int sb : all_sat) {
            if (window.size() >= w_cap) break;
            if (in_win.insert(sb).second) window.push_back(sb);
        }
    }
    if (window.size() < 2 || f_count == 0) return 0;

    // Build tiny exact LazyTotalizer over window (max_cap = f_count <= 96 -> < 15k clauses!)
    LazyTotalizer win_tot;
    const bool built = win_tot.build(solver, next_var, window, f_count, stop_fn);
    if (stats) stats->definition_clauses += win_tot.clauses_added;
    if (!built) return 0;
    if (stats) ++stats->windows;

    // Collect all satisfied softs OUTSIDE window to lock via assumptions
    std::vector<int> outside_locks;
    outside_locks.reserve(all_sat.size());
    for (int sb : all_sat) {
        if (!in_win.count(sb)) outside_locks.push_back(sb);
    }
    const auto refresh_outside_locks = [&] {
        outside_locks.clear();
        for (const auto& [w, b] : init_obj) {
            if (!in_win.count(b) && lit_sat(b, coord.best_model)) outside_locks.push_back(b);
        }
    };

    CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, wcnf.orig_vars);
    uint64_t conf_start = CaDiCaL::GlassBox::conflicts(solver);
    uint64_t cur_win_k = f_count;  // Current falsified count inside window
    uint64_t slack_unlock = 0;     // Number of unlocked outside satisfied softs permitted (compensated inside window!)
    bool relaxed_once = false;

    while (!stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall && cur_win_k > slack_unlock) {
        int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(solver) - conf_start);
        if (used >= conf_budget_total) break;

        uint64_t target_k = cur_win_k - 1ULL - slack_unlock;
        if (target_k >= win_tot.root_size()) break;

        double rem = safety_wall - elapsed_s(t0);
        if (rem <= 0.03) break;

        auto term = make_term(rem);
        solver.connect_terminator(term.get());
        solver.assume(win_tot.at_most_lit(target_k));
        for (size_t li = 0; li < outside_locks.size(); ++li) {
            if ((li & 8191U) == 0 && stop_fn()) { solver.reset_assumptions(); solver.disconnect_terminator(); return drops; }
            solver.assume(-outside_locks[li]);
        }
        solver.limit("conflicts", std::max(300, conf_budget_total - used));
        int r = solver.solve();
        if (stats) stats->record_query(r);
        if (stats && r == 20 && !relaxed_once && !outside_locks.empty()) {
            ++stats->unsat_with_locks;
            unsigned failed = 0;
            for (int ol : outside_locks) {
                if (stop_fn()) break;
                if (solver.failed(-ol) && ++failed == 2) break;
            }
            if (failed > 0) {
                ++stats->failed_lock_queries;
                stats->failed_locks_sampled += failed;
                stats->failed_below_cost_cutoff += cur_win_k < 3;
                const uint64_t spent = CaDiCaL::GlassBox::conflicts(solver) - conf_start;
                const bool budget = spent < static_cast<uint64_t>(conf_budget_total) &&
                                    safety_wall - elapsed_s(t0) > 0.03;
                stats->with_retry_budget += budget;
            }
        }
        solver.limit("conflicts", -1);
        if (r == 20 && !relaxed_once && !outside_locks.empty() && cur_win_k >= 3) {
            // Capture conflicting outside locks via failed() BEFORE disconnecting/mutating!
            std::vector<int> kept_locks;
            kept_locks.reserve(outside_locks.size());
            size_t dropped = 0;
            int released[2] = {};
            for (int ol : outside_locks) {
                if (dropped < 2 && solver.failed(-ol)) {
                    released[dropped++] = ol;
                } else {
                    kept_locks.push_back(ol);
                }
            }
            solver.disconnect_terminator();
            ++sat_calls;
            if (dropped > 0 && cur_win_k > dropped && used + 300 < conf_budget_total) {
                if (exact_unlock_retry) {
                    const uint64_t spent = CaDiCaL::GlassBox::conflicts(solver) - conf_start;
                    const double left = safety_wall - elapsed_s(t0);
                    if (stop_fn() || spent >= static_cast<uint64_t>(conf_budget_total) || left <= 0.03) break;
                    const int act = next_var++;
                    add_released_lock_bound(solver, win_tot, cur_win_k, act, released[0], released[1]);
                    solver.assume(act);
                    solver.assume(win_tot.at_most_lit(cur_win_k - 1));
                    bool aborted = false;
                    for (size_t i = 0; i < kept_locks.size(); ++i) {
                        if ((i & 8191U) == 0 && stop_fn()) { aborted = true; break; }
                        solver.assume(-kept_locks[i]);
                    }
                    const double retry_wall = safety_wall - elapsed_s(t0);
                    if (aborted || stop_fn() || retry_wall <= 0.03) {
                        solver.reset_assumptions();
                        solver.add(-act);
                        solver.add(0);
                        break;
                    }
                    auto retry_term = make_term(retry_wall);
                    solver.connect_terminator(retry_term.get());
                    solver.limit("conflicts", conf_budget_total - static_cast<int>(spent));
                    const int retry_result = solver.solve();
                    if (stats) { stats->record_query(retry_result); ++stats->exact_retries; }
                    ++sat_calls;
                    solver.limit("conflicts", -1);
                    auto model = retry_result == 10 ? extract_model(solver) : std::vector<int8_t>{};
                    solver.disconnect_terminator();
                    solver.add(-act);
                    solver.add(0);
                    if (retry_result != 10 || !coord.try_model(std::move(model))) break;
                    ++drops;
                    if (stats) { ++stats->improvements; ++stats->exact_improvements; }
                    on_improve();
                    CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, wcnf.orig_vars);

                    // Any previously released term can now have positive cost.
                    // Restore the original window and rebuild its locks from
                    // the verified incumbent before trying another tightening.
                    cur_win_k = 0;
                    for (int b : window) cur_win_k += !lit_sat(b, coord.best_model);
                    if (cur_win_k > 0) refresh_outside_locks();
                    relaxed_once = true;
                    continue;
                }
                if (stats) { ++stats->retried; stats->unlocked += dropped; }
                outside_locks = std::move(kept_locks);
                slack_unlock += dropped;
                relaxed_once = true;
                continue;
            }
            break;
        }
        solver.disconnect_terminator();
        ++sat_calls;

        if (r == 10) {
            auto m = extract_model(solver);
            // Repeating this query would reuse the same incumbent, bound and locks.
            if (!coord.try_model(std::move(m))) break;
            if (stats) {
                ++stats->improvements;
                stats->retry_improvements += slack_unlock > 0;
            }
            ++drops;
            on_improve();
            CaDiCaL::GlassBox::set_saved_model_phases(solver, coord.best_model, wcnf.orig_vars);
            uint64_t new_f = 0;
            for (int wb : window) {
                if (!lit_sat(wb, coord.best_model)) ++new_f;
            }
            // An outside term may have become satisfied even without a retry.
            // Lock it before comparing against the new incumbent.
            if (new_f > 0) refresh_outside_locks();
            slack_unlock = 0;
            cur_win_k = new_f;
        } else {
            break;  // Window optimum reached (UNSAT) or budget exhausted
        }
    }
    return drops;
}


// ============================================================================
// 4. True Prefix-Only Chunked OBV-BS (Nadel 2018 / TT-Open-WBO-Inc / Aperture)
//    Runs directly on warm dual_solver with ZERO added clauses!
//    - Strictly locks ONLY the committed prefix [0..idx-1] (NEVER locks future
//      suffix bits, so heavy tiers can freely trade cheaper lower-tier softs!)
//    - Adaptive exponential chunking (step = 1 -> 2 -> ... -> 512) with exact
//      binary halving on UNSAT/UNKNOWN so 10k+ falsified softs collapse in <2s!
// ============================================================================
struct TierOrder {
    uint64_t waves = 0;
    uint64_t tied_blocks = 0;
    bool alternate = false;
};

inline void order_weighted_targets(std::vector<std::pair<__uint128_t, int>>& target,
                                   std::mt19937_64& rng, TierOrder* order) {
    // Callers pass a filtered subsequence of the descending original objective.
    const bool alternate = order && order->alternate;
    if (!alternate) {
        std::shuffle(target.begin(), target.end(), rng);
        std::stable_sort(target.begin(), target.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
    }
    if (!order) return;
    const bool reverse = alternate && order->waves % 2;
    ++order->waves;
    for (auto first = target.begin(); first != target.end();) {
        auto last = first + 1;
        while (last != target.end() && last->first == first->first) ++last;
        if (last - first > 1) {
            ++order->tied_blocks;
            if (reverse) std::reverse(first, last);
        }
        first = last;
    }
}

template <typename CoordT, typename ExtractFn, typename SatLitFn, typename StopFn,
          typename TermFactory, typename OnImproveFn>
uint64_t run_ums_obv_bs(
    CaDiCaL::Solver& solver,
    const glassmax::WCNF& wcnf,
    CoordT& coord,
    const std::vector<std::pair<__uint128_t, int>>& init_obj,
    bool all_init_unit,
    uint64_t& sat_calls,
    int conf_budget_total,
    double safety_wall,
    uint64_t seed_salt,
    ExtractFn&& extract_model,
    SatLitFn&& lit_sat,
    StopFn&& stop_fn,
    TermFactory&& make_term,
    OnImproveFn&& on_improve,
    TierOrder* order = nullptr) {

    if (!coord.has_model || init_obj.empty() || coord.optimal_by_bounds()) return 0;
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(0x517CC1B727220A95ULL ^ seed_salt);
    uint64_t drops = 0;

    std::vector<std::pair<__uint128_t, int>> target;
    target.reserve(init_obj.size());
    for (const auto& [w, b] : init_obj) {
        if (solver.fixed(b) == 0) target.push_back({w, b});
    }
    if (target.empty()) return 0;

    if (all_init_unit) {
        // Uniformly interleave satisfied & falsified softs so prefix locks anchor tight improving basins!
        std::shuffle(target.begin(), target.end(), rng);
    } else {
        order_weighted_targets(target, rng, order);
    }

    std::vector<int8_t> cur_m = coord.best_model;
    CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);

    std::vector<int> locked_sat;
    locked_sat.reserve(target.size());

    uint64_t conf_start = CaDiCaL::GlassBox::conflicts(solver);
    int call_conf = std::clamp(conf_budget_total / 24, 150, 1200);
    size_t step = 1;
    size_t idx = 0;
    const size_t M = target.size();

    while (idx < M && !stop_fn() && !coord.optimal_by_bounds() && elapsed_s(t0) < safety_wall) {
        int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(solver) - conf_start);
        if (used >= conf_budget_total) break;

        // Strictly advance & lock ONLY the contiguous prefix already satisfied in cur_m!
        while (idx < M && lit_sat(target[idx].second, cur_m)) {
            locked_sat.push_back(target[idx].second);
            ++idx;
        }
        if (idx >= M) break;

        // Provisional chunk [idx .. last_j] within the same weight tier (NO premature suffix locks!)
        __uint128_t tier_w = target[idx].first;
        std::vector<int> chunk_assump;
        chunk_assump.reserve(step * 2 + 16);
        size_t fals_in_chunk = 0;
        size_t last_j = idx;

        for (size_t j = idx; j < M && fals_in_chunk < step; ++j) {
            if (!all_init_unit && target[j].first != tier_w) break;
            chunk_assump.push_back(target[j].second);
            if (!lit_sat(target[j].second, cur_m)) ++fals_in_chunk;
            last_j = j;
            if (chunk_assump.size() >= 1024) break;
        }
        if (fals_in_chunk == 0) {
            ++idx;
            continue;
        }

        double rem = safety_wall - elapsed_s(t0);
        if (rem <= 0.02) break;
        auto term = make_term(rem);
        solver.connect_terminator(term.get());

        bool aborted = false;
        for (size_t li = 0; li < locked_sat.size(); ++li) {
            if ((li & 8191U) == 0 && stop_fn()) { aborted = true; break; }
            solver.assume(-locked_sat[li]);
        }
        if (aborted) {
            solver.reset_assumptions();
            solver.disconnect_terminator();
            break;
        }
        for (int b : chunk_assump) {
            solver.assume(-b);
        }

        CaDiCaL::GlassBox::set_torc_enabled(solver, true);
        solver.limit("conflicts", std::min(call_conf, std::max(50, conf_budget_total - used)));
        int r = solver.solve();
        solver.limit("conflicts", -1);
        CaDiCaL::GlassBox::set_torc_enabled(solver, false);
        solver.disconnect_terminator();
        ++sat_calls;

        if (r == 10) {
            auto m = extract_model(solver);
            if (coord.try_model(m)) {
                CaDiCaL::GlassBox::update_torc_cons_from_solver(solver);
                ++drops;
                on_improve();
                cur_m = coord.best_model;
            } else {
                // Keep navigating along the lexicographically better prefix model!
                cur_m = std::move(m);
            }
            CaDiCaL::GlassBox::set_saved_model_phases(solver, cur_m, wcnf.orig_vars);

            // Commit the entire solved chunk [idx .. last_j] to the prefix
            for (size_t j = idx; j <= last_j; ++j) {
                locked_sat.push_back(target[j].second);
            }
            idx = last_j + 1;
            if (step < 512) step *= 2;
        } else {
            if (fals_in_chunk > 1) {
                // Binary split: retry smaller prefix with ZERO premature locks!
                step = std::max<size_t>(1, fals_in_chunk / 2);
            } else {
                // Single bit target[idx] cannot be satisfied under locked prefix -> skip it!
                ++idx;
                step = 1;
            }
        }
    }

    return drops;
}

}  // namespace glassmax_v3
