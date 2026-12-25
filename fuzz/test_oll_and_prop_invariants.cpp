#include "cadical.hpp"
#include "totalizer.hpp"
#include "v3_oll_prop.hpp"
#include "wcnf.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// Brute-force minimum residual objective for a fixed original variable assignment over auxiliary totalizer variables
__uint128_t min_transformed_cost_for_orig(
    int orig_vars,
    int total_vars,
    CaDiCaL::Solver& s_ref,
    const std::vector<std::vector<int>>& aux_clauses,
    const std::vector<std::vector<int>>& orig_hard,
    __uint128_t lb_offset,
    const std::unordered_map<int, __uint128_t>& active_w,
    uint32_t orig_mask) {
    (void)s_ref;
    int extra_v = std::max(0, total_vars - orig_vars);
    assert(extra_v <= 20);
    __uint128_t best = ~__uint128_t(0);
    std::vector<int8_t> assign(static_cast<size_t>(total_vars) + 1, 0);
    for (int v = 1; v <= orig_vars; ++v) assign[v] = ((orig_mask >> (v - 1)) & 1U) ? 1 : 0;

    auto lit_true = [&](int lit) {
        int v = std::abs(lit);
        return (lit > 0) ? (assign[v] == 1) : (assign[v] == 0);
    };

    uint32_t ext_lim = 1U << extra_v;
    for (uint32_t em = 0; em < ext_lim; ++em) {
        for (int e = 0; e < extra_v; ++e) assign[orig_vars + 1 + e] = ((em >> e) & 1U) ? 1 : 0;

        bool ok = true;
        for (const auto& cl : orig_hard) {
            bool sat = false;
            for (int l : cl) if (lit_true(l)) { sat = true; break; }
            if (!sat) { ok = false; break; }
        }
        if (!ok) continue;
        for (const auto& cl : aux_clauses) {
            bool sat = false;
            for (int l : cl) if (lit_true(l)) { sat = true; break; }
            if (!sat) { ok = false; break; }
        }
        if (!ok) continue;

        __uint128_t c = lb_offset;
        for (const auto& [b, w] : active_w) {
            if (lit_true(b)) c += w;
        }
        if (c < best) best = c;
    }
    return best;
}

void test_oll_ownership_splits_and_failures() {
    using glassmax::OllResidualBook;
    using glassmax::TotRef;
    using glassmax::Totalizer;

    // 1. Live same-owner accumulation: weight 5 advancing in parts 2 and 3 from the SAME bound!
    // Also check exhaustive assignment equivalence across split 2 + split 3 + nested core + hardening!
    {
        glassmax::WCNF orig;
        orig.orig_vars = 4;
        // Core 1: {1, 2} (weights 5, 2) -> AMO? No, soft penalties are x1, x2, hard enforces x1 v x2
        orig.add_hard({1, 2});
        orig.add_hard({1, 3});  // overlaps on 1
        orig.add_hard({3, 4});
        orig.add_soft(5ULL, {-1});
        orig.add_soft(2ULL, {-2});
        orig.add_soft(3ULL, {-3});
        orig.add_soft(4ULL, {-4});

        CaDiCaL::Solver ds;
        int next_v = 5;
        ds.declare_more_variables(4);
        std::vector<std::vector<int>> aux_clauses;
        auto add_h_to_both = [&](const std::vector<int>& cl) {
            aux_clauses.push_back(cl);
            for (int l : cl) ds.add(l);
            ds.add(0);
        };
        std::vector<std::vector<int>> orig_hard = {{1, 2}, {1, 3}, {3, 4}};
        for (const auto& cl : orig_hard) {
            for (int l : cl) ds.add(l);
            ds.add(0);
        }

        // Brute-force original cost per mask
        std::vector<__uint128_t> orig_cost(16, ~__uint128_t(0));
        __uint128_t true_opt = ~__uint128_t(0);
        for (uint32_t m = 0; m < 16; ++m) {
            std::vector<int8_t> mv(5, 0);
            for (int v = 1; v <= 4; ++v) mv[v] = ((m >> (v - 1)) & 1U) ? 1 : 0;
            __uint128_t c = 0;
            if (orig.verify_and_eval(mv, c)) {
                orig_cost[m] = c;
                if (c < true_opt) true_opt = c;
            }
        }
        assert(true_opt == 5);  // x1=0,x2=1,x3=1,x4=0 -> cost 2+3=5; x1=1,x2=0,x3=0,x4=1 -> cost 5+4=9

        std::vector<Totalizer> tots;
        std::unordered_map<int, TotRef> tot_owner;
        std::unordered_map<int, __uint128_t> active_w = {{1, 5}, {2, 2}, {3, 3}, {4, 4}};
        std::unordered_set<int> hardened_lits;
        std::unordered_set<int> primal_fixed;
        __uint128_t oll_lb = 0;

        // An incumbent of 5 excludes paying literal 1 in a strict improvement.
        // The dual still has the original core {1,2} and must account for both.
        primal_fixed.insert(1);
        assert(ds.fixed(1) == 0);
        assert(OllResidualBook::preflight_tot_advance(
            1, ds, next_v, tots, tot_owner, active_w, hardened_lits, primal_fixed));
        assert(OllResidualBook::advance_if_totalizer(
            1, 2, ds, next_v, tots, tot_owner, active_w, hardened_lits, primal_fixed));
        assert(active_w.at(1) == 5 && tot_owner.empty());
        hardened_lits.insert(1);
        assert(!OllResidualBook::preflight_tot_advance(
            1, ds, next_v, tots, tot_owner, active_w, hardened_lits, primal_fixed));
        hardened_lits.erase(1);

        // First core: {1, 2}, w_min = 2. Builds tot 0 = Tot({1, 2}) and activates tot0.out[2] with w=2.
        tots.emplace_back(std::vector<int>{1, 2});
        int t0_o2 = tots[0].get_output(ds, next_v, 2);
        // Track clause equivalence for out[2] = (1 + 2 >= 2) <=> (1 & 2)
        aux_clauses.push_back({-1, -2, t0_o2});
        aux_clauses.push_back({-t0_o2, 1});
        aux_clauses.push_back({-t0_o2, 2});
        // Reduce {1:5 -> 3, 2:2 -> 0}, oll_lb += 2, active_w[t0_o2] = 2
        oll_lb += 2;
        active_w[1] -= 2;  // now 3 on lit 1
        active_w.erase(2);
        active_w[t0_o2] = 2;
        tot_owner[t0_o2] = {0, 2};
        // A collision between a totalizer output and a primal fixing is invalid.
        primal_fixed.insert(t0_o2);
        assert(!OllResidualBook::preflight_tot_advance(
            t0_o2, ds, next_v, tots, tot_owner, active_w, hardened_lits, primal_fixed));
        primal_fixed.erase(t0_o2);

        // Second core: {1, 3}, w_min = 3 -> consumes remaining 3 of lit 1 AND 3 of lit 3, puts tot 1 = Tot({1,3})!
        tots.emplace_back(std::vector<int>{1, 3});
        int t1_o2 = tots[1].get_output(ds, next_v, 2);
        aux_clauses.push_back({-1, -3, t1_o2});
        aux_clauses.push_back({-t1_o2, 1});
        aux_clauses.push_back({-t1_o2, 3});
        oll_lb += 3;
        active_w.erase(1);
        active_w.erase(3);
        active_w[t1_o2] = 3;
        tot_owner[t1_o2] = {1, 2};
        assert(oll_lb <= true_opt);

        // Verify ALL 16 assignments match exact original cost!
        for (uint32_t m = 0; m < 16; ++m) {
            __uint128_t tc = min_transformed_cost_for_orig(4, next_v - 1, ds, aux_clauses, orig_hard, oll_lb, active_w, m);
            assert(tc == orig_cost[m]);
        }

        // Now test split advance on a 3-literal Totalizer T2 = Tot({x1, x2, x3}):
        // out[1] has weight 5; first core takes 2 -> shifts 2 to out[2]; second core takes 3 -> shifts 3 to out[2]!
        CaDiCaL::Solver ds2;
        int nv2 = 5;
        ds2.declare_more_variables(4);
        std::vector<Totalizer> tots2;
        tots2.emplace_back(std::vector<int>{1, 2, 3});
        int o1 = glassmax::checked_tot_output(tots2[0], ds2, nv2, 1);
        std::unordered_map<int, TotRef> owner2;
        std::unordered_map<int, __uint128_t> aw2;
        std::unordered_set<int> hard2, pfix2;
        owner2[o1] = {0, 1};
        aw2[o1] = 5;

        // First part: 2 advances from o1 -> o2
        assert(OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        aw2[o1] -= 2;
        assert(OllResidualBook::advance_if_totalizer(o1, 2, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        int o2 = tots2[0].peek_output(2);
        assert(o2 > 0 && aw2[o2] == 2 && aw2[o1] == 3);
        assert(owner2[o2].tot_id == 0 && owner2[o2].bound_1idx == 2);

        // Second part: 3 advances from SAME o1 -> o2 (must accumulate 2 + 3 = 5 once!)
        assert(OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        aw2.erase(o1);
        assert(OllResidualBook::advance_if_totalizer(o1, 3, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(aw2[o2] == 5);

        // Advance past exhausted bound (o3 -> out of bounds, no error!)
        int o3 = glassmax::checked_tot_output(tots2[0], ds2, nv2, 3);
        owner2[o3] = {0, 3};
        aw2[o3] = 4;
        assert(OllResidualBook::preflight_tot_advance(o3, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        aw2.erase(o3);
        assert(OllResidualBook::advance_if_totalizer(o3, 4, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));

        // Conflicting owner rejection: register a DIFFERENT owner on o2 before advancing from o1's clone!
        tots2.emplace_back(std::vector<int>{1, 2, 4});
        int conflict_o1 = glassmax::checked_tot_output(tots2[1], ds2, nv2, 1);
        owner2[conflict_o1] = {1, 1};
        aw2[conflict_o1] = 2;
        owner2[o2] = {1, 3};  // Wrong bound for tid=0 bound=2, AND wrong tid for o2!
        assert(!OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(!OllResidualBook::advance_if_totalizer(o1, 2, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        owner2[o2] = {0, 2};  // Restore valid owner

        // A successor whose weight earlier cores used up becomes active again with the new weight.
        const auto saved_o2_w = aw2[o2];
        aw2.erase(o2);
        assert(OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(OllResidualBook::advance_if_totalizer(o1, 2, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(aw2[o2] == 2);
        aw2[o2] = saved_o2_w;

        // A successor that is hardened or false never costs anything: the advance is fine,
        // but it must not receive weight.
        aw2.erase(o2);
        hard2.insert(o2);
        assert(OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(OllResidualBook::advance_if_totalizer(o1, 2, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(!aw2.count(o2));
        hard2.erase(o2);

        ds2.add(-o2);
        ds2.add(0);
        assert(ds2.fixed(o2) == -1);
        assert(OllResidualBook::preflight_tot_advance(o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(OllResidualBook::advance_if_totalizer(o1, 2, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        assert(!aw2.count(o2));

        // Stale output / invalid tid / invalid bound rejection
        owner2[999999] = {99, 1};  // bad tid
        assert(!OllResidualBook::preflight_tot_advance(999999, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        owner2[999998] = {0, 99};  // bad bound
        assert(!OllResidualBook::preflight_tot_advance(999998, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));
        owner2[conflict_o1] = {0, 2};  // stale lit doesn't match tots2[0].peek_output(2)
        assert(!OllResidualBook::preflight_tot_advance(conflict_o1, ds2, nv2, tots2, owner2, aw2, hard2, pfix2));

        (void)add_h_to_both;
    }
    std::printf("PASS test_oll_ownership_splits_and_failures\n");
}

void test_native_bound_propagator_exact_and_exhaust() {
    using glassmax::DualCore;
    using glassmax::NativeBoundPropagator;

    // 1. Test y + y * max(t - 1, 0), overlapping cores, duplicate literal deduplication, backtracking,
    //    tighten_budget, repropagation, and exhaustive completion verification against active budget!
    {
        CaDiCaL::Solver s;
        s.declare_more_variables(5);
        NativeBoundPropagator prop;
        // Objective penalty weights: x1:10, x2:10, x3:10, x4:7, x5:6
        std::vector<std::pair<__uint128_t, int>> obj = {
            {10ULL, 1}, {10ULL, 2}, {10ULL, 3}, {7ULL, 4}, {6ULL, 5}
        };
        prop.init(s, obj);
        prop.tighten_budget(25ULL);

        // Staged cores at level 0, including duplicate lit {1, 1, 2}!
        // Core 0: {1, 1, 2}, y=6 (deduped -> {1, 2}, y=6)
        // Core 1: {2, 3}, y=4 (overlaps var 2 -> res_w[2] becomes 10-6-4 = 0!)
        std::vector<DualCore> dcores = {
            {{1, 1, 2}, 6ULL},
            {{2, 3}, 4ULL}
        };
        prop.sync_dual_cores(dcores);
        assert(prop.cores.size() == 2);
        assert(prop.dual_lb_sum == 10ULL);  // 6 + 4
        assert(prop.obj[0].res_w == 4ULL);  // var 1: 10 - 6 = 4
        assert(prop.obj[1].res_w == 0ULL);  // var 2: 10 - 6 - 4 = 0
        assert(prop.obj[2].res_w == 6ULL);  // var 3: 10 - 4 = 6

        // Assign t=0: current_lb() = 10 = 6 + 4
        assert(prop.current_lb() == 10ULL);

        // Push level 1: set x1=1 (t0=1, t1=0 -> lb = 10 + res_w[1]=4 + 0 = 14)
        prop.notify_new_decision_level();
        prop.notify_assignment({1});
        assert(prop.current_lb() == 14ULL);

        // Push level 2: set x2=1 (t0=2 (+6), t1=1 (+0) -> lb = 14 + 0 + 6 = 20)
        // Note core 0 now has t=2 => total contribution from core 0 = 6 + 6*(2-1) = 12 == res_w[1]+res_w[2] + ...
        prop.notify_new_decision_level();
        prop.notify_assignment({2});
        assert(prop.current_lb() == 20ULL);

        // Push level 3: set x3=1 (t1=2 (+4) -> lb = 20 + res_w[3]=6 + 4 = 30 > budget 25!)
        prop.notify_new_decision_level();
        prop.notify_assignment({3});
        assert(prop.current_lb() == 30ULL);

        // Under budget 25 at level 2 (x1=1, x2=1 => lb=20), slack=5 -> propagating x4 (w=7 > 5) must propagate -4!
        prop.notify_backtrack(2);
        assert(prop.current_lb() == 20ULL);
        int plit = prop.cb_propagate();
        assert(plit == -3 || plit == -4 || plit == -5);  // x3 delta=10>5, x4 delta=7>5, x5 delta=6>5
        std::vector<int> reason;
        while (true) {
            int rl = prop.cb_add_reason_clause_lit(plit);
            if (rl == 0) break;
            reason.push_back(rl);
        }
        // Repropagation: calling cb_add_reason_clause_lit again starts cleanly from cursor 0!
        int rl0 = prop.cb_add_reason_clause_lit(plit);
        assert(rl0 == reason[0]);
        while (prop.cb_add_reason_clause_lit(plit) != 0) {}

        // Verify sound reason clause over ALL 2^5 completions containing cores {1 v 2} and {2 v 3}:
        // Any assignment satisfying cores (t_core0>=1, t_core1>=1) with raw cost <= 25 MUST satisfy `reason`!
        for (uint32_t mask = 0; mask < 32; ++mask) {
            auto bit = [&](int v) { return ((mask >> (v - 1)) & 1U) != 0; };
            if (!(bit(1) || bit(2))) continue;  // core 0 H-valid completion
            if (!(bit(2) || bit(3))) continue;  // core 1 H-valid completion
            __uint128_t raw = (bit(1) ? 10 : 0) + (bit(2) ? 10 : 0) + (bit(3) ? 10 : 0) +
                              (bit(4) ? 7 : 0) + (bit(5) ? 6 : 0);
            if (raw <= prop.budget) {
                bool r_sat = false;
                for (int rl : reason) {
                    int v = std::abs(rl);
                    if ((rl > 0 && bit(v)) || (rl < 0 && !bit(v))) { r_sat = true; break; }
                }
                assert(r_sat);
            }
        }

        // Backtrack to level 1 cleanly clears in-flight/unassigned reason_map & tests tighten_budget + cancellation
        prop.notify_backtrack(1);
        assert(prop.reason_map.find(plit) == prop.reason_map.end());

        // Stage new cores at level 1 -> stays staged until backtrack to 0!
        prop.sync_dual_cores({{{1, 2}, 4ULL}});
        assert(prop.cores.size() == 2);  // deferred at level 1
        prop.notify_backtrack(0);
        assert(prop.cores.size() == 1);  // applied on backtrack(0)
        assert(prop.dual_lb_sum == 4ULL);

        // Full solve integration test through CaDiCaL: enforce cores {1 v 2}, {2 v 3} in SAT solver + NativeProp bound!
        s.add(1); s.add(2); s.add(0);
        s.add(2); s.add(3); s.add(0);
        prop.tighten_budget(17ULL);  // opt is x1=0, x2=1, x3=0, x4=0, x5=0 (cost 10 <= 17)
        assert(s.solve() == 10);
        __uint128_t sol_c = (s.val(1) > 0 ? 10 : 0) + (s.val(2) > 0 ? 10 : 0) +
                            (s.val(3) > 0 ? 10 : 0) + (s.val(4) > 0 ? 7 : 0) + (s.val(5) > 0 ? 6 : 0);
        assert(sol_c <= 17ULL);

        prop.tighten_budget(9ULL);   // < min feasible 10 -> must return UNSAT (20)!
        assert(s.solve() == 20);
        s.disconnect_external_propagator();
    }
    std::printf("PASS test_native_bound_propagator_exact_and_exhaust\n");
}

}  // namespace

int main() {
    test_oll_ownership_splits_and_failures();
    test_native_bound_propagator_exact_and_exhaust();
    std::printf("ALL OLL AND PROP INVARIANTS PASSED\n");
    return 0;
}
