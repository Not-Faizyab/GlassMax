#include <cassert>
#include <cstdio>
#include <vector>

#include "v3_nuwls.hpp"
#include "wcnf.hpp"

using glassmax::WCNF;
using Engine = glassmax_v3::NuWLSEngine;

struct TestCoord {
    const WCNF& w;
    bool has_model = false;
    __uint128_t ub = 0;
    std::vector<int8_t> best_model;
    bool reject_next = false;
    uint64_t verify_calls = 0;
    uint64_t accepted = 0;

    explicit TestCoord(const WCNF& w_) : w(w_) {}

    bool optimal_by_bounds() const { return false; }

    bool try_model(const std::vector<int8_t>& m) {
        ++verify_calls;
        if (reject_next) {
            reject_next = false;
            return false;
        }
        __uint128_t cost = 0;
        if (!w.verify_and_eval(m, cost)) return false;
        if (has_model && cost >= ub) return false;
        ub = cost;
        best_model = m;
        has_model = true;
        ++accepted;
        return true;
    }
};

static WCNF make_fixture() {
    // Hard: (-x1 v -x2), (x1 v x3)
    // Unit softs: x1, x2, x3 (each weight 1)
    // Feasible seed 001 has cost 2; flipping x1->1 or x2->1?
    // Checking: 001 -> h1(-1v-2)=T, h2(1v3)=T; s1=F, s2=F, s3=T => cost 2.
    // 101 -> h1=T, h2=T; s1=T, s2=F, s3=T => cost 1.
    // 100 -> h1=T, h2=T; s1=T, s2=F, s3=F => cost 2.
    WCNF w;
    w.orig_vars = 3;
    w.add_hard({-1, -2});
    w.add_hard({1, 3});
    w.add_soft(1, {1});
    w.add_soft(1, {2});
    w.add_soft(1, {3});
    return w;
}

static void assert_exact_cost(const WCNF& w, const TestCoord& c) {
    assert(c.has_model);
    __uint128_t real_cost = 0;
    assert(w.verify_and_eval(c.best_model, real_cost));
    assert(real_cost == c.ub);
}

static void test_one_allowed_move() {
    WCNF w = make_fixture();
    TestCoord c{w};
    assert(c.try_model({0, 0, 0, 1}) && c.ub == 2);
    Engine e(w, 1);
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    auto steps = e.search(c, 1, 1.0, false, 0.0, 0.0, true);
    assert_exact_cost(w, c);
    assert(c.ub == 1 && steps == 1);
    // Default v4.4 behavior leaves stale miss counter == 1 while shadow == 0.
    assert(e.consec_no_imp_calls == 1);
    assert(e.shadow_consec_no_imp == 0);
    assert(stats.restart_disagreements == 1);
    assert(stats.restart_disagree_full == 1);
    e.search(c, 0, 1.0, false);
    assert(stats.restarts == 1);
    assert(stats.restart_disagree_consumed == 1);
    std::puts("PASS test_one_allowed_move");
}

static void test_polish_ending_naturally() {
    WCNF w = make_fixture();
    TestCoord c{w};
    assert(c.try_model({0, 0, 0, 1}) && c.ub == 2);
    Engine e(w, 1);
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    e.consec_no_imp_calls = 1;
    e.shadow_consec_no_imp = 1;
    auto moves = e.search(c, 60000, 0.4, true);
    assert_exact_cost(w, c);
    assert(c.ub == 1 && moves == 1);
    assert(e.consec_no_imp_calls == 1);
    assert(e.shadow_consec_no_imp == 0);
    assert(stats.restart_disagree_polish == 1);
    auto again = e.search(c, 1, 0.4, false);
    assert(again == 1);
    assert(e.did_decim_diversify);
    assert(stats.restart_disagree_consumed == 1);
    std::puts("PASS test_polish_ending_naturally");
}

static void test_failed_polish_is_neutral() {
    WCNF w = make_fixture();
    TestCoord c{w};
    assert(c.try_model({0, 1, 0, 1}) && c.ub == 1);
    Engine e(w, 1);
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    e.consec_no_imp_calls = 1;
    e.shadow_consec_no_imp = 1;
    auto rng_before = e.rng;
    e.search(c, 60000, 0.4, true);
    assert_exact_cost(w, c);
    assert(c.ub == 1);
    assert(e.consec_no_imp_calls == 1);
    assert(e.shadow_consec_no_imp == 1);
    assert(stats.restart_disagreements == 0);
    assert(e.rng == rng_before);
    std::puts("PASS test_failed_polish_is_neutral");
}

static void test_last_batch_and_rejected_pending() {
    // TestCoordinator rejection simulates a pending estimate that fails full verification.
    WCNF w = make_fixture();
    TestCoord c{w};
    assert(c.try_model({0, 0, 0, 1}) && c.ub == 2);
    Engine e(w, 1);
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    e.consec_no_imp_calls = 0;
    e.shadow_consec_no_imp = 0;
    const size_t elite_before = e.elite_pool.size();
    c.reject_next = true;
    auto steps = e.search(c, 1, 1.0, false, 0.0, 0.0, true);
    assert(steps == 1);
    // Coordinator rejected the sole candidate, so ub stays 2 and BOTH counters count a miss.
    assert(c.ub == 2);
    assert(e.consec_no_imp_calls == 1);
    assert(e.shadow_consec_no_imp == 1);
    assert(e.elite_pool.size() == elite_before + 1);  // only initial seed 001 recorded
    assert_exact_cost(w, c);
    std::puts("PASS test_last_batch_and_rejected_pending");
}

static void test_external_incumbent_and_zero_move_sync() {
    WCNF w = make_fixture();
    Engine e(w, 1);
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    e.ensure_built();
    assert(e.seed_from_incumbent({0, 0, 0, 1}, 2));
    e.has_last_seen_ub = true;
    e.last_seen_ub = 2;
    e.consec_no_imp_calls = 1;
    e.shadow_consec_no_imp = 1;
    TestCoord c{w};
    assert(c.try_model({0, 1, 0, 1}) && c.ub == 1);
    const auto reported = e.search(c, 0, 1.0, false);
    assert(reported == 1);
    assert(e.sync_flips_total == 1);
    assert(e.move_flips_total == 0);
    assert(e.last_call_syncs == 1);
    assert(e.last_call_moves == 0);
    assert(e.cur_cost == 1);
    assert(!e.did_decim_diversify);  // sync branch ran before restart branch
    assert_exact_cost(w, c);
    // Fixed literal import keeps move_flips untouched and tracks import_flips separately.
    Engine e2(w, 1);
    e2.ensure_built();
    assert(e2.seed_from_incumbent({0, 0, 0, 1}, 2));
    e2.import_fixed_lit(1);
    assert(e2.import_flips_total == 1 && e2.move_flips_total == 0 && e2.cur_cost == 1 && e2.pos_good[1] < 0);
    std::puts("PASS test_external_incumbent_and_zero_move_sync");
}

static void test_postflush_miss_mode() {
    WCNF w = make_fixture();
    TestCoord c{w};
    assert(c.try_model({0, 0, 0, 1}) && c.ub == 2);
    Engine e(w, 1);
    e.postflush_miss_mode = true;
    Engine::DiversificationStats stats;
    e.diversification_stats = &stats;
    e.consec_no_imp_calls = 1;
    e.shadow_consec_no_imp = 1;
    auto moves = e.search(c, 60000, 0.4, true);
    assert_exact_cost(w, c);
    assert(c.ub == 1 && moves == 1);
    // Post-flush miss mode resets consec_no_imp_calls after verified gain!
    assert(e.consec_no_imp_calls == 0);
    assert(e.shadow_consec_no_imp == 0);
    assert(stats.restart_disagreements == 0);
    auto again = e.search(c, 1, 0.4, false);
    assert(again == 1);
    assert(!e.did_decim_diversify);
    assert(stats.restarts == 0);
    // Failed polish stays neutral under postflush_miss_mode too.
    e.consec_no_imp_calls = 1;
    e.shadow_consec_no_imp = 1;
    e.search(c, 60000, 0.4, true);
    assert(e.consec_no_imp_calls == 1);
    assert(e.shadow_consec_no_imp == 1);
    // Rejected pending candidate still counts as a miss.
    TestCoord c2{w};
    assert(c2.try_model({0, 0, 0, 1}) && c2.ub == 2);
    Engine e2(w, 1);
    e2.postflush_miss_mode = true;
    c2.reject_next = true;
    e2.search(c2, 1, 1.0, false, 0.0, 0.0, true);
    assert(c2.ub == 2);
    assert(e2.consec_no_imp_calls == 1);
    std::puts("PASS test_postflush_miss_mode");
}

int main() {
    test_one_allowed_move();
    test_polish_ending_naturally();
    test_failed_polish_is_neutral();
    test_last_batch_and_rejected_pending();
    test_external_incumbent_and_zero_move_sync();
    test_postflush_miss_mode();
    std::puts("ALL NUWLS RESTART REGRESSIONS PASSED");
    return 0;
}
