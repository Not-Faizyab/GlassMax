#include <tuple>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "v3_nuwls.hpp"
#include "v3_prep.hpp"
#include "wcnf.hpp"

struct MockCoord {
    const glassmax::WCNF& wcnf;
    bool has_model = false;
    __uint128_t ub = 0;
    std::vector<int8_t> best_model;
    explicit MockCoord(const glassmax::WCNF& w) : wcnf(w) {}
    bool optimal_by_bounds() const { return false; }
    bool try_model(const std::vector<int8_t>& m) {
        __uint128_t c = 0;
        if (!wcnf.verify_and_eval(m, c)) return false;
        if (!has_model || c < ub) {
            has_model = true;
            ub = c;
            best_model = m;
            return true;
        }
        return false;
    }
};

static bool check_nuwls_invariants(const glassmax_v3::NuWLSEngine& eng, const glassmax::WCNF& wcnf, const char* tag) {
    if (!eng.state_init) return true;

    std::vector<double> exp_hs(eng.n + 1, 0.0);
    for (uint32_t ci = 0; ci < eng.nh; ++ci) {
        int32_t sat = 0, x = 0;
        for (uint32_t idx = eng.h_cl_off[ci]; idx < eng.h_cl_off[ci + 1]; ++idx) {
            int l = eng.h_cl_lits[idx];
            int v = std::abs(l);
            if ((l > 0) ? (eng.val[v] == 1) : (eng.val[v] == 0)) { ++sat; x ^= v; }
        }
        if (sat != eng.h_sat[ci] || x != eng.h_xor[ci]) {
            std::fprintf(stderr, "DIFF [%s]: hard sat/xor mismatch ci=%u (%d vs %d, %d vs %d)\n",
                         tag, ci, sat, eng.h_sat[ci], x, eng.h_xor[ci]);
            return false;
        }
        if (sat == 0) {
            if (eng.pos_h[ci] < 0) {
                std::fprintf(stderr, "DIFF [%s]: unsat_h missing ci=%u\n", tag, ci);
                return false;
            }
            for (uint32_t idx = eng.h_cl_off[ci]; idx < eng.h_cl_off[ci + 1]; ++idx)
                exp_hs[std::abs(eng.h_cl_lits[idx])] += eng.h_w[ci];
        } else {
            if (eng.pos_h[ci] >= 0) {
                std::fprintf(stderr, "DIFF [%s]: sat ci=%u in unsat_h\n", tag, ci);
                return false;
            }
            if (sat == 1 && x > 0 && x <= eng.n) exp_hs[x] -= eng.h_w[ci];
        }
    }

    __uint128_t exp_cost = wcnf.base_cost;
    std::vector<double> exp_bs(eng.n + 1, 0.0);
    const auto& swv = (eng.nh > 0) ? eng.tuned_soft_w : eng.s_w_np;
    for (uint32_t ci = 0; ci < eng.ns; ++ci) {
        int32_t sat = 0, x = 0;
        for (uint32_t idx = eng.s_cl_off[ci]; idx < eng.s_cl_off[ci + 1]; ++idx) {
            int l = eng.s_cl_lits[idx];
            int v = std::abs(l);
            if ((l > 0) ? (eng.val[v] == 1) : (eng.val[v] == 0)) { ++sat; x ^= v; }
        }
        if (sat != eng.s_sat[ci] || x != eng.s_xor[ci]) {
            std::fprintf(stderr, "DIFF [%s]: soft sat/xor mismatch ci=%u\n", tag, ci);
            return false;
        }
        if (sat == 0) {
            exp_cost += static_cast<__uint128_t>(eng.s_real_w[ci]);
            if (eng.pos_s[ci] < 0) {
                std::fprintf(stderr, "DIFF [%s]: unsat_s missing ci=%u\n", tag, ci);
                return false;
            }
            for (uint32_t idx = eng.s_cl_off[ci]; idx < eng.s_cl_off[ci + 1]; ++idx)
                exp_bs[std::abs(eng.s_cl_lits[idx])] += swv[ci];
        } else {
            if (eng.pos_s[ci] >= 0) {
                std::fprintf(stderr, "DIFF [%s]: sat ci=%u in unsat_s\n", tag, ci);
                return false;
            }
            if (sat == 1 && x > 0 && x <= eng.n) exp_bs[x] -= swv[ci];
        }
    }
    if (exp_cost != eng.cur_cost) {
        std::fprintf(stderr, "DIFF [%s]: cost mismatch!\n", tag);
        return false;
    }

    for (int v = 1; v <= eng.n; ++v) {
        double th = std::max(1.0, std::abs(exp_hs[v])) * 1e-7;
        double ts = std::max(1.0, std::abs(exp_bs[v])) * 1e-7;
        if (std::abs(eng.h_score[v] - exp_hs[v]) > th || !std::isfinite(eng.h_score[v])) {
            std::fprintf(stderr, "DIFF [%s]: h_score[%d] mismatch (%.6g vs %.6g)\n",
                         tag, v, eng.h_score[v], exp_hs[v]);
            return false;
        }
        if (std::abs(eng.base_s_score[v] - exp_bs[v]) > ts || !std::isfinite(eng.base_s_score[v])) {
            std::fprintf(stderr, "DIFF [%s]: base_s_score[%d] mismatch (%.6g vs %.6g)\n",
                         tag, v, eng.base_s_score[v], exp_bs[v]);
            return false;
        }
        bool exp_good = (eng.unit_fixed[v] == 0) && (eng.tot_score(v) > 1e-9);
        bool got_good = (eng.pos_good[v] >= 0);
        if (eng.unit_fixed[v] == 0 && std::abs(eng.tot_score(v) - 1e-9) > 1e-11 && exp_good != got_good) {
            std::fprintf(stderr, "DIFF [%s]: good_vars[%d] mismatch (tot=%.6g exp=%d got=%d)\n",
                         tag, v, eng.tot_score(v), exp_good ? 1 : 0, got_good ? 1 : 0);
            return false;
        }
        if (eng.unit_fixed[v] != 0 && got_good) {
            std::fprintf(stderr, "DIFF [%s]: fixed var %d in good_vars\n", tag, v);
            return false;
        }
    }
    return true;
}

static bool test_restart_modes() {
    using Engine = glassmax_v3::NuWLSEngine;
    using Mode = Engine::Restart;
    glassmax::WCNF w;
    w.orig_vars = 3;
    w.base_cost = 11;
    w.add_hard({1, 2});
    w.add_soft(3, {-1, -3});
    w.add_soft(3, {-2});
    const std::vector<int8_t> best{0, 1, 0, 1};
    for (auto mode : {Mode::Continue, Mode::Restore, Mode::Reset}) {
        MockCoord coord(w);
        if (!coord.try_model(best)) return false;
        Engine eng(w, 3, [] { return false; });
        eng.ensure_built();
        eng.restart = mode;
        const __uint128_t bound = __uint128_t(1) << 80;
        if (!eng.admit_pending(bound, false, bound, bound)) return false;
        eng.strict_batch = true;
        if (eng.admit_pending(bound, false, bound, bound) ||
            eng.admit_pending(bound + 1, false, bound, bound) ||
            eng.admit_pending(bound - 1, true, bound - 2, bound) ||
            eng.admit_pending(bound - 2, true, bound - 1, bound - 3) ||
            !eng.admit_pending(bound - 3, true, bound - 2, bound) ||
            !eng.admit_pending(bound, false, 0, ~__uint128_t(0))) return false;
        if (!eng.seed_from_incumbent(best, coord.ub)) return false;
        bool cached = false;
        double sub = 0;
        eng.age_only = true;
        if (eng.prefer_tied(1, 2, cached, sub)) return false;
        eng.last_flip[2] = 1;
        if (!eng.prefer_tied(1, 2, cached, sub) || cached) return false;
        eng.age_only = false;
        eng.prefer_tied(1, 2, cached, sub);
        if (!cached || sub != std::max(eng.compute_subscore(1), eng.compute_subscore(2))) return false;
        eng.flip_var_exact(2);
        const auto walk = eng.val;
        const auto ages = eng.last_flip;
        const auto rng = eng.rng;
        eng.h_w[0] = 4;
        eng.s_mult = 7;
        eng.rebuild_eval_keeping_weights();
        eng.has_last_seen_ub = true;
        eng.last_seen_ub = coord.ub;
        eng.consec_no_imp_calls = 1;
        eng.search(coord, 0, 1, false);
        if (!eng.did_decim_diversify || !eng.state_init || eng.rng != rng ||
            eng.val != (mode == Mode::Continue ? walk : best) || eng.last_flip != ages ||
            eng.s_mult != (mode == Mode::Reset ? 1 : 7) ||
            eng.h_w[0] != (mode == Mode::Reset ? 1 : 4) ||
            coord.best_model != best || coord.ub != 14 ||
            !check_nuwls_invariants(eng, w, "restart")) return false;
        for (int i = 0; i < 24; ++i) {
            eng.flip_var_exact(1 + eng.rng() % 3);
            if (!check_nuwls_invariants(eng, w, "post_restart")) return false;
        }
        eng.import_fixed_lit(2);
        if (eng.compatible_model(best)) return false;
    }
    return true;
}

static int stop_after = -1;
static bool check_rounds() {
    using Engine = glassmax_v3::NuWLSEngine;
    glassmax::WCNF w;
    w.orig_vars = 4;
    w.add_hard({1, 2});
    w.add_hard({-2, 3});
    for (int v : {-1, -2, -3, 4}) w.add_soft(1, {v});
    MockCoord c(w);
    if (!c.try_model({0, 1, 1, 1, 1})) return false;
    Engine a(w, 1, [] { return stop_after >= 0 && stop_after-- == 0; });
    a.ensure_built();
    a.import_fixed_lit(4);
    const auto original = c.best_model;
    for (auto bad : std::vector<std::vector<int8_t>>{{0}, {0,1,1,2,1}, {0,1,1,1,0}, {0,0,0,0,1}})
        if (a.begin_seeded_round(bad, c.ub) || a.state_init) return false;
    if (a.begin_seeded_round(original, c.ub + 1)) return false;
    stop_after = 2;
    if (a.begin_seeded_round(original, c.ub) || a.state_init) return false;
    stop_after = -1;
    for (unsigned work : {0, 1, 17, 256, 2048}) {
        Engine b(w, 1);
        b.ensure_built();
        b.import_fixed_lit(4);
        b.rng = a.rng;
        a.near_feas_model = original;
        a.has_near_feas = a.did_decim_diversify = a.last_call_infeas_stall = true;
        a.local_times = a.consec_no_imp_calls = a.sel_hist[3] = 3;
        a.pre_unsat_cost = a.near_feas_cost = 42;
        if (!a.begin_seeded_round(c.best_model, c.ub) || !b.seed_from_incumbent(c.best_model, c.ub))
            return false;
        if (a.has_near_feas || !a.near_feas_model.empty() || a.near_feas_cost || a.pre_unsat_cost ||
            a.local_times || a.consec_no_imp_calls || a.sel_hist[3] || !a.elite_pool.empty() ||
            a.did_decim_diversify || a.last_call_infeas_stall || !a.has_last_seen_ub || a.last_seen_ub != c.ub)
            return false;
        auto state = [](const Engine& e) {
            return std::tie(e.val, e.unit_fixed, e.h_w, e.h_sat, e.h_xor, e.s_sat, e.s_xor, e.h_score,
                            e.base_s_score, e.s_mult, e.s_w_np, e.max_s_w_np, e.last_flip, e.unsat_h,
                            e.unsat_s, e.pos_h, e.pos_s, e.good_vars, e.pos_good, e.cl_score, e.cl_sel_times,
                            e.total_flips, e.cur_cost, e.rng);
        };
        if (state(a) != state(b)) return false;
        b.state_init = false;
        auto d = c;
        Engine::InitialSearchStats stats;
        auto n = a.search(c, work, 10, false, 0, 0, true, &stats, true);
        if (!stats.seeded || stats.delayed_sync || stats.seed_rejected || stats.decimation_improved ||
            b.search(d, work, 10, false, 0, 0, true) != n || state(a) != state(b) ||
            c.best_model != d.best_model || c.ub != d.ub) return false;
        a.val = {0,0,0,0,1};
        a.rebuild_eval_keeping_weights();
        if (a.unsat_h.empty()) return false;
    }
    if (c.ub >= 3) return false;

    // Force the large-instance pending publication path on a single useful flip.
    glassmax::WCNF large;
    large.orig_vars = 3;
    for (int i = 0; i <= 400000; ++i) large.add_hard({1, 2});
    large.add_soft(1, {3});
    Engine batch(large, 1);
    batch.ensure_built();
    MockCoord pending(large);
    return pending.try_model({0,1,1,0}) && batch.begin_seeded_round(pending.best_model, pending.ub) &&
           batch.search(pending, 1, 10, false, 0, 0, true, nullptr, true) == 1 && pending.ub == 0 &&
           batch.begin_seeded_round(pending.best_model, pending.ub) && batch.cur_cost == 0;
}

int main() {
    if (!check_rounds()) return 1;
    if (!test_restart_modes()) {
        std::fprintf(stderr, "DIFF: restart modes failed\n");
        return 1;
    }
    {
        glassmax::WCNF wcnf;
        wcnf.orig_vars = 3;
        wcnf.add_hard({1, 2});
        wcnf.add_soft(1, {-2, 3});
        MockCoord coord(wcnf);
        const std::vector<int8_t> model = {0, 1, 1, 1};
        if (!coord.try_model(model)) return 1;

        glassmax_v3::NuWLSEngine eng(wcnf, 1, [] { return false; });
        eng.ensure_built();
        if (!eng.seed_from_incumbent(model, coord.ub)) return 1;
        eng.has_last_seen_ub = true;
        eng.last_seen_ub = coord.ub;
        eng.consec_no_imp_calls = 1;
        glassmax_v3::NuWLSEngine::DiversificationStats stats;
        eng.diversification_stats = &stats;
        eng.search(coord, 0, 0.2, false);
        eng.search(coord, 0, 0.2, false);
        if (stats.restarts != 1 || stats.blocked_restarts != 1 ||
            stats.later_calls != 2 || stats.restart_sampled != 3 ||
            stats.productive_restarts != 0 || coord.best_model != model ||
            !check_nuwls_invariants(eng, wcnf, "one_time_diversification")) {
            std::fprintf(stderr, "DIFF: unexpected diversification diagnostics\n");
            return 1;
        }
    }
    {
        glassmax::WCNF wcnf;
        wcnf.orig_vars = 4;
        wcnf.add_hard({1, 2});
        wcnf.add_soft(5, {-1});
        wcnf.add_soft(5, {-2});
        wcnf.add_soft(5, {3});
        wcnf.add_soft(5, {4});
        wcnf.base_cost = 100;
        for (bool enabled : {false, true}) {
            MockCoord coord(wcnf);
            if (!coord.try_model({0, 1, 0, 1, 1}) || coord.ub != 105) return 1;
            glassmax_v3::NuWLSEngine eng(wcnf, 5, [] { return false; });
            eng.ensure_built();
            eng.import_fixed_lit(-3);
            eng.import_fixed_lit(-4);
            eng.rebuild_eval_keeping_weights();
            if (eng.cur_cost != 110 || eng.unsat_h.empty() || !eng.good_vars.empty() ||
                eng.should_increase_soft_weight(false, coord.ub) ||
                !eng.should_increase_soft_weight(true, eng.cur_cost) ||
                eng.should_increase_soft_weight(true, eng.cur_cost + 1)) return 1;
            eng.has_last_seen_ub = true;
            eng.last_seen_ub = coord.ub;
            eng.use_soft_improvement_target = enabled;
            glassmax_v3::NuWLSEngine::InitialSearchStats stats;
            eng.search(coord, 1, 0.2, false, 0.0, 0.0, false, &stats);
            if (stats.weight_update_opportunities != 1 || stats.weight_extra_updates != 1 ||
                stats.soft_weight_updates != static_cast<uint64_t>(enabled) ||
                (eng.s_mult > 1.0) != enabled ||
                !check_nuwls_invariants(eng, wcnf, "strict_soft_weight_target")) {
                std::fprintf(stderr, "DIFF: unexpected soft weight update (target=%d)\n", enabled);
                return 1;
            }
        }
    }
    {
        glassmax::WCNF wcnf;
        wcnf.orig_vars = 4;
        wcnf.add_hard({1, 2});
        wcnf.add_soft(10, {-2, -3});
        wcnf.add_soft(15, {4});
        wcnf.base_cost = 5;
        const std::vector<int8_t> incumbent = {0, 1, 1, 1, 0};
        MockCoord coord(wcnf);
        if (!coord.try_model(incumbent) || coord.ub != 30) return 1;

        glassmax_v3::NuWLSEngine eng(wcnf, 5, [] { return false; });
        eng.ensure_built();
        eng.import_fixed_lit(1);
        using Stats = glassmax_v3::NuWLSEngine::InitialSearchStats;
        Stats stats;
        eng.search(coord, 0, 0.2, false, 0.0, 0.0, true, &stats);
        if (!stats.seeded || !stats.initially_feasible || stats.decimation_improved ||
            eng.val != incumbent || eng.cur_cost != coord.ub || coord.best_model != incumbent ||
            !check_nuwls_invariants(eng, wcnf, "seeded")) return 1;
        eng.flip_var_exact(3);
        eng.import_fixed_lit(4);
        if (!check_nuwls_invariants(eng, wcnf, "seeded_after_flip_and_unit")) return 1;
        if (!coord.try_model(eng.val)) return 1;
        eng.search(coord, 0, 0.2, false, 0.0, 0.0, true);
        if (eng.val != coord.best_model || eng.cur_cost != coord.ub) return 1;

        glassmax_v3::NuWLSEngine incompatible(wcnf, 5, [] { return false; });
        incompatible.ensure_built();
        incompatible.import_fixed_lit(-1);
        Stats fallback;
        incompatible.search(coord, 0, 0.2, false, 0.0, 0.0, true, &fallback);
        if (fallback.seeded || !fallback.seed_rejected || !incompatible.state_init ||
            incompatible.val[1] != 0 || coord.best_model[1] != 1 ||
            !check_nuwls_invariants(incompatible, wcnf, "seed_fallback")) return 1;

        glassmax_v3::NuWLSEngine inconsistent(wcnf, 5, [] { return false; });
        inconsistent.ensure_built();
        if (inconsistent.seed_from_incumbent({0, 1}, coord.ub) ||
            inconsistent.seed_from_incumbent({0, 2, 1, 1, 0}, coord.ub) ||
            inconsistent.seed_from_incumbent({0, 0, 0, 1, 0}, 20) ||
            inconsistent.seed_from_incumbent(incumbent, 29) || inconsistent.state_init) return 1;
    }
    std::mt19937 rng(20271213U);
    for (int tc = 0; tc < 30; ++tc) {
        glassmax::WCNF wcnf;
        int n = 10 + (tc % 12);
        wcnf.orig_vars = n;
        bool pure_soft = (tc % 5 == 0);
        bool weighted = (tc % 2 == 1);
        if (!pure_soft) {
            for (int i = 0; i < n * 2; ++i) {
                int len = 1 + (i % 5);
                std::vector<int> cl;
                for (int j = 0; j < len; ++j) cl.push_back(((rng() & 1) ? 1 : -1) * (1 + static_cast<int>(rng() % n)));
                if (i == 1) cl = {1, -1, 2};
                wcnf.add_hard(cl);
            }
        }
        for (int i = 0; i < n * 3; ++i) {
            int len = 1 + (i % 4);
            std::vector<int> cl;
            for (int j = 0; j < len; ++j) cl.push_back(((rng() & 1) ? 1 : -1) * (1 + static_cast<int>(rng() % n)));
            if (i % 7 == 0 && n >= 2) cl = {1, 2};
            uint64_t w = weighted ? (1ULL + (rng() % 500ULL)) : 1ULL;
            wcnf.add_soft(w, cl);
        }
        if (!pure_soft) {
            wcnf.add_hard({1});
            wcnf.add_soft(5, {-1});
        }

        glassmax_v3::preprocess_wcnf(wcnf, [] { return false; });
        if (wcnf.unsat_hard) continue;

        MockCoord coord(wcnf);
        glassmax_v3::NuWLSEngine eng(wcnf, 1, [] { return false; });
        eng.ensure_built();
        if (!eng.ready) continue;

        eng.decimation_fill(nullptr);
        if (!check_nuwls_invariants(eng, wcnf, "after_decim")) return 1;

        for (int step = 0; step < 50; ++step) {
            std::vector<int> unfixed;
            for (int v = 1; v <= eng.n; ++v) if (eng.unit_fixed[v] == 0) unfixed.push_back(v);
            if (!unfixed.empty()) {
                int fv = unfixed[rng() % unfixed.size()];
                eng.flip_var_exact(fv);
                if (!check_nuwls_invariants(eng, wcnf, "after_flip")) return 1;
            }
            if (step == 20 && !unfixed.empty()) {
                eng.import_fixed_lit((rng() & 1) ? unfixed[0] : -unfixed[0]);
                if (!check_nuwls_invariants(eng, wcnf, "after_import_fixed")) return 1;
            }
        }

        eng.search(coord, 3000ULL, 0.2, false);
        if (!check_nuwls_invariants(eng, wcnf, "after_search")) return 1;

        if (eng.nh > 0) {
            eng.s_mult = 2e9;
            std::fill(eng.h_w.begin(), eng.h_w.end(), 1.0);
            eng.rebuild_eval_keeping_weights();
            eng.search(coord, 5000ULL, 0.2, false);
            if (!check_nuwls_invariants(eng, wcnf, "after_forced_rescale")) return 1;
        }
    }

    {
        glassmax::WCNF wcnf;
        wcnf.orig_vars = 4;
        wcnf.add_hard({1, 2});
        wcnf.add_hard({3, 4});
        wcnf.add_soft(10, {-3, -4});
        wcnf.add_hard({1});
        wcnf.add_soft(5, {-1});
        glassmax_v3::preprocess_wcnf(wcnf, [] { return false; });
        MockCoord coord(wcnf);
        glassmax_v3::NuWLSEngine eng(wcnf, 1, [] { return false; });
        eng.ensure_built();
        eng.decimation_fill(nullptr);
        eng.val[2] = 1; eng.val[3] = 1; eng.val[4] = 1;
        eng.s_mult = 2e9;
        std::fill(eng.h_w.begin(), eng.h_w.end(), 0.5);
        eng.rebuild_eval_keeping_weights();
        eng.search(coord, 2000ULL, 0.2, false);
        if (!check_nuwls_invariants(eng, wcnf, "rescale_and_fixed_soft_direct")) return 1;
        if (!coord.has_model || coord.ub > wcnf.base_cost + 5ULL) {
            std::fprintf(stderr, "DIFF: NuWLS exited prematurely on fixed soft clause! ub=%llu\n",
                         static_cast<unsigned long long>(coord.ub));
            return 1;
        }
    }
    std::printf("ALL NUWLS DIFFERENTIAL CHECKS PASSED!\n");
    return 0;
}
