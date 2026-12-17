#include "v43_tighten.hpp"
#include "cadical.hpp"
#include "v3_engine.hpp"
#include "v3_nuwls.hpp"
#include "v3_weighted.hpp"
#include "wcnf.hpp"

#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

namespace {

struct MockCoord {
    const glassmax::WCNF& wcnf;
    std::vector<int8_t> best_model;
    __uint128_t ub = ~__uint128_t(0);
    bool has_model = false;
    uint64_t valid_calls = 0;
    uint64_t invalid_calls = 0;
    uint64_t improve_calls = 0;

    explicit MockCoord(const glassmax::WCNF& w) : wcnf(w) {}

    bool optimal_by_bounds() const { return false; }

    template <typename Vec>
    bool try_model(Vec&& m, __uint128_t* out_cost = nullptr, bool* out_feas = nullptr) {
        if (out_feas) *out_feas = false;
        __uint128_t cost = 0;
        if (!wcnf.verify_and_eval(m, cost)) {
            ++invalid_calls;
            return false;
        }
        ++valid_calls;
        if (out_feas) *out_feas = true;
        if (out_cost) *out_cost = cost;
        if (!has_model || cost < ub) {
            has_model = true;
            ub = cost;
            best_model.assign(m.begin(), m.end());
            ++improve_calls;
            return true;
        }
        return false;
    }

    template <typename Vec>
    bool try_model(Vec&& m, uint64_t* out_cost) {
        __uint128_t c = 0;
        bool res = try_model(std::forward<Vec>(m), &c, nullptr);
        if (out_cost) {
            *out_cost = (c > std::numeric_limits<uint64_t>::max())
                            ? std::numeric_limits<uint64_t>::max()
                            : static_cast<uint64_t>(c);
        }
        return res;
    }
};

static bool blocker_clause_sat(int blocker_lit, const std::vector<int8_t>& m) {
    // Blocker literal b is paired with soft clause S via (S v b), so S is SAT iff b is FALSE!
    int v = std::abs(blocker_lit);
    if (v <= 0 || v >= static_cast<int>(m.size())) return false;
    return (blocker_lit > 0) ? (m[v] == 0) : (m[v] == 1);
}

static std::vector<int8_t> extract_solver_model(CaDiCaL::Solver& s, int orig_vars) {
    std::vector<int8_t> m(orig_vars + 1, 0);
    for (int v = 1; v <= orig_vars; ++v) m[v] = (s.val(v) > 0) ? 1 : 0;
    return m;
}

static void load_hard_clauses(CaDiCaL::Solver& s, const glassmax::WCNF& w) {
    for (size_t i = 0; i < w.num_hard(); ++i) {
        for (uint64_t k = w.hard_offsets[i]; k < w.hard_offsets[i + 1]; ++k) {
            s.add(w.hard_lits[k]);
        }
        s.add(0);
    }
}

void test_nuwls_build_states_and_long_clauses() {
    using glassmax_v3::NuWLSEngine;

    // 1. REFUSED_EMPTY
    {
        glassmax::WCNF w;
        w.orig_vars = 4;
        NuWLSEngine eng(w, 1ULL);
        assert(!eng.eligible());
        eng.ensure_built();
        assert(!eng.ready);
        assert(eng.build_state == NuWLSEngine::BuildState::REFUSED_EMPTY);
    }

    // Build a satisfiable formula with BOTH a >64-lit hard clause and >64-lit soft clause
    glassmax::WCNF w;
    w.orig_vars = 85;
    // Unit-fix vars 1..78 FALSE, and make var 79..80 coupled to test fallback scan in len=80 clauses.
    for (int v = 1; v <= 78; ++v) w.add_hard({-v});
    // Hard clause of len=80: (1 v 2 v ... v 78 v 79 v 80) -> requires (79 v 80)
    {
        std::vector<int> hc;
        for (int v = 1; v <= 80; ++v) hc.push_back(v);
        w.add_hard(hc);
    }
    // Soft clause of len=80: (1 v 2 v ... v 78 v -79 v -80), weight 5 -> satisfied iff !(79 && 80)
    {
        std::vector<int> sc;
        for (int v = 1; v <= 78; ++v) sc.push_back(v);
        sc.push_back(-79);
        sc.push_back(-80);
        w.add_soft(5ULL, sc);
    }
    // Unit softs encouraging 79=1 and 80=1 with weight 2 each -> opt sets exactly one of 79,80 true -> cost 2
    w.add_soft(2ULL, {79});
    w.add_soft(2ULL, {80});

    // 2. INTERRUPTED
    {
        auto stop_always = []() -> bool { return true; };
        NuWLSEngine eng(w, 1ULL, stop_always);
        assert(eng.eligible());
        eng.ensure_built();
        assert(!eng.ready);
        assert(eng.build_state == NuWLSEngine::BuildState::INTERRUPTED);
        assert(eng.h_cl_lits.empty());
    }

    // 3. REFUSED_BUDGET via GLASSMAX_TEST_MEM_LIMIT_MB=1
    {
        setenv("GLASSMAX_TEST_MEM_LIMIT_MB", "1", 1);
        NuWLSEngine eng(w, 1ULL);
        eng.ensure_built();
        unsetenv("GLASSMAX_TEST_MEM_LIMIT_MB");
        assert(!eng.ready);
        assert(eng.build_state == NuWLSEngine::BuildState::REFUSED_BUDGET);
    }

    // 4. BUILT + long clause >64 fallback scan + strict validity + exact optimum (cost == 2)
    {
        NuWLSEngine eng(w, 1ULL);
        eng.ensure_built();
        assert(eng.ready);
        assert(eng.build_state == NuWLSEngine::BuildState::BUILT);
        MockCoord coord(w);
        eng.search(coord, 50000ULL, 1.0, false);
        assert(coord.invalid_calls == 0);
        assert(coord.has_model);
        assert(coord.ub == 2);
    }
    std::printf("PASS test_nuwls_build_states_and_long_clauses\n");
}

void test_compact_gte_distinct_sums_and_high_u128_cap() {
    // 14 powers of 2 -> up to 16384 distinct sums, crossing COMPACT_THRESH=4096
    glassmax::WCNF w;
    w.orig_vars = 14;
    w.base_cost = 10;
    std::vector<std::pair<uint64_t, int>> obj;
    for (int i = 0; i < 14; ++i) {
        uint64_t wt = uint64_t(1) << i;
        obj.emplace_back(wt, i + 1);
        w.add_soft(wt, {i + 1});
    }

    CaDiCaL::Solver s;
    s.declare_more_variables(14);
    int next_var = 15;
    glassmax_v3::CompactGTE gte;
    bool built = gte.build(s, next_var, obj, 9000ULL, 250000ULL, [] { return false; });
    assert(built);
    assert(gte.outputs.size() > 4096);

    // Test exact bound enforcement at <= 5000 (CompactGTE counts TRUE literals in obj!)
    // Also force var 13 (weight 4096) and var 10 (weight 512) TRUE so solver hits non-trivial sum <= 5000.
    s.clause(13);
    s.clause(10);
    int act = next_var++;
    gte.add_leq(s, act, 5000ULL);
    s.assume(act);
    assert(s.solve() == 10);
    uint64_t sum = 0;
    for (int i = 0; i < 14; ++i) {
        if (s.val(i + 1) > 0) sum += (uint64_t(1) << i);
    }
    assert(sum >= 4608ULL && sum <= 5000ULL);
    s.reset_assumptions();
    // Forcing var 14 (weight 8192 > 5000) together with act must be UNSAT.
    s.assume(act);
    s.assume(14);
    assert(s.solve() == 20);
    s.reset_assumptions();

    // Check overflow-safe ceil_div for huge U64 product with small cap_sum
    CaDiCaL::Solver s2;
    s2.declare_more_variables(3);
    int nv2 = 4;
    std::vector<std::pair<uint64_t, int>> big_obj = {
        {(uint64_t(1) << 60), 1},
        {(uint64_t(1) << 60), 2},
        {(uint64_t(1) << 60), 3},
    };
    glassmax_v3::CompactGTE gte2;
    assert(gte2.build(s2, nv2, big_obj, std::numeric_limits<uint64_t>::max(), 50000ULL, [] { return false; }));
    std::printf("PASS test_compact_gte_distinct_sums_and_high_u128_cap\n");
}

void test_lns_local_unsat_slack_invariants() {
    // Helper: add (soft_lit v blocker_lit) clauses matching main.cpp blocker representation (blocker = -soft_lit -> tautological unless explicit).
    // Even cleaner: introduce soft variables 1..N with soft_lit = v, blocker = -v, i.e. b is FALSE iff v == 1.
    const int N = 73;

    // Unweighted LNS: x1=x2=x3=0 (cost 3), x4..x73=1 (cost 0). Coupling (-1 v -4): improving x1..x3 requires flipping x4 -> 0!
    // Since N - 3 = 70 > s_target(48), outside_locks is non-empty; if -4 is locked outside, slack_unlock rescues it!
    {
        glassmax::WCNF w;
        w.orig_vars = N;
        w.add_hard({-1, 2});
        w.add_hard({-2, 3});
        w.add_hard({-3, 1});
        w.add_hard({-1, -4});
        for (int v = 1; v <= N; ++v) w.add_soft(1ULL, {v});

        MockCoord coord(w);
        std::vector<int8_t> init_m(N + 1, 1);
        init_m[1] = init_m[2] = init_m[3] = 0;
        coord.try_model(init_m);
        assert(coord.ub == 3);

        CaDiCaL::Solver s;
        s.declare_more_variables(N);
        load_hard_clauses(s, w);
        int nv = N + 1;
        std::vector<std::pair<__uint128_t, int>> obj;
        for (int v = 1; v <= N; ++v) obj.push_back({1ULL, -v});  // blocker = -v (FALSE iff v==1)
        std::vector<std::vector<int>> adj(N + 1);
        uint64_t sc = 0;
        struct DummyTerm : CaDiCaL::Terminator { bool terminate() override { return false; } };
        auto ext = [&](CaDiCaL::Solver& sv) { return extract_solver_model(sv, N); };
        auto mk = [](double) { return std::unique_ptr<CaDiCaL::Terminator>(new DummyTerm()); };
        glassmax_v3::run_windowed_lns_totalizer(
            s, nv, w, coord, obj, adj, sc, 4000, 1.0, 42ULL,
            ext, blocker_clause_sat, [] { return false; }, mk, [] {}
        );
        assert(coord.invalid_calls == 0);
        assert(coord.ub == 1);
    }

    // Weighted LNS: SingleWarmWeightedEngine::run_heavy_window_lns
    {
        glassmax::WCNF w;
        w.orig_vars = N;
        w.add_hard({-1, 2});
        w.add_hard({-2, 3});
        w.add_hard({-3, 1});
        w.add_hard({-1, -4});
        for (int v = 1; v <= N; ++v) w.add_soft(10ULL, {v});

        MockCoord coord(w);
        std::vector<int8_t> init_m(N + 1, 1);
        init_m[1] = init_m[2] = init_m[3] = 0;
        coord.try_model(init_m);
        assert(coord.ub == 30);

        CaDiCaL::Solver s;
        s.declare_more_variables(N);
        load_hard_clauses(s, w);
        int nv = N + 1;
        std::vector<std::pair<__uint128_t, int>> obj;
        for (int v = 1; v <= N; ++v) obj.push_back({10ULL, -v});
        glassmax_v3::SingleWarmWeightedEngine eng;
        uint64_t sc = 0;
        struct DummyTerm : CaDiCaL::Terminator { bool terminate() override { return false; } };
        auto ext = [&](CaDiCaL::Solver& sv) { return extract_solver_model(sv, N); };
        auto mk = [](double) { return std::unique_ptr<CaDiCaL::Terminator>(new DummyTerm()); };
        eng.run_heavy_window_lns(
            s, nv, w, coord, obj, sc, 4000, 1.0, 99ULL,
            ext, blocker_clause_sat, [] { return false; }, mk, [] {}
        );
        assert(coord.invalid_calls == 0);
        assert(coord.ub == 10);
    }
    std::printf("PASS test_lns_local_unsat_slack_invariants\n");
}

void test_expanded_window_bound() {
    // x, y, c, d are in the window. The incumbent pays for x, y and c.
    // Improvement requires releasing a or b while still paying for c or d.
    glassmax::WCNF w;
    w.orig_vars = 6;
    w.add_hard({1, 5, 6});
    w.add_hard({2, 5, 6});
    w.add_hard({3, 4});
    for (int v = 1; v <= 6; ++v) w.add_soft(1, {-v});

    for (int released : {1, 2}) {
        CaDiCaL::Solver solver;
        solver.declare_more_variables(6);
        load_hard_clauses(solver, w);
        int next_var = 7;
        glassmax_v3::LazyTotalizer tot;
        assert(tot.build(solver, next_var, {1, 2, 3, 4}, 3, [] { return false; }));
        solver.assume(tot.at_most_lit(2));
        solver.assume(-5);
        solver.assume(-6);
        assert(solver.solve() == 20);
        assert(solver.failed(-5) && solver.failed(-6));
        solver.assume(tot.at_most_lit(2 - released));
        if (released == 1) solver.assume(-6);
        const int conservative = solver.solve();
        assert(conservative == (released == 1 ? 10 : 20));

        const int act = next_var++;
        glassmax_v3::add_released_lock_bound(solver, tot, 3, act, 5, released == 2 ? 6 : 0);
        for (unsigned mask = 0; mask < 64; ++mask) {
            std::vector<int8_t> m(7);
            for (int v = 1; v <= 6; ++v) {
                m[v] = (mask >> (v - 1)) & 1U;
                solver.assume(m[v] ? v : -v);
            }
            solver.assume(act);
            solver.assume(tot.at_most_lit(2));
            if (released == 1) solver.assume(-6);
            __uint128_t cost = 0;
            const bool expected = w.verify_and_eval(m, cost) && cost <= 2 &&
                                  (released == 2 || !m[6]);
            assert(solver.solve() == (expected ? 10 : 20));
        }
        solver.add(-act);
        solver.add(0);
        // Retiring the temporary bound restores the incumbent and other models.
        for (int lit : {1, 2, 3, -4, -5, -6}) solver.assume(lit);
        assert(solver.solve() == 10);
    }

    // Pad the instance so the production selector leaves a and b outside.
    // The three violated terms are seeded and the graph contributes 48
    // satisfied terms, including d, before the window reaches its cap.
    constexpr int vars = 53;
    w.orig_vars = vars;
    for (int v = 7; v <= vars; ++v) w.add_soft(1, {-v});
    for (bool expand : {false, true}) {
        MockCoord coord(w);
        std::vector<int8_t> incumbent(vars + 1);
        incumbent[1] = incumbent[2] = incumbent[3] = 1;
        assert(coord.try_model(incumbent));
        std::vector<std::pair<__uint128_t, int>> obj;
        for (int v = 1; v <= vars; ++v) obj.emplace_back(1, v);
        std::vector<std::vector<int>> adj(vars + 1);
        adj[1].push_back(4);
        for (int v = 7; v <= vars; ++v) adj[1].push_back(v);
        CaDiCaL::Solver solver;
        solver.declare_more_variables(vars);
        load_hard_clauses(solver, w);
        int next_var = vars + 1;
        uint64_t sat_calls = 0;
        glassmax_v3::WindowLnsStats stats;
        struct DummyTerm : CaDiCaL::Terminator { bool terminate() override { return false; } };
        auto make_term = [](double) { return std::make_unique<DummyTerm>(); };
        const uint64_t improvements = glassmax_v3::run_windowed_lns_totalizer(
            solver, next_var, w, coord, obj, adj, sat_calls, 4000, 1.0, 42,
            [&](CaDiCaL::Solver& s) { return extract_solver_model(s, vars); },
            blocker_clause_sat, [] { return false; }, make_term, [] {}, nullptr, &stats, expand);
        assert(coord.invalid_calls == 0 && coord.ub == (expand ? 2 : 3));
        assert(improvements == static_cast<uint64_t>(expand));
        assert(stats.exact_retries == static_cast<uint64_t>(expand));
        for (int v = 1; v <= vars; ++v) solver.assume(incumbent[v] ? v : -v);
        assert(solver.solve() == 10);
    }
    std::printf("PASS test_expanded_window_bound\n");
}

void test_window_ends_when_witness_is_rejected() {
    glassmax::WCNF w;
    w.orig_vars = 4;
    for (int v = 1; v <= 4; ++v) w.add_soft(1, {-v});
    MockCoord coord(w);
    assert(coord.try_model(std::vector<int8_t>(5, 1)));
    CaDiCaL::Solver solver;
    solver.declare_more_variables(4);
    int next_var = 5;
    uint64_t queries = 0;
    std::vector<std::pair<__uint128_t, int>> objective{{1, 1}, {1, 2}, {1, 3}, {1, 4}};
    struct DummyTerm : CaDiCaL::Terminator { bool terminate() override { return false; } };
    const uint64_t gains = glassmax_v3::run_windowed_lns_totalizer(
        solver, next_var, w, coord, objective, {}, queries, 4000, 1.0, 42,
        [&](CaDiCaL::Solver&) { return coord.best_model; },
        blocker_clause_sat, [] { return false; },
        [](double) { return std::make_unique<DummyTerm>(); }, [] {});
    assert(gains == 0 && queries == 1 && coord.ub == 4);
    assert(solver.solve() == 10);
    std::printf("PASS test_window_ends_when_witness_is_rejected\n");
}

void test_window_relocks_newly_satisfied_terms() {
    // More violated terms than either selector can fit. The first query
    // keeps x true and satisfies every other soft clause. The next query
    // forces x false, so the hard disjunction needs a different violation.
    // With refreshed locks every such violation is forbidden.
    constexpr int vars = 225;
    for (bool weighted : {false, true}) {
        glassmax::WCNF w;
        w.orig_vars = vars;
        std::vector<int> disjunction;
        std::vector<std::pair<__uint128_t, int>> objective;
        for (int v = 1; v <= vars; ++v) {
            const uint64_t weight = weighted ? (v % 2 == 0 ? 20 : 10) : 1;
            disjunction.push_back(v);
            w.add_soft(weight, {-v});
            objective.emplace_back(weight, v);
        }
        w.add_hard(disjunction);
        CaDiCaL::Solver solver;
        solver.declare_more_variables(vars);
        load_hard_clauses(solver, w);
        MockCoord coord(w);
        const std::vector<int8_t> incumbent(vars + 1, 1);
        assert(coord.try_model(incumbent));
        const std::vector<int> hot{1};
        int next_var = vars + 1;
        uint64_t queries = 0;
        unsigned extractions = 0;
        struct DummyTerm : CaDiCaL::Terminator { bool terminate() override { return false; } };
        auto make_term = [&](double) {
            if (queries == 0) {
                solver.assume(1);
                for (int v = 2; v <= vars; ++v) solver.assume(-v);
            }
            return std::make_unique<DummyTerm>();
        };
        auto extract = [&](CaDiCaL::Solver& s) {
            ++extractions;
            return extract_solver_model(s, vars);
        };
        auto stop = [] { return false; };
        auto on_improve = [] {};
        uint64_t gains;
        if (weighted) {
            glassmax_v3::SingleWarmWeightedEngine engine;
            gains = engine.run_heavy_window_lns(
                solver, next_var, w, coord, objective, queries, 4000, 2.0, 42,
                extract, blocker_clause_sat, stop, make_term, on_improve, nullptr, &hot);
        } else {
            gains = glassmax_v3::run_windowed_lns_totalizer(
                solver, next_var, w, coord, objective, {}, queries, 4000, 2.0, 42,
                extract, blocker_clause_sat, stop, make_term, on_improve, &hot);
        }
        assert(gains == 1 && coord.ub == (weighted ? 10 : 1));
        assert(queries == 2 && extractions == 1);
        // The original model is feasible after all temporary bounds expire.
        for (int v = 1; v <= vars; ++v) solver.assume(v);
        assert(solver.solve() == 10);
    }
    std::printf("PASS test_window_relocks_newly_satisfied_terms\n");
}

}  // namespace

static void test_heavy_context() {
    const std::vector<std::pair<__uint128_t, int>> terms{{100,-1},{80,-2},{30,-3},{10,-4}};
    auto sat = [](int b, const auto& model) { return model[-b] != 0; };
    std::vector<int8_t> model{0,1,1,0,0};
    std::vector<int> locks;
    glassmax_v3::collect_heavy_context(terms, 30, model, sat, locks, [] {return false;});
    assert((locks == std::vector<int>{-1, -2}));
    for (bool clash : {false, true}) {
        CaDiCaL::Solver solver;
        solver.declare_more_variables(4);
        solver.add(-3);
        solver.add(clash ? -1 : -4);
        solver.add(0);
        unsigned feasible = 0;
        for (int bits = 0; bits < 16; ++bits) {
            for (int v = 1; v <= 4; ++v) model[v] = (bits >> (v-1)) & 1;
            if (!model[3] || model[clash ? 1 : 4]) continue;
            if (std::all_of(locks.begin(), locks.end(), [&](int b){return sat(b, model);}))
                ++feasible;
        }
        solver.assume(3);
        for (int b : locks) solver.assume(-b);
        assert(solver.solve() == (feasible ? 10 : 20));
        assert(feasible == (clash ? 0u : 1u));
        solver.assume(3);
        assert(solver.solve() == 10);
    }
}

static void check_strict_tightening() {
    using namespace glassmax_v3;
    assert(strict_bound(7, 1, 3, 10, 0).state == StrictBound::Closed);
    assert(strict_bound(7, 1, 3, 9, 1).state == StrictBound::Invalid);
    assert(strict_bound(7, 1, 3, 14, 1).state == StrictBound::Invalid);
    assert(strict_bound(1, ~__uint128_t(0), 2, 1, 1).state == StrictBound::Invalid);
    assert(strict_bound(0, 0, 0, 1, 1).state == StrictBound::Invalid);
    assert(!admit_strict(4, 2, 10, INT_MAX - 1));
    assert(!admit_strict(20000, 20000, 1, 1));

    // Cost = 7 + 3 (opposite units) + 3 * (x + !y + !(x or y) + z).
    // The relaxation variable can be true even for a satisfied soft clause.
    glassmax::WCNF w;
    w.orig_vars = 3;
    w.base_cost = 7;
    w.add_hard({3});
    w.add_soft(3, {-1});
    w.add_soft(3, {2});
    w.add_soft(3, {1, 2});
    w.add_soft(3, {-3});
    w.add_soft(3, {1});
    w.add_soft(3, {-1});
    const std::vector<std::pair<__uint128_t, int>> obj{{1,1}, {1,-2}, {1,4}, {1,3}};
    auto load = [](CaDiCaL::Solver& s) {
        for (int l : {3,0,1,2,4,0}) s.add(l);
    };
    auto never = [] { return false; };
    for (size_t cap = 1; cap <= 4; ++cap) {
        CaDiCaL::Solver s;
        load(s);
        int next = 5;
        LazyTotalizer t;
        assert(t.build(s, next, {1,-2,4,3}, cap, never));
        assert(t.root_size() == cap);
        for (size_t k = 0; k < cap; ++k) {
            for (int bits = 0; bits < 8; ++bits) {
                std::vector<int8_t> m(4);
                for (int v = 1; v <= 3; ++v) {
                    m[v] = (bits >> (v - 1)) & 1;
                    s.assume(m[v] ? v : -v);
                }
                __uint128_t cost = 0;
                s.assume(t.at_most_lit(k));
                const bool ok = w.verify_and_eval(m, cost) && cost <= 10 + 3*k;
                assert(s.solve() == (ok ? 10 : 20));
            }
        }
        s.assume(-3);
        s.reset_assumptions();
        assert(s.solve() == 10);
    }
    for (int mode = 0; mode < 5; ++mode) {
        CaDiCaL::Solver s;
        load(s);
        MockCoord c(w);
        assert(c.try_model(std::vector<int8_t>{0,1,0,1}));
        int next = 5, polls = 0, reads = 0;
        auto solve = [&](int lit) {
            if (mode == 1) return 0;
            s.assume(lit);
            return s.solve();
        };
        auto extract = [&](CaDiCaL::Solver& sat) {
            ++reads;
            if (mode == 4) return c.best_model;
            std::vector<int8_t> m(4);
            for (int v = 1; v <= 3; ++v) m[v] = sat.val(v) > 0;
            return m;
        };
        if (mode == 3) setenv("GLASSMAX_TEST_MEM_LIMIT_MB", "1", 1);
        auto result = tighten(s, next, c, obj, 7, 1, 3, 1,
                              [&] { return mode == 2 && ++polls >= 6; }, solve, extract);
        if (mode == 3) unsetenv("GLASSMAX_TEST_MEM_LIMIT_MB");
        const char* names[] = {"exhausted", "unknown", "stop", "budget", "invariant_failure"};
        assert(std::string(result.reason) == names[mode]);
        if (!mode) assert(c.ub == 13 && result.gains && result.calls == result.gains + 1);
        if (mode >= 1 && mode <= 3) assert(reads == 0 && result.gains == 0);
        if (mode == 2) assert(next > 5 && !result.admitted);
        if (mode == 3) assert(next == 5);
        if (mode == 4) assert(result.calls == 1);
        assert(s.solve() == 10);
    }
}

int main() {
    check_strict_tightening();
    test_heavy_context();
    {
        const __uint128_t high = __uint128_t(1) << 72;
        std::vector<std::pair<__uint128_t, int>> terms{{high,1},{high,-2},{8,3},{1,4},{1,-5}};
        const auto original = terms;
        glassmax_v3::TierOrder order;
        order.alternate = true;
        std::mt19937_64 rng(123);
        glassmax_v3::order_weighted_targets(terms, rng, &order);
        assert(terms == original);
        glassmax_v3::order_weighted_targets(terms, rng, &order);
        assert(terms[0] == original[1] && terms[1] == original[0] && terms[2] == original[2]);
        assert(terms[3] == original[4] && terms[4] == original[3]);
        assert(order.waves == 2 && order.tied_blocks == 4);
    }
    test_nuwls_build_states_and_long_clauses();
    test_compact_gte_distinct_sums_and_high_u128_cap();
    test_lns_local_unsat_slack_invariants();
    test_expanded_window_bound();
    test_window_ends_when_witness_is_rejected();
    test_window_relocks_newly_satisfied_terms();
    std::printf("ALL ENCODINGS INVARIANTS PASSED\n");
    return 0;
}
