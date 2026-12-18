#include "cadical.hpp"
#include "glassbox.hpp"
#include "v3_weighted.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

namespace {

void test_one_chunk_release() {
    glassmax_v3::OneChunkRelease release;
    const __uint128_t ub = (__uint128_t{1} << 80) + 10;
    for (int mode : {0, 1, 2}) {
        for (int conflicts : {7999, 8000, 8001}) {
            release.schedule(mode, conflicts, 9, ub);
            assert(release.consume((mode + 1) % 3, 9, ub) == (mode == 0 && conflicts >= 8000));
            assert(!release.consume(1, 9, ub));
        }
    }
    release.schedule(0, 8000, 9, ub);
    assert(!release.consume(1, 8, ub));
    assert(!release.consume(1, 9, ub));
    release.schedule(0, 8000, 9, ub);
    assert(!release.consume(1, 9, 10));
}

void test_stabilize_only_transitions() {
    CaDiCaL::Solver s;
    assert(!CaDiCaL::GlassBox::is_stable(s));

    s.clause(1, 2);
    s.clause(-1, 3);
    s.clause(-2, -3);

    CaDiCaL::GlassBox::set_stabilize_only(s, true);
    int r1 = s.solve();
    assert(r1 == 10);
    assert(CaDiCaL::GlassBox::is_stable(s));

    s.assume(-1);
    int r2 = s.solve();
    assert(r2 == 10);
    assert(CaDiCaL::GlassBox::is_stable(s));

    CaDiCaL::GlassBox::set_stabilize_only(s, false);
    int r3 = s.solve();
    assert(r3 == 10);
    assert(!CaDiCaL::GlassBox::is_stable(s));

    CaDiCaL::GlassBox::set_stabilize_only(s, true);
    assert(CaDiCaL::GlassBox::is_stable(s));
    s.assume(1);
    s.assume(-3);
    int r4 = s.solve();
    assert(r4 == 20);
    assert(CaDiCaL::GlassBox::is_stable(s));

    CaDiCaL::GlassBox::set_stabilize_only(s, false);
    int r5 = s.solve();
    assert(r5 == 10);
    assert(!CaDiCaL::GlassBox::is_stable(s));
    std::printf("PASS test_stabilize_only_transitions\n");
}

void test_forced_phase_snapshot_across_compact_and_elim() {
    CaDiCaL::Solver s;
    s.set("elim", 1);
    s.set("compact", 1);
    s.set("compactint", 0);
    s.set("elimint", 0);
    s.set("lucky", 0);
    s.set("walk", 0);
    s.set("rephase", 0);

    // Variables 1..80 are unit/equivalent chains that simplify + compact away.
    for (int v = 1; v <= 40; ++v) {
        s.clause(v);
    }
    for (int v = 41; v <= 80; ++v) {
        int partner = v + 40;
        s.clause(-v, partner);
        s.clause(v, -partner);
    }

    // Surviving external variables 121..130 kept active in parity 3-clauses (all solutions exist for +/-121 and +/-123)
    // and frozen on 121, 123 so BVE cannot eliminate them onto the extension stack while 1..80 eliminate & compact.
    auto add_xor3 = [&](int a, int b, int c) {
        s.clause(a, b, c);
        s.clause(-a, -b, c);
        s.clause(-a, b, -c);
        s.clause(a, -b, -c);
    };
    add_xor3(121, 122, 124);
    add_xor3(123, 125, 126);
    s.freeze(121);
    s.freeze(123);
    for (int v = 127; v <= 130; v += 2) {
        s.clause(v, v + 1);
        s.clause(-v, -(v + 1));
    }

    // Pre-existing forced phases on surviving external vars 121 (-1) and 123 (+1).
    s.phase(-121);
    s.phase(123);
    // Also force phase on soon-to-be-eliminated var 45.
    s.phase(-45);

    std::vector<int> obj_lits = {127, -129};
    std::vector<int8_t> model(131, 1);
    // Override 121 to +1 and 123 to 0 in model so scope flips them vs pre-existing forced phases,
    // and satisfy XOR3 parities: (121=1,122=1,124=1 -> 1^1^1=1) and (123=0,125=0,126=1 -> 0^0^1=1).
    model[121] = 1;
    model[122] = 1;
    model[124] = 1;
    model[123] = 0;
    model[125] = 0;
    model[126] = 1;

    // A zero model span must still override both objective signs.
    // Inspect external signs through a nested snapshot, independently of
    // which variables the solver happens to branch on.
    s.phase(127);
    s.phase(-129);
    auto check = [&](int positive, int negative) {
        CaDiCaL::ForcedPhaseSnapshot snapshot;
        CaDiCaL::GlassBox::push_aperture_torc(s, {121, 123, 127, -129}, model, 0, snapshot);
        const std::vector<std::pair<int, signed char>> expected = {
            {121, -1}, {123, 1}, {127, static_cast<signed char>(positive)},
            {129, static_cast<signed char>(negative)}};
        assert(snapshot.prev == expected);
        CaDiCaL::GlassBox::pop_forced_phases(s, snapshot);
    };
    {
        glassmax_v3::ScopedForcedPhases guard(s, obj_lits, model, 0);
        check(-1, 1);
    }
    check(1, -1);
    s.unphase(127);
    s.unphase(129);

    {
        glassmax_v3::ScopedForcedPhases guard(s, obj_lits, model, 130);
        // Solve triggers elimination of 41..80 + compaction of 1..80, remapping internal slots of 121..130.
        int r_simp = s.simplify(3);
        assert(r_simp == 0 || r_simp == 10);
        int r_in = s.solve();
        assert(r_in == 10);
        assert(s.val(121) > 0);
        assert(s.val(123) < 0);
    }

    // After pop_forced_phases: surviving 121 must restore -1 and 123 must restore +1!
    // Unforced objective pairs remain satisfiable and no contract violation occurs.
    int r_after = s.solve();
    assert(r_after == 10);
    assert(s.val(121) < 0);
    assert(s.val(123) > 0);

    // Nested guards + release() safety + pop with empty snapshot.
    CaDiCaL::ForcedPhaseSnapshot empty_snap;
    CaDiCaL::GlassBox::pop_forced_phases(s, empty_snap);
    {
        glassmax_v3::ScopedForcedPhases g1(s, obj_lits, model, 130);
        {
            glassmax_v3::ScopedForcedPhases g2(s, {125}, model, 130);
            assert(s.solve() == 10);
        }
        g1.release();
    }
    // Cleanly reset forced phase via explicit snapshot push/pop.
    {
        glassmax_v3::ScopedForcedPhases g3(s, obj_lits, model, 130);
    }
    assert(s.solve() == 10);
    std::printf("PASS test_forced_phase_snapshot_across_compact_and_elim\n");
}

}  // namespace

int main() {
    test_one_chunk_release();
    test_stabilize_only_transitions();
    test_forced_phase_snapshot_across_compact_and_elim();
    std::printf("ALL GLASSBOX INVARIANTS PASSED\n");
    return 0;
}
