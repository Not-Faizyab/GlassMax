#include "v42_repair.hpp"
#include <cassert>
#include <cstdio>

int main() {
    // Hard x or y. Paying for either x or y suffices. With both locked the
    // local contradiction must leave the unrestricted problem satisfiable.
    for (int slack : {0, 1}) {
        CaDiCaL::Solver solver;
        solver.add(1); solver.add(2); solver.add(0);
        std::vector<int> locks{1, 2};
        uint64_t calls = 0;
        int res = repair_locked(solver, locks, slack, 100, calls, [] { return false; });
        assert(res == (slack ? 10 : 0));
        assert(calls == 1U + slack);
        if (res == 10) assert(solver.val(1) < 0 || solver.val(2) < 0);
        solver.assume(1); solver.assume(2);
        assert(solver.solve() == 10);
    }
    CaDiCaL::Solver solver;
    solver.add(1); solver.add(0);
    std::vector<int> locks(1025);
    for (int i = 0; i < 1025; ++i) locks[i] = i + 1;
    int polls = 0;
    uint64_t calls = 0;
    assert(repair_locked(solver, locks, 1, 100, calls, [&] { return ++polls == 3; }) == 0);
    assert(!calls && solver.solve() == 10);
    std::puts("Locked repair checks passed");
}
