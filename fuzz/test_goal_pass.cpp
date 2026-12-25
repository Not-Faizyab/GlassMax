// The goal pass must only report valid solutions, never drop below the true optimum, keep
// the solver usable, and get close to the optimum on small formulas.
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <unistd.h>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "totalizer.hpp"
#include "v3_count_bound.hpp"
#include "v3_goal_pass.hpp"

using Clauses = std::vector<std::vector<int>>;
using Model = std::vector<int8_t>;
static unsigned long current_seed = 0;

static void hung(int) {
    std::fprintf(stderr, "HANG at seed %lu\n", current_seed);
    _exit(3);
}

struct TestCoord {
    const Clauses& formula;
    const std::vector<std::pair<__uint128_t, int>>& penalties;
    bool has_model = false, invalid = false;
    __uint128_t ub = 0;
    Model best_model{};

    bool optimal_by_bounds() const { return has_model && ub == 0; }
    static bool holds(int lit, const Model& m) { return (m[static_cast<size_t>(std::abs(lit))] == 1) == (lit > 0); }
    bool try_model(const Model& m) {
        for (const auto& c : formula)
            if (std::none_of(c.begin(), c.end(), [&](int l) { return holds(l, m); })) invalid = true;
        __uint128_t cost = 0;
        for (const auto& [w, b] : penalties)
            if (holds(b, m)) cost += w;
        if (has_model && cost >= ub) return false;
        ub = cost;
        best_model = m;
        return has_model = true;
    }
};

struct Never : CaDiCaL::Terminator {
    bool terminate() override { return false; }
};

int main(int argc, char** argv) {
    const int count = argc > 1 ? std::atoi(argv[1]) : 300;
    const unsigned long first = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 1;
    std::signal(SIGALRM, hung);
    unsigned long calls = 0, passes = 0, optimal = 0, solved = 0, bounded = 0;
    for (unsigned long seed = first; seed < first + static_cast<unsigned long>(count); ++seed) {
        current_seed = seed;
        alarm(20);
        std::mt19937_64 rng(seed);
        auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned long>(hi - lo + 1)); };
        const int n = pick(15, 60), soft = pick(4, std::min(40, n));
        Clauses f;
        for (int i = pick(2 * n, 4 * n); i > 0; --i) {
            std::vector<int> c;
            for (int k = pick(2, 4); k > 0; --k) c.push_back(pick(1, n) * (rng() & 1 ? 1 : -1));
            f.push_back(c);
        }
        std::vector<int> vars(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) vars[static_cast<size_t>(i)] = i + 1;
        std::shuffle(vars.begin(), vars.end(), rng);
        const int heaviest = rng() & 1 ? 1 : pick(2, 9);
        std::vector<std::pair<__uint128_t, int>> penalties;
        std::vector<int> copies, plain;
        for (int i = 0; i < soft; ++i) {
            const int b = vars[static_cast<size_t>(i)] * (rng() & 1 ? 1 : -1), w = pick(1, heaviest);
            penalties.emplace_back(w, b);
            plain.push_back(b);
            copies.insert(copies.end(), static_cast<size_t>(w), b);
        }

        // True optimum: a totalizer that counts a penalty once per unit of weight.
        int optimum = -1;
        {
            CaDiCaL::Solver s;
            for (const auto& c : f) s.clause(c);
            int next = n + 1;
            glassmax::Totalizer tot(copies);
            while (s.solve() == 10) {
                optimum = 0;
                for (int b : copies) optimum += s.val(b) == b;
                if (optimum == 0) break;
                s.add(-tot.get_output(s, next, optimum));
                s.add(0);
            }
        }
        if (optimum < 0) continue;
        ++solved;

        CaDiCaL::Solver s;
        CaDiCaL::GlassBox::configure_maxsat(s, true);
        for (const auto& c : f) s.clause(c);
        TestCoord coord{f, penalties};
        auto extract = [&](CaDiCaL::Solver& from) {
            Model m(static_cast<size_t>(n) + 1, 0);
            for (int v = 1; v <= n; ++v) m[static_cast<size_t>(v)] = from.val(v) > 0;
            return m;
        };
        if (s.solve() != 10) { std::fprintf(stderr, "seed %lu: no solution\n", seed); return 1; }
        coord.try_model(extract(s));

        // Sometimes under a limit that only allows better solutions.
        glassmax_v3::CountBound bound;
        int fixed = 0;
        auto tighten = [&]() {
            if (bound.active() && coord.ub > static_cast<unsigned>(fixed))
                bound.set_limit(static_cast<uint64_t>(coord.ub) - static_cast<uint64_t>(fixed) - 1);
        };
        if (heaviest == 1 && rng() % 2 == 0 && coord.ub > 0 && CaDiCaL::GlassBox::restore_around(s, plain)) {
            std::vector<int> free;
            for (int b : plain) {
                if (s.fixed(b) == 0) free.push_back(b);
                fixed += s.fixed(b) == 1;
            }
            if (coord.ub > static_cast<unsigned>(fixed)) {
                if (!bound.connect(s, free, static_cast<uint64_t>(coord.ub) - static_cast<uint64_t>(fixed) - 1)) return 1;
                ++bounded;
            }
        }
        glassmax_v3::GoalPass pass;
        uint64_t sat_calls = 0;
        const int turns = pick(1, 4);
        for (int turn = 0; turn < turns; ++turn) {
            // Stop after a random number of checks, so that turns end in the middle of a pass.
            int budget = pick(3, 120);
            pass.run(s, coord, n, penalties, sat_calls, 5.0, extract,
                     [](int b, const Model& m) { return !TestCoord::holds(b, m); },
                     [&]() { return --budget < 0; }, [](double) { return std::make_unique<Never>(); }, tighten);
            if (rng() % 3 == 0) {  // other searches run in between
                s.limit("conflicts", pick(1, 50));
                if (s.solve() == 10) coord.try_model(extract(s));
                tighten();
            }
        }
        if (coord.invalid || coord.ub < static_cast<unsigned>(optimum)) {
            std::fprintf(stderr, "seed %lu: invalid %d, cost %llu, optimum %d\n", seed, coord.invalid,
                         static_cast<unsigned long long>(coord.ub), optimum);
            return 1;
        }
        const int left = s.solve();
        if (left != 10 && !(bound.active() && coord.ub == static_cast<unsigned>(optimum))) {
            std::fprintf(stderr, "seed %lu: solver lost its solutions (%d)\n", seed, left);
            return 1;
        }
        optimal += coord.ub == static_cast<unsigned>(optimum);
        calls += pass.calls;
        passes += pass.passes;
    }
    std::printf("goal pass: %lu formulas (%lu under a limit), %lu passes, %lu calls, optimum reached on %lu\n",
                solved, bounded, passes, calls, optimal);
    if (optimal * 10 < solved * 7) {
        std::fprintf(stderr, "the pass finds too few good solutions\n");
        return 1;
    }
    return 0;
}
