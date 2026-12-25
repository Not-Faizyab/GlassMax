// The clause-free limit must give the same optimum as a counter made of clauses.
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "totalizer.hpp"
#include "v3_count_bound.hpp"

using Clauses = std::vector<std::vector<int>>;
static unsigned long current_seed = 0;

static void hung(int) {
    std::fprintf(stderr, "HANG at seed %lu\n", current_seed);
    _exit(3);
}

static void load(CaDiCaL::Solver& s, const Clauses& f) {
    for (const auto& c : f) s.clause(c);
}

static int cost_of(CaDiCaL::Solver& s, const Clauses& f, const std::vector<int>& pen, bool& valid) {
    valid = true;
    for (const auto& c : f)
        if (std::none_of(c.begin(), c.end(), [&](int l) { return s.val(l) == l; })) valid = false;
    int n = 0;
    for (int p : pen) n += s.val(p) == p;
    return n;
}

int main(int argc, char** argv) {
    const int count = argc > 1 ? std::atoi(argv[1]) : 300;
    const unsigned long first = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 1;
    const int scale = argc > 3 ? std::atoi(argv[3]) : 1;  // larger formulas
    std::signal(SIGALRM, hung);
    unsigned long improved = 0, reasons = 0, conflicts = 0;
    for (unsigned long seed = first; seed < first + static_cast<unsigned long>(count); ++seed) {
        current_seed = seed;
        alarm(20);
        std::mt19937_64 rng(seed);
        auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned long>(hi - lo + 1)); };
        const int n = scale * pick(20, 90), soft = pick(5, std::min(60 * scale, n));
        Clauses f;
        for (int i = pick(2 * n, 4 * n); i > 0; --i) {
            std::vector<int> c;
            for (int k = pick(2, 4); k > 0; --k) c.push_back(pick(1, n) * (rng() & 1 ? 1 : -1));
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
            if (c.size() > 1 || rng() % 8 == 0) f.push_back(c);
        }
        std::vector<int> vars(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) vars[static_cast<size_t>(i)] = i + 1;
        std::shuffle(vars.begin(), vars.end(), rng);
        std::vector<int> pen;
        for (int i = 0; i < soft; ++i) pen.push_back(vars[static_cast<size_t>(i)] * (rng() & 1 ? 1 : -1));

        // Reference: assumptions on a totalizer.
        int reference = -1;
        {
            CaDiCaL::Solver s;
            load(s, f);
            if (s.solve() == 10) {
                int next = n + 1;
                glassmax::Totalizer tot(pen);
                bool ok;
                reference = cost_of(s, f, pen, ok);
                while (reference > 0) {
                    s.assume(-tot.get_output(s, next, reference));
                    if (s.solve() != 10) break;
                    reference = cost_of(s, f, pen, ok);
                }
            }
        }

        CaDiCaL::Solver s;
        CaDiCaL::GlassBox::configure_maxsat(s, true);
        CaDiCaL::GlassBox::set_search_inproc(s, true, true, true, true, true);
        load(s, f);
        int best = -1;
        bool valid = true;
        glassmax_v3::CountBound bound;
        if (s.solve() == 10) {
            best = cost_of(s, f, pen, valid);
            if (rng() & 1) s.simplify(pick(1, 3));  // may remove penalties from the formula
            if (best > 0) {
                bool open = CaDiCaL::GlassBox::restore_around(s, pen);
                std::vector<int> free;
                int fixed = 0;
                for (int p : pen) {
                    if (s.fixed(p) == 0) free.push_back(p);
                    fixed += s.fixed(p) == 1;
                }
                if (best <= fixed) open = false;
                if (open && !bound.connect(s, free, static_cast<uint64_t>(best - fixed - 1))) {
                    std::fprintf(stderr, "seed %lu: could not connect\n", seed);
                    return 1;
                }
                while (open && valid && best > fixed) {
                    bound.set_limit(static_cast<uint64_t>(best - fixed - 1));
                    if (rng() % 3 == 0) s.limit("conflicts", pick(1, 40));
                    if (rng() % 3 == 0) s.assume(pick(1, n) * (rng() & 1 ? 1 : -1));
                    const int limited = s.solve();
                    int r = limited;
                    if (r != 10) r = s.solve();
                    if (r != 10) break;
                    const int c = cost_of(s, f, pen, valid);
                    if (c >= best) {
                        std::fprintf(stderr, "seed %lu: cost %d is over the limit %d\n", seed, c, best - 1);
                        return 1;
                    }
                    best = c;
                    ++improved;
                    if (rng() % 4 == 0) s.simplify(1);
                }
            }
        }
        if (!valid || best != reference) {
            std::fprintf(stderr, "seed %lu: valid %d, got %d, expected %d\n", seed, valid, best, reference);
            return 1;
        }
        reasons += bound.reasons();
        conflicts += bound.conflicts();
    }
    std::printf("count bound: %d formulas, %lu improvements, %lu reasons, %lu conflicts, all correct\n",
                count, improved, reasons, conflicts);
    return 0;
}
