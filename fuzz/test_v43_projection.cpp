#include "v43_projection.hpp"
#include "v3_prep.hpp"
#include <cassert>
#include <random>

using namespace glassmax_v3::projection;
static bool never() { return false; }

struct Formula {
    struct Term { uint64_t w; std::vector<int> lits; };
    std::vector<Term> terms;
    WCNF active() const {
        WCNF w;
        w.orig_vars = 6;
        w.base_cost = 13;
        for (auto& t : terms) {
            if (t.w) w.add_soft(t.w,t.lits);
            else w.add_hard(t.lits);
        }
        return w;
    }
    Cost price(const Model& m) const {
        Cost sum = 13;
        for (auto& t : terms) {
            bool sat = false;
            for (int l : t.lits) sat |= l > 0 ? m[l] : !m[-l];
            if (!sat && !t.w) return ~Cost(0);
            if (!sat) sum += t.w;
        }
        return sum;
    }
};

static Model bits(int i) {
    Model m(7);
    for (int v = 1; v <= 6; ++v) m[v] = (i >> (v-1)) & 1;
    return m;
}

static void oracle(const Formula& f, bool prep, int expected = -1) {
    auto w = f.active();
    if (prep) glassmax_v3::preprocess_wcnf(w,never);
    View t;
    auto status = build(t,w,{},true,never);
    if (w.unsat_hard || status == Status::Inconsistent) {
        for (int i = 0; i < 64; ++i) assert(f.price(bits(i)) == ~Cost(0));
        return;
    }
    assert(status == Status::Ready || status == Status::Empty);
    if (expected >= 0) assert(int(t.groups.size()) == expected);
    assert(t.clauses.size() == w.num_hard()+w.num_soft());
    int mask = 63;
    for (auto g : t.groups) mask &= ~(1 << (std::abs(g.blocker)-1));
    std::vector<Cost> minima(64,~Cost(0));
    for (int i = 0; i < 64; ++i) minima[i&mask] = std::min(minima[i&mask],f.price(bits(i)));
    Cost best = ~Cost(0);
    for (int i = 0; i < 64; ++i) {
        auto m = bits(i);
        bool legal = true;
        for (int v = 1; v <= 6; ++v) if (t.fixed[v] && (t.fixed[v]>0) != bool(m[v])) legal = false;
        if (!legal) { assert(minima[i&mask] == ~Cost(0)); continue; }
        Reference ref;
        assert(evaluate_full(t,m,ref,never));
        if (ref.hard) { assert(minima[i&mask] == ~Cost(0)); continue; }
        Cost active = 0;
        assert(w.verify_and_eval(ref.model,active) && active == ref.cost);
        assert(ref.cost == minima[i&mask] && ref.cost == f.price(ref.model));
        best = std::min(best,ref.cost);
    }
    assert(best == *std::min_element(minima.begin(),minima.end()));
}

int main() {
    Formula base{{{7,{-1}}, {0,{1,3}}, {0,{1,4}}, {3,{5}}}};
    View t;
    assert(build(t,base.active(),{},true,never) == Status::Ready);
    Reference ref;
    assert(evaluate_full(t,bits(0),ref,never) && ref.cost == 23 && ref.bad[0] == 2);
    assert(evaluate_full(t,bits(13),ref,never) && ref.cost == 16 && !ref.model[1]);
    assert(build(t,base.active(),{1},true,never) == Status::Empty);
    assert(build(t,base.active(),{1,-1},true,never) == Status::Inconsistent);
    assert(build(t,base.active(),{},true,[] { return true; }) == Status::Stopped);
    auto wide = base.active();
    wide.base_cost = WCNF::MAX_TOTAL_COST;
    assert(build(t,wide,{},true,never) == Status::Overflow);
    auto bad = base.active();
    bad.hard_lits[0] = INT_MIN;
    assert(build(t,bad,{},true,never) == Status::Unsupported);
    auto large = base.active();
    large.add_hard(std::vector<int>(50000,5));
    int ticks = 0;
    assert(build(t,large,{},true,[&] { return ++ticks == 3; }) == Status::Stopped);
    setenv("GLASSMAX_TEST_MEM_LIMIT_MB","1",1);
    assert(build(t,base.active(),{},true,never) == Status::Budget);
    unsetenv("GLASSMAX_TEST_MEM_LIMIT_MB");
    oracle({{{11,{1}},{0,{-1,3}},{0,{-1,4}}}},false,1);
    oracle({{{5,{-1}},{0,{1,3}},{0,{1,-3}}}},false,1);
    oracle({{{9,{-1}},{0,{1,3,4}},{0,{1,3,5}}}},false,1);
    oracle({{{7,{-1}},{0,{1,3}},{0,{3,1}}}},false,0);
    oracle({{{1,{-1}},{0,{1,3}},{0,{1,4}},{0,{1,3,-3}}}},false,1);
    oracle({{{1,{-1}},{0,{1,3}},{0,{1,4}},{0,{1,-1}}}},false,0);
    oracle({{{2,{-1}},{0,{1,3}},{0,{1,4}},{0,{3,4}},{0,{-3,4}},{0,{3,-4}},{0,{-3,-4}}}},false,1);
    oracle({{{2,{-1,6}},{0,{1,3}},{0,{1,4}},{0,{-6}},{4,{6}},{2,{5}},{2,{-5}}}},true,1);
    oracle({{{UINT64_MAX,{-1}},{0,{1,3}},{0,{1,4}},{UINT64_MAX,{2}},{0,{-2,3}},{0,{-2,4}},
             {1000000000000000000ULL,{5}},{(1ULL<<53)+1,{-6}}}},false,2);

    std::mt19937 rng(4302027);
    for (int i = 0; i < 600; ++i) {
        int b = rng()%2 ? 1 : -1;
        Formula f{{{7,{-b}},{0,{b,3}},{0,{b,4}},{11,{2}},{0,{-2,-3}},{0,{-2,5}}}};
        int expected = 1;
        switch (i%10) {
            case 0: expected = 2; break;
            case 1: f.terms.push_back({0,{-b,5}}); break;
            case 2: f.terms.push_back({7,{b,5}}); break;
            case 3: f.terms.push_back({7,{-b}}); break;
            case 4: f.terms.push_back({0,{b}}); break;
            case 5: f.terms.push_back({0,{b,-2}}); expected = 0; break;
            case 6: f.terms.push_back({0,{b,b,5}}); break;
            case 7: f.terms.push_back({7,{b,-b}}); break;
            case 8: f.terms.push_back({0,{b,5,5}}); expected = 2; break;
            case 9: f.terms.push_back({0,{b,6,-6}}); expected = 2; break;
        }
        for (int k = 0; k < 5; ++k) {
            auto lit = [&] { return (rng()%2 ? 1 : -1)*(3+int(rng()%4)); };
            f.terms.push_back({rng()%2 ? 0 : uint64_t(rng()+1ULL),{lit(),lit()}});
        }
        oracle(f,false,expected);
        oracle(f,true);
        auto g = f;
        std::reverse(g.terms.begin(),g.terms.end());
        for (auto& term : g.terms) for (int& l : term.lits) l = (l>0 ? -1 : 1)*(7-std::abs(l));
        for (int j = 0; j < 64; ++j) {
            auto m = bits(j), other = m;
            for (int v = 1; v <= 6; ++v) other[7-v] = !m[v];
            assert(f.price(m) == g.price(other));
        }
        oracle(g,false,expected);
    }
    puts("Projection completion oracle passed");
}
