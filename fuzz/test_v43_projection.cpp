#include "v43_walk.hpp"
#include "v43_moves.hpp"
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

static void validate(const Moves& s) {
    Reference r;
    assert(s.ready && evaluate_full(s.t,s.bits,r,never));
    Model m;
    assert(s.reconstruct(m,never) && m == r.model);
    assert(s.cost == r.cost && s.bad == r.bad && s.hard == r.hard);
    for (const auto* stack : {&s.objectives,&s.hard_targets})
        for (size_t i = 0; i < stack->items.size(); ++i) assert(stack->pos[stack->items[i]] == int(i));
    int bodies = 0;
    for (size_t i = 0; i < s.count.size(); ++i) {
        const auto& c = s.t.clauses[i];
        int count = 0;
        for (size_t j = c.begin; j < c.end; ++j) count += truth(s.bits,s.t.lits[j]);
        assert(count == s.count[i]);
        bool target = !count && s.mutable_count[i];
        assert((s.hard_targets.pos[i]>=0) == (target && c.kind == Kind::Hard));
        assert((s.objectives.pos[i]>=0) == ((target && c.kind == Kind::Soft) ||
               (c.kind == Kind::Charge && s.top[c.group])));
        assert((s.body_pos[i]>=0) == (target && c.kind == Kind::Body));
        if (s.body_pos[i]>=0) assert(s.body_stack[s.body_pos[i]] == int(i));
        bodies += !count && c.kind == Kind::Body;
    }
    assert(s.bodies == bodies);
    for (size_t g = 0; g < s.top.size(); ++g)
        for (int j = 0; j < s.top[g]; ++j) {
            int pos = int(s.t.groups[g].begin)+j;
            int id = s.body_stack[pos];
            assert(s.body_pos[id] == pos && s.t.clauses[id].group == int(g));
        }
}

static void test_moves(const View& t, const Model& m) {
    Moves s(t);
    assert(s.init(m,never));
    validate(s);
    s.stamp = UINT64_MAX;
    for (int v = 1; v <= 6; ++v) {
        Delta d;
        if (!t.movable(v)) { assert(!s.evaluate(v,d,never)); continue; }
        auto x = m;
        x[v] ^= 1;
        Reference r;
        assert(evaluate_full(t,x,r,never));
        assert(s.evaluate(v,d,never));
        assert(d.cost == __int128(r.cost)-__int128(s.cost) && d.hard == r.hard-s.hard);
        Delta scratch;
        s.evaluate(7-v,scratch,never);
        assert(s.commit(v,scratch,never) && scratch.cost == d.cost);
        validate(s);
        assert(s.commit(v,scratch,never) && scratch.cost == -d.cost);
        validate(s);
    }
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
    View raw;
    assert(build(raw,w,{},false,never) == status && raw.owner == t.owner);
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
        test_moves(t,m);
        test_moves(raw,m);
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

struct Witness {
    const WCNF& w;
    Model best_model;
    Cost ub = 0;
    Witness(const WCNF& w, Model m) : w(w), best_model(m) {
        assert(w.verify_and_eval(m,ub));
    }
    bool try_model(const Model& m, Cost* price, bool* feasible) {
        *feasible = w.verify_and_eval(m,*price);
        assert(*feasible && *price < ub);
        ub = *price;
        best_model = m;
        return true;
    }
};

static void test_walk() {
    Formula f{{{7,{-1}},{0,{1,3}},{0,{1,4}},{3,{-3}},{3,{-4}}}};
    const auto w = f.active();
    uint64_t fingerprint = 0;
    for (bool project : {false,true}) {
        Witness a(w,bits(1)), b(w,bits(1));
        auto r = walk(w,{},project,a,5000,never);
        auto q = walk(w,{},project,b,5000,never);
        assert(!r.failed && r.used && r.moves == 5000 && q.moves == r.moves);
        assert(q.reversals == r.reversals && q.scanned == r.scanned && q.gains == r.gains);
        assert(a.ub == b.ub && a.best_model == b.best_model);
        if (project) assert(r.fingerprint == fingerprint && r.freed && r.gains && a.ub == 19);
        else fingerprint = r.fingerprint;
    }
    Witness paid(w,bits(13));
    auto r = walk(w,{},true,paid,0,never);
    assert(r.seed_gain && !r.gains && paid.ub == 19 && !paid.best_model[1]);
    Witness fixed(w,bits(1));
    auto q = walk(w,{-3,-4},true,fixed,100,never);
    assert(q.used && !q.failed && !q.moves && std::string(q.reason) == "no_target");
    auto stopped = walk(w,{},true,paid,100,[] { return true; });
    assert(!stopped.used && !stopped.failed);
    Witness incorrect(w,bits(1));
    incorrect.ub = 1;
    assert(walk(w,{},true,incorrect,100,never).failed);
}

int main() {
    test_walk();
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
    WCNF high;
    high.orig_vars = 6;
    for (int i = 0; i < 10000; ++i) high.add_soft(1,{1,2});
    assert(build(t,high,{},true,never) == Status::Empty);
    Moves s(t);
    assert(s.init(bits(0),never));
    Delta d;
    ticks = 0;
    assert(!s.evaluate(1,d,[&] { return ++ticks == 2; }));
    validate(s);
    for (int i = 0; i < 100; ++i) {
        assert(s.commit(1+rng()%2,d,never));
        validate(s);
    }
    ticks = 0;
    s.scanned = 0;
    assert(!s.commit(1,d,[&] { return ++ticks == 4; }) && !s.ready);
    puts("Projection completion oracle passed");
}
