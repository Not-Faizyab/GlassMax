#pragma once
#include "v43_moves.hpp"
#include <array>
#include <chrono>
#include <random>
#include <tuple>

namespace glassmax_v3::projection {
using Clock = std::chrono::steady_clock;
struct Trial {
    bool used = false, failed = false;
    const char* reason = "bypass";
    Cost canonical = 0;
    size_t groups = 0, covered = 0;
    uint64_t moves = 0, evaluations = 0, scanned = 0, reversals = 0, returns = 0;
    uint64_t seed_gain = 0, gains = 0, freed = 0, progress = 0, changes = 0;
    uint64_t fingerprint = 14695981039346656037ULL;
    double build = 0, reconstruction = 0, verify = 0, infeasible = 0, search = 0;
};

template<class Coord, class Stop>
Trial walk(const WCNF& w, const std::vector<int>& units, bool project, Coord& coord,
           uint64_t limit, Stop stop, uint64_t seed = 4302027) {
    const auto start = Clock::now();
    auto seconds = [](auto t) { return std::chrono::duration<double>(Clock::now()-t).count(); };
    Trial r;
    r.canonical = coord.ub;
    View t;
    auto status = build(t,w,units,project,stop);
    r.build = seconds(start);
    if (status != Status::Ready) {
        switch (status) {
            case Status::Empty: r.reason = "empty"; break;
            case Status::Budget: r.reason = "budget"; break;
            case Status::Unsupported: r.reason = "unsupported"; break;
            case Status::Stopped: r.reason = "stop_build"; break;
            default: r.failed = true; r.reason = "invalid_view";
        }
        return r;
    }
    r.groups = t.groups.size();
    r.covered = t.bodies.size();
    Moves s(t);
    if (!s.init(coord.best_model,stop)) {
        r.failed = !stop();
        r.reason = "seed_init";
        return r;
    }
    for (size_t i = 1; i < coord.best_model.size(); ++i) {
        if (!(i & 4095) && stop()) { r.reason = "seed_stop"; return r; }
        r.fingerprint = (r.fingerprint ^ coord.best_model[i])*1099511628211ULL;
    }
    std::vector<uint64_t> age(s.bits.size());
    std::mt19937_64 rng(seed);
    auto draw = [&](int n) { return std::uniform_int_distribution<int>(0,n-1)(rng); };
    r.build = seconds(start);
    r.canonical = s.cost;
    r.used = true;
    const auto search = Clock::now();
    auto broken = search;
    auto finish = [&](const char* why, bool error = false) {
        if (s.ready && s.hard) r.infeasible += seconds(broken);
        r.scanned = s.scanned;
        r.search = seconds(search)-r.reconstruction-r.verify;
        r.reason = why;
        r.failed = error;
        return r;
    };
    if (s.hard || s.cost > coord.ub || (!project && s.cost != coord.ub))
        return finish("seed_price",true);
    Model proposal;
    bool interrupted = false;
    auto publish = [&] {
        const auto begin = Clock::now();
        bool complete = s.reconstruct(proposal,stop);
        r.reconstruction += seconds(begin);
        if (!complete) { interrupted = stop(); return false; }
        const auto verify = Clock::now();
        Cost price = 0;
        bool feasible = false;
        bool accepted = coord.try_model(proposal,&price,&feasible);
        r.verify += seconds(verify);
        return accepted && feasible && price == s.cost && coord.ub == price;
    };
    if (s.cost < coord.ub) {
        if (!publish()) return finish("seed_publish",!interrupted);
        ++r.seed_gain;
    }
    int last = 0;
    while (r.moves < limit) {
        if (stop()) return finish("cutoff");
        const auto& targets = s.hard ? s.hard_targets.items : s.objectives.items;
        if (targets.empty()) return finish("no_target");
        int id = targets[draw(int(targets.size()))];
        if (t.clauses[id].kind == Kind::Charge) {
            int g = t.clauses[id].group;
            id = s.body_stack[t.groups[g].begin+draw(s.top[g])];
        }
        const auto& cl = t.clauses[id];
        std::array<int,48> sample;
        int n = 0;
        for (size_t j = cl.begin; j < cl.end; ++j) {
            if (!(j & 4095) && stop()) return finish("sample_stop");
            int v = std::abs(t.lits[j]);
            if (!t.movable(v)) continue;
            int pos = n < 48 ? n : draw(n+1);
            if (pos < 48) sample[pos] = v;
            ++n;
        }
        if (!n) return finish("empty_target",true);
        n = std::min(48,n);
        int winner = 0, ties = 0;
        std::tuple<int,__int128,int,uint64_t> best;
        if (draw(1000) < 91) winner = sample[draw(n)];
        else for (int j = 0; j < n; ++j) {
            int v = sample[j];
            Delta d;
            ++r.evaluations;
            if (!s.evaluate(v,d,stop)) return finish("evaluation",!stop());
            auto score = std::tuple(d.hard,d.cost,d.bodies,age[v]);
            if (!winner || score < best) { winner = v; best = score; ties = 1; }
            else if (score == best && !draw(++ties)) winner = v;
        }
        const bool was_broken = s.hard > 0;
        Delta d;
        if (!s.commit(winner,d,stop)) return finish("commit",!stop());
        age[winner] = ++r.moves;
        r.reversals += last == winner;
        last = winner;
        r.freed += d.freed;
        r.progress += d.bodies < 0;
        r.changes += d.cost != 0;
        if (!was_broken && s.hard) broken = Clock::now();
        if (was_broken && !s.hard) { ++r.returns; r.infeasible += seconds(broken); }
        if (!s.hard && s.cost < coord.ub) {
            if (!publish()) return finish("move_publish",!interrupted);
            ++r.gains;
        }
    }
    return finish("limit");
}
} // namespace glassmax_v3::projection
