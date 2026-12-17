#pragma once
#include "v43_projection.hpp"

namespace glassmax_v3::projection {
struct Stack {
    std::vector<int> items, pos;
    void init(size_t n) { items.reserve(n); pos.assign(n,-1); }
    void set(int i, bool present) {
        int p = pos[i];
        if (present == (p >= 0)) return;
        if (present) {
            pos[i] = int(items.size());
            items.push_back(i);
        } else {
            items[p] = items.back();
            pos[items[p]] = p;
            items.pop_back();
            pos[i] = -1;
        }
    }
};
struct Delta {
    int hard = 0, bodies = 0, freed = 0;
    __int128 cost = 0;
};
struct Moves {
    const View& t;
    Model bits;
    struct Edge { int clause, lit; };
    std::vector<Edge> edges;
    std::vector<size_t> off;
    std::vector<int> count, bad, mutable_count, body_stack, body_pos, top;
    // Hard and objective stacks contain only repairable violations.
    // A charged group uses its original soft ID in the objective stack.
    Stack hard_targets, objectives;
    Cost cost = 0;
    int hard = 0, bodies = 0;
    bool ready = false;
    uint64_t scanned = 0;
    std::vector<int> change, touched;
    std::vector<uint64_t> seen;
    uint64_t stamp = 0;

    explicit Moves(const View& view) : t(view) {}

    void body(int g, int i, bool insert) {
        auto start = t.groups[g].begin;
        if (insert) {
            int p = int(start)+top[g]++;
            body_pos[i] = p;
            body_stack[p] = i;
        } else {
            int p = body_pos[i];
            body_stack[p] = body_stack[start+(--top[g])];
            body_pos[body_stack[p]] = p;
            body_pos[i] = -1;
        }
        objectives.set(int(t.hard+t.groups[g].soft), top[g] > 0);
    }

    void transition(int i, int d) {
        const auto& c = t.clauses[i];
        const bool active = d > 0;
        if (c.kind == Kind::Hard) {
            hard += d;
            if (mutable_count[i]) hard_targets.set(i,active);
        } else if (c.kind == Kind::Soft) {
            if (mutable_count[i]) objectives.set(i,active);
        } else if (c.kind == Kind::Body) {
            bad[c.group] += d;
            bodies += d;
            if (mutable_count[i]) body(c.group,i,active);
        }
    }

    template<class Stop>
    bool init(const Model& m, Stop stop) {
        if (!bits.empty()) return false;
        Reference ref;
        if (!evaluate_full(t,m,ref,stop)) return false;
        bits = std::move(ref.model);
        cost = ref.cost;
        size_t n = t.clauses.size(), groups = t.groups.size();
        off.resize(bits.size()+1);
        count.resize(n);
        mutable_count.resize(n);
        hard_targets.init(n);
        objectives.init(n);
        bad.resize(groups);
        top.resize(groups);
        body_stack.resize(t.bodies.size());
        body_pos.assign(n,-1);
        seen.resize(groups);
        change.resize(groups);
        touched.reserve(groups);
        size_t ticks = 0;
        auto poll = [&] { return !(++ticks & 4095) && stop(); };
        for (size_t i = 0; i < n; ++i) {
            if (poll()) return false;
            const auto& cl = t.clauses[i];
            for (size_t j = cl.begin; j < cl.end; ++j) {
                if (poll()) return false;
                int l = t.lits[j], v = std::abs(l);
                count[i] += truth(bits,l);
                if (t.movable(v)) { ++off[v+1]; ++mutable_count[i]; }
            }
            if (!count[i]) transition(int(i),1);
        }
        for (size_t i = 1; i < off.size(); ++i) {
            if (poll()) return false;
            off[i] += off[i-1];
        }
        edges.resize(off.back());
        auto next = off;
        for (size_t i = 0; i < n; ++i) {
            if (poll()) return false;
            const auto& cl = t.clauses[i];
            for (size_t j = cl.begin; j < cl.end; ++j) {
                if (poll()) return false;
                int l = t.lits[j], v = std::abs(l);
                if (t.movable(v)) edges[next[v]++] = {int(i),l};
            }
        }
        ready = !stop() && ref.hard == hard && ref.bad == bad;
        return ready;
    }

    template<class Stop>
    bool evaluate(int v, Delta& out, Stop stop) {
        if (!ready || v <= 0 || size_t(v) >= bits.size() || !t.movable(v) || stop()) return false;
        if (!++stamp) { std::fill(seen.begin(),seen.end(),0); ++stamp; }
        touched.clear();
        Delta d;
        for (size_t j = off[v]; j < off[v+1]; ++j) {
            if (!(++scanned & 4095) && stop()) return false;
            auto [i,l] = edges[j];
            int after = count[i] + (truth(bits,l) ? -1 : 1);
            int diff = (after == 0) - (count[i] == 0);
            if (!diff) continue;
            const auto& c = t.clauses[i];
            if (c.kind == Kind::Hard) d.hard += diff;
            else if (c.kind == Kind::Soft) d.cost += __int128(c.weight)*diff;
            else {
                int g = c.group;
                if (seen[g] != stamp) {
                    seen[g] = stamp;
                    touched.push_back(g);
                    change[g] = 0;
                }
                change[g] += diff;
                d.bodies += diff;
            }
        }
        size_t ticks = 0;
        for (int g : touched) {
            if (!(++ticks & 4095) && stop()) return false;
            const auto& group = t.groups[g];
            int after = bad[g]+change[g];
            if (after < 0 || size_t(after) > group.end-group.begin) return false;
            int diff = (after > 0) - (bad[g] > 0);
            d.cost += __int128(group.weight)*diff;
            d.freed += diff < 0;
        }
        out = d;
        return true;
    }

    template<class Stop>
    bool commit(int v, Delta& d, Stop stop) {
        if (!evaluate(v,d,stop)) return false;
        ready = false;
        // Signed deltas are bounded by the checked total of all weights.
        if (d.cost < -__int128(cost) || d.cost > __int128(WCNF::MAX_TOTAL_COST-cost)) return false;
        size_t ticks = 0;
        for (size_t j = off[v]; j < off[v+1]; ++j) {
            if (!(++ticks & 4095) && stop()) return false;
            auto [i,l] = edges[j];
            int old = count[i];
            count[i] += truth(bits,l) ? -1 : 1;
            int diff = (count[i] == 0) - (old == 0);
            if (diff) transition(i,diff);
        }
        bits[v] ^= 1;
        cost = Cost(__int128(cost)+d.cost);
        ready = true;
        return true;
    }

    template<class Stop>
    bool reconstruct(Model& m, Stop stop) const {
        if (!ready || stop()) return false;
        m = bits;
        if (t.projected) for (size_t i = 0; i < bad.size(); ++i) {
            if (!(i & 4095) && stop()) return false;
            int b = t.groups[i].blocker;
            m[std::abs(b)] = (b > 0) == (bad[i] > 0);
        }
        return !stop();
    }
};
} // namespace glassmax_v3::projection
