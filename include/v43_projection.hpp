#pragma once
#include "wcnf.hpp"
#include <climits>
#include <cstdint>
#include <vector>

namespace glassmax_v3::projection {
using Cost = __uint128_t;
using Model = std::vector<int8_t>;
using glassmax::WCNF;
enum class Status { Ready, Empty, Unsupported, Budget, Stopped, Inconsistent, Overflow };
enum class Kind { Hard, Soft, Body, True, Charge };
struct Clause {
    size_t begin, end;
    uint64_t weight;
    Kind kind;
    int group = -1;
};
struct Group {
    int blocker;
    size_t soft, begin, end;
    uint64_t weight;
};
struct View {
    Cost base = 0;
    size_t hard = 0, residual = 0, estimate_mb = 0;
    size_t extra_soft = 0, polarity = 0, repeated = 0, fixed_label = 0, few = 0, collision = 0;
    bool projected = false;
    Model fixed;
    std::vector<int> owner, lits;
    std::vector<Clause> clauses; // Original hard IDs, then soft IDs shifted by hard.
    std::vector<Group> groups;
    std::vector<int> bodies;
    bool movable(int v) const { return !fixed[v] && (!projected || owner[v] < 0); }
};

inline bool truth(const Model& m, int lit) { return m[std::abs(lit)] == (lit > 0); }

struct Candidate {
    int b = 0, first = -1;
    size_t soft = 0;
    bool extra = false, wrong = false, duplicate = false, distinct = false;
    bool provisional = false, shared = false;
};

template<class Stop>
Status build(View& out, const WCNF& w, const std::vector<int>& units, bool project, Stop stop) {
    if (stop()) return Status::Stopped;
    if (w.unsat_hard) return Status::Inconsistent;
    if (w.orig_vars < 1 || w.orig_vars == INT_MAX || w.hard_offsets.empty() ||
        w.soft_offsets.size() != w.num_soft()+1 || w.hard_offsets.front() || w.soft_offsets.front() ||
        w.hard_offsets.back() != w.hard_lits.size() || w.soft_offsets.back() != w.soft_lits.size())
        return Status::Unsupported;
    size_t n = w.orig_vars, nh = w.num_hard(), ns = w.num_soft();
    const Cost count = Cost(nh) + ns, literals = Cost(w.hard_lits.size()) + w.soft_lits.size();
    if (count >= INT_MAX || literals >= INT_MAX) return Status::Unsupported;
    // Includes peak temporary storage and the later incidence, stacks and scratch.
    const size_t mb = 16 + ((320 * Cost(n+1) + 160 * count + 32 * literals) >> 20);
    if (!glassmax::rss_budget_ok(mb)) return Status::Budget;
    View t;
    t.estimate_mb = mb;
    t.hard = nh;
    t.base = w.base_cost;
    t.projected = project;
    t.fixed.assign(n+1, 0);
    t.owner.assign(n+1, -1);
    t.clauses.reserve(nh+ns);
    t.lits.reserve(size_t(literals));
    std::vector<Candidate> a(n+1);
    std::vector<int> seen(n+1);
    auto valid = [&](int l) { return l && l >= -w.orig_vars && l <= w.orig_vars; };
    auto fix = [&](int l) {
        auto& x = t.fixed[std::abs(l)];
        if (x && (x > 0) != (l > 0)) return false;
        x = l > 0 ? 1 : -1;
        return true;
    };
    size_t ticks = 0;
    auto poll = [&] { return !(++ticks & 4095) && stop(); };
    for (int l : units) {
        if (poll()) return Status::Stopped;
        if (!valid(l)) return Status::Unsupported;
        if (!fix(l)) return Status::Inconsistent;
    }
    Cost total = t.base;
    if (total > WCNF::MAX_TOTAL_COST) return Status::Overflow;
    // Audit all raw soft occurrences, even in tautologies and duplicate units.
    for (size_t i = 0; i < ns; ++i) {
        if (poll()) return Status::Stopped;
        auto lo = w.soft_offsets[i], hi = w.soft_offsets[i+1];
        if (lo > hi || hi > w.soft_lits.size() || !w.soft_weights[i]) return Status::Unsupported;
        if (w.soft_weights[i] > WCNF::MAX_TOTAL_COST-total) return Status::Overflow;
        total += w.soft_weights[i];
        for (size_t j = lo; j < hi; ++j) {
            if (poll()) return Status::Stopped;
            int l = w.soft_lits[j];
            if (!valid(l)) return Status::Unsupported;
            auto& c = a[std::abs(l)];
            if (hi-lo != 1 || c.b) c.extra = true;
            else { c.b = -l; c.soft = i; }
        }
    }
    for (size_t i = 0; i < nh+ns; ++i) {
        if (poll()) return Status::Stopped;
        bool hard = i < nh;
        size_t id = hard ? i : i-nh;
        auto& off = hard ? w.hard_offsets : w.soft_offsets;
        auto& ls = hard ? w.hard_lits : w.soft_lits;
        if (off[id] > off[id+1] || off[id+1] > ls.size()) return Status::Unsupported;
        size_t start = t.lits.size();
        bool taut = false;
        for (size_t j = off[id]; j < off[id+1]; ++j) {
            if (poll()) return Status::Stopped;
            int l = ls[j];
            if (!valid(l)) return Status::Unsupported;
            int v = std::abs(l);
            if (hard && a[v].b && a[v].b != l) a[v].wrong = true;
            if (seen[v]) {
                if (seen[v] != l) taut = true;
                if (hard) a[v].duplicate = true;
            } else {
                seen[v] = l;
                t.lits.push_back(l);
            }
        }
        const size_t len = t.lits.size()-start;
        if (hard && !len) return Status::Inconsistent;
        if (hard && !taut && len == 1 && !fix(t.lits[start])) return Status::Inconsistent;
        for (size_t j = start; hard && !taut && j < t.lits.size(); ++j) {
            if (poll()) return Status::Stopped;
            auto& c = a[std::abs(t.lits[j])];
            if (!c.b || c.extra || c.distinct) continue;
            if (c.first < 0) { c.first = int(i); continue; }
            const auto& prev = t.clauses[c.first];
            c.distinct = len != prev.end-prev.begin;
            for (size_t k = prev.begin; !c.distinct && k < prev.end; ++k) {
                if (poll()) return Status::Stopped;
                int l = t.lits[k];
                c.distinct = seen[std::abs(l)] != l;
            }
        }
        for (size_t j = start; j < t.lits.size(); ++j) {
            if (poll()) return Status::Stopped;
            seen[std::abs(t.lits[j])] = 0;
        }
        if (taut) t.lits.resize(start);
        t.clauses.push_back({start,t.lits.size(),hard ? 0 : w.soft_weights[id],
                             taut ? Kind::True : hard ? Kind::Hard : Kind::Soft});
    }
    for (size_t v = 1; v <= n; ++v) {
        if (poll()) return Status::Stopped;
        auto& c = a[v];
        if (!c.b) continue;
        if (c.extra) ++t.extra_soft;
        else if (c.wrong) ++t.polarity;
        else if (c.duplicate) ++t.repeated;
        else if (t.fixed[v]) ++t.fixed_label;
        else if (!c.distinct) ++t.few;
        else c.provisional = true;
    }
    for (size_t i = 0; i < nh; ++i) {
        if (poll()) return Status::Stopped;
        auto& cl = t.clauses[i];
        int first = 0;
        for (size_t j = cl.begin; j < cl.end; ++j) {
            if (poll()) return Status::Stopped;
            int v = std::abs(t.lits[j]);
            if (!a[v].provisional) continue;
            if (first) a[v].shared = a[first].shared = true;
            else first = v;
        }
    }
    for (size_t v = 1; v <= n; ++v) {
        if (poll()) return Status::Stopped;
        auto& c = a[v];
        if (!c.provisional) continue;
        if (c.shared) { ++t.collision; continue; }
        int id = int(t.groups.size());
        t.owner[v] = id;
        t.groups.push_back({c.b,c.soft,0,0,w.soft_weights[c.soft]});
        auto& cl = t.clauses[nh+c.soft];
        cl.group = id;
        if (project) { cl.kind = Kind::Charge; cl.end = cl.begin; }
    }
    for (size_t i = 0; i < nh; ++i) {
        if (poll()) return Status::Stopped;
        auto& cl = t.clauses[i];
        if (cl.kind != Kind::Hard) continue;
        for (size_t j = cl.begin; j < cl.end; ++j) {
            if (poll()) return Status::Stopped;
            int g = t.owner[std::abs(t.lits[j])];
            if (g < 0) continue;
            if (cl.group >= 0 || t.lits[j] != t.groups[g].blocker || cl.end-cl.begin < 2)
                return Status::Inconsistent;
            cl.group = g;
            ++t.groups[g].end;
            if (project) {
                cl.kind = Kind::Body;
                std::swap(t.lits[j],t.lits[cl.begin++]);
            }
        }
        t.residual += cl.kind == Kind::Hard;
    }
    size_t sum = 0;
    for (auto& g : t.groups) {
        if (poll()) return Status::Stopped;
        if (g.end < 2) return Status::Inconsistent;
        g.begin = sum;
        sum += g.end;
        g.end = g.begin;
    }
    t.bodies.resize(sum);
    for (size_t i = 0; i < nh; ++i) {
        if (poll()) return Status::Stopped;
        int g = t.clauses[i].group;
        if (g >= 0) t.bodies[t.groups[g].end++] = int(i);
    }
    if (stop()) return Status::Stopped;
    out = std::move(t);
    return out.groups.empty() ? Status::Empty : Status::Ready;
}

struct Reference {
    Model model;
    Cost cost = 0, ordinary = 0;
    int hard = 0;
    std::vector<int> bad;
};

template<class Stop>
bool evaluate_full(const View& t, const Model& bits, Reference& out, Stop stop) {
    if (bits.size() != t.fixed.size() || stop()) return false;
    Reference r;
    r.model = bits;
    r.bad.resize(t.groups.size());
    for (size_t v = 1; v < bits.size(); ++v) {
        if (!(v & 4095) && stop()) return false;
        if ((bits[v] != 0 && bits[v] != 1) || (t.fixed[v] && (t.fixed[v] > 0) != bool(bits[v])))
            return false;
    }
    size_t ticks = 0;
    for (const auto& cl : t.clauses) {
        if (!(++ticks & 4095) && stop()) return false;
        bool sat = false;
        for (size_t j = cl.begin; j < cl.end; ++j) {
            if (!(++ticks & 4095) && stop()) return false;
            if (truth(bits,t.lits[j])) { sat = true; break; }
        }
        if (sat) continue;
        if (cl.kind == Kind::Hard) ++r.hard;
        if (cl.kind == Kind::Soft) r.ordinary += cl.weight;
        if (cl.kind == Kind::Body) ++r.bad[cl.group];
    }
    r.cost = t.base + r.ordinary;
    if (t.projected) for (size_t i = 0; i < t.groups.size(); ++i) {
        if (!(i & 4095) && stop()) return false;
        int b = t.groups[i].blocker;
        r.model[std::abs(b)] = (b > 0) == (r.bad[i] > 0);
        if (r.bad[i]) r.cost += t.groups[i].weight;
    }
    if (stop()) return false;
    out = std::move(r);
    return true;
}
} // namespace glassmax_v3::projection
