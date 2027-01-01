#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "cadical.hpp"

namespace glassmax_v3 {

// A small second SAT engine for improving a known solution step by step. CaDiCaL is built
// for hard proofs and changes its strategy during a run. This one does a single thing:
// decisions by activity, frequent restarts that wait when the assignment is nearly
// complete, and phases that stay close to the best known solution. On some formulas one of
// the two finds better solutions quickly while the other gets stuck, so they take turns.
//
// Literals outside this class are signed variable numbers, as in CaDiCaL.
class GlueEngine {
public:
    // Copies the clauses of 'from', including those of any counter in it. Eliminated
    // variables get their values back in 'model'.
    explicit GlueEngine(const CaDiCaL::Solver& from) {
        struct Reader : CaDiCaL::ClauseIterator {
            GlueEngine& to;
            explicit Reader(GlueEngine& t) : to(t) {}
            bool clause(const std::vector<int>& c) override {
                to.buffer_ = c;
                to.add_buffer();
                return true;
            }
        } clauses(*this);
        from.traverse_clauses(clauses);
        struct Undo : CaDiCaL::WitnessIterator {
            GlueEngine& to;
            explicit Undo(GlueEngine& t) : to(t) {}
            bool witness(const std::vector<int>& c, const std::vector<int>& w, int64_t) override {
                to.undo_.insert(to.undo_.end(), w.begin(), w.end());
                to.undo_.push_back(0);
                to.undo_.insert(to.undo_.end(), c.begin(), c.end());
                to.undo_.push_back(0);
                return true;
            }
        } undo(*this);
        from.traverse_witnesses_backward(undo);
        buffer_.clear();
    }
    GlueEngine(const GlueEngine&) = delete;
    GlueEngine& operator=(const GlueEngine&) = delete;

    // Add a clause literal by literal and end it with 0.
    void add(int lit) {
        if (lit != 0) {
            buffer_.push_back(lit);
            return;
        }
        add_buffer();
        buffer_.clear();
    }

    // Prefer this literal whenever its variable is decided.
    // No preference any more: the variable takes its last value again.
    void prefer_nothing(int v) {
        if (static_cast<size_t>(v) < preferred_.size()) preferred_[static_cast<size_t>(v)] = 0;
    }
    void prefer(int lit) {
        const int v = std::abs(lit);
        grow(v);
        preferred_[static_cast<size_t>(v)] = lit > 0 ? 1 : -1;
    }

    // 10: solution found, 20: no solution exists, 0: stopped by the conflict limit or 'stop'.
    template <typename Stop>
    int solve(int64_t max_conflicts, Stop&& stop) {
        backtrack(0);
        if (!ok_ || propagate() != kNone) {
            ok_ = false;
            return 20;
        }
        const int64_t last = conflicts_ + max_conflicts;
        recent_glue_.clear();
        uint64_t steps = 0;
        for (;;) {
            const uint32_t conflict = propagate();
            if (conflict != kNone) {
                ++conflicts_;
                if (!enter_conflict_level(conflict)) {
                    if (ok_) continue;
                    return 20;
                }
                if (conflicts_ % 5000 == 0 && decay_ < 0.95) decay_ += 0.01;
                trail_sizes_.push(static_cast<uint32_t>(trail_.size()));
                if (conflicts_ > 10000 && recent_glue_.full() && static_cast<double>(trail_.size()) > 1.4 * trail_sizes_.average()) {
                    recent_glue_.clear();  // Unusually many variables assigned: do not restart now.
                }
                learn_from(conflict);
                if ((conflicts_ & 63) == 0 && stop()) return leave(0);
                continue;
            }
            if (recent_glue_.full() && 0.8 * recent_glue_.average() > glue_sum_ / static_cast<double>(conflicts_)) {
                recent_glue_.clear();
                ++restarts_;
                backtrack(0);
                if (conflicts_ >= last) return leave(0);
                continue;
            }
            if (conflicts_ >= last) return leave(0);
            if (level() == 0 && conflicts_ >= next_reduce_) reduce();
            if (conflicts_ >= next_reduce_ + 2000) {  // No restart for a while.
                backtrack(0);
                continue;
            }
            if ((++steps & 4095) == 0 && stop()) return leave(0);
            const int v = next_variable();
            if (v == 0) {
                store_model();
                return leave(10);
            }
            const auto i = static_cast<size_t>(v);
            const int8_t sign = preferred_[i] != 0 ? preferred_[i] : saved_[i];
            trail_limits_.push_back(static_cast<uint32_t>(trail_.size()));
            assign(sign > 0 ? pos(v) : neg(v), kNone);
        }
    }

    // Values of the last solution for variables 1 to n, 1 for true.
    std::vector<int8_t> model(int n) const {
        std::vector<int8_t> m(static_cast<size_t>(n) + 1, 0);
        for (size_t v = 1; v < m.size() && v < model_.size(); ++v) m[v] = model_[v] > 0;
        return m;
    }

    int64_t conflicts() const { return conflicts_; }
    int64_t restarts() const { return restarts_; }
    uint64_t propagations() const { return propagations_; }
    size_t bytes() const { return arena_.capacity() * 4 + undo_.capacity() * 4 + static_cast<size_t>(vars_) * 128; }

private:
    using Code = uint32_t;  // 2v for the literal v, 2v+1 for its negation.
    static constexpr uint32_t kNone = 0xffffffffu;
    static constexpr uint32_t kHeader = 3;  // Size, glue (0 for original clauses), activity.
    static constexpr uint32_t kDeleted = 0x80000000u;
    static constexpr uint32_t kFarBack = 100;

    struct Watch {
        uint32_t clause;
        Code other;  // Some literal of the clause. If it is true, the clause needs no visit.
    };
    template <size_t N>
    struct Window {  // Average of the last N values.
        std::vector<uint32_t> values;
        size_t next = 0;
        uint64_t sum = 0;
        void push(uint32_t x) {
            if (values.size() < N) {
                values.push_back(x);
            } else {
                sum -= values[next];
                values[next] = x;
                next = (next + 1) % N;
            }
            sum += x;
        }
        bool full() const { return values.size() == N; }
        double average() const { return static_cast<double>(sum) / static_cast<double>(std::max<size_t>(1, values.size())); }
        void clear() {
            values.clear();
            next = 0;
            sum = 0;
        }
    };

    int vars_ = 0;
    bool ok_ = true;
    std::vector<uint32_t> arena_;
    std::vector<uint32_t> learned_;
    std::vector<std::vector<Watch>> watches_;        // By literal: clauses to visit once it is false.
    std::vector<std::vector<Watch>> pairs_;          // The same for clauses of two literals.
    std::vector<int8_t> value_;                      // By literal: 1 true, -1 false, 0 open.
    std::vector<int8_t> preferred_, saved_, model_;  // By variable.
    std::vector<uint32_t> reason_, level_;
    std::vector<uint8_t> seen_;
    std::vector<Code> trail_;
    std::vector<uint32_t> trail_limits_;
    size_t head_ = 0;
    std::vector<double> activity_;
    std::vector<int> heap_, heap_place_;
    double bump_ = 1.0, decay_ = 0.8;
    float clause_bump_ = 1.0f;
    int64_t conflicts_ = 0, restarts_ = 0, next_reduce_ = 2000, reductions_ = 0;
    uint64_t propagations_ = 0;
    size_t wasted_ = 0;
    double glue_sum_ = 0.0;
    Window<50> recent_glue_;
    Window<5000> trail_sizes_;
    std::vector<int> buffer_;
    std::vector<int> undo_;  // Witness, 0, clause, 0, and so on, latest elimination first.
    std::vector<Code> clause_, stack_, to_clear_;
    std::vector<uint32_t> level_mark_;
    uint32_t mark_ = 0;
    std::vector<int> bumped_again_;

    static Code pos(int v) { return 2 * static_cast<Code>(v); }
    static Code neg(int v) { return 2 * static_cast<Code>(v) + 1; }
    static Code code(int lit) { return lit > 0 ? pos(lit) : neg(-lit); }
    static int var(Code c) { return static_cast<int>(c >> 1); }
    uint32_t level() const { return static_cast<uint32_t>(trail_limits_.size()); }
    Code* literals(uint32_t c) { return &arena_[c + kHeader]; }
    uint32_t size(uint32_t c) const { return arena_[c]; }
    uint32_t& glue(uint32_t c) { return arena_[c + 1]; }
    float clause_activity(uint32_t c) const {
        float f;
        std::memcpy(&f, &arena_[c + 2], sizeof f);
        return f;
    }
    void set_clause_activity(uint32_t c, float f) { std::memcpy(&arena_[c + 2], &f, sizeof f); }

    void grow(int v) {
        if (v <= vars_) return;
        const auto n = static_cast<size_t>(v) + 1;
        watches_.resize(2 * n);
        pairs_.resize(2 * n);
        value_.resize(2 * n, 0);
        preferred_.resize(n, 0);
        saved_.resize(n, -1);
        reason_.resize(n, kNone);
        level_.resize(n, 0);
        seen_.resize(n, 0);
        activity_.resize(n, 0.0);
        heap_place_.resize(n, -1);
        level_mark_.resize(n + 1, 0);
        for (int u = vars_ + 1; u <= v; ++u) heap_insert(u);
        vars_ = v;
    }

    int leave(int result) {
        backtrack(0);
        return result;
    }

    void add_buffer() {
        if (!ok_) return;
        if (level() != 0) backtrack(0);
        for (int l : buffer_) grow(std::abs(l));
        clause_.clear();
        for (int l : buffer_) {
            const Code c = code(l);
            if (value_[c] > 0) return;
            if (value_[c] == 0) clause_.push_back(c);
        }
        std::sort(clause_.begin(), clause_.end());
        clause_.erase(std::unique(clause_.begin(), clause_.end()), clause_.end());
        for (size_t i = 1; i < clause_.size(); ++i)
            if (clause_[i] == (clause_[i - 1] ^ 1u)) return;
        if (clause_.empty()) {
            ok_ = false;
        } else if (clause_.size() == 1) {
            assign(clause_[0], kNone);
        } else {
            attach(store(clause_, 0));
        }
    }

    uint32_t store(const std::vector<Code>& lits, uint32_t quality) {
        const auto c = static_cast<uint32_t>(arena_.size());
        arena_.push_back(static_cast<uint32_t>(lits.size()));
        arena_.push_back(quality);
        arena_.push_back(0);
        arena_.insert(arena_.end(), lits.begin(), lits.end());
        return c;
    }
    void attach(uint32_t c) {
        const Code* l = literals(c);
        auto& lists = size(c) == 2 ? pairs_ : watches_;
        lists[l[0]].push_back({c, l[1]});
        lists[l[1]].push_back({c, l[0]});
    }

    void assign(Code c, uint32_t why) { assign(c, why, level()); }
    void assign(Code c, uint32_t why, uint32_t at) {
        const auto v = static_cast<size_t>(var(c));
        value_[c] = 1;
        value_[c ^ 1u] = -1;
        reason_[v] = why;
        level_[v] = at;
        trail_.push_back(c);
    }

    void backtrack(uint32_t target) {
        if (level() <= target) return;
        const size_t keep = trail_limits_[target];
        kept_.clear();
        for (size_t i = trail_.size(); i-- > keep;) {
            const Code c = trail_[i];
            const int v = var(c);
            if (level_[static_cast<size_t>(v)] <= target) {  // Assigned late, but valid here too.
                kept_.push_back(c);
                continue;
            }
            value_[c] = value_[c ^ 1u] = 0;
            saved_[static_cast<size_t>(v)] = (c & 1u) ? -1 : 1;
            if (heap_place_[static_cast<size_t>(v)] < 0) heap_insert(v);
        }
        trail_.resize(keep);
        trail_limits_.resize(target);
        head_ = std::min(head_, keep);
        trail_.insert(trail_.end(), kept_.rbegin(), kept_.rend());
    }

    // After a short step back the trail may hold literals of lower levels. Finds the highest
    // level in the conflict and goes there. If a single literal has that level, the clause
    // sets it one level lower, and there is nothing to learn (false).
    bool enter_conflict_level(uint32_t conflict) {
        const Code* l = literals(conflict);
        uint32_t top = 0, second = 0, count = 0;
        Code single = 0;
        for (uint32_t i = 0; i < size(conflict); ++i) {
            const uint32_t at = level_[static_cast<size_t>(var(l[i]))];
            if (at > top) {
                second = top;
                top = at;
                count = 1;
                single = l[i];
            } else if (at == top) {
                ++count;
            } else {
                second = std::max(second, at);
            }
        }
        if (top == 0) {
            ok_ = false;
            return false;
        }
        if (count > 1) {
            backtrack(top);
            return true;
        }
        watch_first_and_highest(conflict, single);
        backtrack(top - 1);
        assign(single, conflict, second);
        return false;
    }
    // Makes 'first' and the highest of the other literals the watched ones.
    void watch_first_and_highest(uint32_t c, Code first) {
        Code* l = literals(c);
        const uint32_t n = size(c);
        if (n == 2) return;
        const Code before[2] = {l[0], l[1]};
        for (uint32_t i = 0; i < n; ++i)
            if (l[i] == first) std::swap(l[0], l[i]);
        for (uint32_t i = 2; i < n; ++i)
            if (level_[static_cast<size_t>(var(l[i]))] > level_[static_cast<size_t>(var(l[1]))]) std::swap(l[1], l[i]);
        for (Code old : before)
            if (old != l[0] && old != l[1]) std::erase_if(watches_[old], [&](const Watch& w) { return w.clause == c; });
        for (int k : {0, 1})
            if (l[k] != before[0] && l[k] != before[1]) watches_[l[k]].push_back({c, l[1 - k]});
    }
    std::vector<Code> kept_;

    uint32_t propagate() {
        while (head_ < trail_.size()) {
            const Code lit = trail_[head_++];
            const Code gone = lit ^ 1u;
            const uint32_t gone_at = level_[static_cast<size_t>(var(lit))];
            ++propagations_;
            for (const Watch& w : pairs_[gone]) {
                const int8_t v = value_[w.other];
                if (v < 0) return w.clause;
                if (v == 0) assign(w.other, w.clause, gone_at);
            }
            auto& list = watches_[gone];
            Watch *in = list.data(), *out = in, *const end = in + list.size();
            while (in != end) {
                const Watch w = *in++;
                if (value_[w.other] > 0) {
                    *out++ = w;
                    continue;
                }
                Code* l = literals(w.clause);
                if (l[0] == gone) std::swap(l[0], l[1]);
                const Code first = l[0];
                if (first != w.other && value_[first] > 0) {
                    *out++ = {w.clause, first};
                    continue;
                }
                const uint32_t n = size(w.clause);
                uint32_t k = 2;
                while (k < n && value_[l[k]] < 0) ++k;
                if (k < n) {
                    l[1] = l[k];
                    l[k] = gone;
                    watches_[l[1]].push_back({w.clause, first});
                    continue;
                }
                if (value_[first] == 0 && gone_at < level()) {  // Watch the literal that is undone first.
                    uint32_t high = 1, at = gone_at;
                    for (k = 2; k < n; ++k) {
                        const uint32_t x = level_[static_cast<size_t>(var(l[k]))];
                        if (x > at) at = x, high = k;
                    }
                    if (high != 1) {
                        std::swap(l[1], l[high]);
                        watches_[l[1]].push_back({w.clause, first});
                    } else {
                        *out++ = {w.clause, first};
                    }
                    assign(first, w.clause, at);
                    continue;
                }
                *out++ = {w.clause, first};
                if (value_[first] < 0) {
                    while (in != end) *out++ = *in++;
                    list.resize(static_cast<size_t>(out - list.data()));
                    return w.clause;
                }
                assign(first, w.clause);
            }
            list.resize(static_cast<size_t>(out - list.data()));
        }
        return kNone;
    }

    template <typename Lits>
    uint32_t count_levels(const Lits* l, size_t n) {
        ++mark_;
        uint32_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t& m = level_mark_[level_[static_cast<size_t>(var(l[i]))]];
            if (m != mark_) {
                m = mark_;
                ++count;
            }
        }
        return count;
    }

    void learn_from(uint32_t conflict) {
        clause_.assign(1, 0);
        bumped_again_.clear();
        size_t index = trail_.size();
        int open = 0;
        Code lit = 0;
        uint32_t why = conflict;
        do {
            if (glue(why) != 0) {
                bump_clause(why);
                if (glue(why) > 2) glue(why) = std::max(1u, std::min(glue(why), count_levels(literals(why), size(why))));
            }
            const Code* l = literals(why);
            for (uint32_t i = 0; i < size(why); ++i) {
                const Code q = l[i];
                const auto v = static_cast<size_t>(var(q));
                if (q == lit || seen_[v] || level_[v] == 0) continue;
                seen_[v] = 1;
                bump_variable(static_cast<int>(v));
                if (level_[v] >= level()) {
                    ++open;
                    if (reason_[v] != kNone && glue(reason_[v]) != 0) bumped_again_.push_back(static_cast<int>(v));
                } else {
                    clause_.push_back(q);
                }
            }
            do {
                --index;
            } while (!seen_[static_cast<size_t>(var(trail_[index]))] || level_[static_cast<size_t>(var(trail_[index]))] < level());
            lit = trail_[index];
            why = reason_[static_cast<size_t>(var(lit))];
            seen_[static_cast<size_t>(var(lit))] = 0;
            --open;
        } while (open > 0);
        clause_[0] = lit ^ 1u;

        // Drop literals that the others imply.
        to_clear_ = clause_;
        size_t kept = 1;
        for (size_t i = 1; i < clause_.size(); ++i)
            if (reason_[static_cast<size_t>(var(clause_[i]))] == kNone || !implied(clause_[i])) clause_[kept++] = clause_[i];
        clause_.resize(kept);
        for (Code c : to_clear_) seen_[static_cast<size_t>(var(c))] = 0;
        uint32_t quality = count_levels(clause_.data(), clause_.size());
        if (clause_.size() <= 30 && quality <= 6) shorten_with_pairs(quality);

        // Variables whose reason was a better clause than this one deserve more.
        for (int v : bumped_again_)
            if (glue(reason_[static_cast<size_t>(v)]) < quality) bump_variable(v);

        glue_sum_ += quality;
        recent_glue_.push(quality);
        uint32_t back = 0;
        if (clause_.size() > 1) {
            size_t top = 1;
            for (size_t i = 2; i < clause_.size(); ++i)
                if (level_[static_cast<size_t>(var(clause_[i]))] > level_[static_cast<size_t>(var(clause_[top]))]) top = i;
            std::swap(clause_[1], clause_[top]);
            back = level_[static_cast<size_t>(var(clause_[1]))];
        }
        // Undoing many levels means assigning most of them again. One step back is enough then.
        backtrack(level() - back >= kFarBack ? level() - 1 : back);
        if (clause_.size() == 1) {
            assign(clause_[0], kNone, 0);
        } else {
            const uint32_t c = store(clause_, std::max(1u, quality));
            attach(c);
            if (clause_.size() > 2) learned_.push_back(c);
            bump_clause(c);
            assign(clause_[0], c, back);
        }
        bump_ /= decay_;
        clause_bump_ /= 0.999f;
    }

    // True if the literal follows from other literals of the learned clause.
    bool implied(Code start) {
        stack_.assign(1, start);
        const size_t before = to_clear_.size();
        while (!stack_.empty()) {
            const uint32_t why = reason_[static_cast<size_t>(var(stack_.back()))];
            const auto from = var(stack_.back());
            stack_.pop_back();
            const Code* l = literals(why);
            for (uint32_t i = 0; i < size(why); ++i) {
                const auto v = static_cast<size_t>(var(l[i]));
                if (static_cast<int>(v) == from || seen_[v] || level_[v] == 0) continue;
                if (reason_[v] == kNone || !level_in_clause(level_[v])) {
                    for (size_t j = before; j < to_clear_.size(); ++j) seen_[static_cast<size_t>(var(to_clear_[j]))] = 0;
                    to_clear_.resize(before);
                    return false;
                }
                seen_[v] = 1;
                stack_.push_back(l[i]);
                to_clear_.push_back(l[i]);
            }
        }
        return true;
    }
    // A literal can only be implied if every level it depends on occurs in the clause.
    bool level_in_clause(uint32_t wanted) {
        if (checked_conflict_ != conflicts_) {
            checked_conflict_ = conflicts_;
            ++mark_;
            for (size_t i = 1; i < clause_.size(); ++i) level_mark_[level_[static_cast<size_t>(var(clause_[i]))]] = mark_;
        }
        return level_mark_[wanted] == mark_;
    }
    int64_t checked_conflict_ = -1;

    void shorten_with_pairs(uint32_t& quality) {
        // If the first literal being false makes another one false, that one is not needed.
        for (size_t i = 1; i < clause_.size(); ++i) seen_[static_cast<size_t>(var(clause_[i]))] = static_cast<uint8_t>(2 + (clause_[i] & 1u));
        size_t dropped = 0;
        for (const Watch& w : pairs_[clause_[0]]) {
            const Code other = w.other ^ 1u;
            uint8_t& s = seen_[static_cast<size_t>(var(other))];
            if (s == 2 + (other & 1u)) {
                s = 0;
                ++dropped;
            }
        }
        size_t kept = 1;
        for (size_t i = 1; i < clause_.size(); ++i) {
            uint8_t& s = seen_[static_cast<size_t>(var(clause_[i]))];
            if (s != 0) clause_[kept++] = clause_[i];
            s = 0;
        }
        clause_.resize(kept);
        if (dropped > 0) quality = count_levels(clause_.data(), clause_.size());
    }

    // Forget the worse half of the learned clauses. Runs at level 0 only.
    void reduce() {
        ++reductions_;
        next_reduce_ = conflicts_ + 2000 + 300 * reductions_;
        std::sort(learned_.begin(), learned_.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ga = glue(a), gb = glue(b);
            if ((ga <= 2) != (gb <= 2)) return gb <= 2;
            if (ga != gb && ga > 2) return ga > gb;
            const float x = clause_activity(a), y = clause_activity(b);
            return x != y ? x < y : a < b;
        });
        const size_t half = learned_.size() / 2;
        size_t kept = 0;
        for (size_t i = 0; i < learned_.size(); ++i) {
            const uint32_t c = learned_[i];
            if (i < half && glue(c) > 2) {
                wasted_ += size(c) + kHeader;
                glue(c) |= kDeleted;
            } else {
                learned_[kept++] = c;
            }
        }
        learned_.resize(kept);
        for (auto& list : watches_)
            std::erase_if(list, [&](const Watch& w) { return (arena_[w.clause + 1] & kDeleted) != 0; });
        if (wasted_ > arena_.size() / 4) compact();
    }

    void compact() {
        // Reasons of level 0 are never read, so only the lists refer to clauses.
        for (auto& r : reason_) r = kNone;
        std::vector<uint32_t> fresh;
        fresh.reserve(arena_.size() - wasted_);
        for (uint32_t c = 0; c < arena_.size();) {
            const uint32_t n = size(c) + kHeader;
            if (!(arena_[c + 1] & kDeleted)) {
                const auto to = static_cast<uint32_t>(fresh.size());
                fresh.insert(fresh.end(), arena_.begin() + c, arena_.begin() + c + n);
                arena_[c + 2] = to;  // Leave the new place behind.
            }
            c += n;
        }
        for (auto* lists : {&watches_, &pairs_})
            for (auto& list : *lists)
                for (Watch& w : list) w.clause = arena_[w.clause + 2];
        for (uint32_t& c : learned_) c = arena_[c + 2];
        arena_ = std::move(fresh);
        wasted_ = 0;
    }

    void store_model() {
        model_.assign(static_cast<size_t>(vars_) + 1, -1);
        for (int v = 1; v <= vars_; ++v) model_[static_cast<size_t>(v)] = value_[pos(v)] > 0 ? 1 : -1;
        auto holds = [&](int l) {
            const auto v = static_cast<size_t>(std::abs(l));
            return v < model_.size() ? (model_[v] > 0) == (l > 0) : l < 0;
        };
        for (size_t i = 0; i < undo_.size();) {
            const size_t witness = i;
            while (undo_[i] != 0) ++i;
            bool satisfied = false;
            for (++i; undo_[i] != 0; ++i) satisfied = satisfied || holds(undo_[i]);
            ++i;
            if (satisfied) continue;
            for (size_t j = witness; undo_[j] != 0; ++j) {
                const auto v = static_cast<size_t>(std::abs(undo_[j]));
                if (v >= model_.size()) model_.resize(v + 1, -1);
                model_[v] = undo_[j] > 0 ? 1 : -1;
            }
        }
    }

    void bump_clause(uint32_t c) {
        const float a = clause_activity(c) + clause_bump_;
        set_clause_activity(c, a);
        if (a > 1e20f) {
            for (uint32_t l : learned_) set_clause_activity(l, clause_activity(l) * 1e-20f);
            clause_bump_ *= 1e-20f;
        }
    }
    void bump_variable(int v) {
        double& a = activity_[static_cast<size_t>(v)];
        a += bump_;
        if (a > 1e100) {
            for (double& x : activity_) x *= 1e-100;
            bump_ *= 1e-100;
        }
        if (heap_place_[static_cast<size_t>(v)] >= 0) sift_up(heap_place_[static_cast<size_t>(v)]);
    }

    // Heap of the variables that may still need a decision, highest activity first.
    double score(int v) const { return activity_[static_cast<size_t>(v)]; }
    void place(int v, int at) {
        heap_[static_cast<size_t>(at)] = v;
        heap_place_[static_cast<size_t>(v)] = at;
    }
    void sift_up(int at) {
        const int v = heap_[static_cast<size_t>(at)];
        while (at > 0) {
            const int up = (at - 1) / 2;
            if (score(heap_[static_cast<size_t>(up)]) >= score(v)) break;
            place(heap_[static_cast<size_t>(up)], at);
            at = up;
        }
        place(v, at);
    }
    void sift_down(int at) {
        const int v = heap_[static_cast<size_t>(at)], n = static_cast<int>(heap_.size());
        for (int child = 2 * at + 1; child < n; child = 2 * at + 1) {
            if (child + 1 < n && score(heap_[static_cast<size_t>(child) + 1]) > score(heap_[static_cast<size_t>(child)])) ++child;
            if (score(heap_[static_cast<size_t>(child)]) <= score(v)) break;
            place(heap_[static_cast<size_t>(child)], at);
            at = child;
        }
        place(v, at);
    }
    void heap_insert(int v) {
        heap_.push_back(v);
        heap_place_[static_cast<size_t>(v)] = static_cast<int>(heap_.size()) - 1;
        sift_up(static_cast<int>(heap_.size()) - 1);
    }
    int next_variable() {
        while (!heap_.empty()) {
            const int v = heap_[0], last = heap_.back();
            heap_.pop_back();
            heap_place_[static_cast<size_t>(v)] = -1;
            if (!heap_.empty()) {
                place(last, 0);
                sift_down(0);
            }
            if (value_[pos(v)] == 0) return v;
        }
        return 0;
    }
};

}  // namespace glassmax_v3
