#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"

namespace glassmax_v3 {

// Local search on the clauses that are left after simplification. Most variables of a
// circuit-like encoding only repeat what others say, and moves on them are wasted. Here they
// are gone, and the SAT solver that removed them fills in their values afterwards.
//
// Hard clauses gain weight whenever the search is stuck, and all penalties gain weight
// together (one common factor) whenever it is stuck at a cost that is not a new best. After a
// long time without success the search restarts, in turn from its best solution and from a
// fresh assignment that meets as many goals as unit propagation allows.
class ReducedSearch {
public:
    using Cost = __uint128_t;

    struct Settings {
        double random_pick = 0.079;  // chance to take any improving variable
        double random_walk = 0.087;  // chance to take any variable of a violated clause
        int samples = 96;            // improving variables compared otherwise
        double hard_step = 1.0;
        uint64_t patience = 3000000;  // moves without success before a restart
        // A walk that took long to its best solution may also go on for this many times as long.
        double persistence = 0.0;
        bool growing_patience = false;  // twice as long after both kinds of restart have failed
        double shake = 0.02;           // variables changed when restarting from the best solution
        bool fresh_starts = true;
    } settings;

    bool ready() const { return ready_; }
    // Moves it may take until a walk returns to a solution for the first time.
    uint64_t warm_up() const { return 4 * static_cast<uint64_t>(n_) + soft_.size(); }
    bool warming_up() const { return step_ - walk_start_ < warm_up() && walk_start_ >= last_success_; }
    uint64_t moves() const { return step_; }
    uint64_t rounds() const { return rounds_; }
    uint64_t rejected() const { return rejected_; }
    size_t num_clauses() const { return hard_.size(); }
    int num_vars() const { return n_; }

    // Takes the remaining clauses of `solver`, which must stay alive. A penalty (w, b) costs w
    // when literal b is true. Penalties above `last_original` stand for a clause of their own.
    template <typename StopFn>
    bool load(CaDiCaL::Solver& solver, const std::vector<std::pair<Cost, int>>& penalties,
              int last_original, size_t max_literals, StopFn&& stop) {
        ready_ = false;
        solver_ = &solver;
        last_original_ = last_original;
        struct Reader : CaDiCaL::ClauseIterator {
            std::vector<int> lits;
            std::vector<uint32_t> ends{0};
            size_t limit;
            bool clause(const std::vector<int>& c) override {
                lits.insert(lits.end(), c.begin(), c.end());
                ends.push_back(static_cast<uint32_t>(lits.size()));
                return lits.size() <= limit;
            }
        } in;
        in.limit = std::min<size_t>(max_literals, 1u << 31);
        if (!solver.traverse_clauses(in) || stop()) return false;

        size_t top = static_cast<size_t>(last_original);
        for (int l : in.lits) top = std::max(top, static_cast<size_t>(std::abs(l)));
        for (const auto& p : penalties) top = std::max(top, static_cast<size_t>(std::abs(p.second)));
        std::vector<int8_t> fixed(top + 1, 0);
        std::vector<uint32_t> uses(top + 1, 0), last_use(top + 1, 0);
        const size_t m = in.ends.size() - 1;
        for (size_t i = 0; i < m; ++i) {
            if (in.ends[i + 1] - in.ends[i] == 1) {
                const int l = in.lits[in.ends[i]];
                fixed[std::abs(l)] = l > 0 ? 1 : -1;
            }
            for (uint32_t k = in.ends[i]; k < in.ends[i + 1]; ++k) {
                const int v = std::abs(in.lits[k]);
                uses[v] += in.lits[k] > 0 ? 1 : 2;  // one positive use only: exactly 1
                last_use[v] = static_cast<uint32_t>(i);
            }
        }

        // Penalties first: one that stands for a clause of its own becomes that clause again.
        std::vector<uint8_t> taken(m, 0);
        std::vector<int> soft_lits;
        std::vector<uint32_t> soft_ends{0};
        std::vector<uint64_t> weights;
        Cost total = 0;
        for (const auto& [w, b] : penalties) {
            const int v = std::abs(b);
            if (fixed[v]) continue;  // the same for every solution
            if (b > last_original && uses[v] == 1 && !taken[last_use[v]]) {
                const uint32_t i = last_use[v];
                taken[i] = 1;
                for (uint32_t k = in.ends[i]; k < in.ends[i + 1]; ++k)
                    if (in.lits[k] != b) soft_lits.push_back(in.lits[k]);
            } else {
                soft_lits.push_back(-b);
            }
            if (soft_lits.size() == soft_ends.back()) continue;
            soft_ends.push_back(static_cast<uint32_t>(soft_lits.size()));
            total += w;
            if (total >> 62) return false;
            weights.push_back(static_cast<uint64_t>(w));
        }
        if (weights.empty()) return false;

        // Number the variables that are left.
        std::vector<int> number(top + 1, 0);
        outer_.assign(1, 0);
        auto inner = [&](int l) {
            int& x = number[std::abs(l)];
            if (!x) {
                x = static_cast<int>(outer_.size());
                outer_.push_back(std::abs(l));
            }
            return 2 * x + (l < 0);
        };
        hard_lits_.clear();
        hard_ends_.assign(1, 0);
        for (size_t i = 0; i < m; ++i) {
            if (taken[i] || in.ends[i + 1] - in.ends[i] == 1) continue;
            for (uint32_t k = in.ends[i]; k < in.ends[i + 1]; ++k) hard_lits_.push_back(inner(in.lits[k]));
            hard_ends_.push_back(static_cast<uint32_t>(hard_lits_.size()));
        }
        soft_ends_ = std::move(soft_ends);
        soft_lits_.clear();
        for (int l : soft_lits) soft_lits_.push_back(inner(l));
        n_ = static_cast<int>(outer_.size()) - 1;
        weights_ = std::move(weights);
        const double mean = static_cast<double>(total) / static_cast<double>(weights_.size());
        weighted_ = false;
        share_.resize(weights_.size());
        for (size_t i = 0; i < weights_.size(); ++i) {
            weighted_ |= weights_[i] != weights_[0];
            share_[i] = static_cast<double>(weights_[i]) / mean;
        }
        hard_.assign(hard_ends_.size() - 1, {});
        index_pairs();
        index(hard_lits_, hard_ends_, hard_first_, hard_uses_, true);
        index(soft_lits_, soft_ends_, soft_first_, soft_uses_, false);
        soft_.assign(soft_ends_.size() - 1, {});
        vars_.assign(static_cast<size_t>(n_) + 1, {});
        hard_place_.assign(hard_.size(), -1);
        soft_place_.assign(soft_.size(), -1);
        have_start_ = false;
        ready_ = true;
        return true;
    }

    void release() { *this = ReducedSearch(rng_()); }

    explicit ReducedSearch(uint64_t seed) : rng_(seed) {}

    // Searches for `seconds` or `max_moves`, and ends early after `quiet` seconds without a
    // new best. Continues where the last call stopped unless a better solution was found
    // elsewhere. Returns the number of moves.
    template <typename CoordT, typename SatLitFn, typename StopFn>
    uint64_t run(CoordT& coord, double seconds, double quiet, uint64_t max_moves, SatLitFn&& avoided, StopFn&& stop) {
        if (!ready_ || !coord.has_model) return 0;
        const auto begin = std::chrono::steady_clock::now();
        auto now = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
        if (!have_start_ || coord.ub < known_) start_from(coord, avoided);
        const uint64_t first = step_;
        double last_gain = 0.0, last_publish = 0.0;
        bool unpublished = false;
        for (uint32_t tick = 1; hard_violated_.size() + soft_violated_.size() > 0; ++tick) {
            if ((tick & 127) == 0) {
                const double t = now();
                if (t > seconds || t - last_gain > quiet || step_ - first >= max_moves || stop()) break;
                if (unpublished && t - last_publish > 1.0) {
                    publish(coord);
                    unpublished = false;
                    last_publish = t;
                    if (!ready_) return step_ - first;
                }
            }
            if (step_ - last_success_ > patience()) restart();
            const int v = choose();
            if (!v) continue;
            flip(v);
            if (hard_violated_.empty() && cost_ < best_) {
                keep_best();
                last_success_ = step_;
                last_gain = now();
                unpublished = true;
            }
        }
        if (unpublished) publish(coord);
        return step_ - first;
    }

private:
    struct Clause {
        int32_t count = 0;   // true literals
        int32_t parity = 0;  // XOR of their variables: the variable itself if there is one
        float weight = 1;
    };
    // Most hard clauses have two literals. They are kept in the lists of both literals, where
    // nothing but the other literal is needed, and `Clause` holds their places in these lists.
    struct Pair {
        int32_t other;
        float weight;
    };
    struct alignas(32) Var {
        double hard = 0, soft = 0;  // change of satisfied weight when flipped
        uint64_t last = 0;          // move that flipped it
        int32_t place = -1;         // position among the improving variables
        int32_t value = 0;
    };

    void index_pairs() {
        pair_first_.assign(2 * static_cast<size_t>(n_) + 3, 0);
        const uint32_t m = static_cast<uint32_t>(hard_ends_.size() - 1);
        auto is_pair = [&](uint32_t i) { return hard_ends_[i + 1] - hard_ends_[i] == 2; };
        for (uint32_t i = 0; i < m; ++i)
            if (is_pair(i))
                for (int j : {0, 1}) ++pair_first_[static_cast<size_t>(hard_lits_[hard_ends_[i] + j]) + 1];
        for (size_t i = 1; i < pair_first_.size(); ++i) pair_first_[i] += pair_first_[i - 1];
        pair_.resize(pair_first_.back());
        pair_clause_.resize(pair_first_.back());
        auto next = pair_first_;
        for (uint32_t i = 0; i < m; ++i) {
            if (!is_pair(i)) continue;
            const int a = hard_lits_[hard_ends_[i]], b = hard_lits_[hard_ends_[i] + 1];
            const uint32_t x = next[a]++, y = next[b]++;
            pair_[x] = {b, 1};
            pair_[y] = {a, 1};
            pair_clause_[x] = pair_clause_[y] = i;
            hard_[i].count = static_cast<int32_t>(x);
            hard_[i].parity = static_cast<int32_t>(y);
        }
    }

    void index(const std::vector<int>& lits, const std::vector<uint32_t>& ends, std::vector<uint32_t>& first,
               std::vector<uint32_t>& uses, bool skip_pairs) {
        first.assign(2 * static_cast<size_t>(n_) + 3, 0);
        auto skip = [&](uint32_t i) { return skip_pairs && ends[i + 1] - ends[i] == 2; };
        for (uint32_t i = 0; i + 1 < ends.size(); ++i)
            for (uint32_t k = ends[i]; k < ends[i + 1] && !skip(i); ++k) ++first[static_cast<size_t>(lits[k]) + 1];
        for (size_t i = 1; i < first.size(); ++i) first[i] += first[i - 1];
        uses.resize(first.back());
        auto next = first;
        for (uint32_t i = 0; i + 1 < ends.size(); ++i)
            if (!skip(i)) for (uint32_t k = ends[i]; k < ends[i + 1]; ++k) uses[next[static_cast<size_t>(lits[k])]++] = i;
    }

    uint64_t patience() const {
        const uint64_t least = settings.patience << std::min(settings.growing_patience ? failures_ / 2 : 0, 10);
        return std::max(least, static_cast<uint64_t>(settings.persistence * static_cast<double>(last_success_ - walk_start_)));
    }

    double chance() { return static_cast<double>(rng_() >> 11) * 0x1p-53; }
    // Uniform enough for this purpose and much cheaper than a division.
    size_t below(size_t n) { return static_cast<size_t>((static_cast<__uint128_t>(rng_()) * n) >> 64); }

    double score(int v) const { return vars_[v].hard + factor_ * vars_[v].soft; }

    void refresh(int v) {
        Var& x = vars_[v];
        if (x.hard + factor_ * x.soft > 1e-9) {
            if (x.place < 0) {
                x.place = static_cast<int32_t>(improving_.size());
                improving_.push_back(v);
            }
        } else if (x.place >= 0) {
            const int w = improving_.back();
            improving_[static_cast<size_t>(x.place)] = w;
            vars_[w].place = x.place;
            improving_.pop_back();
            x.place = -1;
        }
    }

    bool better(int a, int b) const {
        const double x = score(a), y = score(b);
        return x > y || (x == y && vars_[a].last < vars_[b].last);
    }

    static void add(std::vector<uint32_t>& list, std::vector<int32_t>& place, uint32_t i) {
        place[i] = static_cast<int32_t>(list.size());
        list.push_back(i);
    }
    static void remove(std::vector<uint32_t>& list, std::vector<int32_t>& place, uint32_t i) {
        const uint32_t j = list.back();
        list[static_cast<size_t>(place[i])] = j;
        place[j] = place[i];
        list.pop_back();
        place[i] = -1;
    }

    // Whether an assignment is a solution, and its cost.
    bool check(const std::vector<int8_t>& x, uint64_t& cost) const {
        auto met = [&](const std::vector<int>& lits, uint32_t k, uint32_t e) {
            for (; k < e; ++k)
                if (x[static_cast<size_t>(lits[k] >> 1)] != (lits[k] & 1)) return true;
            return false;
        };
        for (size_t i = 0; i < hard_.size(); ++i)
            if (!met(hard_lits_, hard_ends_[i], hard_ends_[i + 1])) return false;
        cost = 0;
        for (size_t i = 0; i < soft_.size(); ++i)
            if (!met(soft_lits_, soft_ends_[i], soft_ends_[i + 1])) cost += weights_[i];
        return true;
    }

    // Sets all counters for an assignment. Weights are kept or start again.
    void begin_from(const std::vector<int8_t>& values, bool fresh_weights) {
        if (fresh_weights) {
            factor_ = weighted_ ? 0.0 : 1.0;
            for (auto& c : hard_) c.weight = 1;
            for (auto& p : pair_) p.weight = 1;
        }
        for (int v = 1; v <= n_; ++v) {
            Var& x = vars_[v];
            x.hard = x.soft = 0;
            x.place = -1;
            x.value = values[v];
            if (fresh_weights) x.last = 0;
        }
        improving_.clear();
        hard_violated_.clear();
        soft_violated_.clear();
        cost_ = 0;
        count<false>();
        count<true>();
        for (int v = 1; v <= n_; ++v) refresh(v);
        log_.clear();
        log_full_ = true;
        walk_start_ = step_;
    }

    template <bool Soft>
    void count() {
        auto& clauses = Soft ? soft_ : hard_;
        const auto& lits = Soft ? soft_lits_ : hard_lits_;
        const auto& ends = Soft ? soft_ends_ : hard_ends_;
        for (uint32_t i = 0; i < clauses.size(); ++i) {
            int32_t c = 0, x = 0;
            for (uint32_t k = ends[i]; k < ends[i + 1]; ++k)
                if (vars_[lits[k] >> 1].value != (lits[k] & 1)) {
                    ++c;
                    x ^= lits[k] >> 1;
                }
            if (Soft || ends[i + 1] - ends[i] != 2) {
                clauses[i].count = c;
                clauses[i].parity = x;
            }
            const double w = Soft ? share_[i] : clauses[i].weight;
            if (c == 0) {
                for (uint32_t k = ends[i]; k < ends[i + 1]; ++k)
                    (Soft ? vars_[lits[k] >> 1].soft : vars_[lits[k] >> 1].hard) += w;
                if (Soft) {
                    add(soft_violated_, soft_place_, i);
                    cost_ += weights_[i];
                } else {
                    add(hard_violated_, hard_place_, i);
                }
            } else if (c == 1) {
                (Soft ? vars_[x].soft : vars_[x].hard) -= w;
            }
        }
    }

    template <bool Soft>
    void update(int v, int now_true, int now_false) {
        auto& clauses = Soft ? soft_ : hard_;
        const auto& lits = Soft ? soft_lits_ : hard_lits_;
        const auto& ends = Soft ? soft_ends_ : hard_ends_;
        const auto& first = Soft ? soft_first_ : hard_first_;
        const auto& uses = Soft ? soft_uses_ : hard_uses_;
        auto& violated = Soft ? soft_violated_ : hard_violated_;
        auto& place = Soft ? soft_place_ : hard_place_;
        auto part = [&](int u) -> double& { return Soft ? vars_[u].soft : vars_[u].hard; };
        for (uint32_t k = first[now_true], e = first[now_true + 1]; k < e; ++k) {
            if (k + 8 < e) __builtin_prefetch(&clauses[uses[k + 8]], 1);
            const uint32_t i = uses[k];
            Clause& c = clauses[i];
            c.parity ^= v;
            const int before = c.count++;
            if (before > 1) continue;
            const double w = Soft ? share_[i] : c.weight;
            if (before == 0) {
                remove(violated, place, i);
                if (Soft) cost_ -= weights_[i];
                for (uint32_t j = ends[i]; j < ends[i + 1]; ++j) {
                    const int u = lits[j] >> 1;
                    part(u) -= w;
                    if (u != v) refresh(u);
                }
                part(v) -= w;
            } else {
                const int u = c.parity ^ v;
                part(u) += w;
                refresh(u);
            }
        }
        for (uint32_t k = first[now_false], e = first[now_false + 1]; k < e; ++k) {
            if (k + 8 < e) __builtin_prefetch(&clauses[uses[k + 8]], 1);
            const uint32_t i = uses[k];
            Clause& c = clauses[i];
            c.parity ^= v;
            const int after = --c.count;
            if (after > 1) continue;
            const double w = Soft ? share_[i] : c.weight;
            if (after == 0) {
                add(violated, place, i);
                if (Soft) cost_ += weights_[i];
                for (uint32_t j = ends[i]; j < ends[i + 1]; ++j) {
                    const int u = lits[j] >> 1;
                    part(u) += w;
                    if (u != v) refresh(u);
                }
                part(v) += w;
            } else {
                const int u = c.parity;
                part(u) -= w;
                refresh(u);
            }
        }
    }

    void update_pairs(int v, int now_true, int now_false) {
        double change = 0;
        for (uint32_t k = pair_first_[now_true], e = pair_first_[now_true + 1]; k < e; ++k) {
            if (k + 8 < e) __builtin_prefetch(&vars_[pair_[k + 8].other >> 1], 1);
            const auto [o, w] = pair_[k];
            Var& y = vars_[o >> 1];
            if (y.value != (o & 1)) {
                y.hard += w;
            } else {
                remove(hard_violated_, hard_place_, pair_clause_[k]);
                y.hard -= w;
                change -= 2 * static_cast<double>(w);
            }
            refresh(o >> 1);
        }
        for (uint32_t k = pair_first_[now_false], e = pair_first_[now_false + 1]; k < e; ++k) {
            if (k + 8 < e) __builtin_prefetch(&vars_[pair_[k + 8].other >> 1], 1);
            const auto [o, w] = pair_[k];
            Var& y = vars_[o >> 1];
            if (y.value != (o & 1)) {
                y.hard -= w;
            } else {
                add(hard_violated_, hard_place_, pair_clause_[k]);
                y.hard += w;
                change += 2 * static_cast<double>(w);
            }
            refresh(o >> 1);
        }
        vars_[v].hard += change;
    }

    void flip(int v) {
        Var& x = vars_[v];
        x.value ^= 1;
        const int now_true = 2 * v + (x.value == 0), now_false = now_true ^ 1;
        update_pairs(v, now_true, now_false);
        update<false>(v, now_true, now_false);
        update<true>(v, now_true, now_false);
        refresh(v);
        x.last = ++step_;
        if (!log_full_) {
            log_.push_back(v);
            log_full_ = log_.size() > static_cast<size_t>(n_) / 4 + 16;
        }
    }

    // The next variable to flip, or 0 if there is none this time.
    int choose() {
        if (!improving_.empty()) {
            const size_t g = improving_.size();
            if (chance() < settings.random_pick) return improving_[below(g)];
            const bool all = g <= static_cast<size_t>(settings.samples);
            const size_t tries = all ? g : static_cast<size_t>(settings.samples);
            int v = improving_[all ? 0 : below(g)];
            for (size_t i = 1; i < tries; ++i) {
                const int u = improving_[all ? i : below(g)];
                if (better(u, v)) v = u;
            }
            return v;
        }
        const float h = static_cast<float>(settings.hard_step);
        for (uint32_t i : hard_violated_) {
            Clause& c = hard_[i];
            c.weight += h;
            if (hard_ends_[i + 1] - hard_ends_[i] == 2) pair_[c.count].weight = pair_[c.parity].weight = c.weight;
            for (uint32_t k = hard_ends_[i]; k < hard_ends_[i + 1]; ++k) {
                const int u = hard_lits_[k] >> 1;
                vars_[u].hard += h;
                refresh(u);
            }
        }
        if (cost_ >= best_) {
            factor_ += 1.0;
            for (uint32_t i : soft_violated_)
                for (uint32_t k = soft_ends_[i]; k < soft_ends_[i + 1]; ++k) refresh(soft_lits_[k] >> 1);
        }
        const bool hard = !hard_violated_.empty();
        const auto& list = hard ? hard_violated_ : soft_violated_;
        const auto& ends = hard ? hard_ends_ : soft_ends_;
        const auto& lits = hard ? hard_lits_ : soft_lits_;
        const uint32_t i = list[below(list.size())], b = ends[i], e = ends[i + 1];
        if (b == e) return 0;
        if (chance() < settings.random_walk) return lits[b + below(e - b)] >> 1;
        int v = lits[b] >> 1;
        for (uint32_t k = b + 1; k < e; ++k)
            if (better(lits[k] >> 1, v)) v = lits[k] >> 1;
        return v;
    }

    void keep_best() {
        best_ = cost_;
        if (log_full_) {
            best_values_.resize(static_cast<size_t>(n_) + 1);
            for (int v = 1; v <= n_; ++v) best_values_[v] = static_cast<int8_t>(vars_[v].value);
        } else {
            for (int v : log_) best_values_[v] = static_cast<int8_t>(vars_[v].value);
        }
        log_.clear();
        log_full_ = false;
    }

    template <typename CoordT, typename SatLitFn>
    void start_from(CoordT& coord, SatLitFn&& avoided) {
        std::vector<int8_t> x(static_cast<size_t>(n_) + 1, 0);
        for (int v = 1; v <= n_; ++v) {
            const int o = outer_[v];
            x[v] = o <= last_original_ ? coord.best_model[o] == 1 : !avoided(o, coord.best_model);
        }
        // On a large formula the way to the first solution is long. A walk that is still on
        // it goes on, and only has to beat a better one now.
        if (have_start_ && warming_up()) {
            uint64_t cost = 0;
            if (check(x, cost)) {
                best_ = cost;
                best_values_ = std::move(x);
                log_full_ = true;
                round_best_ = best_;
                known_ = coord.ub;
                return;
            }
        }
        begin_from(x, true);
        known_ = coord.ub;
        best_ = ~static_cast<uint64_t>(0);
        if (hard_violated_.empty()) {
            keep_best();
        } else {  // cannot happen with clauses that follow from the original ones
            best_values_ = x;
        }
        round_best_ = best_;
        last_success_ = step_;
        have_start_ = true;
        failures_ = 0;
    }

    template <typename CoordT>
    void publish(CoordT& coord) {
        std::vector<int8_t> values;
        values.assign(static_cast<size_t>(std::max(outer_.empty() ? 0 : *std::max_element(outer_.begin(), outer_.end()), last_original_)) + 1, 0);
        for (int v = 1; v <= n_; ++v) values[outer_[v]] = best_values_[v];
        CaDiCaL::GlassBox::extend_solution(*solver_, values);
        values.resize(static_cast<size_t>(last_original_) + 1);
        const Cost before = coord.ub;
        coord.try_model(std::move(values));
        known_ = coord.ub;
        if (coord.ub >= before && ++rejected_ > 3) ready_ = false;
    }

    void restart() {
        const bool success = best_ < round_best_;
        round_best_ = best_;
        ++rounds_;
        last_success_ = step_;
        failures_ = success ? 0 : failures_ + 1;
        if (settings.fresh_starts && (failures_ & 1)) {
            begin_from(fresh_start(), true);
            return;
        }
        std::vector<int8_t> x = best_values_;
        if (!success)
            for (int v = 1; v <= n_; ++v)
                if (chance() < settings.shake) x[v] ^= 1;
        begin_from(x, true);
    }

    // Meets the penalties' goals in random order (heavy ones first if weights differ) and
    // propagates after each. Conflicts are ignored; the search repairs them.
    std::vector<int8_t> fresh_start() {
        const size_t nh = hard_.size(), ns = soft_.size();
        std::vector<int8_t> x(static_cast<size_t>(n_) + 1, -1);
        std::vector<uint32_t> hard_free(nh), soft_free(ns);
        std::vector<int> hard_left(nh, 0), soft_left(ns, 0);
        std::vector<uint8_t> hard_done(nh, 0), soft_done(ns, 0);
        std::vector<int> forced;
        std::vector<uint32_t> goals;
        for (uint32_t i = 0; i < nh; ++i) {
            hard_free[i] = hard_ends_[i + 1] - hard_ends_[i];
            for (uint32_t k = hard_ends_[i]; k < hard_ends_[i + 1]; ++k) hard_left[i] ^= hard_lits_[k];
            if (hard_free[i] == 1) forced.push_back(hard_left[i]);
        }
        for (uint32_t i = 0; i < ns; ++i) {
            soft_free[i] = soft_ends_[i + 1] - soft_ends_[i];
            for (uint32_t k = soft_ends_[i]; k < soft_ends_[i + 1]; ++k) soft_left[i] ^= soft_lits_[k];
            if (soft_free[i] == 1) goals.push_back(i);
        }
        auto set = [&](int l) {
            const int v = l >> 1;
            if (x[v] >= 0) return;
            x[v] = !(l & 1);
            for (uint32_t k = pair_first_[l]; k < pair_first_[l + 1]; ++k) hard_done[pair_clause_[k]] = 1;
            for (uint32_t k = hard_first_[l]; k < hard_first_[l + 1]; ++k) hard_done[hard_uses_[k]] = 1;
            for (uint32_t k = soft_first_[l]; k < soft_first_[l + 1]; ++k) soft_done[soft_uses_[k]] = 1;
            const int m = l ^ 1;
            for (uint32_t k = pair_first_[m]; k < pair_first_[m + 1]; ++k)
                if (!hard_done[pair_clause_[k]]) forced.push_back(pair_[k].other);
            for (uint32_t k = hard_first_[m]; k < hard_first_[m + 1]; ++k) {
                const uint32_t i = hard_uses_[k];
                hard_left[i] ^= m;
                if (--hard_free[i] == 1 && !hard_done[i]) forced.push_back(hard_left[i]);
            }
            for (uint32_t k = soft_first_[m]; k < soft_first_[m + 1]; ++k) {
                const uint32_t i = soft_uses_[k];
                soft_left[i] ^= m;
                if (--soft_free[i] == 1 && !soft_done[i]) goals.push_back(i);
            }
        };
        std::vector<int> order(static_cast<size_t>(n_));
        for (int v = 0; v < n_; ++v) order[v] = v + 1;
        std::shuffle(order.begin(), order.end(), rng_);
        for (size_t next = 0;;) {
            if (!forced.empty()) {
                std::swap(forced[below(forced.size())], forced.back());
                const int l = forced.back();
                forced.pop_back();
                set(l);
            } else if (!goals.empty()) {
                size_t j = below(goals.size());
                for (int t = 0; weighted_ && t < 14; ++t) {
                    const size_t g = below(goals.size());
                    if (weights_[goals[g]] > weights_[goals[j]]) j = g;
                }
                const uint32_t i = goals[j];
                goals[j] = goals.back();
                goals.pop_back();
                if (!soft_done[i] && soft_free[i] == 1) set(soft_left[i]);
            } else {
                while (next < order.size() && x[order[next]] >= 0) ++next;
                if (next == order.size()) break;
                set(2 * order[next] + static_cast<int>(rng_() & 1));
            }
        }
        x[0] = 0;
        return x;
    }

    std::mt19937_64 rng_;
    CaDiCaL::Solver* solver_ = nullptr;
    int last_original_ = 0;
    int n_ = 0;
    bool ready_ = false, weighted_ = false, have_start_ = false, log_full_ = true;
    std::vector<int> outer_;  // variable numbers in the SAT solver
    std::vector<int> hard_lits_, soft_lits_;  // literals as 2v, or 2v + 1 if negated
    std::vector<uint32_t> hard_ends_, soft_ends_, hard_first_, soft_first_, hard_uses_, soft_uses_;
    std::vector<Clause> hard_, soft_;
    std::vector<Pair> pair_;
    std::vector<uint32_t> pair_first_, pair_clause_;
    std::vector<int32_t> hard_place_, soft_place_;
    std::vector<uint32_t> hard_violated_, soft_violated_;
    std::vector<uint64_t> weights_;
    std::vector<double> share_;  // weight relative to the mean
    std::vector<Var> vars_;
    std::vector<int> improving_, log_;
    std::vector<int8_t> best_values_;
    double factor_ = 1.0;  // common factor of all penalties
    uint64_t cost_ = 0, best_ = 0, round_best_ = 0;
    uint64_t step_ = 0, walk_start_ = 0, last_success_ = 0, rounds_ = 0, rejected_ = 0;
    int failures_ = 0;
    Cost known_ = 0;
};

}  // namespace glassmax_v3
