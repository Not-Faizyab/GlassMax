#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "wcnf.hpp"

namespace glassmax_v3 {

// Local search for formulas without hard clauses, where every assignment is a solution.
// Tabu search on the true cost: 'delta[v]' is what flipping v changes. Good solutions are
// kept in a small pool. A new start either keeps what two of them agree on and picks the
// other variables at random, or changes a random part of one of them.
class SoftOnlySearch {
public:
    static constexpr int kMaxVars = 20000;
    static constexpr size_t kMaxLits = 20000000;

    explicit SoftOnlySearch(uint64_t seed) : rng_(seed) {}

    bool ready() const { return ready_; }
    uint64_t rounds() const { return rounds_; }

    // Returns false if the formula has hard clauses or is too large for this search.
    bool build(const glassmax::WCNF& f) {
        n_ = f.orig_vars;
        const size_t m = f.num_soft();
        if (f.num_hard() != 0 || n_ < 2 || n_ > kMaxVars || m == 0 || f.soft_lits.size() > kMaxLits) return false;
        __uint128_t total = 0;
        for (size_t c = 0; c < m; ++c) total += f.soft_weights[c];
        if (total > static_cast<__uint128_t>(std::numeric_limits<int64_t>::max() / 4)) return false;

        begin_.assign(1, 0);
        std::vector<int> clause;
        for (size_t c = 0; c < m; ++c) {
            clause.assign(f.soft_lits.begin() + static_cast<std::ptrdiff_t>(f.soft_offsets[c]),
                          f.soft_lits.begin() + static_cast<std::ptrdiff_t>(f.soft_offsets[c + 1]));
            std::sort(clause.begin(), clause.end());
            clause.erase(std::unique(clause.begin(), clause.end()), clause.end());
            const bool always_true = std::any_of(clause.begin(), clause.end(), [&](int l) {
                return l > 0 && std::binary_search(clause.begin(), clause.end(), -l);
            });
            if (clause.empty() || always_true) continue;  // Its cost never changes.
            lits_.insert(lits_.end(), clause.begin(), clause.end());
            begin_.push_back(static_cast<uint32_t>(lits_.size()));
            weight_.push_back(static_cast<int64_t>(f.soft_weights[c]));
        }
        const size_t kept = weight_.size();
        if (kept == 0) return false;
        occ_begin_.assign(2 * static_cast<size_t>(n_) + 3, 0);
        for (int l : lits_) ++occ_begin_[slot(l) + 1];
        for (size_t i = 1; i < occ_begin_.size(); ++i) occ_begin_[i] += occ_begin_[i - 1];
        occ_.resize(lits_.size());
        std::vector<uint32_t> fill(occ_begin_.begin(), occ_begin_.end() - 1);
        for (uint32_t c = 0; c < kept; ++c)
            for (uint32_t i = begin_[c]; i < begin_[c + 1]; ++i) occ_[fill[slot(lits_[i])]++] = c;
        true_count_.resize(kept);
        true_xor_.resize(kept);
        ready_ = true;
        return true;
    }

    // Searches for up to 'seconds' and hands every new best solution to 'coord'.
    template <typename CoordT, typename StopFn>
    uint64_t run(CoordT& coord, double seconds, StopFn&& stop) {
        const auto start = std::chrono::steady_clock::now();
        auto out_of_time = [&]() {
            return stop() || std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= seconds;
        };
        const uint64_t flips_before = flips_;
        if (coord.has_model && coord.best_model.size() > static_cast<size_t>(n_) && (rounds_ == 0 || coord.ub < known_ub_)) {
            add_to_pool(evaluated(coord.best_model));
        }
        while (!out_of_time() && !coord.optimal_by_bounds()) {
            ++rounds_;
            Solution next = tabu(new_start(), out_of_time);
            if (next.cost < best_found_) {
                best_found_ = next.cost;
                coord.try_model(next.value);
            }
            add_to_pool(std::move(next));
        }
        if (coord.has_model) known_ub_ = coord.ub;
        return flips_ - flips_before;
    }

private:
    struct Solution {
        std::vector<int8_t> value;  // Indexed by variable, 1 for true.
        int64_t cost = 0;
    };
    static constexpr size_t kPoolSize = 10, kStaleRounds = 150;

    // A set of small integers with constant-time changes and random access.
    struct IndexSet {
        std::vector<uint32_t> items, place;  // 'place' is the position plus one, or zero.
        void reset(size_t universe) { items.clear(); place.assign(universe, 0); }
        void insert(uint32_t x) {
            if (place[x]) return;
            items.push_back(x);
            place[x] = static_cast<uint32_t>(items.size());
        }
        void erase(uint32_t x) {
            if (!place[x]) return;
            items[place[x] - 1] = items.back();
            place[items.back()] = place[x];
            items.pop_back();
            place[x] = 0;
        }
    };

    int n_ = 0;
    bool ready_ = false;
    uint64_t flips_ = 0, rounds_ = 0;
    std::mt19937_64 rng_;
    std::vector<uint32_t> begin_, occ_begin_, occ_;
    std::vector<int> lits_;
    std::vector<int64_t> weight_, delta_, tabu_until_;
    std::vector<uint32_t> true_count_, true_xor_;
    std::vector<int8_t> value_;
    IndexSet improving_, violated_;  // Variables with a negative delta, clauses that cost something.
    int64_t cost_ = 0, best_found_ = std::numeric_limits<int64_t>::max();
    __uint128_t known_ub_ = 0;  // The caller's cost when the last call ended.
    std::vector<Solution> pool_;
    struct RuleRecord {
        double average = 0.0;
        uint64_t rounds = 0;
    } rules_[2];  // Focused moves, full scans.

    static size_t slot(int lit) { return 2 * static_cast<size_t>(std::abs(lit)) + (lit < 0); }
    int64_t best_cost() const {
        int64_t best = std::numeric_limits<int64_t>::max();
        for (const auto& s : pool_) best = std::min(best, s.cost);
        return best;
    }
    std::vector<int8_t> random_value() {
        std::vector<int8_t> v(static_cast<size_t>(n_) + 1, 0);
        for (int i = 1; i <= n_; ++i) v[static_cast<size_t>(i)] = static_cast<int8_t>(rng_() & 1);
        return v;
    }

    void load(const std::vector<int8_t>& value) {
        value_ = value;
        cost_ = 0;
        delta_.assign(static_cast<size_t>(n_) + 1, 0);
        improving_.reset(static_cast<size_t>(n_) + 1);
        violated_.reset(weight_.size());
        for (size_t c = 0; c < weight_.size(); ++c) {
            true_count_[c] = true_xor_[c] = 0;
            for (uint32_t i = begin_[c]; i < begin_[c + 1]; ++i) {
                const int v = std::abs(lits_[i]);
                if ((lits_[i] > 0) == (value_[static_cast<size_t>(v)] != 0)) {
                    ++true_count_[c];
                    true_xor_[c] ^= static_cast<uint32_t>(v);
                }
            }
            if (true_count_[c] == 0) {
                cost_ += weight_[c];
                violated_.insert(static_cast<uint32_t>(c));
                add_to_all(c, -weight_[c]);
            } else if (true_count_[c] == 1) {
                change_delta(true_xor_[c], weight_[c]);
            }
        }
    }
    void change_delta(size_t v, int64_t change) {
        const bool was = delta_[v] < 0;
        delta_[v] += change;
        const bool is = delta_[v] < 0;
        if (was != is) is ? improving_.insert(static_cast<uint32_t>(v)) : improving_.erase(static_cast<uint32_t>(v));
    }
    void add_to_all(size_t c, int64_t change) {
        for (uint32_t i = begin_[c]; i < begin_[c + 1]; ++i) change_delta(static_cast<size_t>(std::abs(lits_[i])), change);
    }
    void flip(int v) {
        const int was_true = value_[static_cast<size_t>(v)] ? v : -v;
        for (uint32_t i = occ_begin_[slot(was_true)]; i < occ_begin_[slot(was_true) + 1]; ++i) {
            const uint32_t c = occ_[i];
            true_xor_[c] ^= static_cast<uint32_t>(v);
            if (--true_count_[c] == 0) {
                change_delta(static_cast<size_t>(v), -weight_[c]);
                add_to_all(c, -weight_[c]);
                violated_.insert(c);
                cost_ += weight_[c];
            } else if (true_count_[c] == 1) {
                change_delta(true_xor_[c], weight_[c]);
            }
        }
        for (uint32_t i = occ_begin_[slot(-was_true)]; i < occ_begin_[slot(-was_true) + 1]; ++i) {
            const uint32_t c = occ_[i];
            if (++true_count_[c] == 1) {
                add_to_all(c, weight_[c]);
                change_delta(static_cast<size_t>(v), weight_[c]);
                violated_.erase(c);
                cost_ -= weight_[c];
            } else if (true_count_[c] == 2) {
                change_delta(true_xor_[c], -weight_[c]);
            }
            true_xor_[c] ^= static_cast<uint32_t>(v);
        }
        value_[static_cast<size_t>(v)] ^= 1;
        ++flips_;
    }

    Solution evaluated(const std::vector<int8_t>& model) {
        Solution s;
        s.value.assign(model.begin(), model.begin() + n_ + 1);
        for (auto& x : s.value) x = x != 0;
        s.value[0] = 0;
        load(s.value);
        s.cost = cost_;
        return s;
    }

    std::vector<int8_t> new_start() {
        if (rounds_ <= 1 && !pool_.empty()) return pool_[0].value;
        if (pool_.size() < 2 || (pool_.size() < kPoolSize && (rng_() & 1))) return random_value();
        const size_t a = rng_() % pool_.size();
        std::vector<int8_t> child = pool_[a].value;
        if (rng_() & 1) {
            const size_t b = (a + 1 + rng_() % (pool_.size() - 1)) % pool_.size();
            for (size_t v = 1; v < child.size(); ++v)
                if (child[v] != pool_[b].value[v]) child[v] = static_cast<int8_t>(rng_() & 1);
        } else {
            const size_t changes = 2 + rng_() % (child.size() / 3 + 1);
            for (size_t i = 0; i < changes; ++i) child[1 + rng_() % static_cast<size_t>(n_)] ^= 1;
        }
        return child;
    }

    // The best move overall, or 0 if every move is tabu.
    int best_of_all(int64_t step, int64_t best) {
        int64_t best_delta = std::numeric_limits<int64_t>::max();
        int pick = 0;
        uint64_t ties = 0;
        for (int v = 1; v <= n_; ++v) consider(v, step, best, best_delta, pick, ties);
        return pick;
    }
    // Cheap on large formulas: a good improving move, or the best way to satisfy some violated clause.
    int focused(int64_t step, int64_t best) {
        int64_t best_delta = std::numeric_limits<int64_t>::max();
        int pick = 0;
        uint64_t ties = 0;
        const auto& good = improving_.items;
        const size_t samples = std::min<size_t>(good.size(), 50);
        for (size_t i = 0; i < samples; ++i)
            consider(static_cast<int>(samples == good.size() ? good[i] : good[rng_() % good.size()]), step, best, best_delta, pick, ties);
        if (pick != 0 || violated_.items.empty()) return pick;
        const uint32_t c = violated_.items[rng_() % violated_.items.size()];
        for (uint32_t i = begin_[c]; i < begin_[c + 1]; ++i) consider(std::abs(lits_[i]), step, best, best_delta, pick, ties);
        return pick != 0 ? pick : std::abs(lits_[begin_[c] + rng_() % (begin_[c + 1] - begin_[c])]);
    }
    void consider(int v, int64_t step, int64_t best, int64_t& best_delta, int& pick, uint64_t& ties) {
        const int64_t d = delta_[static_cast<size_t>(v)];
        if (d > best_delta) return;
        if (tabu_until_[static_cast<size_t>(v)] > step && cost_ + d >= best) return;
        if (d < best_delta) {
            best_delta = d;
            pick = v;
            ties = 1;
        } else if (rng_() % ++ties == 0) {
            pick = v;
        }
    }

    template <typename StopFn>
    Solution tabu(const std::vector<int8_t>& from, StopFn&& out_of_time) {
        load(from);
        tabu_until_.assign(static_cast<size_t>(n_) + 1, 0);
        Solution best{value_, cost_};
        // No single setting suits every formula, so each round draws its own.
        const bool full = pick_full_scan();
        const int64_t patience = (std::max<int64_t>(2000, 5 * static_cast<int64_t>(n_)) << (rng_() % 3)) * (full ? 1 : 10);
        const int64_t tenure = std::min<int64_t>((full ? n_ / 100 : 0) + 1 + static_cast<int64_t>(rng_() % 15), n_ / 4);
        for (int64_t step = 1, last = 0; step - last < patience; ++step) {
            if ((step & 255) == 0 && out_of_time()) break;
            const int pick = full ? best_of_all(step, best.cost) : focused(step, best.cost);
            if (pick == 0) continue;
            flip(pick);
            tabu_until_[static_cast<size_t>(pick)] = step + 1 + tenure + static_cast<int64_t>(rng_() % 10);
            if (cost_ < best.cost) {
                best.cost = cost_;
                best.value = value_;
                last = step;
            }
        }
        RuleRecord& record = rules_[full];
        const double cost = static_cast<double>(best.cost);
        record.average = record.rounds == 0 ? cost : 0.9 * record.average + 0.1 * cost;
        ++record.rounds;
        return best;
    }

    // Which way of choosing moves works depends on the formula. Try both a few times,
    // then mostly use the one whose rounds end at a lower cost.
    bool pick_full_scan() {
        if (rules_[0].rounds < 4 || rules_[1].rounds < 4) return rules_[1].rounds <= rules_[0].rounds;
        const bool better = rules_[1].average <= rules_[0].average;
        return rng_() % 8 == 0 ? !better : better;
    }

    // Solutions in the pool differ from each other. If its best one has not improved for
    // many rounds, the search starts over with an empty pool. The caller has the solution.
    void add_to_pool(Solution s) {
        if (pool_.empty() || s.cost < best_cost()) {
            stale_rounds_ = 0;
        } else if (++stale_rounds_ > kStaleRounds) {
            stale_rounds_ = 0;
            pool_.clear();
            return;
        }
        for (const auto& p : pool_)
            if (p.cost == s.cost && p.value == s.value) return;
        if (pool_.size() < kPoolSize) {
            pool_.push_back(std::move(s));
            return;
        }
        auto worst = std::max_element(pool_.begin(), pool_.end(), by_cost);
        if (s.cost <= worst->cost) *worst = std::move(s);
    }
    static bool by_cost(const Solution& a, const Solution& b) { return a.cost < b.cost; }
    size_t stale_rounds_ = 0;
};

}  // namespace glassmax_v3
