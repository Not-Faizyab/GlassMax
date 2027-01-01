#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "cadical.hpp"
#include "v3_glue_engine.hpp"
#include "wcnf.hpp"

namespace glassmax_v3 {

// Walks down from a known solution in many small steps. Three things work together here, and
// it gets stuck when one is missing:
//  - an engine that stays close to the best solution and restarts rarely (GlueEngine),
//  - a counter in two digits, "how many times P" and "how many more", which is small and
//    leaves the search more room than a counter with one output per unit of cost. With
//    penalties of different weights, a counter with one output for each sum that can occur
//    (Joshi, Martins and Manquinho, CP 2015) is the alternative,
//  - a separate switch for each penalty. The search prefers the switches off, while the
//    variables of the formula keep the values of the best solution.
class StepSearch {
public:
    // Loads the formula and a counter for costs below 'ub'. False if the counter needs more
    // than 'max_clauses' clauses or 'stop' ended the work. With 'by_sums' it gets one output
    // per sum if that is small enough.
    template <typename Stop>
    bool build(const glassmax::WCNF& f, __uint128_t ub, uint64_t max_clauses, Stop&& stop, bool by_sums = false) {
        engine_.reset();
        vars_ = f.orig_vars;
        base_ = f.base_cost;
        unit_ = 0;
        std::vector<size_t> paying;
        for (size_t i = 0; i < f.num_soft(); ++i) {
            if (f.soft_weights[i] == 0) continue;
            unit_ = std::gcd(unit_, f.soft_weights[i]);
            paying.push_back(i);
        }
        if (paying.empty() || ub <= base_) return false;
        const __uint128_t most = (ub - base_ - 1) / unit_;
        if (most >= kMostCost) return false;
        most_ = static_cast<uint64_t>(most);
        std::vector<uint64_t> weights;
        for (size_t i : paying) weights.push_back(std::min<uint64_t>(f.soft_weights[i] / unit_, most_ + 1));

        by_sums_ = by_sums && count_sums(weights, max_clauses) <= max_clauses;
        // The size depends on P. Its best value is near the square root of the largest cost.
        uint64_t fewest = std::numeric_limits<uint64_t>::max();
        for (double factor : {0.5, 0.7, 1.0, 1.4, 2.0}) {
            const auto p = static_cast<uint64_t>(std::max(2.0, std::ceil(factor * std::sqrt(static_cast<double>(most_) + 1.0))));
            const uint64_t clauses = count(weights, p, max_clauses);
            if (clauses < fewest) {
                fewest = clauses;
                digit_ = p;
            }
        }
        if (!by_sums_ && fewest > max_clauses) return false;

        const CaDiCaL::Solver none;
        engine_ = std::make_unique<GlueEngine>(none);
        next_ = vars_;
        counter_clauses_ = 0;
        counter_values_.clear();
        for (size_t i = 0; i < f.num_hard(); ++i) {
            if ((i & 65535) == 0 && stop()) return drop();
            for (auto j = f.hard_offsets[i]; j < f.hard_offsets[i + 1]; ++j) engine_->add(f.hard_lits[j]);
            engine_->add(0);
        }
        switches_.clear();
        std::vector<Sum> sums;
        for (size_t k = 0; k < paying.size(); ++k) {
            const int s = ++next_;
            for (auto j = f.soft_offsets[paying[k]]; j < f.soft_offsets[paying[k] + 1]; ++j) engine_->add(f.soft_lits[j]);
            clause({s});
            switches_.push_back(s);
            if (by_sums_) continue;
            Sum leaf;
            leaf.high.assign(std::min(weights[k] / digit_, high_limit()), s);
            leaf.low.assign(weights[k] % digit_, s);
            sums.push_back(std::move(leaf));
        }
        if (by_sums_ && !add_sums(weights, stop)) return drop();
        while (sums.size() > 1) {
            std::vector<Sum> merged;
            for (size_t i = 0; i + 1 < sums.size(); i += 2) {
                if (stop()) return drop();
                merged.push_back(merge(sums[i], sums[i + 1]));
            }
            if (sums.size() % 2 == 1) merged.push_back(std::move(sums.back()));
            sums = std::move(merged);
        }
        if (!by_sums_) total_ = std::move(sums[0]);
        for (int s : switches_) engine_->prefer(-s);
        limit_ = std::numeric_limits<uint64_t>::max();
        finished_ = false;
        return true;
    }

    // Whether the variables of the counter keep their values from the last solution found here
    // as well. With and without this the search gets stuck in different places.
    bool holds_counter() const { return hold_counter_; }
    void hold_counter(bool on) {
        hold_counter_ = on;
        if (!engine_) return;
        if (on) follow_counter(counter_values_);
        else for (int v = switches_.back() + 1; v <= next_; ++v) engine_->prefer_nothing(v);
    }

    bool ready() const { return engine_ != nullptr && !finished_; }
    // True once the engine found that nothing better exists.
    bool finished() const { return finished_; }
    size_t counter_clauses() const { return counter_clauses_; }
    bool by_sums() const { return by_sums_; }
    int64_t conflicts() const { return engine_ ? engine_->conflicts() : 0; }
    // Effort so far, in the same unit as for the main SAT solver.
    double work() const { return engine_ ? static_cast<double>(engine_->conflicts()) + static_cast<double>(engine_->propagations()) / 250.0 : 0.0; }
    size_t megabytes() const { return engine_ ? engine_->bytes() >> 20 : 0; }
    void release() { drop(); }

    // Searches below the cost of the best solution. Every solution found goes to
    // accept(model), which checks it and returns the cost to beat from then on. If that is
    // not lower than before, the search stops. 'model' and 'ub' are the best solution so far.
    // Returns the number of solutions.
    template <typename Stop, typename Accept>
    uint64_t run(const std::vector<int8_t>& model, __uint128_t ub, Stop&& stop, Accept&& accept) {
        uint64_t found = 0;
        if (!ready()) return found;
        follow(model);
        while (ready() && !stop()) {
            if (ub <= base_ || !tighten(ub)) {
                finished_ = true;
                break;
            }
            const int result = engine_->solve(std::numeric_limits<int64_t>::max() / 4, stop);
            if (result == 20) finished_ = true;
            if (result != 10) break;
            ++found;
            std::vector<int8_t> m = engine_->model(next_);
            follow(m);
            counter_values_ = m;
            if (hold_counter_) follow_counter(m);
            m.resize(static_cast<size_t>(vars_) + 1);
            const __uint128_t next = accept(std::move(m));
            if (next >= ub) break;
            ub = next;
        }
        return found;
    }

private:
    static constexpr __uint128_t kMostCost = static_cast<__uint128_t>(1) << 40;
    // high[k]: at least k+1 times P. low[k]: at least k+1 more, below P. Both may be too
    // high in a solution, never too low.
    struct Sum {
        std::vector<int> high, low;
    };

    std::unique_ptr<GlueEngine> engine_;
    int vars_ = 0, next_ = 0;
    __uint128_t base_ = 0;
    uint64_t unit_ = 0, most_ = 0, digit_ = 2, limit_ = 0;
    std::vector<int> switches_;
    Sum total_;
    bool by_sums_ = false;
    std::vector<std::pair<uint64_t, int>> outputs_;  // sums still allowed, lowest first
    size_t counter_clauses_ = 0;
    bool finished_ = false;
    bool hold_counter_ = false;
    std::vector<int8_t> counter_values_;  // of the last solution, with the formula and the switches

    bool drop() {
        engine_.reset();
        return false;
    }
    uint64_t high_limit() const { return most_ / digit_ + 1; }

    void clause(std::initializer_list<int> lits) {
        for (int l : lits)
            if (l != 0) engine_->add(l);
        engine_->add(0);
        ++counter_clauses_;
    }

    // Follow the values of this solution, but keep the switches off where possible.
    void follow(const std::vector<int8_t>& m) {
        for (int v = 1; v <= vars_; ++v) engine_->prefer(static_cast<size_t>(v) < m.size() && m[static_cast<size_t>(v)] ? v : -v);
    }

    // The same for the variables of the counter. They come after the switches.
    void follow_counter(const std::vector<int8_t>& m) {
        for (int v = switches_.back() + 1; v <= next_ && static_cast<size_t>(v) < m.size(); ++v) engine_->prefer(m[static_cast<size_t>(v)] ? v : -v);
    }

    // Number of clauses for a digit P, or anything above 'enough' if it is more than that.
    uint64_t count(const std::vector<uint64_t>& weights, uint64_t p, uint64_t enough) const {
        const uint64_t top = most_ / p + 1;
        std::vector<std::pair<uint64_t, uint64_t>> sizes;
        for (uint64_t w : weights) sizes.emplace_back(std::min(w / p, top), w % p);
        uint64_t sum = 0;
        while (sizes.size() > 1) {
            size_t to = 0;
            for (size_t i = 0; i < sizes.size(); i += 2) {
                if (i + 1 == sizes.size()) {
                    sizes[to++] = sizes[i];
                    break;
                }
                const auto [ah, al] = sizes[i];
                const auto [bh, bl] = sizes[i + 1];
                const bool carry = al + bl >= p;
                sum += (al + 1) * (bl + 1) + (ah + 1) * (bh + 1) * (carry ? 2 : 1);
                if (sum > enough) return sum;
                sizes[to++] = {std::min(top, ah + bh + (carry ? 1 : 0)), std::min(p - 1, al + bl)};
            }
            sizes.resize(to);
        }
        return sum;
    }

    Sum merge(const Sum& a, const Sum& b) {
        Sum c;
        const size_t p = digit_, al = a.low.size(), bl = b.low.size();
        for (size_t k = 0; k < std::min(p - 1, al + bl); ++k) c.low.push_back(++next_);
        const int carry = al + bl >= p ? ++next_ : 0;
        const size_t high = std::min<size_t>(high_limit(), a.high.size() + b.high.size() + (carry ? 1 : 0));
        for (size_t k = 0; k < high; ++k) c.high.push_back(++next_);
        for (size_t x = 0; x <= al; ++x) {
            for (size_t y = 0; y <= bl; ++y) {
                const size_t t = x + y;
                if (t == 0) continue;
                const int na = x ? -a.low[x - 1] : 0, nb = y ? -b.low[y - 1] : 0;
                if (t < p) clause({na, nb, c.low[t - 1], carry});
                else if (t == p) clause({na, nb, carry});
                else clause({na, nb, c.low[t - p - 1]});
            }
        }
        for (size_t x = 0; x <= a.high.size(); ++x) {
            for (size_t y = 0; y <= b.high.size(); ++y) {
                const size_t t = x + y;
                const int na = x ? -a.high[x - 1] : 0, nb = y ? -b.high[y - 1] : 0;
                if (t > 0) clause({na, nb, c.high[std::min(t, high) - 1]});
                if (carry != 0) clause({na, nb, -carry, c.high[std::min(t + 1, high) - 1]});
            }
        }
        return c;
    }

    // The order in which penalties enter the counter by sums. Equal weights side by side give
    // few different sums.
    static std::vector<size_t> by_weight(const std::vector<uint64_t>& weights) {
        std::vector<size_t> order(weights.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return weights[a] < weights[b]; });
        return order;
    }

    // All sums of one value from each side, or of one side alone, up to the largest cost.
    std::vector<uint64_t> sums_of(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) const {
        std::vector<uint64_t> all(a);
        all.insert(all.end(), b.begin(), b.end());
        for (uint64_t x : a)
            for (uint64_t y : b) {
                if (x + y > most_) break;
                all.push_back(x + y);
            }
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        return all;
    }

    // Number of clauses of the counter by sums, or anything above 'enough' if it is more.
    uint64_t count_sums(const std::vector<uint64_t>& weights, uint64_t enough) const {
        std::vector<std::vector<uint64_t>> nodes;
        for (size_t i : by_weight(weights)) {
            nodes.emplace_back();
            if (weights[i] <= most_) nodes.back().push_back(weights[i]);
        }
        uint64_t sum = 0;
        while (nodes.size() > 1) {
            size_t to = 0;
            for (size_t i = 0; i < nodes.size(); i += 2) {
                if (i + 1 == nodes.size()) {
                    nodes[to++] = std::move(nodes[i]);
                    break;
                }
                sum += nodes[i].size() * nodes[i + 1].size() + nodes[i].size() + nodes[i + 1].size();
                if (sum > enough) return sum;
                nodes[to++] = sums_of(nodes[i], nodes[i + 1]);
            }
            nodes.resize(to);
        }
        return sum;
    }

    template <typename Stop>
    bool add_sums(const std::vector<uint64_t>& weights, Stop&& stop) {
        using Node = std::vector<std::pair<uint64_t, int>>;
        std::vector<Node> nodes;
        for (size_t i : by_weight(weights)) {
            nodes.emplace_back();
            if (weights[i] <= most_) nodes.back().emplace_back(weights[i], switches_[i]);
            else clause({-switches_[i]});  // too expensive
        }
        while (nodes.size() > 1) {
            size_t to = 0;
            for (size_t i = 0; i < nodes.size(); i += 2) {
                if (stop()) return false;
                if (i + 1 == nodes.size()) {
                    nodes[to++] = std::move(nodes[i]);
                    break;
                }
                const Node a = std::move(nodes[i]), b = std::move(nodes[i + 1]);
                std::vector<uint64_t> x, y;
                for (const auto& p : a) x.push_back(p.first);
                for (const auto& p : b) y.push_back(p.first);
                Node c;
                for (uint64_t v : sums_of(x, y)) c.emplace_back(v, ++next_);
                auto output = [&](uint64_t v) {
                    return std::lower_bound(c.begin(), c.end(), v, [](const auto& p, uint64_t w) { return p.first < w; })->second;
                };
                for (const auto& [v, l] : a) clause({-l, output(v)});
                for (const auto& [v, l] : b) clause({-l, output(v)});
                for (const auto& [v, l] : a)
                    for (const auto& [w, m] : b) clause({-l, -m, v + w > most_ ? 0 : output(v + w)});
                nodes[to++] = std::move(c);
            }
            nodes.resize(to);
        }
        outputs_ = std::move(nodes[0]);
        return true;
    }

    // Allow only costs below 'ub' from now on. False if no such cost is left.
    bool tighten(__uint128_t ub) {
        const __uint128_t left = (ub - base_ - 1) / unit_;
        const uint64_t most = left > most_ ? most_ : static_cast<uint64_t>(left);
        if (most >= limit_) return true;
        limit_ = most;
        if (by_sums_) {
            for (; !outputs_.empty() && outputs_.back().first > most; outputs_.pop_back()) clause({-outputs_.back().second});
            return true;
        }
        const uint64_t high = most / digit_, low = most % digit_;
        if (high > total_.high.size()) return true;  // Not even all penalties together cost that much.
        if (high < total_.high.size()) clause({-total_.high[high]});
        if (low < total_.low.size()) clause({high > 0 ? -total_.high[high - 1] : 0, -total_.low[low]});
        return true;
    }
};

}  // namespace glassmax_v3
