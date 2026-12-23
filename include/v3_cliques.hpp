#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

namespace glassmax_v3 {

// Penalty literals of which at most one can be avoided form a clique: all but the
// cheapest must be paid. Splitting the conflict graph into good cliques gives a
// strong bound before any core is found. Greedy choices matter a lot here, so try
// many randomized covers for a short time and keep the best one.
class CliqueCover {
public:
    using Weight = unsigned __int128;
    struct Clique {
        std::vector<int> members;
        Weight weight = 0;
    };

    explicit CliqueCover(std::vector<Weight> weights)
        : n_(static_cast<int>(weights.size())), words_((n_ + 63) / 64), weight_(std::move(weights)),
          adj_(static_cast<size_t>(n_) * static_cast<size_t>(words_), 0) {}

    void add_edge(int a, int b) {
        if (a == b) return;
        row(a)[b >> 6] |= 1ULL << (b & 63);
        row(b)[a >> 6] |= 1ULL << (a & 63);
    }

    template <typename Stop>
    std::vector<Clique> solve(double seconds, Weight enough, uint64_t seed, Stop&& stop) {
        const auto start = std::chrono::steady_clock::now();
        std::mt19937_64 rng(seed);
        std::vector<Clique> best;
        Weight best_gain = 0;
        for (int round = 0;; ++round) {
            Weight gain = 0;
            std::vector<Clique> cover = build(round, rng, gain, stop);
            if (gain > best_gain) {
                best_gain = gain;
                best = std::move(cover);
            }
            if (best_gain >= enough || stop() ||
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds) {
                return best;
            }
        }
    }

private:
    int n_, words_;
    std::vector<Weight> weight_;
    std::vector<uint64_t> adj_;

    uint64_t* row(int v) { return adj_.data() + static_cast<size_t>(v) * static_cast<size_t>(words_); }
    const uint64_t* row(int v) const { return adj_.data() + static_cast<size_t>(v) * static_cast<size_t>(words_); }

    int common(const std::vector<uint64_t>& set, int v) const {
        const uint64_t* r = row(v);
        int count = 0;
        for (int i = 0; i < words_; ++i) count += __builtin_popcountll(set[i] & r[i]);
        return count;
    }

    template <typename Stop>
    std::vector<Clique> build(int round, std::mt19937_64& rng, Weight& gain, Stop&& stop) {
        std::vector<Weight> left = weight_;
        std::vector<uint64_t> live(static_cast<size_t>(words_), 0), cand;
        for (int v = 0; v < n_; ++v) if (left[v] > 0) live[v >> 6] |= 1ULL << (v & 63);
        // Start each clique at the vertex that is hardest to place, with some noise
        // after the first round.
        std::vector<int> order(static_cast<size_t>(n_));
        std::vector<double> key(static_cast<size_t>(n_));
        for (int v = 0; v < n_; ++v) {
            order[v] = v;
            const double noise = round == 0 ? 0.0 : static_cast<double>(rng() % 1000) / 1000.0;
            key[v] = common(live, v) * (1.0 + 0.5 * noise);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : a < b; });

        std::vector<Clique> cover;
        for (size_t at = 0; at < order.size();) {
            const int first = order[at];
            if (left[first] == 0) { ++at; continue; }
            if (stop()) break;
            Clique c;
            c.members.push_back(first);
            cand.assign(row(first), row(first) + words_);
            for (int i = 0; i < words_; ++i) cand[i] &= live[i];
            for (;;) {
                int pick = -1, pick_deg = -1;
                uint64_t tie = 0;
                for (int i = 0; i < words_; ++i) {
                    for (uint64_t bits = cand[i]; bits; bits &= bits - 1) {
                        const int v = i * 64 + __builtin_ctzll(bits);
                        const int deg = common(cand, v);
                        const uint64_t t = rng();
                        if (deg > pick_deg || (deg == pick_deg && t > tie)) { pick = v; pick_deg = deg; tie = t; }
                    }
                }
                if (pick < 0) break;
                c.members.push_back(pick);
                const uint64_t* r = row(pick);
                for (int i = 0; i < words_; ++i) cand[i] &= r[i];
            }
            if (c.members.size() < 2) { ++at; continue; }
            c.weight = left[first];
            for (int v : c.members) c.weight = std::min(c.weight, left[v]);
            for (int v : c.members) {
                left[v] -= c.weight;
                if (left[v] == 0) live[v >> 6] &= ~(1ULL << (v & 63));
            }
            gain += c.weight * static_cast<Weight>(c.members.size() - 1);
            cover.push_back(std::move(c));
        }
        return cover;
    }
};

}  // namespace glassmax_v3
