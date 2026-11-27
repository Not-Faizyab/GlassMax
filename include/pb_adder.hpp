#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "cadical.hpp"

namespace glassmax {

class PBAdder {
public:
    PBAdder(CaDiCaL::Solver& solver, int& next_var,
            const std::vector<std::pair<int, uint64_t>>& terms) {
        if (terms.empty()) return;

        std::vector<std::vector<int>> buckets(64);
        int max_bit = 0;
        for (const auto& [lit, w] : terms) {
            if (w == 0) continue;
            for (int b = 0; b < 64; ++b) {
                if ((w >> b) & 1ULL) {
                    buckets[b].push_back(lit);
                    if (b > max_bit) max_bit = b;
                }
            }
        }

        for (int b = 0; b <= max_bit || (b < 64 && !buckets[b].empty()); ++b) {
            size_t idx = 0;
            while (buckets[b].size() - idx >= 3) {
                int x = buckets[b][idx++];
                int y = buckets[b][idx++];
                int z = buckets[b][idx++];
                int s = next_var++;
                int c = next_var++;
                emit_full_adder(solver, x, y, z, s, c);
                buckets[b].push_back(s);
                if (b + 1 < 64) buckets[b + 1].push_back(c);
            }
            if (buckets[b].size() - idx == 2) {
                int x = buckets[b][idx++];
                int y = buckets[b][idx++];
                int s = next_var++;
                int c = next_var++;
                emit_half_adder(solver, x, y, s, c);
                buckets[b].push_back(s);
                if (b + 1 < 64) buckets[b + 1].push_back(c);
            }
            if (buckets[b].size() - idx == 1) {
                sum_bits_.push_back(buckets[b][idx]);
            } else {
                sum_bits_.push_back(0);
            }
        }
        while (!sum_bits_.empty() && sum_bits_.back() == 0) {
            sum_bits_.pop_back();
        }
    }

    bool build_leq_clauses(uint64_t K, std::vector<std::vector<int>>& out_clauses) const {
        out_clauses.clear();
        int B = static_cast<int>(sum_bits_.size());
        if (B == 0) return true;
        if (B < 64 && K >= ((1ULL << B) - 1ULL)) return true;

        std::vector<int> prefix_ones;
        prefix_ones.reserve(static_cast<size_t>(B));

        for (int k = B - 1; k >= 0; --k) {
            int bit_lit = sum_bits_[static_cast<size_t>(k)];
            bool k_one = ((K >> k) & 1ULL) != 0;
            if (k_one) {
                if (bit_lit != 0) {
                    prefix_ones.push_back(bit_lit);
                } else {
                    break;
                }
            } else {
                if (bit_lit != 0) {
                    std::vector<int> cl;
                    cl.reserve(prefix_ones.size() + 1);
                    for (int p : prefix_ones) cl.push_back(-p);
                    cl.push_back(-bit_lit);
                    out_clauses.push_back(std::move(cl));
                }
            }
        }
        return true;
    }

    void add_permanent_leq(CaDiCaL::Solver& solver, uint64_t K) const {
        std::vector<std::vector<int>> cls;
        build_leq_clauses(K, cls);
        for (const auto& cl : cls) {
            for (int l : cl) solver.add(l);
            solver.add(0);
        }
    }

private:
    std::vector<int> sum_bits_;

    static void emit_half_adder(CaDiCaL::Solver& solver, int x, int y, int s, int c) {
        solver.clause(-x, -y, -s);
        solver.clause(x, y, -s);
        solver.clause(-x, y, s);
        solver.clause(x, -y, s);

        solver.clause(-x, -y, c);
        solver.clause(x, -c);
        solver.clause(y, -c);
    }

    static void emit_full_adder(CaDiCaL::Solver& solver, int x, int y, int z, int s, int c) {
        solver.clause(-x, -y, -z, s);
        solver.clause(-x, y, z, s);
        solver.clause(x, -y, z, s);
        solver.clause(x, y, -z, s);

        solver.clause(x, y, z, -s);
        solver.clause(x, -y, -z, -s);
        solver.clause(-x, y, -z, -s);
        solver.clause(-x, -y, z, -s);

        solver.clause(-x, -y, c);
        solver.clause(-x, -z, c);
        solver.clause(-y, -z, c);
        solver.clause(x, y, -c);
        solver.clause(x, z, -c);
        solver.clause(y, z, -c);
    }
};

}  // namespace glassmax
