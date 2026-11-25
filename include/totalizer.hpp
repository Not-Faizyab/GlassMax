#pragma once

#include <algorithm>
#include <memory>
#include <vector>

#include "cadical.hpp"

namespace glassmax {

struct TotNode {
    std::unique_ptr<TotNode> left;
    std::unique_ptr<TotNode> right;
    std::vector<int> out;
    int size = 0;
    int encoded_ub = 0;

    void ensure_bound(CaDiCaL::Solver& solver, int& next_var, int target_ub) {
        int cap = std::min(target_ub, size);
        if (cap <= encoded_ub) return;

        left->ensure_bound(solver, next_var, cap);
        right->ensure_bound(solver, next_var, cap);

        for (int k = encoded_ub + 1; k <= cap; ++k) {
            int v = next_var++;
            out.push_back(v);
            if (k >= 2) {
                solver.add(-out[k - 1]);
                solver.add(out[k - 2]);
                solver.add(0);
            }
        }

        int nl = std::min(left->size, cap);
        int nr = std::min(right->size, cap);

        for (int i = 0; i <= nl; ++i) {
            for (int j = 0; j <= nr; ++j) {
                int s = i + j;
                if (s <= encoded_ub || s > cap) continue;
                if (i == 0) {
                    solver.add(-right->out[j - 1]);
                    solver.add(out[s - 1]);
                    solver.add(0);
                } else if (j == 0) {
                    solver.add(-left->out[i - 1]);
                    solver.add(out[s - 1]);
                    solver.add(0);
                } else {
                    solver.add(-left->out[i - 1]);
                    solver.add(-right->out[j - 1]);
                    solver.add(out[s - 1]);
                    solver.add(0);
                }
            }
        }

        encoded_ub = cap;
    }
};

struct Totalizer {
    std::unique_ptr<TotNode> root;

    static std::unique_ptr<TotNode> build_node(const std::vector<int>& lits, size_t lo, size_t hi) {
        auto node = std::make_unique<TotNode>();
        if (hi - lo == 1) {
            node->out.push_back(lits[lo]);
            node->size = 1;
            node->encoded_ub = 1;
            return node;
        }
        size_t mid = lo + (hi - lo) / 2;
        node->left = build_node(lits, lo, mid);
        node->right = build_node(lits, mid, hi);
        node->size = node->left->size + node->right->size;
        node->encoded_ub = 0;
        return node;
    }

    explicit Totalizer(const std::vector<int>& core_lits) {
        root = build_node(core_lits, 0, core_lits.size());
    }

    int size() const { return root->size; }

    int get_output(CaDiCaL::Solver& solver, int& next_var, int bound_1idx) {
        root->ensure_bound(solver, next_var, bound_1idx);
        return root->out[bound_1idx - 1];
    }
};

}  // namespace glassmax
