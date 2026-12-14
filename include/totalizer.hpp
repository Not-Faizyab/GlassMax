#pragma once

#include <algorithm>
#include <vector>
#include "cadical.hpp"

namespace glassmax {

class Totalizer {
public:
    explicit Totalizer(const std::vector<int>& lits) : total_size_(static_cast<int>(lits.size())) {
        if (lits.empty()) return;
        nodes_.reserve(lits.size() * 2);
        root_ = build_tree(lits, 0, total_size_);
    }

    int size() const { return total_size_; }

    bool has_output(int bound_1idx) const {
        if (root_ < 0 || bound_1idx < 1 || bound_1idx > total_size_) return false;
        const Node& r = nodes_[static_cast<size_t>(root_)];
        return bound_1idx <= r.encoded &&
               static_cast<size_t>(bound_1idx - 1) < r.out.size() &&
               r.out[static_cast<size_t>(bound_1idx - 1)] > 0;
    }

    int peek_output(int bound_1idx) const {
        if (!has_output(bound_1idx)) return 0;
        return nodes_[static_cast<size_t>(root_)].out[static_cast<size_t>(bound_1idx - 1)];
    }

    // Lazily encodes sum(lits) >= bound_1idx and returns the corresponding output literal.
    int get_output(CaDiCaL::Solver& solver, int& next_var, int bound_1idx) {
        if (bound_1idx < 1) bound_1idx = 1;
        if (bound_1idx > total_size_) bound_1idx = total_size_;
        ensure(solver, next_var, root_, bound_1idx);
        return nodes_[root_].out[static_cast<size_t>(bound_1idx - 1)];
    }

private:
    struct Node {
        int left = -1;
        int right = -1;
        int size = 0;
        int encoded = 0;
        std::vector<int> out;
    };

    int total_size_ = 0;
    int root_ = -1;
    std::vector<Node> nodes_;

    int build_tree(const std::vector<int>& lits, int l, int r) {
        int id = static_cast<int>(nodes_.size());
        nodes_.push_back(Node{});
        if (r - l == 1) {
            nodes_[id].size = 1;
            nodes_[id].encoded = 1;
            nodes_[id].out.push_back(lits[static_cast<size_t>(l)]);
            return id;
        }
        int mid = l + (r - l) / 2;
        int lid = build_tree(lits, l, mid);
        int rid = build_tree(lits, mid, r);
        nodes_[id].left = lid;
        nodes_[id].right = rid;
        nodes_[id].size = r - l;
        return id;
    }

    void ensure(CaDiCaL::Solver& solver, int& next_var, int uid, int target) {
        Node& u = nodes_[static_cast<size_t>(uid)];
        if (u.encoded >= target) return;

        int lid = u.left;
        int rid = u.right;
        int lsize = nodes_[static_cast<size_t>(lid)].size;
        int rsize = nodes_[static_cast<size_t>(rid)].size;

        ensure(solver, next_var, lid, std::min(lsize, target));
        ensure(solver, next_var, rid, std::min(rsize, target));

        while (static_cast<int>(u.out.size()) < target) {
            u.out.push_back(next_var++);
        }

        const auto& lout = nodes_[static_cast<size_t>(lid)].out;
        const auto& rout = nodes_[static_cast<size_t>(rid)].out;

        for (int s = u.encoded + 1; s <= target; ++s) {
            int out_s = u.out[static_cast<size_t>(s - 1)];
            if (s >= 2) {
                solver.add(-out_s);
                solver.add(u.out[static_cast<size_t>(s - 2)]);
                solver.add(0);
            }
            int i_min = std::max(0, s - rsize);
            int i_max = std::min(s, lsize);
            for (int i = i_min; i <= i_max; ++i) {
                int j = s - i;
                if (i > 0) solver.add(-lout[static_cast<size_t>(i - 1)]);
                if (j > 0) solver.add(-rout[static_cast<size_t>(j - 1)]);
                solver.add(out_s);
                solver.add(0);
            }
        }
        u.encoded = target;
    }
};

}  // namespace glassmax
