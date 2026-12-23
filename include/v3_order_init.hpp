#pragma once

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "wcnf.hpp"

namespace glassmax_v3 {

// Encodings usually number the inputs first and derived variables later. Fixing
// variables in that order and propagating every consequence then rebuilds a
// consistent assignment that violates few clauses. Clauses that end up falsified
// are left behind, so without hard clauses the result is always feasible.
class OrderPropagation {
public:
    explicit OrderPropagation(const glassmax::WCNF& w) : w_(w), n_(w.orig_vars), clauses_(w.num_soft()) {
        first_.assign(2 * static_cast<size_t>(n_) + 3, 0);
        for (int lit : w.soft_lits) ++first_[slot(lit) + 1];
        for (size_t i = 1; i < first_.size(); ++i) first_[i] += first_[i - 1];
        occ_.resize(w.soft_lits.size());
        std::vector<uint64_t> at(first_.begin(), first_.end() - 1);
        for (size_t c = 0; c < clauses_; ++c) {
            for (uint64_t i = w.soft_offsets[c]; i < w.soft_offsets[c + 1]; ++i) {
                occ_[at[slot(w.soft_lits[i])]++] = static_cast<uint32_t>(c);
            }
        }
    }

    // Unit clauses go first: they fix the observed values, and propagation from both
    // ends leaves far fewer conflicts. Returns values indexed by variable, or an
    // empty vector when stopped.
    template <typename Stop>
    std::vector<int8_t> build(bool ascending, int8_t phase, Stop&& stop) {
        std::vector<int8_t> value(static_cast<size_t>(n_) + 1, -1);
        std::vector<uint8_t> satisfied(clauses_, 0);
        std::vector<uint32_t> open(clauses_);
        std::vector<int> queue;
        queue.reserve(static_cast<size_t>(n_));
        for (size_t c = 0; c < clauses_; ++c) {
            open[c] = static_cast<uint32_t>(w_.soft_offsets[c + 1] - w_.soft_offsets[c]);
            if (open[c] == 1) queue.push_back(w_.soft_lits[w_.soft_offsets[c]]);
        }
        size_t head = 0;
        for (int step = 0; step <= n_; ++step) {
            for (; head < queue.size(); ++head) {
                if ((head & 4095U) == 0 && stop()) return {};
                const int lit = queue[head];
                if (value[std::abs(lit)] != -1) continue;
                value[std::abs(lit)] = lit > 0 ? 1 : 0;
                for (uint64_t i = first_[slot(lit)]; i < first_[slot(lit) + 1]; ++i) satisfied[occ_[i]] = 1;
                for (uint64_t i = first_[slot(-lit)]; i < first_[slot(-lit) + 1]; ++i) {
                    const uint32_t c = occ_[i];
                    if (--open[c] != 1 || satisfied[c]) continue;
                    for (uint64_t j = w_.soft_offsets[c]; j < w_.soft_offsets[c + 1]; ++j) {
                        if (value[std::abs(w_.soft_lits[j])] == -1) { queue.push_back(w_.soft_lits[j]); break; }
                    }
                }
            }
            if (step == n_) break;
            const int v = ascending ? step + 1 : n_ - step;
            if (value[v] == -1) queue.push_back(phase ? v : -v);
        }
        value[0] = 0;
        return value;
    }

private:
    const glassmax::WCNF& w_;
    int n_;
    size_t clauses_;
    std::vector<uint64_t> first_;
    std::vector<uint32_t> occ_;

    size_t slot(int lit) const { return lit > 0 ? static_cast<size_t>(lit) : static_cast<size_t>(n_ - lit); }
};

}  // namespace glassmax_v3
