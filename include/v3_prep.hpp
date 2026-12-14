#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "wcnf.hpp"

namespace glassmax_v3 {

struct PrepStats {
    size_t units_propagated = 0;
    size_t hard_dropped = 0;
    size_t hard_deduped = 0;
    size_t soft_sat_dropped = 0;
    size_t soft_ssr_lits = 0;
    size_t soft_merged = 0;
    size_t unit_pairs_canceled = 0;
    __uint128_t base_cost_gain = 0;
};

inline uint64_t pack_lit_pair(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

struct VecIntHash {
    size_t operator()(const std::vector<int>& v) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(v.size());
        for (int x : v) {
            uint64_t k = static_cast<uint32_t>(x);
            k ^= k >> 16;
            k *= 0x45d9f3bULL;
            h ^= k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

// Strictly equivalence-preserving WCNF preprocessing:
// Every assignment feasible on orig_wcnf has the EXACT same feasibility and cost on prep_wcnf!
template <typename StopFn>
PrepStats preprocess_wcnf(glassmax::WCNF& wcnf, StopFn&& stop_fn) {
    PrepStats st;
    if (wcnf.unsat_hard || wcnf.orig_vars <= 0) return st;

    const int n = wcnf.orig_vars;
    const __uint128_t base0 = wcnf.base_cost;

    // ------------------------------------------------------------------------
    // Pass 1: Exact Hard Unit Propagation to Fixpoint
    // ------------------------------------------------------------------------
    std::vector<int8_t> assign(static_cast<size_t>(n) + 1, 0);
    std::vector<int> unit_q;
    size_t nh = wcnf.num_hard();

    auto enqueue_unit = [&](int lit) -> bool {
        int v = std::abs(lit);
        if (v <= 0 || v > n) return true;
        int8_t sgn = (lit > 0) ? 1 : -1;
        if (assign[v] == -sgn) {
            wcnf.unsat_hard = true;
            return false;
        }
        if (assign[v] == 0) {
            assign[v] = sgn;
            unit_q.push_back(lit);
        }
        return true;
    };

    for (size_t i = 0; i < nh; ++i) {
        uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
        if (end == beg) { wcnf.unsat_hard = true; return st; }
        if (end - beg == 1) {
            if (!enqueue_unit(wcnf.hard_lits[beg])) return st;
        }
    }

    if (!unit_q.empty() && !stop_fn()) {
        const __uint128_t hl128 = static_cast<__uint128_t>(wcnf.hard_lits.size());
        const __uint128_t nh128 = static_cast<__uint128_t>(nh);
        const __uint128_t n128 = static_cast<__uint128_t>(std::max(0, n));
        const __uint128_t est_occ_bytes = 48ULL * n128 + 64ULL + 4ULL * hl128 + 5ULL * nh128;
        const __uint128_t est_occ_mb128 = ((est_occ_bytes + ((1ULL << 20) - 1ULL)) >> 20) + 16ULL;
        const size_t est_occ_mb = (est_occ_mb128 > static_cast<__uint128_t>(std::numeric_limits<size_t>::max()))
                                      ? std::numeric_limits<size_t>::max()
                                      : static_cast<size_t>(est_occ_mb128);
        if (wcnf.hard_lits.size() <= 25000000ULL &&
            nh <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) &&
            glassmax::rss_budget_ok(est_occ_mb)) {
            // Fast O(touched) occurrence-list UP to exact fixpoint
            std::vector<uint64_t> occ_cnt(static_cast<size_t>(n) * 2ULL + 2ULL, 0);
            auto lidx = [](int l) -> size_t {
                int64_t v = (l > 0) ? (2LL * static_cast<int64_t>(l))
                                    : (2LL * static_cast<int64_t>(-l) + 1LL);
                return static_cast<size_t>(v);
            };
            std::vector<uint32_t> rem_len(nh, 0);
            std::vector<uint8_t> cl_sat(nh, 0);
            for (size_t i = 0; i < nh; ++i) {
                uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
                rem_len[i] = static_cast<uint32_t>(end - beg);
                if (rem_len[i] <= 1) continue;
                for (uint64_t idx = beg; idx < end; ++idx) {
                    int l = wcnf.hard_lits[idx];
                    if (std::abs(l) <= n) ++occ_cnt[lidx(l)];
                }
            }
            std::vector<uint64_t> occ_off(occ_cnt.size() + 1, 0);
            for (size_t i = 0; i < occ_cnt.size(); ++i) occ_off[i + 1] = occ_off[i] + occ_cnt[i];
            std::vector<uint32_t> occ_cl(static_cast<size_t>(occ_off.back()), 0);
            std::vector<uint64_t> fill = occ_off;
            for (size_t i = 0; i < nh; ++i) {
                uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
                if (end - beg <= 1) continue;
                for (uint64_t idx = beg; idx < end; ++idx) {
                    int l = wcnf.hard_lits[idx];
                    if (std::abs(l) <= n) occ_cl[fill[lidx(l)]++] = static_cast<uint32_t>(i);
                }
            }

            for (size_t qh = 0; qh < unit_q.size(); ++qh) {
                if ((qh & 1023U) == 0 && stop_fn()) break;
                int u = unit_q[qh];
                // Mark clauses containing +u as satisfied
                size_t pi = lidx(u);
                for (uint64_t k = occ_off[pi]; k < occ_off[pi + 1]; ++k) {
                    cl_sat[occ_cl[k]] = 1;
                }
                // Shorten clauses containing -u
                size_t ni = lidx(-u);
                for (uint64_t k = occ_off[ni]; k < occ_off[ni + 1]; ++k) {
                    uint32_t ci = occ_cl[k];
                    if (cl_sat[ci]) continue;
                    if (rem_len[ci] > 0) --rem_len[ci];
                    if (rem_len[ci] == 0) {
                        wcnf.unsat_hard = true;
                        return st;
                    }
                    if (rem_len[ci] == 1) {
                        int sole = 0;
                        uint64_t beg = wcnf.hard_offsets[ci], end = wcnf.hard_offsets[ci + 1];
                        for (uint64_t idx = beg; idx < end; ++idx) {
                            int l = wcnf.hard_lits[idx];
                            int v = std::abs(l);
                            int8_t av = assign[v];
                            if (av == 0) { sole = l; break; }
                            if ((l > 0 && av == 1) || (l < 0 && av == -1)) { cl_sat[ci] = 1; sole = 0; break; }
                        }
                        if (!cl_sat[ci]) {
                            if (sole == 0) { wcnf.unsat_hard = true; return st; }
                            if (!enqueue_unit(sole)) return st;
                        }
                    }
                }
            }
        } else {
            // Memory-safe linear UP passes for >25M-lit formulas
            for (int pass = 0; pass < 3 && !stop_fn(); ++pass) {
                size_t prev_q = unit_q.size();
                for (size_t i = 0; i < nh; ++i) {
                    if ((i & 8191U) == 0 && stop_fn()) break;
                    uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
                    int unass_cnt = 0, sole = 0;
                    bool sat = false;
                    for (uint64_t idx = beg; idx < end; ++idx) {
                        int l = wcnf.hard_lits[idx];
                        int8_t av = assign[std::abs(l)];
                        if (av == 0) { sole = l; ++unass_cnt; }
                        else if ((l > 0 && av == 1) || (l < 0 && av == -1)) { sat = true; break; }
                    }
                    if (sat) continue;
                    if (unass_cnt == 0) { wcnf.unsat_hard = true; return st; }
                    if (unass_cnt == 1 && !enqueue_unit(sole)) return st;
                }
                if (unit_q.size() == prev_q) break;
            }
        }
    }

    st.units_propagated = unit_q.size();

    // Rebuild simplified hard & soft clauses if any units were propagated
    if (!unit_q.empty() && !stop_fn()) {
        std::vector<int32_t> new_hlits;
        std::vector<uint64_t> new_hoff;
        new_hlits.reserve(wcnf.hard_lits.size());
        new_hoff.reserve(nh + unit_q.size() + 1);
        new_hoff.push_back(0);

        // Emit forced unit clauses first so every downstream solver enforces them at Level 0!
        for (int u : unit_q) {
            new_hlits.push_back(u);
            new_hoff.push_back(static_cast<uint64_t>(new_hlits.size()));
        }

        std::vector<int> tmp;
        tmp.reserve(64);
        for (size_t i = 0; i < nh; ++i) {
            uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            bool sat = false;
            tmp.clear();
            for (uint64_t idx = beg; idx < end; ++idx) {
                int l = wcnf.hard_lits[idx];
                int8_t av = assign[std::abs(l)];
                if (av == 0) {
                    tmp.push_back(l);
                } else if ((l > 0 && av == 1) || (l < 0 && av == -1)) {
                    sat = true;
                    break;
                }
            }
            if (sat) { ++st.hard_dropped; continue; }
            if (tmp.empty()) { wcnf.unsat_hard = true; return st; }
            new_hlits.insert(new_hlits.end(), tmp.begin(), tmp.end());
            new_hoff.push_back(static_cast<uint64_t>(new_hlits.size()));
        }
        wcnf.hard_lits.swap(new_hlits);
        wcnf.hard_offsets.swap(new_hoff);
        nh = wcnf.num_hard();

        // Simplify soft clauses under forced units
        const size_t ns = wcnf.num_soft();
        std::vector<int32_t> new_slits;
        std::vector<uint64_t> new_soff;
        std::vector<uint64_t> new_sw;
        new_slits.reserve(wcnf.soft_lits.size());
        new_soff.reserve(ns + 1);
        new_sw.reserve(ns);
        new_soff.push_back(0);
        for (size_t si = 0; si < ns; ++si) {
            uint64_t beg = wcnf.soft_offsets[si], end = wcnf.soft_offsets[si + 1];
            uint64_t w = wcnf.soft_weights[si];
            bool sat = false;
            tmp.clear();
            for (uint64_t idx = beg; idx < end; ++idx) {
                int l = wcnf.soft_lits[idx];
                int8_t av = assign[std::abs(l)];
                if (av == 0) {
                    tmp.push_back(l);
                } else if ((l > 0 && av == 1) || (l < 0 && av == -1)) {
                    sat = true;
                    break;
                }
            }
            if (sat) {
                ++st.soft_sat_dropped;
                continue;
            }
            if (tmp.empty()) {
                wcnf.base_cost += w;
                continue;
            }
            new_slits.insert(new_slits.end(), tmp.begin(), tmp.end());
            new_soff.push_back(static_cast<uint64_t>(new_slits.size()));
            new_sw.push_back(w);
        }
        wcnf.soft_lits.swap(new_slits);
        wcnf.soft_offsets.swap(new_soff);
        wcnf.soft_weights.swap(new_sw);
    }

    // ------------------------------------------------------------------------
    // Pass 2: Binary-Hard Soft Subsumption & Self-Subsuming Resolution (SSR)
    // ------------------------------------------------------------------------
    if (wcnf.num_soft() > 0 && nh > 0 && !stop_fn()) {
        std::unordered_set<uint64_t> bin_hard;
        bin_hard.reserve(std::min<size_t>(nh, 524288));
        size_t bin_cnt = 0;
        for (size_t i = 0; i < nh && bin_cnt < 1000000; ++i) {
            uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            if (end - beg == 2) {
                int a = wcnf.hard_lits[beg], b = wcnf.hard_lits[beg + 1];
                if (a > b) std::swap(a, b);
                bin_hard.insert(pack_lit_pair(a, b));
                ++bin_cnt;
            }
        }
        if (!bin_hard.empty()) {
            auto has_bin = [&](int a, int b) -> bool {
                if (a > b) std::swap(a, b);
                return bin_hard.find(pack_lit_pair(a, b)) != bin_hard.end();
            };
            const size_t ns = wcnf.num_soft();
            std::vector<int32_t> kept_slits;
            std::vector<uint64_t> kept_soff;
            std::vector<uint64_t> kept_sw;
            kept_slits.reserve(wcnf.soft_lits.size());
            kept_soff.reserve(ns + 1);
            kept_sw.reserve(ns);
            kept_soff.push_back(0);
            for (size_t si = 0; si < ns; ++si) {
                if ((si & 8191U) == 0 && stop_fn()) {
                    for (size_t k = si; k < ns; ++k) {
                        uint64_t kb = wcnf.soft_offsets[k], ke = wcnf.soft_offsets[k + 1];
                        kept_slits.insert(kept_slits.end(), wcnf.soft_lits.begin() + kb, wcnf.soft_lits.begin() + ke);
                        kept_soff.push_back(static_cast<uint64_t>(kept_slits.size()));
                        kept_sw.push_back(wcnf.soft_weights[k]);
                    }
                    break;
                }
                uint64_t sbeg = wcnf.soft_offsets[si], send = wcnf.soft_offsets[si + 1];
                size_t k = static_cast<size_t>(send - sbeg);
                bool subsumed = false;
                uint16_t dead_mask = 0;
                if (k >= 2 && k <= 16) {
                    for (size_t a = 0; a < k && !subsumed; ++a) {
                        if (dead_mask & (1U << a)) continue;
                        for (size_t b = a + 1; b < k; ++b) {
                            if (dead_mask & (1U << b)) continue;
                            int la = wcnf.soft_lits[sbeg + a], lb = wcnf.soft_lits[sbeg + b];
                            if (has_bin(la, lb)) {
                                subsumed = true;
                                break;
                            }
                            // Hard (-la v lb) => (la -> lb) => la is redundant while lb stays alive!
                            if (has_bin(-la, lb)) {
                                dead_mask |= static_cast<uint16_t>(1U << a);
                                ++st.soft_ssr_lits;
                                break;
                            }
                            // Hard (la v -lb) => (lb -> la) => lb is redundant while la stays alive!
                            if (has_bin(la, -lb)) {
                                dead_mask |= static_cast<uint16_t>(1U << b);
                                ++st.soft_ssr_lits;
                            }
                        }
                    }
                }
                if (subsumed) {
                    ++st.soft_sat_dropped;
                    continue;
                }
                if (dead_mask != 0) {
                    for (size_t a = 0; a < k; ++a) {
                        if (!(dead_mask & (1U << a))) kept_slits.push_back(wcnf.soft_lits[sbeg + a]);
                    }
                } else {
                    kept_slits.insert(kept_slits.end(), wcnf.soft_lits.begin() + sbeg, wcnf.soft_lits.begin() + send);
                }
                kept_soff.push_back(static_cast<uint64_t>(kept_slits.size()));
                kept_sw.push_back(wcnf.soft_weights[si]);
            }
            wcnf.soft_lits.swap(kept_slits);
            wcnf.soft_offsets.swap(kept_soff);
            wcnf.soft_weights.swap(kept_sw);
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: Exact Soft Clause Deduplication + Complementary Unit Cancellation
    // ------------------------------------------------------------------------
    const size_t ns3 = wcnf.num_soft();
    const __uint128_t pass3_bytes = static_cast<__uint128_t>(wcnf.soft_lits.size()) * 16ULL +
                                    static_cast<__uint128_t>(ns3) * 96ULL;
    const __uint128_t pass3_mb128 = ((pass3_bytes + ((1ULL << 20) - 1ULL)) >> 20) + 16ULL;
    const size_t est_pass3_mb = (pass3_mb128 > static_cast<__uint128_t>(std::numeric_limits<size_t>::max()))
                                    ? std::numeric_limits<size_t>::max()
                                    : static_cast<size_t>(pass3_mb128);
    if (ns3 > 0 && ns3 <= 2500000ULL && !stop_fn() &&
        glassmax::rss_budget_ok(est_pass3_mb)) {
        std::unordered_map<int, __uint128_t> unit_soft_w;
        unit_soft_w.reserve(ns3);
        std::unordered_map<std::vector<int>, size_t, VecIntHash> multi_idx;
        multi_idx.reserve(ns3 / 2 + 16);
        std::vector<int32_t> m_slits;
        std::vector<uint64_t> m_soff{0};
        std::vector<__uint128_t> m_sw;
        m_slits.reserve(wcnf.soft_lits.size());
        m_soff.reserve(ns3 / 2 + 16);
        m_sw.reserve(ns3 / 2 + 16);

        const uint64_t MAX_U64 = std::numeric_limits<uint64_t>::max();
        std::vector<int> cl_buf;
        cl_buf.reserve(32);

        for (size_t si = 0; si < ns3; ++si) {
            __uint128_t w = static_cast<__uint128_t>(wcnf.soft_weights[si]);
            if (w == 0) continue;
            uint64_t sbeg = wcnf.soft_offsets[si], send = wcnf.soft_offsets[si + 1];
            if (send - sbeg == 1) {
                int l = wcnf.soft_lits[sbeg];
                auto opp = unit_soft_w.find(-l);
                if (opp != unit_soft_w.end() && opp->second > 0) {
                    __uint128_t c = std::min(w, opp->second);
                    wcnf.base_cost += c;
                    w -= c;
                    opp->second -= c;
                    ++st.unit_pairs_canceled;
                    if (opp->second == 0) unit_soft_w.erase(opp);
                }
                if (w > 0) {
                    auto it = unit_soft_w.find(l);
                    if (it != unit_soft_w.end()) {
                        it->second += w;
                        ++st.soft_merged;
                    } else {
                        unit_soft_w.emplace(l, w);
                    }
                }
            } else {
                cl_buf.assign(wcnf.soft_lits.begin() + sbeg, wcnf.soft_lits.begin() + send);
                std::sort(cl_buf.begin(), cl_buf.end());
                auto it = multi_idx.find(cl_buf);
                if (it != multi_idx.end()) {
                    m_sw[it->second] += w;
                    ++st.soft_merged;
                } else {
                    multi_idx.emplace(cl_buf, m_sw.size());
                    m_slits.insert(m_slits.end(), cl_buf.begin(), cl_buf.end());
                    m_soff.push_back(static_cast<uint64_t>(m_slits.size()));
                    m_sw.push_back(w);
                }
            }
        }

        // Rebuild deterministic sorted soft CSR; split > MAX_U64 sums cleanly after all merging/cancellation.
        std::vector<std::pair<int, __uint128_t>> units_vec(unit_soft_w.begin(), unit_soft_w.end());
        std::sort(units_vec.begin(), units_vec.end());

        std::vector<int32_t> final_slits;
        std::vector<uint64_t> final_soff;
        std::vector<uint64_t> final_sw;
        final_slits.reserve(units_vec.size() + m_slits.size());
        final_soff.reserve(units_vec.size() + m_sw.size() + 1);
        final_sw.reserve(units_vec.size() + m_sw.size());
        final_soff.push_back(0);
        auto emit_soft_chunks = [&](const int32_t* lits_ptr, size_t len, __uint128_t w128) {
            while (w128 > 0) {
                uint64_t chunk = (w128 > static_cast<__uint128_t>(MAX_U64))
                                     ? MAX_U64
                                     : static_cast<uint64_t>(w128);
                final_slits.insert(final_slits.end(), lits_ptr, lits_ptr + len);
                final_soff.push_back(static_cast<uint64_t>(final_slits.size()));
                final_sw.push_back(chunk);
                w128 -= static_cast<__uint128_t>(chunk);
            }
        };
        for (const auto& [l, w] : units_vec) {
            if (w > 0) {
                int32_t ulit = l;
                emit_soft_chunks(&ulit, 1, w);
            }
        }
        for (size_t mi = 0; mi < m_sw.size(); ++mi) {
            if (m_sw[mi] > 0) {
                uint64_t b = m_soff[mi], e = m_soff[mi + 1];
                emit_soft_chunks(m_slits.data() + b, static_cast<size_t>(e - b), m_sw[mi]);
            }
        }
        wcnf.soft_lits.swap(final_slits);
        wcnf.soft_offsets.swap(final_soff);
        wcnf.soft_weights.swap(final_sw);
    }

    // ------------------------------------------------------------------------
    // Pass 4: Exact Hard Clause Deduplication (when nh <= 1.5M)
    // ------------------------------------------------------------------------
    nh = wcnf.num_hard();
    if (nh > 1 && nh <= 1500000 && !stop_fn() &&
        glassmax::rss_budget_ok(((wcnf.hard_lits.size() * 16ULL + nh * 96ULL) >> 20) + 16ULL)) {
        std::unordered_set<std::vector<int>, VecIntHash> seen_h;
        seen_h.reserve(nh);
        std::vector<int32_t> new_hlits;
        std::vector<uint64_t> new_hoff;
        new_hlits.reserve(wcnf.hard_lits.size());
        new_hoff.reserve(nh + 1);
        new_hoff.push_back(0);
        std::vector<int> cl;
        cl.reserve(32);

        for (size_t i = 0; i < nh; ++i) {
            if ((i & 16383U) == 0 && stop_fn()) {
                for (size_t k = i; k < nh; ++k) {
                    uint64_t b = wcnf.hard_offsets[k], e = wcnf.hard_offsets[k + 1];
                    new_hlits.insert(new_hlits.end(), wcnf.hard_lits.begin() + b, wcnf.hard_lits.begin() + e);
                    new_hoff.push_back(static_cast<uint64_t>(new_hlits.size()));
                }
                break;
            }
            uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            cl.assign(wcnf.hard_lits.begin() + beg, wcnf.hard_lits.begin() + end);
            if (seen_h.insert(cl).second) {
                new_hlits.insert(new_hlits.end(), cl.begin(), cl.end());
                new_hoff.push_back(static_cast<uint64_t>(new_hlits.size()));
            } else {
                ++st.hard_deduped;
            }
        }
        wcnf.hard_lits.swap(new_hlits);
        wcnf.hard_offsets.swap(new_hoff);
    }

    st.base_cost_gain = (wcnf.base_cost >= base0) ? (wcnf.base_cost - base0) : 0ULL;
    return st;
}

}  // namespace glassmax_v3
