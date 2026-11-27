#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "totalizer.hpp"
#include "wcnf.hpp"

using namespace glassmax;

struct TotRef {
    size_t tot_id;
    int bound_1idx;
};

static double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

class WallClockTerminator : public CaDiCaL::Terminator {
public:
    explicit WallClockTerminator(double max_sec)
        : deadline_(std::chrono::steady_clock::now() +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(max_sec))) {}

    bool terminate() override {
        if ((++ticks_ & 31U) != 0) return false;
        return std::chrono::steady_clock::now() >= deadline_;
    }

private:
    std::chrono::steady_clock::time_point deadline_;
    uint32_t ticks_ = 0;
};

static void print_model(const std::vector<int8_t>& model, int orig_vars) {
    std::string out;
    out.reserve(static_cast<size_t>(orig_vars) + 4);
    out += "v ";
    for (int v = 1; v <= orig_vars; ++v) {
        out.push_back((v < static_cast<int>(model.size()) && model[v] == 1) ? '1' : '0');
    }
    out.push_back('\n');
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
}

// Flat-CSR O(1) sat_xor Feasible-First BandMaxSAT + NuWLS Local Search Engine
struct NuWLSEngine {
    const WCNF& wcnf;
    uint64_t w_gcd = 1;
    int n = 0;
    size_t nh_raw = 0;
    size_t ns_raw = 0;
    bool built = false;
    bool ready = false;

    uint32_t nh = 0;
    uint32_t ns = 0;
    std::vector<uint32_t> h_cl_off, s_cl_off;
    std::vector<int32_t> h_cl_lits, s_cl_lits;
    std::vector<uint64_t> s_real_w;
    std::vector<int64_t> base_soft_w;
    int64_t max_base_soft_w = 100;
    double avg_real_w = 1.0;

    std::vector<uint32_t> h_pos_off, h_neg_off, s_pos_off, s_neg_off;
    std::vector<uint32_t> h_pos_cl, h_neg_cl, s_pos_cl, s_neg_cl;
    std::vector<int8_t> unit_fixed;

    int64_t h_init_w = 100;
    int64_t h_inc_w = 35;
    int64_t h_max_w = 6000;

    NuWLSEngine(const WCNF& w, uint64_t gcd) : wcnf(w), w_gcd(gcd) {
        n = wcnf.orig_vars;
        nh_raw = wcnf.num_hard();
        ns_raw = wcnf.soft_clauses.size();
    }

    bool eligible() const {
        if (n <= 0 || ns_raw == 0) return false;
        return (n <= 250000) && ((wcnf.hard_lits.size() + ns_raw * 3ULL) <= 8500000ULL);
    }

    void ensure_built() {
        if (built) return;
        built = true;
        if (!eligible()) return;

        unit_fixed.assign(static_cast<size_t>(n) + 1, 0);
        std::vector<int8_t> seen(static_cast<size_t>(n) + 1, 0);
        std::vector<int32_t> tmp;
        tmp.reserve(64);

        std::vector<uint32_t> hp_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> hn_cnt(static_cast<size_t>(n) + 1, 0);
        h_cl_off.reserve(nh_raw + 1);
        h_cl_lits.reserve(wcnf.hard_lits.size());
        h_cl_off.push_back(0);

        for (size_t i = 0; i < nh_raw; ++i) {
            bool taut = false;
            tmp.clear();
            uint32_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            for (uint32_t idx = beg; idx < end; ++idx) {
                int l = wcnf.hard_lits[idx];
                int v = std::abs(l);
                if (v <= 0 || v > n) continue;
                int8_t sgn = (l > 0) ? 1 : -1;
                if (seen[v] == -sgn) { taut = true; break; }
                if (seen[v] == 0) {
                    seen[v] = sgn;
                    tmp.push_back(l);
                }
            }
            for (int l : tmp) seen[std::abs(l)] = 0;
            if (taut || tmp.empty()) continue;
            if (tmp.size() == 1) {
                int l = tmp[0];
                unit_fixed[std::abs(l)] = (l > 0) ? 1 : -1;
            }
            for (int l : tmp) {
                h_cl_lits.push_back(l);
                if (l > 0) hp_cnt[l]++;
                else hn_cnt[-l]++;
            }
            h_cl_off.push_back(static_cast<uint32_t>(h_cl_lits.size()));
        }
        nh = static_cast<uint32_t>(h_cl_off.size() - 1);

        long double sum_w = 0.0L;
        long double sum_real = 0.0L;
        for (size_t i = 0; i < ns_raw; ++i) {
            sum_w += static_cast<long double>(std::max<uint64_t>(1, wcnf.soft_clauses[i].weight / w_gcd));
            sum_real += static_cast<long double>(wcnf.soft_clauses[i].weight);
        }
        long double avg_w = std::max<long double>(1.0L, sum_w / static_cast<long double>(ns_raw));
        avg_real_w = std::max<double>(1.0, static_cast<double>(sum_real / static_cast<long double>(ns_raw)));

        std::vector<uint32_t> sp_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> sn_cnt(static_cast<size_t>(n) + 1, 0);
        s_cl_off.reserve(ns_raw + 1);
        s_cl_lits.reserve(ns_raw * 2);
        s_real_w.reserve(ns_raw);
        base_soft_w.reserve(ns_raw);
        s_cl_off.push_back(0);
        max_base_soft_w = 100;

        for (size_t i = 0; i < ns_raw; ++i) {
            bool taut = false;
            tmp.clear();
            for (int l : wcnf.soft_clauses[i].lits) {
                int v = std::abs(l);
                if (v <= 0 || v > n) continue;
                int8_t sgn = (l > 0) ? 1 : -1;
                if (seen[v] == -sgn) { taut = true; break; }
                if (seen[v] == 0) {
                    seen[v] = sgn;
                    tmp.push_back(l);
                }
            }
            for (int l : tmp) seen[std::abs(l)] = 0;
            if (taut || tmp.empty()) continue;

            long double sw = static_cast<long double>(std::max<uint64_t>(1, wcnf.soft_clauses[i].weight / w_gcd));
            long double norm = (sw * 100.0L) / avg_w;
            int64_t bw = std::max<int64_t>(1, static_cast<int64_t>(std::llround(std::clamp<long double>(norm, 1.0L, 4000.0L))));
            if (bw > max_base_soft_w) max_base_soft_w = bw;

            s_real_w.push_back(wcnf.soft_clauses[i].weight);
            base_soft_w.push_back(bw);
            for (int l : tmp) {
                s_cl_lits.push_back(l);
                if (l > 0) sp_cnt[l]++;
                else sn_cnt[-l]++;
            }
            s_cl_off.push_back(static_cast<uint32_t>(s_cl_lits.size()));
        }
        ns = static_cast<uint32_t>(s_cl_off.size() - 1);
        if (ns == 0) return;

        h_init_w = 100;
        h_inc_w = 35;
        h_max_w = max_base_soft_w * 4 + 2500;

        auto build_occ = [&](const std::vector<uint32_t>& cnt,
                             std::vector<uint32_t>& off,
                             std::vector<uint32_t>& arr) {
            off.resize(static_cast<size_t>(n) + 2, 0);
            uint32_t tot = 0;
            for (int v = 1; v <= n; ++v) {
                off[v] = tot;
                tot += cnt[v];
            }
            off[n + 1] = tot;
            arr.resize(tot);
        };
        build_occ(hp_cnt, h_pos_off, h_pos_cl);
        build_occ(hn_cnt, h_neg_off, h_neg_cl);
        build_occ(sp_cnt, s_pos_off, s_pos_cl);
        build_occ(sn_cnt, s_neg_off, s_neg_cl);

        std::vector<uint32_t> hp_cur = h_pos_off, hn_cur = h_neg_off;
        for (uint32_t ci = 0; ci < nh; ++ci) {
            for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                int l = h_cl_lits[idx];
                if (l > 0) h_pos_cl[hp_cur[l]++] = ci;
                else h_neg_cl[hn_cur[-l]++] = ci;
            }
        }
        std::vector<uint32_t> sp_cur = s_pos_off, sn_cur = s_neg_off;
        for (uint32_t ci = 0; ci < ns; ++ci) {
            for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                int l = s_cl_lits[idx];
                if (l > 0) s_pos_cl[sp_cur[l]++] = ci;
                else s_neg_cl[sn_cur[-l]++] = ci;
            }
        }
        ready = true;
    }

    void search(uint64_t& ub, bool& has_model, std::vector<int8_t>& best_model,
                double max_time_sec, double cold_stag_sec, double hot_stag_sec,
                int max_restarts, uint64_t seed) {
        if (nh_raw > 0 && !has_model) return;
        ensure_built();
        if (!ready) return;

        auto t0 = std::chrono::steady_clock::now();
        auto t_last_imp = t0;
        bool improved_any = false;
        std::mt19937_64 rng(seed);

        std::vector<int8_t> val(static_cast<size_t>(n) + 1, 0);
        std::vector<int32_t> h_sat(nh, 0), s_sat(ns, 0);
        std::vector<int32_t> h_xor(nh, 0), s_xor(ns, 0);
        std::vector<int64_t> h_w(nh, h_init_w), s_w(ns, 100);
        std::vector<int64_t> h_score(static_cast<size_t>(n) + 1, 0);
        std::vector<int64_t> s_score(static_cast<size_t>(n) + 1, 0);
        std::vector<int32_t> h_break_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> last_flip(static_cast<size_t>(n) + 1, 0);

        std::vector<uint32_t> unsat_h, unsat_s;
        std::vector<int32_t> pos_h(nh, -1), pos_s(ns, -1);

        std::vector<uint32_t> weighted_h, weighted_s;
        std::vector<uint8_t> in_wh(nh, 0), in_ws(ns, 0);

        // 3 specialized O(1) candidate sets for Feasible-Solution Priority:
        // 1. h_good: h_score > 0 (strict hard-clause repair when unsat_h > 0)
        // 2. safe_good: h_break_cnt == 0 && s_score > 0 (zero-hard-break UB drop when unsat_h == 0)
        // 3. all_good: h_score + s_score > 0 (soft-driven barrier tunneling when unsat_h == 0)
        std::vector<int32_t> h_good, safe_good, all_good;
        std::vector<int32_t> pos_hg(static_cast<size_t>(n) + 1, -1);
        std::vector<int32_t> pos_sg(static_cast<size_t>(n) + 1, -1);
        std::vector<int32_t> pos_ag(static_cast<size_t>(n) + 1, -1);

        // BandMaxSAT Multi-Armed Bandit state across feasible local optima
        std::vector<double> arm_val(ns, 0.0);
        std::vector<uint32_t> arm_pulls(ns, 0);
        uint32_t local_opt_cnt = 0;

        auto sync_vec = [](int v, bool cond, std::vector<int32_t>& vec, std::vector<int32_t>& pos) {
            int32_t idx = pos[v];
            if (cond && idx == -1) {
                pos[v] = static_cast<int32_t>(vec.size());
                vec.push_back(v);
            } else if (!cond && idx != -1) {
                int32_t last = vec.back();
                vec[idx] = last;
                pos[last] = idx;
                vec.pop_back();
                pos[v] = -1;
            }
        };

        auto sync_good = [&](int v) {
            bool free_v = (unit_fixed[v] == 0);
            sync_vec(v, free_v && (h_score[v] > 0), h_good, pos_hg);
            sync_vec(v, free_v && (h_break_cnt[v] == 0) && (s_score[v] > 0), safe_good, pos_sg);
            sync_vec(v, free_v && ((h_score[v] + s_score[v]) > 0), all_good, pos_ag);
        };

        auto add_h = [&](uint32_t ci) {
            if (pos_h[ci] == -1) {
                pos_h[ci] = static_cast<int32_t>(unsat_h.size());
                unsat_h.push_back(ci);
            }
        };
        auto rem_h = [&](uint32_t ci) {
            int32_t idx = pos_h[ci];
            if (idx != -1) {
                uint32_t last = unsat_h.back();
                unsat_h[idx] = last;
                pos_h[last] = idx;
                unsat_h.pop_back();
                pos_h[ci] = -1;
            }
        };
        auto add_s = [&](uint32_t ci) {
            if (pos_s[ci] == -1) {
                pos_s[ci] = static_cast<int32_t>(unsat_s.size());
                unsat_s.push_back(ci);
            }
        };
        auto rem_s = [&](uint32_t ci) {
            int32_t idx = pos_s[ci];
            if (idx != -1) {
                uint32_t last = unsat_s.back();
                unsat_s[idx] = last;
                pos_s[last] = idx;
                unsat_s.pop_back();
                pos_s[ci] = -1;
            }
        };

        auto stag_expired = [&]() -> bool {
            double lim = improved_any ? hot_stag_sec : cold_stag_sec;
            return elapsed_sec(t_last_imp) > lim;
        };

        for (int restart = 0; restart < max_restarts; ++restart) {
            if (elapsed_sec(t0) > max_time_sec || stag_expired()) break;

            std::fill(h_sat.begin(), h_sat.end(), 0);
            std::fill(s_sat.begin(), s_sat.end(), 0);
            std::fill(h_xor.begin(), h_xor.end(), 0);
            std::fill(s_xor.begin(), s_xor.end(), 0);
            std::fill(h_w.begin(), h_w.end(), h_init_w);
            s_w = base_soft_w;
            std::fill(h_score.begin(), h_score.end(), 0);
            std::fill(s_score.begin(), s_score.end(), 0);
            std::fill(h_break_cnt.begin(), h_break_cnt.end(), 0);
            std::fill(last_flip.begin(), last_flip.end(), 0);
            std::fill(pos_h.begin(), pos_h.end(), -1);
            std::fill(pos_s.begin(), pos_s.end(), -1);
            std::fill(in_wh.begin(), in_wh.end(), 0);
            std::fill(in_ws.begin(), in_ws.end(), 0);
            std::fill(pos_hg.begin(), pos_hg.end(), -1);
            std::fill(pos_sg.begin(), pos_sg.end(), -1);
            std::fill(pos_ag.begin(), pos_ag.end(), -1);
            unsat_h.clear();
            unsat_s.clear();
            weighted_h.clear();
            weighted_s.clear();
            h_good.clear();
            safe_good.clear();
            all_good.clear();

            if (has_model && static_cast<int>(best_model.size()) > n) {
                val = best_model;
                if (restart > 0) {
                    int kflips = std::max(2, std::min(16, n / 100));
                    for (int k = 0; k < kflips; ++k) {
                        int v = 1 + static_cast<int>(rng() % static_cast<uint64_t>(n));
                        if (unit_fixed[v] == 0) val[v] ^= 1;
                    }
                }
            } else if (restart == 0) {
                for (int v = 1; v <= n; ++v) {
                    if (unit_fixed[v] != 0) {
                        val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                    } else {
                        int64_t pw = 0, nw = 0;
                        for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) pw += base_soft_w[s_pos_cl[k]];
                        for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) nw += base_soft_w[s_neg_cl[k]];
                        val[v] = (pw >= nw) ? 1 : 0;
                    }
                }
            } else {
                for (int v = 1; v <= n; ++v) {
                    val[v] = (unit_fixed[v] != 0) ? ((unit_fixed[v] > 0) ? 1 : 0)
                                                  : static_cast<int8_t>(rng() & 1ULL);
                }
            }

            for (uint32_t ci = 0; ci < nh; ++ci) {
                int32_t sc = 0, sx = 0;
                uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
                for (uint32_t idx = beg; idx < end; ++idx) {
                    int l = h_cl_lits[idx];
                    int v = std::abs(l);
                    if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) {
                        ++sc;
                        sx ^= v;
                    }
                }
                h_sat[ci] = sc;
                h_xor[ci] = sx;
                if (sc == 0) {
                    add_h(ci);
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        h_score[std::abs(h_cl_lits[idx])] += h_w[ci];
                    }
                } else if (sc == 1) {
                    h_score[sx] -= h_w[ci];
                    h_break_cnt[sx]++;
                }
            }

            uint64_t cur_cost = wcnf.base_cost;
            for (uint32_t ci = 0; ci < ns; ++ci) {
                int32_t sc = 0, sx = 0;
                uint32_t beg = s_cl_off[ci], end = s_cl_off[ci + 1];
                for (uint32_t idx = beg; idx < end; ++idx) {
                    int l = s_cl_lits[idx];
                    int v = std::abs(l);
                    if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) {
                        ++sc;
                        sx ^= v;
                    }
                }
                s_sat[ci] = sc;
                s_xor[ci] = sx;
                if (sc == 0) {
                    cur_cost += s_real_w[ci];
                    add_s(ci);
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        s_score[std::abs(s_cl_lits[idx])] += s_w[ci];
                    }
                } else if (sc == 1) {
                    s_score[sx] -= s_w[ci];
                }
            }
            for (int v = 1; v <= n; ++v) sync_good(v);

            if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
                uint64_t verified = 0;
                if (wcnf.verify_and_eval(val, verified) && (!has_model || verified < ub)) {
                    ub = verified;
                    best_model = val;
                    has_model = true;
                    improved_any = true;
                    t_last_imp = std::chrono::steady_clock::now();
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                    std::fflush(stdout);
                }
            }

            auto flip_var = [&](int v, uint32_t step) {
                bool was_one = (val[v] == 1);
                val[v] ^= 1;
                last_flip[v] = step;

                uint32_t hl_b = was_one ? h_pos_off[v] : h_neg_off[v];
                uint32_t hl_e = was_one ? h_pos_off[v + 1] : h_neg_off[v + 1];
                const auto& hl_arr = was_one ? h_pos_cl : h_neg_cl;

                for (uint32_t k = hl_b; k < hl_e; ++k) {
                    uint32_t ci = hl_arr[k];
                    h_xor[ci] ^= v;
                    int32_t sc = --h_sat[ci];
                    int64_t w = h_w[ci];
                    if (sc == 0) {
                        add_h(ci);
                        h_score[v] += 2 * w;
                        h_break_cnt[v]--;
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(h_cl_lits[idx]);
                            if (u != v) {
                                h_score[u] += w;
                                sync_good(u);
                            }
                        }
                    } else if (sc == 1) {
                        int u = h_xor[ci];
                        h_score[u] -= w;
                        h_break_cnt[u]++;
                        sync_good(u);
                    }
                }

                uint32_t hg_b = was_one ? h_neg_off[v] : h_pos_off[v];
                uint32_t hg_e = was_one ? h_neg_off[v + 1] : h_pos_off[v + 1];
                const auto& hg_arr = was_one ? h_neg_cl : h_pos_cl;

                for (uint32_t k = hg_b; k < hg_e; ++k) {
                    uint32_t ci = hg_arr[k];
                    h_xor[ci] ^= v;
                    int32_t sc = ++h_sat[ci];
                    int64_t w = h_w[ci];
                    if (sc == 1) {
                        rem_h(ci);
                        h_score[v] -= 2 * w;
                        h_break_cnt[v]++;
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(h_cl_lits[idx]);
                            if (u != v) {
                                h_score[u] -= w;
                                sync_good(u);
                            }
                        }
                    } else if (sc == 2) {
                        int prev_u = h_xor[ci] ^ v;
                        h_score[prev_u] += w;
                        h_break_cnt[prev_u]--;
                        sync_good(prev_u);
                    }
                }

                uint32_t sl_b = was_one ? s_pos_off[v] : s_neg_off[v];
                uint32_t sl_e = was_one ? s_pos_off[v + 1] : s_neg_off[v + 1];
                const auto& sl_arr = was_one ? s_pos_cl : s_neg_cl;

                for (uint32_t k = sl_b; k < sl_e; ++k) {
                    uint32_t ci = sl_arr[k];
                    s_xor[ci] ^= v;
                    int32_t sc = --s_sat[ci];
                    int64_t w = s_w[ci];
                    if (sc == 0) {
                        cur_cost += s_real_w[ci];
                        add_s(ci);
                        s_score[v] += 2 * w;
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            if (u != v) {
                                s_score[u] += w;
                                sync_good(u);
                            }
                        }
                    } else if (sc == 1) {
                        int u = s_xor[ci];
                        s_score[u] -= w;
                        sync_good(u);
                    }
                }

                uint32_t sg_b = was_one ? s_neg_off[v] : s_pos_off[v];
                uint32_t sg_e = was_one ? s_neg_off[v + 1] : s_pos_off[v + 1];
                const auto& sg_arr = was_one ? s_neg_cl : s_pos_cl;

                for (uint32_t k = sg_b; k < sg_e; ++k) {
                    uint32_t ci = sg_arr[k];
                    s_xor[ci] ^= v;
                    int32_t sc = ++s_sat[ci];
                    int64_t w = s_w[ci];
                    if (sc == 1) {
                        cur_cost -= s_real_w[ci];
                        rem_s(ci);
                        s_score[v] -= 2 * w;
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            if (u != v) {
                                s_score[u] -= w;
                                sync_good(u);
                            }
                        }
                    } else if (sc == 2) {
                        int prev_u = s_xor[ci] ^ v;
                        s_score[prev_u] += w;
                        sync_good(prev_u);
                    }
                }

                sync_good(v);
            };

            auto smooth_weights = [&]() {
                size_t keep = 0;
                for (size_t i = 0; i < weighted_h.size(); ++i) {
                    uint32_t ci = weighted_h[i];
                    int64_t excess = h_w[ci] - h_init_w;
                    if (excess <= 0) { in_wh[ci] = 0; continue; }
                    int64_t dec = std::max<int64_t>(h_inc_w, excess / 3);
                    if (dec > excess) dec = excess;
                    h_w[ci] -= dec;
                    if (h_sat[ci] == 0) {
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(h_cl_lits[idx]);
                            h_score[u] -= dec;
                            sync_good(u);
                        }
                    } else if (h_sat[ci] == 1) {
                        int u = h_xor[ci];
                        h_score[u] += dec;
                        sync_good(u);
                    }
                    if (h_w[ci] > h_init_w) weighted_h[keep++] = ci;
                    else in_wh[ci] = 0;
                }
                weighted_h.resize(keep);

                keep = 0;
                for (size_t i = 0; i < weighted_s.size(); ++i) {
                    uint32_t ci = weighted_s[i];
                    int64_t excess = s_w[ci] - base_soft_w[ci];
                    if (excess <= 0) { in_ws[ci] = 0; continue; }
                    int64_t dec = std::max<int64_t>(20, excess / 3);
                    if (dec > excess) dec = excess;
                    s_w[ci] -= dec;
                    if (s_sat[ci] == 0) {
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            s_score[u] -= dec;
                            sync_good(u);
                        }
                    } else if (s_sat[ci] == 1) {
                        int u = s_xor[ci];
                        s_score[u] += dec;
                        sync_good(u);
                    }
                    if (s_w[ci] > base_soft_w[ci]) weighted_s[keep++] = ci;
                    else in_ws[ci] = 0;
                }
                weighted_s.resize(keep);
            };

            int prev_flipped = 0;
            int32_t last_arm = -1;
            uint64_t last_feas_cost = has_model ? ub : cur_cost;
            uint32_t steps_since_imp = 0;
            const uint32_t restart_stag_steps = 220000;

            for (uint32_t step = 1; step <= 4000000; ++step) {
                if ((step & 1023U) == 0) {
                    if (elapsed_sec(t0) > max_time_sec || stag_expired()) break;
                    if (steps_since_imp > restart_stag_steps && restart + 1 < max_restarts) break;
                }
                if (unsat_h.empty() && unsat_s.empty()) break;

                int chosen_v = -1;

                if (!unsat_h.empty()) {
                    // FEASIBLE-FIRST HARD REPAIR: never let soft gains break more hard clauses while infeasible!
                    if (!h_good.empty()) {
                        size_t gsz = h_good.size();
                        size_t samples = std::min<size_t>(gsz, 45);
                        int64_t best_sc = std::numeric_limits<int64_t>::min();
                        uint32_t best_age = std::numeric_limits<uint32_t>::max();
                        for (size_t k = 0; k < samples; ++k) {
                            int v = (gsz <= 45) ? h_good[k] : h_good[rng() % gsz];
                            if (v == prev_flipped && gsz > 1) continue;
                            int64_t sc = h_score[v] * 2 + s_score[v];
                            if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                best_sc = sc;
                                best_age = last_flip[v];
                                chosen_v = v;
                            }
                        }
                        if (chosen_v == -1) chosen_v = h_good[0];
                    } else {
                        if ((rng() % 100) < 2 && !weighted_h.empty()) smooth_weights();
                        for (uint32_t ci : unsat_h) {
                            if (h_w[ci] < h_max_w) {
                                int64_t inc = std::min(h_inc_w, h_max_w - h_w[ci]);
                                h_w[ci] += inc;
                                if (!in_wh[ci]) { in_wh[ci] = 1; weighted_h.push_back(ci); }
                                for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                                    int u = std::abs(h_cl_lits[idx]);
                                    h_score[u] += inc;
                                    sync_good(u);
                                }
                            }
                        }
                        uint32_t ci = unsat_h[rng() % unsat_h.size()];
                        uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
                        uint32_t len = end - beg;
                        if (len == 0) break;

                        if ((rng() % 100) < 10) {
                            for (int tries = 0; tries < 6; ++tries) {
                                int cand = std::abs(h_cl_lits[beg + (rng() % len)]);
                                if (unit_fixed[cand] == 0 && (cand != prev_flipped || len == 1)) {
                                    chosen_v = cand;
                                    break;
                                }
                            }
                        }
                        if (chosen_v == -1) {
                            int64_t best_sc = std::numeric_limits<int64_t>::min();
                            uint32_t best_age = std::numeric_limits<uint32_t>::max();
                            int fallback_v = -1;
                            uint32_t samples = std::min<uint32_t>(len, 32U);
                            for (uint32_t k = 0; k < samples; ++k) {
                                uint32_t off = (len <= 32U) ? k : static_cast<uint32_t>(rng() % len);
                                int v = std::abs(h_cl_lits[beg + off]);
                                if (unit_fixed[v] != 0) continue;
                                fallback_v = v;
                                if (v == prev_flipped && len > 1) continue;
                                int64_t sc = h_score[v] * 2 + s_score[v];
                                if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                    best_sc = sc;
                                    best_age = last_flip[v];
                                    chosen_v = v;
                                }
                            }
                            if (chosen_v == -1) chosen_v = fallback_v;
                        }
                    }
                } else {
                    // FEASIBLE MANIFOLD (unsat_h == 0):
                    // Priority 1: O(1) zero-hard-break soft improvements (instant UB drop!)
                    if (!safe_good.empty()) {
                        size_t gsz = safe_good.size();
                        size_t samples = std::min<size_t>(gsz, 45);
                        int64_t best_sc = std::numeric_limits<int64_t>::min();
                        uint32_t best_age = std::numeric_limits<uint32_t>::max();
                        for (size_t k = 0; k < samples; ++k) {
                            int v = (gsz <= 45) ? safe_good[k] : safe_good[rng() % gsz];
                            if (v == prev_flipped && gsz > 1) continue;
                            int64_t sc = s_score[v];
                            if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                best_sc = sc;
                                best_age = last_flip[v];
                                chosen_v = v;
                            }
                        }
                        if (chosen_v == -1) chosen_v = safe_good[0];
                    } else if (!all_good.empty()) {
                        // Priority 2: soft-driven barrier tunneling move
                        size_t gsz = all_good.size();
                        size_t samples = std::min<size_t>(gsz, 45);
                        int64_t best_sc = std::numeric_limits<int64_t>::min();
                        uint32_t best_age = std::numeric_limits<uint32_t>::max();
                        for (size_t k = 0; k < samples; ++k) {
                            int v = (gsz <= 45) ? all_good[k] : all_good[rng() % gsz];
                            if (v == prev_flipped && gsz > 1) continue;
                            int64_t sc = h_score[v] + s_score[v];
                            if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                best_sc = sc;
                                best_age = last_flip[v];
                                chosen_v = v;
                            }
                        }
                        if (chosen_v == -1) chosen_v = all_good[0];
                    } else {
                        // Priority 3: Feasible Local Optimum -> BandMaxSAT UCB Bandit + Dist-Weighting
                        ++local_opt_cnt;
                        if (last_arm >= 0) {
                            double reward = (last_feas_cost > cur_cost)
                                                ? (static_cast<double>(last_feas_cost - cur_cost) / avg_real_w)
                                                : -0.05;
                            uint32_t p = arm_pulls[last_arm];
                            arm_val[last_arm] += (reward - arm_val[last_arm]) / static_cast<double>(p);
                        }
                        last_feas_cost = cur_cost;

                        if ((rng() % 100) < 2 && (!weighted_h.empty() || !weighted_s.empty())) {
                            smooth_weights();
                        }

                        size_t bcnt = std::min<size_t>(16, unsat_s.size());
                        for (size_t k = 0; k < bcnt; ++k) {
                            uint32_t ci = (unsat_s.size() <= 16) ? unsat_s[k] : unsat_s[rng() % unsat_s.size()];
                            int64_t cap = base_soft_w[ci] * 6 + 600;
                            if (s_w[ci] < cap) {
                                int64_t inc = std::max<int64_t>(20, base_soft_w[ci] / 2);
                                s_w[ci] += inc;
                                if (!in_ws[ci]) { in_ws[ci] = 1; weighted_s.push_back(ci); }
                                for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                                    int u = std::abs(s_cl_lits[idx]);
                                    s_score[u] += inc;
                                    sync_good(u);
                                }
                            }
                        }

                        // UCB Multi-Armed Bandit clause selection over up to 20 sampled falsified soft clauses
                        double log_n = std::log(static_cast<double>(local_opt_cnt + 2));
                        size_t arm_samples = std::min<size_t>(20, unsat_s.size());
                        uint32_t best_ci = unsat_s[rng() % unsat_s.size()];
                        double best_ucb = -1e18;
                        for (size_t k = 0; k < arm_samples; ++k) {
                            uint32_t cand_c = (unsat_s.size() <= 20) ? unsat_s[k] : unsat_s[rng() % unsat_s.size()];
                            double ucb = arm_val[cand_c] +
                                         0.6 * std::sqrt(log_n / static_cast<double>(arm_pulls[cand_c] + 1)) +
                                         0.2 * (static_cast<double>(s_w[cand_c]) / 100.0);
                            if (ucb > best_ucb) {
                                best_ucb = ucb;
                                best_ci = cand_c;
                            }
                        }
                        arm_pulls[best_ci]++;
                        last_arm = static_cast<int32_t>(best_ci);

                        uint32_t beg = s_cl_off[best_ci], end = s_cl_off[best_ci + 1];
                        uint32_t len = end - beg;
                        if (len == 0) continue;

                        if ((rng() % 100) < 12) {
                            for (int tries = 0; tries < 6; ++tries) {
                                int cand = std::abs(s_cl_lits[beg + (rng() % len)]);
                                if (unit_fixed[cand] == 0 && (cand != prev_flipped || len == 1)) {
                                    chosen_v = cand;
                                    break;
                                }
                            }
                        }
                        if (chosen_v == -1) {
                            int64_t best_sc = std::numeric_limits<int64_t>::min();
                            uint32_t best_age = std::numeric_limits<uint32_t>::max();
                            int fallback_v = -1;
                            uint32_t samples = std::min<uint32_t>(len, 32U);
                            for (uint32_t k = 0; k < samples; ++k) {
                                uint32_t off = (len <= 32U) ? k : static_cast<uint32_t>(rng() % len);
                                int v = std::abs(s_cl_lits[beg + off]);
                                if (unit_fixed[v] != 0) continue;
                                fallback_v = v;
                                if (v == prev_flipped && len > 1) continue;
                                int64_t sc = h_score[v] + s_score[v];
                                if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                    best_sc = sc;
                                    best_age = last_flip[v];
                                    chosen_v = v;
                                }
                            }
                            if (chosen_v == -1) chosen_v = fallback_v;
                        }
                    }
                }

                if (chosen_v <= 0) break;
                flip_var(chosen_v, step);
                prev_flipped = chosen_v;
                ++steps_since_imp;

                if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
                    uint64_t verified = 0;
                    if (wcnf.verify_and_eval(val, verified) && (!has_model || verified < ub)) {
                        ub = verified;
                        best_model = val;
                        has_model = true;
                        improved_any = true;
                        steps_since_imp = 0;
                        t_last_imp = std::chrono::steady_clock::now();
                        std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                        std::fflush(stdout);
                    }
                }
            }
        }
    }
};

// 64-bit Bitboard BnB with MaxSatz-style Unit + Disjoint Binary Core LB (hard == 0, vars <= 64)
static void solve_bitboard_bnb(const WCNF& wcnf, uint64_t& ub, bool& has_model,
                               std::vector<int8_t>& best_model) {
    int n = wcnf.orig_vars;
    uint64_t all_vars = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);

    struct BitClause {
        uint64_t pos;
        uint64_t neg;
        uint64_t w;
    };

    std::vector<BitClause> clauses;
    clauses.reserve(wcnf.soft_clauses.size());
    std::vector<uint64_t> var_weight(n, 0);
    std::vector<uint64_t> pos_w(n, 0), neg_w(n, 0);

    for (const auto& sc : wcnf.soft_clauses) {
        uint64_t pm = 0, nm = 0;
        for (int l : sc.lits) {
            int b = std::abs(l) - 1;
            if (l > 0) { pm |= (1ULL << b); pos_w[b] += sc.weight; }
            else { nm |= (1ULL << b); neg_w[b] += sc.weight; }
            var_weight[b] += sc.weight;
        }
        clauses.push_back({pm, nm, sc.weight});
    }

    std::sort(clauses.begin(), clauses.end(), [](const BitClause& a, const BitClause& b) {
        return a.w > b.w;
    });

    uint64_t nodes = 0;
    auto dfs = [&](auto& self, uint64_t fixed, uint64_t assign) -> void {
        ++nodes;
        uint64_t base = wcnf.base_cost;
        uint64_t cur_cost = base;
        uint64_t req_pos[64] = {};
        uint64_t req_neg[64] = {};

        while (true) {
            bool changed = false;
            cur_cost = base;
            std::memset(req_pos, 0, sizeof(uint64_t) * n);
            std::memset(req_neg, 0, sizeof(uint64_t) * n);
            uint64_t unfixed = (~fixed) & all_vars;

            for (const auto& c : clauses) {
                uint64_t sat = ((c.pos & assign) | (c.neg & ~assign)) & fixed;
                if (sat != 0) continue;

                uint64_t rem = (c.pos | c.neg) & unfixed;
                if (rem == 0) {
                    cur_cost += c.w;
                    if (cur_cost >= ub) return;
                } else if ((rem & (rem - 1)) == 0) {
                    int b = std::countr_zero(rem);
                    if ((c.pos & rem) != 0) req_pos[b] += c.w;
                    else req_neg[b] += c.w;
                }
            }

            uint64_t unit_lb = 0;
            uint64_t u = unfixed;
            while (u) {
                int b = std::countr_zero(u);
                u &= (u - 1);
                uint64_t rp = req_pos[b], rn = req_neg[b];
                uint64_t m = std::min(rp, rn);
                unit_lb += m;
                if (cur_cost + unit_lb >= ub) return;

                uint64_t bit = 1ULL << b;
                bool forbid_zero = (cur_cost + rp >= ub);
                bool forbid_one = (cur_cost + rn >= ub);
                if (forbid_zero && forbid_one) return;
                if (forbid_zero) {
                    fixed |= bit;
                    assign |= bit;
                    changed = true;
                } else if (forbid_one) {
                    fixed |= bit;
                    assign &= ~bit;
                    changed = true;
                }
            }
            if (!changed) break;
        }

        uint64_t unfixed = (~fixed) & all_vars;
        if (unfixed == 0) {
            if (cur_cost < ub) {
                ub = cur_cost;
                has_model = true;
                best_model.assign(static_cast<size_t>(n) + 1, 0);
                for (int b = 0; b < n; ++b) {
                    best_model[b + 1] = ((assign >> b) & 1ULL) ? 1 : 0;
                }
                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                std::fflush(stdout);
            }
            return;
        }

        uint64_t lb = cur_cost;
        uint64_t rem_pos[64] = {};
        uint64_t rem_neg[64] = {};
        uint64_t u = unfixed;
        while (u) {
            int b = std::countr_zero(u);
            u &= (u - 1);
            uint64_t m = std::min(req_pos[b], req_neg[b]);
            lb += m;
            rem_pos[b] = req_pos[b] - m;
            rem_neg[b] = req_neg[b] - m;
        }
        if (lb >= ub) return;

        for (const auto& c : clauses) {
            uint64_t sat = ((c.pos & assign) | (c.neg & ~assign)) & fixed;
            if (sat != 0) continue;
            uint64_t rem = (c.pos | c.neg) & unfixed;
            if (std::popcount(rem) == 2) {
                int b1 = std::countr_zero(rem);
                int b2 = std::countr_zero(rem & (rem - 1));
                uint64_t& c1 = ((c.pos >> b1) & 1ULL) ? rem_pos[b1] : rem_neg[b1];
                uint64_t& c2 = ((c.pos >> b2) & 1ULL) ? rem_pos[b2] : rem_neg[b2];
                uint64_t d = std::min({c.w, c1, c2});
                if (d > 0) {
                    c1 -= d;
                    c2 -= d;
                    lb += d;
                    if (lb >= ub) return;
                }
            }
        }

        int best_b = -1;
        uint64_t best_score = 0;
        u = unfixed;
        while (u) {
            int b = std::countr_zero(u);
            u &= (u - 1);
            uint64_t score = (req_pos[b] + req_neg[b]) * 8ULL + var_weight[b] + 1ULL;
            if (score > best_score) {
                best_score = score;
                best_b = b;
            }
        }

        uint64_t bit = 1ULL << best_b;
        bool pref_one = (req_pos[best_b] > req_neg[best_b]) ||
                        (req_pos[best_b] == req_neg[best_b] && pos_w[best_b] >= neg_w[best_b]);
        if (pref_one) {
            self(self, fixed | bit, assign | bit);
            self(self, fixed | bit, assign & ~bit);
        } else {
            self(self, fixed | bit, assign & ~bit);
            self(self, fixed | bit, assign | bit);
        }
    };

    dfs(dfs, 0ULL, 0ULL);
    std::printf("c stats mode=bitboard_bnb nodes=%llu\n", static_cast<unsigned long long>(nodes));
}

int main(int argc, char** argv) {
    auto t_start = std::chrono::steady_clock::now();
    std::string wcnf_path;
    bool use_min = true;
    bool use_amo = true;
    bool use_exhaust = true;
    bool use_beaver = true;
    bool trace = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (std::strcmp(argv[i], "--no-exhaust") == 0) use_exhaust = false;
        else if (std::strcmp(argv[i], "--no-beaver") == 0) use_beaver = false;
        else if (std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if (argv[i][0] != '-') wcnf_path = argv[i];
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] [--no-exhaust] [--no-beaver] [--trace] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v1.5 | vars=%d hard=%zu soft=%zu base_cost=%llu parse=%.3fs\n",
                wcnf.orig_vars, wcnf.num_hard(), wcnf.soft_clauses.size(),
                static_cast<unsigned long long>(wcnf.base_cost), elapsed_sec(t_start));
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        std::printf("s UNSATISFIABLE\n");
        return 0;
    }

    uint64_t w_gcd = 0;
    for (const auto& sc : wcnf.soft_clauses) {
        w_gcd = (w_gcd == 0) ? sc.weight : std::gcd(w_gcd, sc.weight);
        if (w_gcd == 1) break;
    }
    if (w_gcd == 0) w_gcd = 1;

    bool has_model = false;
    uint64_t ub = std::numeric_limits<uint64_t>::max();
    std::vector<int8_t> best_model;

    NuWLSEngine nuwls(wcnf, w_gcd);

    // 1. Pure MaxSAT (hard == 0): BandMaxSAT-NuWLS seed + 64-bit Bitboard BnB
    if (wcnf.num_hard() == 0) {
        nuwls.search(ub, has_model, best_model, 0.25, 0.08, 0.12, 8, 20271501ULL);
        if (wcnf.orig_vars <= 64) {
            if (!has_model || ub > wcnf.base_cost) {
                solve_bitboard_bnb(wcnf, ub, has_model, best_model);
            }
            std::printf("s OPTIMUM FOUND\n");
            print_model(best_model, wcnf.orig_vars);
            return 0;
        }
    }

    bool allow_init_elim = (wcnf.hard_lits.size() <= 150000ULL) && (wcnf.orig_vars <= 40000);
    bool heavy_formula = (wcnf.hard_lits.size() > 350000ULL) || (wcnf.orig_vars > 80000);
    bool ultra_heavy = (wcnf.orig_vars > 250000) || (wcnf.hard_lits.size() > 3000000ULL);

    CaDiCaL::Solver solver;
    CaDiCaL::GlassBox::configure_maxsat(solver, allow_init_elim);

    int next_var = wcnf.orig_vars + 1;

    // 2. Stream hard clauses from flat CSR into CaDiCaL
    size_t nh = wcnf.num_hard();
    for (size_t i = 0; i < nh; ++i) {
        for (uint32_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
            solver.add(wcnf.hard_lits[idx]);
        }
        solver.add(0);
    }

    // 3. Load soft clauses, normalize weights by w_gcd
    uint64_t lb_scaled = 0;
    auto real_lb = [&]() -> uint64_t {
        return wcnf.base_cost + lb_scaled * w_gcd;
    };

    std::unordered_map<int, uint64_t> active_w;
    active_w.reserve(wcnf.soft_clauses.size() * 2 + 16);
    std::vector<int> soft_obj_lit;
    soft_obj_lit.reserve(wcnf.soft_clauses.size());
    std::unordered_map<int, std::vector<size_t>> lit_to_softs;
    lit_to_softs.reserve(wcnf.soft_clauses.size() * 2 + 16);

    auto add_obj_lit = [&](int b, uint64_t sw) {
        if (sw == 0) return;
        auto opp = active_w.find(-b);
        if (opp != active_w.end()) {
            uint64_t cancel = std::min(sw, opp->second);
            lb_scaled += cancel;
            sw -= cancel;
            opp->second -= cancel;
            if (opp->second == 0) active_w.erase(opp);
        }
        if (sw > 0) active_w[b] += sw;
    };

    for (size_t i = 0; i < wcnf.soft_clauses.size(); ++i) {
        const auto& sc = wcnf.soft_clauses[i];
        uint64_t sw = sc.weight / w_gcd;
        if (sc.lits.size() == 1) {
            int b = -sc.lits[0];
            soft_obj_lit.push_back(b);
            lit_to_softs[b].push_back(i);
            add_obj_lit(b, sw);
        } else {
            int r = next_var++;
            for (int l : sc.lits) solver.add(l);
            solver.add(r);
            solver.add(0);
            soft_obj_lit.push_back(r);
            lit_to_softs[r].push_back(i);
            add_obj_lit(r, sw);
        }
    }

    if (allow_init_elim) {
        for (const auto& kv : active_w) {
            solver.freeze(std::abs(kv.first));
        }
    }

    // Always set soft saved-phase hints on ALL objective vars before INITSAT (zero VSIDS distortion!)
    {
        std::vector<int> obj_lits;
        obj_lits.reserve(active_w.size());
        for (const auto& kv : active_w) obj_lits.push_back(kv.first);
        CaDiCaL::GlassBox::set_saved_objective_phases(solver, obj_lits);
    }

    auto extract_model = [&]() -> std::vector<int8_t> {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        int svars = solver.vars();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            if (v <= svars) m[v] = (solver.val(v) > 0) ? 1 : 0;
        }
        return m;
    };

    auto lit_satisfied_in_model = [&](int b, const std::vector<int8_t>& m) -> bool {
        if (std::abs(b) <= wcnf.orig_vars) {
            int v = std::abs(b);
            return (b > 0) ? (m[v] == 0) : (m[v] == 1);
        }
        auto it = lit_to_softs.find(b);
        if (it == lit_to_softs.end()) return false;
        for (size_t idx : it->second) {
            bool cl_sat = false;
            for (int lit : wcnf.soft_clauses[idx].lits) {
                int v = std::abs(lit);
                if (v <= wcnf.orig_vars && ((lit > 0 && m[v] == 1) || (lit < 0 && m[v] == 0))) {
                    cl_sat = true;
                    break;
                }
            }
            if (!cl_sat) return false;
        }
        return true;
    };

    // 4. Stage 1: Terminator-Capped Optimistic INITSAT -> Instant Unbiased Fallback
    if (!has_model && nh > 0) {
        int init_res = 0;

        // Phase 1A: Optimistic forced polarities with strict wall-clock Terminator (NEVER stalls > 0.25s on heavy!)
        if (active_w.size() <= 50000 && !ultra_heavy) {
            for (const auto& kv : active_w) solver.phase(-kv.first);
            WallClockTerminator term(heavy_formula ? 0.25 : 0.45);
            solver.connect_terminator(&term);
            solver.limit("conflicts", heavy_formula ? 1200 : 2500);
            init_res = solver.solve();
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
            for (const auto& kv : active_w) solver.unphase(kv.first);
        }

        // Phase 1B: Fast unbiased fallback (keeps soft phases.saved intact -> guarantees zero '-' regressions!)
        if (init_res == 0) {
            solver.limit("conflicts", heavy_formula ? 1200 : 2500);
            init_res = solver.solve();
            solver.limit("conflicts", -1);
        }

        if (init_res == 20) {
            std::printf("s UNSATISFIABLE\n");
            return 0;
        } else if (init_res == 10) {
            auto m = extract_model();
            uint64_t cost = 0;
            if (wcnf.verify_and_eval(m, cost)) {
                ub = cost;
                best_model = std::move(m);
                has_model = true;
                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                std::fflush(stdout);
            }
        }
    }

    // Lock out heavy inprocessing permanently before incremental search
    CaDiCaL::GlassBox::set_phase(solver, CaDiCaL::GlassPhase::CORE_EXTRACT);

    // Stage 2: Feasible-First BandMaxSAT + NuWLS (fast exit if cold, deep run while dropping!)
    if (has_model && ub > real_lb() && nuwls.eligible()) {
        nuwls.search(ub, has_model, best_model,
                     heavy_formula ? 1.40 : 1.95,
                     heavy_formula ? 0.16 : 0.20,
                     heavy_formula ? 0.35 : 0.48,
                     heavy_formula ? 5 : 10,
                     20271502ULL);
    }

    // Bias objective EVSIDS scores AFTER INITSAT so OLL/Beaver focus on heavy soft variables
    {
        std::vector<int> obj_lits;
        std::vector<uint64_t> obj_wts;
        obj_lits.reserve(active_w.size());
        obj_wts.reserve(active_w.size());
        for (const auto& kv : active_w) {
            obj_lits.push_back(kv.first);
            obj_wts.push_back(kv.second);
        }
        CaDiCaL::GlassBox::bias_objective_variables(solver, obj_lits, obj_wts);
    }

    uint64_t forced_units = 0;
    uint64_t beaver_drops = 0;

    // Stage 3: Alternating Prefix-Locking & Violated-First MRS-Beaver (Chunked OBV-BS)
    if (use_beaver && has_model && !active_w.empty() && ub > real_lb()) {
        bool is_weighted = false;
        for (const auto& kv : active_w) {
            if (kv.second != 1) { is_weighted = true; break; }
        }

        std::vector<std::pair<uint64_t, int>> work;
        work.reserve(active_w.size());
        for (const auto& kv : active_w) work.push_back({kv.second, kv.first});
        std::sort(work.begin(), work.end(), std::greater<>());
        if (work.size() > 8000) work.resize(8000);

        CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
        for (const auto& [w, b] : work) solver.phase(-b);

        auto t_bv = std::chrono::steady_clock::now();
        auto t_bv_imp = t_bv;
        double bv_max = ultra_heavy ? 0.30 : (heavy_formula ? 0.85 : 1.50);
        double bv_stag = ultra_heavy ? 0.12 : (heavy_formula ? 0.24 : 0.38);
        int max_iters = ultra_heavy ? 2 : (heavy_formula ? 5 : 10);
        int base_conf = heavy_formula ? 120 : 260;
        std::mt19937_64 bv_rng(1971603567ULL);

        for (int iter = 0; iter < max_iters; ++iter) {
            if (elapsed_sec(t_bv) > bv_max || ub <= real_lb()) break;
            if (iter > 0 && elapsed_sec(t_bv_imp) > bv_stag) break;

            std::vector<int> order;
            order.reserve(work.size());

            if (iter % 2 == 0) {
                // Even iters: prefix-locking order (protects satisfied prefix for FREE!)
                for (const auto& [w, b] : work) {
                    if (active_w.count(b)) order.push_back(b);
                }
                if (iter > 0 || !is_weighted) {
                    std::shuffle(order.begin(), order.end(), bv_rng);
                    if (is_weighted) {
                        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                            return std::bit_width(active_w[a]) > std::bit_width(active_w[b]);
                        });
                    }
                }
            } else {
                // Odd iters: violated-first shuffled order (snipes trade-off basins like 3fc9af17 & b80d8eab!)
                std::vector<std::pair<uint64_t, int>> viol, satl;
                for (const auto& [w, b] : work) {
                    if (!active_w.count(b)) continue;
                    if (lit_satisfied_in_model(b, best_model)) satl.push_back({w, b});
                    else viol.push_back({w, b});
                }
                std::shuffle(viol.begin(), viol.end(), bv_rng);
                std::shuffle(satl.begin(), satl.end(), bv_rng);
                if (is_weighted) {
                    std::stable_sort(viol.begin(), viol.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    std::stable_sort(satl.begin(), satl.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& [w, b] : viol) order.push_back(b);
                for (const auto& [w, b] : satl) order.push_back(b);
            }

            std::vector<int8_t> cur_m = best_model;
            std::vector<int> locked_A;
            locked_A.reserve(std::min<size_t>(order.size(), 4096));
            int calls_this_iter = 0;
            int max_calls_iter = heavy_formula ? 45 : 130;

            size_t idx = 0;
            while (idx < order.size() && calls_this_iter < max_calls_iter) {
                if (elapsed_sec(t_bv) > bv_max || ub <= real_lb()) break;
                if (calls_this_iter >= 20 && elapsed_sec(t_bv_imp) > bv_stag) break;

                int b = order[idx];
                auto ait = active_w.find(b);
                if (ait == active_w.end()) { ++idx; continue; }

                if (lit_satisfied_in_model(b, cur_m)) {
                    if (locked_A.size() < 4096) locked_A.push_back(-b);
                    ++idx;
                    continue;
                }

                std::vector<int> chunk;
                size_t scan = idx;
                size_t max_chunk = is_weighted ? 4 : 8;
                while (scan < order.size() && chunk.size() < max_chunk) {
                    int cand_b = order[scan];
                    if (active_w.count(cand_b) && !lit_satisfied_in_model(cand_b, cur_m)) {
                        chunk.push_back(cand_b);
                    }
                    ++scan;
                }

                size_t csz = chunk.size();
                while (csz >= 1 && calls_this_iter < max_calls_iter) {
                    if (elapsed_sec(t_bv) > bv_max || ub <= real_lb()) break;
                    for (int l : locked_A) solver.assume(l);
                    for (size_t k = 0; k < csz; ++k) solver.assume(-chunk[k]);
                    solver.limit("conflicts", (csz > 1) ? std::max(40, base_conf / 2) : base_conf);
                    int r = solver.solve();
                    solver.limit("conflicts", -1);
                    ++calls_this_iter;

                    if (r == 10) {
                        auto m = extract_model();
                        uint64_t cost = 0;
                        if (wcnf.verify_and_eval(m, cost)) {
                            cur_m = m;
                            if (cost < ub) {
                                ub = cost;
                                best_model = std::move(m);
                                ++beaver_drops;
                                t_bv_imp = std::chrono::steady_clock::now();
                                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                                std::fflush(stdout);
                                CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
                            }
                            for (size_t k = 0; k < csz && locked_A.size() < 4096; ++k) {
                                locked_A.push_back(-chunk[k]);
                            }
                        }
                        break;
                    } else if (r == 20 && csz == 1 && locked_A.empty()) {
                        auto it1 = active_w.find(chunk[0]);
                        if (it1 != active_w.end()) {
                            lb_scaled += it1->second;
                            active_w.erase(it1);
                            solver.add(chunk[0]);
                            solver.add(0);
                            ++forced_units;
                        }
                        break;
                    }
                    if (csz == 1) break;
                    csz /= 2;
                }
                ++idx;
            }
            base_conf = std::min(600, base_conf + 60);
        }

        for (const auto& [w, b] : work) solver.unphase(b);

        if (beaver_drops > 0 && ub > real_lb() && nuwls.eligible()) {
            nuwls.search(ub, has_model, best_model, 0.35, 0.10, 0.18, 4, 20271503ULL);
        }
    }

    std::vector<Totalizer> tots;
    std::unordered_map<int, TotRef> tot_owner;
    uint64_t hardened_units = 0;
    uint64_t exhausted_steps = 0;

    auto advance_if_totalizer = [&](int b, uint64_t delta) {
        auto it = tot_owner.find(b);
        if (it == tot_owner.end()) return;
        size_t tid = it->second.tot_id;
        int next_bound = it->second.bound_1idx + 1;
        if (next_bound <= tots[tid].size()) {
            int next_lit = tots[tid].get_output(solver, next_var, next_bound);
            active_w[next_lit] += delta;
            tot_owner[next_lit] = {tid, next_bound};
        }
    };

    auto harden_above_gap = [&]() {
        if (!has_model || ub < real_lb()) return;
        uint64_t gap_scaled = (ub - real_lb()) / w_gcd;
        std::vector<int> to_harden;
        for (const auto& kv : active_w) {
            if (kv.second > gap_scaled) to_harden.push_back(kv.first);
        }
        for (int b : to_harden) {
            auto it = active_w.find(b);
            if (it == active_w.end()) continue;
            active_w.erase(it);
            solver.add(-b);
            solver.add(0);
            ++hardened_units;
        }
    };

    harden_above_gap();

    // 5. Sign-Exact Free-Unit, AtMost1 Mutex, and Backbone Core Harvesting
    std::unordered_map<int, std::unordered_set<int>> mutex_adj;
    if (!active_w.empty() && (!has_model || real_lb() < ub)) {
        auto t_probe = std::chrono::steady_clock::now();
        std::vector<int> probe_lits;
        probe_lits.reserve(active_w.size());
        for (const auto& kv : active_w) probe_lits.push_back(kv.first);
        std::sort(probe_lits.begin(), probe_lits.end(), [&](int a, int b) {
            uint64_t wa = active_w[a], wb = active_w[b];
            return (wa != wb) ? (wa > wb) : (a < b);
        });

        size_t max_up_probes = heavy_formula ? 400 : 2500;
        if (probe_lits.size() > max_up_probes) probe_lits.resize(max_up_probes);

        std::vector<int> imp;
        for (int b : probe_lits) {
            if (elapsed_sec(t_probe) > 0.15) break;
            auto it = active_w.find(b);
            if (it == active_w.end()) continue;

            solver.assume(b);
            int pres = solver.propagate();
            if (pres == 20) {
                solver.reset_assumptions();
                active_w.erase(it);
                solver.add(-b);
                solver.add(0);
                ++forced_units;
                continue;
            }
            if (use_amo && !heavy_formula) {
                imp.clear();
                solver.implied(imp);
                for (int lit : imp) {
                    int other = -lit;
                    if (other != b && active_w.find(other) != active_w.end()) {
                        mutex_adj[b].insert(other);
                        mutex_adj[other].insert(b);
                    }
                }
            }
            solver.reset_assumptions();

            solver.assume(-b);
            int sprop = solver.propagate();
            solver.reset_assumptions();
            if (sprop == 20) {
                lb_scaled += it->second;
                active_w.erase(it);
                solver.add(b);
                solver.add(0);
                ++forced_units;
            }
        }
        harden_above_gap();
    }

    if (has_model && real_lb() >= ub) {
        std::printf("c stats mode=preproc sat_calls=0 cores=0 beaver=%llu forced=%llu hard_u=%llu t=%.3fs\n",
                    static_cast<unsigned long long>(beaver_drops),
                    static_cast<unsigned long long>(forced_units),
                    static_cast<unsigned long long>(hardened_units),
                    elapsed_sec(t_start));
        std::printf("s OPTIMUM FOUND\n");
        print_model(best_model, wcnf.orig_vars);
        return 0;
    }

    auto is_amo_clique = [&](const std::vector<int>& core) -> bool {
        if (!use_amo || core.size() < 2) return false;
        for (size_t i = 0; i < core.size(); ++i) {
            auto it = mutex_adj.find(core[i]);
            if (it == mutex_adj.end()) return false;
            for (size_t j = i + 1; j < core.size(); ++j) {
                if (it->second.find(core[j]) == it->second.end()) return false;
            }
        }
        return true;
    };

    // 6. Shuffled Core Trimming + Chunked Deletion Minimization
    std::mt19937 trim_rng(20270801U);
    auto minimize_core = [&](std::vector<int>& core) {
        if (!use_min || core.size() <= 1) return;
        auto t_min = std::chrono::steady_clock::now();

        int trim_budget = heavy_formula ? 40 : 120;
        for (int tr = 0; tr < 4 && core.size() > 1 && elapsed_sec(t_min) < 0.012; ++tr) {
            if (tr == 0) std::reverse(core.begin(), core.end());
            else std::shuffle(core.begin(), core.end(), trim_rng);

            for (int b : core) solver.assume(-b);
            solver.limit("conflicts", trim_budget);
            int tres = solver.solve();
            solver.limit("conflicts", -1);
            if (tres == 20) {
                std::vector<int> shrunk;
                shrunk.reserve(core.size());
                for (int b : core) {
                    if (solver.failed(-b)) shrunk.push_back(b);
                }
                if (shrunk.empty()) {
                    core.clear();
                    return;
                }
                bool improved = (shrunk.size() < core.size());
                core = std::move(shrunk);
                if (!improved && tr >= 1) break;
            } else {
                break;
            }
        }

        if (core.size() <= 2 || core.size() > 128) {
            std::sort(core.begin(), core.end());
            return;
        }

        std::sort(core.begin(), core.end(), [&](int a, int b) {
            uint64_t wa = active_w.count(a) ? active_w[a] : 0;
            uint64_t wb = active_w.count(b) ? active_w[b] : 0;
            return (wa != wb) ? (wa < wb) : (a < b);
        });

        int conf_budget = heavy_formula ? 25 : 60;
        if (core.size() > 20) {
            size_t chunk = std::max<size_t>(4, core.size() / 8);
            size_t pos = 0;
            while (pos < core.size() && core.size() > 12 && elapsed_sec(t_min) < 0.020) {
                size_t end = std::min(core.size(), pos + chunk);
                for (size_t j = 0; j < core.size(); ++j) {
                    if (j < pos || j >= end) solver.assume(-core[j]);
                }
                solver.limit("conflicts", conf_budget);
                int mres = solver.solve();
                solver.limit("conflicts", -1);
                if (mres == 20) {
                    std::vector<int> shrunk;
                    shrunk.reserve(core.size() - (end - pos));
                    for (size_t j = 0; j < core.size(); ++j) {
                        if ((j < pos || j >= end) && solver.failed(-core[j])) {
                            shrunk.push_back(core[j]);
                        }
                    }
                    if (shrunk.empty()) {
                        core.clear();
                        return;
                    }
                    core = std::move(shrunk);
                    chunk = std::max<size_t>(2, core.size() / 8);
                } else {
                    pos = end;
                }
            }
        }

        size_t i = 0;
        int attempts = 0;
        int max_attempts = heavy_formula ? 10 : 20;
        while (i < core.size() && core.size() > 2 && attempts < max_attempts && elapsed_sec(t_min) < 0.025) {
            ++attempts;
            for (size_t j = 0; j < core.size(); ++j) {
                if (j != i) solver.assume(-core[j]);
            }
            solver.limit("conflicts", conf_budget);
            int mres = solver.solve();
            solver.limit("conflicts", -1);
            if (mres == 20) {
                std::vector<int> shrunk;
                shrunk.reserve(core.size() - 1);
                for (size_t j = 0; j < core.size(); ++j) {
                    if (j != i && solver.failed(-core[j])) shrunk.push_back(core[j]);
                }
                if (shrunk.empty()) {
                    core.clear();
                    return;
                }
                core = std::move(shrunk);
                i = 0;
            } else {
                ++i;
            }
        }
        std::sort(core.begin(), core.end());
    };

    uint64_t strat_thresh = 1;
    for (const auto& kv : active_w) {
        if (kv.second > strat_thresh) strat_thresh = kv.second;
    }

    uint64_t sat_calls = 0;
    uint64_t cores_found = 0;
    uint64_t amo_cores = 0;

    auto print_done = [&](const char* mode) {
        std::printf("c stats mode=%s sat_calls=%llu cores=%llu beaver=%llu exhaust=%llu amo=%llu forced=%llu hard_u=%llu tot=%zu gcd=%llu t=%.3fs\n",
                    mode,
                    static_cast<unsigned long long>(sat_calls),
                    static_cast<unsigned long long>(cores_found),
                    static_cast<unsigned long long>(beaver_drops),
                    static_cast<unsigned long long>(exhausted_steps),
                    static_cast<unsigned long long>(amo_cores),
                    static_cast<unsigned long long>(forced_units),
                    static_cast<unsigned long long>(hardened_units),
                    tots.size(), static_cast<unsigned long long>(w_gcd), elapsed_sec(t_start));
        std::printf("s OPTIMUM FOUND\n");
        print_model(best_model, wcnf.orig_vars);
    };

    auto lower_strat = [&]() {
        uint64_t max_below = 0;
        for (const auto& kv : active_w) {
            if (kv.second < strat_thresh && kv.second > max_below) {
                max_below = kv.second;
            }
        }
        if (max_below == 0) {
            strat_thresh = 1;
        } else {
            strat_thresh = std::max<uint64_t>(1, std::min(max_below, strat_thresh / 2));
        }
    };

    // 7. Complete Core-Guided OLL + Exact Exhaustion + Tight Loandra Residual Switch
    while (true) {
        harden_above_gap();

        if (has_model && real_lb() >= ub) {
            print_done("oll");
            return 0;
        }

        if (active_w.empty()) {
            if (!has_model) {
                if (solver.solve() == 10) {
                    best_model = extract_model();
                    wcnf.verify_and_eval(best_model, ub);
                    has_model = true;
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                } else {
                    std::printf("s UNSATISFIABLE\n");
                    return 0;
                }
            }
            print_done("oll");
            return 0;
        }

        // Tight Loandra Residual Switch
        bool all_unit = true;
        for (const auto& kv : active_w) {
            if (kv.second != 1) { all_unit = false; break; }
        }
        if (has_model && all_unit && ub > real_lb() &&
            ((ub - real_lb()) / w_gcd) <= 12 && active_w.size() <= 350 &&
            (cores_found >= 40 && tots.size() >= 30)) {
            int gap_init = static_cast<int>((ub - real_lb()) / w_gcd);
            std::vector<int> res_lits;
            res_lits.reserve(active_w.size() * 2);
            std::unordered_set<int> res_seen;
            for (const auto& kv : active_w) {
                int b = kv.first;
                auto it = tot_owner.find(b);
                if (it == tot_owner.end()) {
                    if (res_seen.insert(b).second) res_lits.push_back(b);
                } else {
                    size_t tid = it->second.tot_id;
                    int start_k = it->second.bound_1idx;
                    int end_k = std::min(tots[tid].size(), start_k + gap_init - 1);
                    for (int bk = start_k; bk <= end_k; ++bk) {
                        int olit = tots[tid].get_output(solver, next_var, bk);
                        if (res_seen.insert(olit).second) res_lits.push_back(olit);
                    }
                }
            }
            if (res_lits.size() <= 400) {
                if (trace) {
                    std::fprintf(stderr, "[t=%.3f] LOANDRA_SWITCH gap=%d res_lits=%zu tots=%zu lb=%llu ub=%llu\n",
                                 elapsed_sec(t_start), gap_init, res_lits.size(), tots.size(),
                                 static_cast<unsigned long long>(real_lb()), static_cast<unsigned long long>(ub));
                }
                std::sort(res_lits.begin(), res_lits.end());
                Totalizer res_tot(res_lits);

                while (ub > real_lb()) {
                    int k = static_cast<int>((ub - real_lb()) / w_gcd);
                    int out_k = res_tot.get_output(solver, next_var, k);
                    solver.add(-out_k);
                    solver.add(0);

                    ++sat_calls;
                    int sres = solver.solve();
                    if (sres == 20) {
                        print_done("loandra_res_ub");
                        return 0;
                    } else if (sres == 10) {
                        auto m = extract_model();
                        uint64_t cost = 0;
                        if (!wcnf.verify_and_eval(m, cost) || cost >= ub) {
                            std::fprintf(stderr, "FATAL: Residual Totalizer model violation!\n");
                            return 2;
                        }
                        ub = cost;
                        best_model = std::move(m);
                        std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                        std::fflush(stdout);
                    } else {
                        std::printf("s UNKNOWN\n");
                        return 1;
                    }
                }
                print_done("loandra_res_ub");
                return 0;
            }
        }

        std::vector<int> stratum;
        stratum.reserve(active_w.size());
        for (const auto& kv : active_w) {
            if (kv.second >= strat_thresh) stratum.push_back(kv.first);
        }
        if (stratum.empty() && strat_thresh > 1) {
            lower_strat();
            continue;
        }
        std::sort(stratum.begin(), stratum.end(), [&](int a, int b) {
            bool ta = (tot_owner.find(a) != tot_owner.end());
            bool tb = (tot_owner.find(b) != tot_owner.end());
            if (ta != tb) return !ta;
            uint64_t wa = active_w[a], wb = active_w[b];
            if (wa != wb) return wa > wb;
            return a < b;
        });

        std::unordered_set<int> excluded;
        bool extracted_any_core = false;

        while (true) {
            std::vector<int> round_assump;
            round_assump.reserve(stratum.size());
            for (int b : stratum) {
                if (excluded.find(b) == excluded.end() && active_w.find(b) != active_w.end()) {
                    round_assump.push_back(b);
                }
            }

            if (round_assump.empty() && extracted_any_core) break;

            for (int b : round_assump) solver.assume(-b);

            ++sat_calls;
            double t_call = elapsed_sec(t_start);
            int res = solver.solve();
            if (trace) {
                std::fprintf(stderr, "[t=%.3f] call=%llu dt=%.3fs res=%d assump=%zu lb=%llu ub=%llu active=%zu tots=%zu strat=%llu\n",
                             elapsed_sec(t_start), static_cast<unsigned long long>(sat_calls),
                             elapsed_sec(t_start) - t_call, res, round_assump.size(),
                             static_cast<unsigned long long>(real_lb()),
                             has_model ? static_cast<unsigned long long>(ub) : 0ULL,
                             active_w.size(), tots.size(), static_cast<unsigned long long>(strat_thresh));
            }

            if (res == 10) {
                auto model = extract_model();
                uint64_t actual_cost = 0;
                if (!wcnf.verify_and_eval(model, actual_cost)) {
                    std::fprintf(stderr, "FATAL: SAT model violates hard clause!\n");
                    return 2;
                }
                if (!has_model || actual_cost < ub) {
                    ub = actual_cost;
                    best_model = std::move(model);
                    has_model = true;
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                    std::fflush(stdout);
                    if (nuwls.eligible() && ub > real_lb()) {
                        nuwls.search(ub, has_model, best_model, 0.25, 0.05, 0.12, 2, 20271505ULL + sat_calls);
                    }
                    harden_above_gap();
                }

                if (has_model && real_lb() >= ub) {
                    print_done("oll");
                    return 0;
                }

                if (!extracted_any_core) {
                    if (strat_thresh <= 1) {
                        print_done("oll");
                        return 0;
                    }
                    lower_strat();
                }
                break;

            } else if (res == 20) {
                std::vector<int> core;
                for (int b : round_assump) {
                    if (solver.failed(-b)) core.push_back(b);
                }

                if (core.empty()) {
                    std::printf("s UNSATISFIABLE\n");
                    return 0;
                }

                minimize_core(core);
                if (core.empty()) {
                    std::printf("s UNSATISFIABLE\n");
                    return 0;
                }

                CaDiCaL::GlassBox::bump_core_literals(solver, core);

                ++cores_found;
                extracted_any_core = true;
                for (int b : core) excluded.insert(b);

                if (trace) {
                    std::fprintf(stderr, "[t=%.3f]   core#%llu sz=%zu\n",
                                 elapsed_sec(t_start), static_cast<unsigned long long>(cores_found), core.size());
                }

                if (core.size() == 1) {
                    int b = core[0];
                    uint64_t w = active_w[b];
                    lb_scaled += w;
                    active_w.erase(b);
                    advance_if_totalizer(b, w);
                    solver.add(b);
                    solver.add(0);
                } else {
                    uint64_t w_min = std::numeric_limits<uint64_t>::max();
                    for (int b : core) {
                        uint64_t wb = active_w[b];
                        if (wb < w_min) w_min = wb;
                    }

                    lb_scaled += w_min;

                    for (int b : core) {
                        auto it = active_w.find(b);
                        it->second -= w_min;
                        if (it->second == 0) active_w.erase(it);
                        advance_if_totalizer(b, w_min);
                    }

                    if (is_amo_clique(core)) {
                        ++amo_cores;
                        for (int b : core) solver.add(b);
                        solver.add(0);
                    } else {
                        size_t new_tid = tots.size();
                        tots.emplace_back(core);

                        auto t_ex = std::chrono::steady_clock::now();
                        int bound = 2;
                        int exhaust_budget = heavy_formula ? 0 : 60;
                        while (bound <= tots[new_tid].size()) {
                            int out_k = tots[new_tid].get_output(solver, next_var, bound);
                            if (!use_exhaust) {
                                active_w[out_k] += w_min;
                                tot_owner[out_k] = {new_tid, bound};
                                break;
                            }

                            solver.assume(-out_k);
                            int eres = solver.propagate();
                            solver.reset_assumptions();

                            if (eres != 20 && exhaust_budget > 0 && elapsed_sec(t_ex) < 0.010) {
                                solver.assume(-out_k);
                                solver.limit("conflicts", exhaust_budget);
                                eres = solver.solve();
                                solver.limit("conflicts", -1);
                            }

                            if (eres == 20) {
                                lb_scaled += w_min;
                                solver.add(out_k);
                                solver.add(0);
                                ++exhausted_steps;
                                ++bound;
                                if (has_model && real_lb() >= ub) break;
                            } else {
                                if (eres == 10) {
                                    auto m = extract_model();
                                    uint64_t cost = 0;
                                    if (wcnf.verify_and_eval(m, cost) && (!has_model || cost < ub)) {
                                        ub = cost;
                                        best_model = std::move(m);
                                        has_model = true;
                                        std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                                        std::fflush(stdout);
                                    }
                                }
                                active_w[out_k] += w_min;
                                tot_owner[out_k] = {new_tid, bound};
                                break;
                            }
                        }
                    }
                }

                harden_above_gap();

                if (has_model && real_lb() >= ub) {
                    print_done("oll");
                    return 0;
                }
            } else {
                std::printf("s UNKNOWN\n");
                return 1;
            }
        }
    }
}
