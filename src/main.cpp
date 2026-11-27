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

// Exact Monotonic Binary Adder Tree for Top-Down Weighted LSU (2*c + s >= x + y + z, gated LEQ)
struct WeightedAdder {
    std::vector<int> out_bits;  // LSB to MSB (0 == constant false bit)
    bool built = false;

    static size_t estimate_bits(const std::vector<std::pair<uint64_t, int>>& wlits) {
        size_t total = 0;
        for (const auto& [w, lit] : wlits) {
            total += static_cast<size_t>(std::popcount(w));
        }
        return total;
    }

    void build(CaDiCaL::Solver& solver, int& next_var,
               const std::vector<std::pair<uint64_t, int>>& wlits) {
        if (built) return;
        built = true;
        std::vector<std::vector<int>> buckets;
        for (const auto& [w, lit] : wlits) {
            uint64_t rem = w;
            int bit = 0;
            while (rem) {
                if (rem & 1ULL) {
                    if (static_cast<size_t>(bit) >= buckets.size()) buckets.resize(bit + 1);
                    buckets[bit].push_back(lit);
                }
                rem >>= 1;
                ++bit;
            }
        }
        auto add3 = [&](int a, int b2, int d) {
            solver.add(a); solver.add(b2); solver.add(d); solver.add(0);
        };
        auto add4 = [&](int a, int b2, int d, int e) {
            solver.add(a); solver.add(b2); solver.add(d); solver.add(e); solver.add(0);
        };
        for (size_t b = 0; b < buckets.size(); ++b) {
            size_t head = 0;
            while (buckets[b].size() - head >= 2) {
                if (buckets[b].size() - head >= 3) {
                    int x = buckets[b][head++];
                    int y = buckets[b][head++];
                    int z = buckets[b][head++];
                    int s = next_var++;
                    int c = next_var++;
                    add3(-x, c, s);
                    add3(-y, c, s);
                    add3(-z, c, s);
                    add3(-x, -y, c);
                    add3(-x, -z, c);
                    add3(-y, -z, c);
                    add4(-x, -y, -z, s);
                    buckets[b].push_back(s);
                    if (b + 1 >= buckets.size()) buckets.resize(b + 2);
                    buckets[b + 1].push_back(c);
                } else {
                    int x = buckets[b][head++];
                    int y = buckets[b][head++];
                    int s = next_var++;
                    int c = next_var++;
                    add3(-x, c, s);
                    add3(-y, c, s);
                    add3(-x, -y, c);
                    buckets[b].push_back(s);
                    if (b + 1 >= buckets.size()) buckets.resize(b + 2);
                    buckets[b + 1].push_back(c);
                }
            }
            out_bits.push_back((head < buckets[b].size()) ? buckets[b][head] : 0);
        }
    }

    // Asserts (act_lit => sum <= K) using zero auxiliary comparator variables
    void add_leq_gated(CaDiCaL::Solver& solver, int act_lit, uint64_t K) const {
        if (out_bits.empty()) return;
        if (out_bits.size() < 64 && (K >> out_bits.size()) != 0) return;

        std::vector<int> higher_ones;
        higher_ones.reserve(64);
        for (int i = static_cast<int>(out_bits.size()) - 1; i >= 0; --i) {
            bool k_bit = (i < 64) ? (((K >> i) & 1ULL) != 0) : false;
            int bi = out_bits[i];
            if (k_bit) {
                if (bi == 0) break;  // Constant 0 < 1 guarantees sum < K for all lower bits
                higher_ones.push_back(bi);
            } else if (bi != 0) {
                solver.add(-act_lit);
                solver.add(-bi);
                for (int hj : higher_ones) solver.add(-hj);
                solver.add(0);
            }
        }
    }
};

// Flat-CSR O(1) sat_xor NuWeighting + Discounted-Reward BandMaxSAT with Exact O(1) Global soft_mult
struct NuWLSEngine {
    const WCNF& wcnf;
    uint64_t w_gcd = 1;
    int n = 0;
    size_t nh_raw = 0;
    size_t ns_raw = 0;
    bool is_weighted = false;
    bool built = false;
    bool ready = false;

    uint32_t nh = 0;
    uint32_t ns = 0;
    std::vector<uint32_t> h_cl_off, s_cl_off;
    std::vector<int32_t> h_cl_lits, s_cl_lits;
    std::vector<uint64_t> s_real_w;
    std::vector<double> tuned_soft_w;

    std::vector<uint32_t> h_pos_off, h_neg_off, s_pos_off, s_neg_off;
    std::vector<uint32_t> h_pos_cl, h_neg_cl, s_pos_cl, s_neg_cl;
    std::vector<int8_t> unit_fixed;

    NuWLSEngine(const WCNF& w, uint64_t gcd) : wcnf(w), w_gcd(gcd) {
        n = wcnf.orig_vars;
        nh_raw = wcnf.num_hard();
        ns_raw = wcnf.soft_clauses.size();
        for (const auto& sc : wcnf.soft_clauses) {
            if (sc.weight / w_gcd != 1) { is_weighted = true; break; }
        }
    }

    bool eligible() const {
        if (n <= 0 || ns_raw == 0) return false;
        return (n <= 1500000) && ((wcnf.hard_lits.size() + ns_raw * 2ULL) <= 10500000ULL);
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
        for (size_t i = 0; i < ns_raw; ++i) {
            sum_w += static_cast<long double>(std::max<uint64_t>(1, wcnf.soft_clauses[i].weight / w_gcd));
        }
        long double avg_w = std::max<long double>(1.0L, sum_w / static_cast<long double>(ns_raw));

        std::vector<uint32_t> sp_cnt(static_cast<size_t>(n) + 1, 0);
        std::vector<uint32_t> sn_cnt(static_cast<size_t>(n) + 1, 0);
        s_cl_off.reserve(ns_raw + 1);
        s_cl_lits.reserve(ns_raw * 2);
        s_real_w.reserve(ns_raw);
        tuned_soft_w.reserve(ns_raw);
        s_cl_off.push_back(0);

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

            double tw = 1.0;
            if (is_weighted) {
                long double sw = static_cast<long double>(std::max<uint64_t>(1, wcnf.soft_clauses[i].weight / w_gcd));
                tw = static_cast<double>(sw / avg_w);
                if (nh == 0) tw *= 1000.0;
            } else {
                tw = (nh == 0) ? 397.0 : 1.0;
            }

            s_real_w.push_back(wcnf.soft_clauses[i].weight);
            tuned_soft_w.push_back(std::max(1e-4, tw));
            for (int l : tmp) {
                s_cl_lits.push_back(l);
                if (l > 0) sp_cnt[l]++;
                else sn_cnt[-l]++;
            }
            s_cl_off.push_back(static_cast<uint32_t>(s_cl_lits.size()));
        }
        ns = static_cast<uint32_t>(s_cl_off.size() - 1);
        if (ns == 0) return;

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
                uint64_t seed, int max_restarts = 1) {
        if (nh_raw > 0 && !has_model) return;
        ensure_built();
        if (!ready) return;

        bool tiny = (n <= 200 && nh <= 1000 && ns <= 1000);
        if (tiny) {
            max_time_sec = std::min(max_time_sec, 0.012);
            cold_stag_sec = std::min(cold_stag_sec, 0.004);
            hot_stag_sec = std::min(hot_stag_sec, 0.008);
            max_restarts = 1;
        }
        if (n > 250000 && max_restarts > 2) max_restarts = 2;

        auto t0 = std::chrono::steady_clock::now();
        auto t_last_imp = t0;
        bool improved_any = false;
        std::mt19937_64 rng(seed);
        auto rand01 = [&]() -> double {
            return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        };

        const double h_inc_base = (nh == 0) ? 0.0 : (is_weighted ? 1.0 : 2.0);
        const double s_inc = is_weighted ? (nh > 0 ? 6.0 : 3.0) : 1.0;
        const double soft_inc_ratio = is_weighted ? 1.00144 : 1.00003;
        const size_t hd_thresh = (nh > 0) ? (is_weighted ? 11 : 48) : (is_weighted ? 22 : 94);
        const double rdprob = (nh > 0) ? (is_weighted ? 0.148 : 0.089) : (is_weighted ? 0.036 : 0.007);
        const double rwprob = (nh > 0) ? (is_weighted ? 0.492 : 0.091) : (is_weighted ? 0.48 : 0.047);
        const int arm_num = 12;
        const double ucb_lambda = 0.15;
        const int backward_step = 54;
        const double gamma = 0.72;
        const double max_clause_score = 81.0 * 20.0;

        std::vector<int8_t> val(static_cast<size_t>(n) + 1, 0);
        std::vector<int32_t> h_sat(nh, 0), s_sat(ns, 0);
        std::vector<int32_t> h_xor(nh, 0), s_xor(ns, 0);
        std::vector<double> h_w(nh, 1.0);
        std::vector<double> s_w;  // Only used when nh == 0 (pure MaxSAT)
        if (nh == 0) s_w.resize(ns, 1.0);

        std::vector<double> h_score(static_cast<size_t>(n) + 1, 0.0);
        std::vector<double> s_score(static_cast<size_t>(n) + 1, 0.0);
        std::vector<uint32_t> last_flip(static_cast<size_t>(n) + 1, 0);

        std::vector<uint32_t> unsat_h, unsat_s;
        std::vector<int32_t> pos_h(nh, -1), pos_s(ns, -1);

        std::vector<int32_t> good_vars;
        std::vector<int32_t> pos_good(static_cast<size_t>(n) + 1, -1);

        std::vector<double> clause_score(ns, 0.0);
        std::vector<uint32_t> selected_times(ns, 0);
        std::vector<uint32_t> selected_clauses(static_cast<size_t>(backward_step), 0);

        double soft_mult = 1.0;
        double h_inc_cur = h_inc_base;

        auto tot_score = [&](int v) -> double {
            return h_score[v] + soft_mult * s_score[v];
        };

        auto sync_good = [&](int v) {
            double eps_thr = 1e-12 * std::max(h_inc_cur, soft_mult);
            bool is_good = (unit_fixed[v] == 0) && (tot_score(v) > eps_thr);
            int32_t idx = pos_good[v];
            if (is_good && idx == -1) {
                pos_good[v] = static_cast<int32_t>(good_vars.size());
                good_vars.push_back(v);
            } else if (!is_good && idx != -1) {
                int32_t last = good_vars.back();
                good_vars[idx] = last;
                pos_good[last] = idx;
                good_vars.pop_back();
                pos_good[v] = -1;
            }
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

        for (int restart = 0; restart < max_restarts; ++restart) {
            double stag_lim_chk = improved_any ? hot_stag_sec : cold_stag_sec;
            if (elapsed_sec(t0) > max_time_sec || elapsed_sec(t_last_imp) > stag_lim_chk) break;
            if (has_model && ub <= wcnf.base_cost) break;

            soft_mult = 1.0;
            h_inc_cur = h_inc_base;
            std::fill(h_sat.begin(), h_sat.end(), 0);
            std::fill(s_sat.begin(), s_sat.end(), 0);
            std::fill(h_xor.begin(), h_xor.end(), 0);
            std::fill(s_xor.begin(), s_xor.end(), 0);
            std::fill(h_w.begin(), h_w.end(), 1.0);
            if (nh == 0) s_w = tuned_soft_w;
            std::fill(h_score.begin(), h_score.end(), 0.0);
            std::fill(s_score.begin(), s_score.end(), 0.0);
            std::fill(last_flip.begin(), last_flip.end(), 0);
            std::fill(pos_h.begin(), pos_h.end(), -1);
            std::fill(pos_s.begin(), pos_s.end(), -1);
            std::fill(pos_good.begin(), pos_good.end(), -1);
            std::fill(clause_score.begin(), clause_score.end(), 0.0);
            std::fill(selected_times.begin(), selected_times.end(), 0);
            unsat_h.clear();
            unsat_s.clear();
            good_vars.clear();

            uint32_t local_times = 0;

            if (has_model && static_cast<int>(best_model.size()) > n) {
                val = best_model;
                if (restart > 0) {
                    int kflips = std::max(2, std::min(24, n / 120));
                    for (int k = 0; k < kflips; ++k) {
                        int v = 1 + static_cast<int>(rng() % static_cast<uint64_t>(n));
                        if (unit_fixed[v] == 0) val[v] ^= 1;
                    }
                }
            } else {
                for (int v = 1; v <= n; ++v) {
                    if (unit_fixed[v] != 0) {
                        val[v] = (unit_fixed[v] > 0) ? 1 : 0;
                    } else {
                        double pw = 0.0, nw = 0.0;
                        for (uint32_t k = s_pos_off[v]; k < s_pos_off[v + 1]; ++k) pw += tuned_soft_w[s_pos_cl[k]];
                        for (uint32_t k = s_neg_off[v]; k < s_neg_off[v + 1]; ++k) nw += tuned_soft_w[s_neg_cl[k]];
                        val[v] = (pw >= nw) ? 1 : 0;
                    }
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
                double sw_ci = (nh > 0) ? tuned_soft_w[ci] : s_w[ci];
                if (sc == 0) {
                    cur_cost += s_real_w[ci];
                    add_s(ci);
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        s_score[std::abs(s_cl_lits[idx])] += sw_ci;
                    }
                } else if (sc == 1) {
                    s_score[sx] -= sw_ci;
                }
            }
            for (int v = 1; v <= n; ++v) sync_good(v);

            if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
                ub = cur_cost;
                best_model = val;
                has_model = true;
                improved_any = true;
                t_last_imp = std::chrono::steady_clock::now();
                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                std::fflush(stdout);
            }
            uint64_t pre_unsat_weight = cur_cost;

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
                    double w = h_w[ci];
                    if (sc == 0) {
                        add_h(ci);
                        h_score[v] += 2.0 * w;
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
                    double w = h_w[ci];
                    if (sc == 1) {
                        rem_h(ci);
                        h_score[v] -= 2.0 * w;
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
                    double w = (nh > 0) ? tuned_soft_w[ci] : s_w[ci];
                    if (sc == 0) {
                        cur_cost += s_real_w[ci];
                        add_s(ci);
                        s_score[v] += 2.0 * w;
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
                    double w = (nh > 0) ? tuned_soft_w[ci] : s_w[ci];
                    if (sc == 1) {
                        cur_cost -= s_real_w[ci];
                        rem_s(ci);
                        s_score[v] -= 2.0 * w;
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

            auto update_clause_weights = [&]() {
                if (nh > 0) {
                    for (uint32_t ci : unsat_h) {
                        h_w[ci] += h_inc_cur;
                        for (uint32_t idx = h_cl_off[ci]; idx < h_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(h_cl_lits[idx]);
                            h_score[u] += h_inc_cur;
                            sync_good(u);
                        }
                    }
                    // Exact O(1) Global soft_mult Update (mathematically identical to NuWeighting over ALL ns softs!)
                    if (!has_model || cur_cost >= ub) {
                        soft_mult = soft_inc_ratio * (soft_mult + 1.0);
                        if (soft_mult > 1e7) {
                            const double f = 1e-5;
                            soft_mult *= f;
                            h_inc_cur *= f;
                            for (double& x : h_w) x *= f;
                            for (double& x : h_score) x *= f;
                        }
                        double eps_thr = 1e-12 * std::max(h_inc_cur, soft_mult);
                        for (int i = static_cast<int>(good_vars.size()) - 1; i >= 0; --i) {
                            int v = good_vars[i];
                            if (tot_score(v) <= eps_thr) {
                                int last = good_vars.back();
                                good_vars[i] = last;
                                pos_good[last] = i;
                                good_vars.pop_back();
                                pos_good[v] = -1;
                            }
                        }
                        if (unsat_s.size() * 2 > static_cast<size_t>(n)) {
                            for (int v = 1; v <= n; ++v) sync_good(v);
                        } else {
                            for (uint32_t ci : unsat_s) {
                                for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                                    sync_good(std::abs(s_cl_lits[idx]));
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t ci : unsat_s) {
                        double inc = is_weighted ? tuned_soft_w[ci] : s_inc;
                        s_w[ci] += inc;
                        for (uint32_t idx = s_cl_off[ci]; idx < s_cl_off[ci + 1]; ++idx) {
                            int u = std::abs(s_cl_lits[idx]);
                            s_score[u] += inc;
                            sync_good(u);
                        }
                    }
                }
            };

            auto update_bandit_scores = [&](int64_t delta_cost) {
                uint64_t opt_ref = has_model ? std::min(ub, cur_cost) : cur_cost;
                double denom = static_cast<double>((pre_unsat_weight >= opt_ref) ? (pre_unsat_weight - opt_ref + 1ULL) : 1ULL);
                double stemp = static_cast<double>(delta_cost) / denom;
                bool exceed = false;

                if (local_times < static_cast<uint32_t>(backward_step)) {
                    for (uint32_t i = 0; i < local_times; ++i) {
                        double disc = std::pow(gamma, static_cast<int>(local_times - 1 - i));
                        uint32_t c = selected_clauses[i];
                        clause_score[c] += disc * stemp;
                        if (std::abs(clause_score[c]) > max_clause_score) exceed = true;
                    }
                } else {
                    uint32_t cur_slot = local_times % static_cast<uint32_t>(backward_step);
                    for (uint32_t i = 0; i < static_cast<uint32_t>(backward_step); ++i) {
                        if (i == cur_slot) continue;
                        int dist = (i < cur_slot)
                                       ? static_cast<int>(cur_slot - 1 - i)
                                       : static_cast<int>(cur_slot + static_cast<uint32_t>(backward_step) - 1 - i);
                        double disc = std::pow(gamma, dist);
                        uint32_t c = selected_clauses[i];
                        clause_score[c] += disc * stemp;
                        if (std::abs(clause_score[c]) > max_clause_score) exceed = true;
                    }
                }
                if (exceed) {
                    for (uint32_t c = 0; c < ns; ++c) clause_score[c] *= 0.5;
                }
            };

            uint32_t max_steps = tiny ? 20000U : 15000000U;
            uint32_t steps_since_imp = 0;
            for (uint32_t step = 1; step <= max_steps; ++step) {
                if ((step & 1023U) == 0) {
                    double stag_lim = improved_any ? hot_stag_sec : cold_stag_sec;
                    if (elapsed_sec(t0) > max_time_sec || elapsed_sec(t_last_imp) > stag_lim) break;
                    if (max_restarts > 1 && steps_since_imp > 450000U && restart + 1 < max_restarts) break;
                }
                if (unsat_h.empty() && unsat_s.empty()) break;

                int chosen_v = -1;

                if (!good_vars.empty()) {
                    size_t gsz = good_vars.size();
                    if (rand01() < rdprob) {
                        chosen_v = good_vars[rng() % gsz];
                    } else {
                        size_t samples = std::min(gsz, hd_thresh);
                        int best_v = (gsz <= hd_thresh) ? good_vars[0] : good_vars[rng() % gsz];
                        double best_sc = tot_score(best_v);
                        for (size_t k = 1; k < samples; ++k) {
                            int v = (gsz <= hd_thresh) ? good_vars[k] : good_vars[rng() % gsz];
                            double sc = tot_score(v);
                            if (sc > best_sc || (sc == best_sc && last_flip[v] < last_flip[best_v])) {
                                best_v = v;
                                best_sc = sc;
                            }
                        }
                        chosen_v = best_v;
                    }
                } else {
                    update_clause_weights();

                    if (!unsat_h.empty()) {
                        uint32_t ci = unsat_h[rng() % unsat_h.size()];
                        uint32_t beg = h_cl_off[ci], end = h_cl_off[ci + 1];
                        uint32_t len = end - beg;
                        if (len == 0) break;
                        if (rand01() < rwprob) {
                            for (int tries = 0; tries < 6; ++tries) {
                                int cand = std::abs(h_cl_lits[beg + (rng() % len)]);
                                if (unit_fixed[cand] == 0) { chosen_v = cand; break; }
                            }
                        }
                        if (chosen_v == -1) {
                            double best_sc = -1e300;
                            uint32_t best_age = std::numeric_limits<uint32_t>::max();
                            uint32_t samples = std::min<uint32_t>(len, 32U);
                            for (uint32_t k = 0; k < samples; ++k) {
                                uint32_t off = (len <= 32U) ? k : static_cast<uint32_t>(rng() % len);
                                int v = std::abs(h_cl_lits[beg + off]);
                                if (unit_fixed[v] != 0) continue;
                                double sc = tot_score(v);
                                if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                    best_sc = sc;
                                    best_age = last_flip[v];
                                    chosen_v = v;
                                }
                            }
                        }
                    } else {
                        uint32_t sel_c = unsat_s[rng() % unsat_s.size()];
                        if (unsat_s.size() > 1) {
                            uint32_t sampled[12];
                            int kcnt = std::min<int>(arm_num, static_cast<int>(unsat_s.size()));
                            sampled[0] = unsat_s[rng() % unsat_s.size()];
                            double cmin = clause_score[sampled[0]], cmax = cmin;
                            for (int i = 1; i < kcnt; ++i) {
                                sampled[i] = unsat_s[rng() % unsat_s.size()];
                                double cs = clause_score[sampled[i]];
                                if (cs < cmin) cmin = cs;
                                if (cs > cmax) cmax = cs;
                            }
                            if (cmax == cmin) {
                                sel_c = sampled[0];
                                for (int i = 1; i < kcnt; ++i) {
                                    uint32_t c = sampled[i];
                                    double wc = (nh > 0) ? tuned_soft_w[c] : s_w[c];
                                    double ws = (nh > 0) ? tuned_soft_w[sel_c] : s_w[sel_c];
                                    if (selected_times[c] < selected_times[sel_c] ||
                                        (selected_times[c] == selected_times[sel_c] && wc > ws)) {
                                        sel_c = c;
                                    }
                                }
                            } else {
                                double log_lt = std::log(static_cast<double>(local_times + 1));
                                sel_c = sampled[0];
                                double best_u = clause_score[sel_c] +
                                                ucb_lambda * std::sqrt(log_lt / static_cast<double>(selected_times[sel_c] + 1));
                                for (int i = 1; i < kcnt; ++i) {
                                    uint32_t c = sampled[i];
                                    double u = clause_score[c] +
                                               ucb_lambda * std::sqrt(log_lt / static_cast<double>(selected_times[c] + 1));
                                    if (u > best_u) {
                                        best_u = u;
                                        sel_c = c;
                                    }
                                }
                            }
                        }

                        selected_clauses[local_times % static_cast<uint32_t>(backward_step)] = sel_c;
                        selected_times[sel_c]++;
                        if (local_times > 0) {
                            int64_t delta = static_cast<int64_t>(pre_unsat_weight) - static_cast<int64_t>(cur_cost);
                            update_bandit_scores(delta);
                        }
                        pre_unsat_weight = cur_cost;
                        ++local_times;

                        uint32_t beg = s_cl_off[sel_c], end = s_cl_off[sel_c + 1];
                        uint32_t len = end - beg;
                        if (len == 0) continue;

                        if (rand01() < rwprob) {
                            for (int tries = 0; tries < 6; ++tries) {
                                int cand = std::abs(s_cl_lits[beg + (rng() % len)]);
                                if (unit_fixed[cand] == 0) { chosen_v = cand; break; }
                            }
                        }
                        if (chosen_v == -1) {
                            double best_sc = -1e300;
                            uint32_t best_age = std::numeric_limits<uint32_t>::max();
                            uint32_t samples = std::min<uint32_t>(len, 32U);
                            for (uint32_t k = 0; k < samples; ++k) {
                                uint32_t off = (len <= 32U) ? k : static_cast<uint32_t>(rng() % len);
                                int v = std::abs(s_cl_lits[beg + off]);
                                if (unit_fixed[v] != 0) continue;
                                double sc = tot_score(v);
                                if (sc > best_sc || (sc == best_sc && last_flip[v] < best_age)) {
                                    best_sc = sc;
                                    best_age = last_flip[v];
                                    chosen_v = v;
                                }
                            }
                        }
                    }
                }

                if (chosen_v <= 0) break;
                flip_var(chosen_v, step);
                ++steps_since_imp;

                if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
                    ub = cur_cost;
                    best_model = val;
                    has_model = true;
                    improved_any = true;
                    steps_since_imp = 0;
                    t_last_imp = std::chrono::steady_clock::now();
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                    std::fflush(stdout);
                    if (ub <= wcnf.base_cost) break;
                }
            }
        }

        if (improved_any && has_model) {
            uint64_t verified = 0;
            if (!wcnf.verify_and_eval(best_model, verified) || verified != ub) {
                std::fprintf(stderr, "FATAL: NuWLS incremental invariant mismatch! got=%llu expected=%llu\n",
                             static_cast<unsigned long long>(verified),
                             static_cast<unsigned long long>(ub));
                std::exit(2);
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
    bool force_lsu = false;
    bool trace = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (std::strcmp(argv[i], "--no-exhaust") == 0) use_exhaust = false;
        else if (std::strcmp(argv[i], "--no-beaver") == 0) use_beaver = false;
        else if (std::strcmp(argv[i], "--test-lsu") == 0) force_lsu = true;
        else if (std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if (argv[i][0] != '-') wcnf_path = argv[i];
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] [--no-exhaust] [--no-beaver] [--test-lsu] [--trace] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v1.9 | vars=%d hard=%zu soft=%zu base_cost=%llu parse=%.3fs\n",
                wcnf.orig_vars, wcnf.num_hard(), wcnf.soft_clauses.size(),
                static_cast<unsigned long long>(wcnf.base_cost), elapsed_sec(t_start));
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        std::printf("s UNSATISFIABLE\n");
        return 0;
    }

    uint64_t w_gcd = 0;
    size_t unit_pos_soft = 0, unit_neg_soft = 0;
    for (const auto& sc : wcnf.soft_clauses) {
        w_gcd = (w_gcd == 0) ? sc.weight : std::gcd(w_gcd, sc.weight);
        if (sc.lits.size() == 1) {
            if (sc.lits[0] > 0) ++unit_pos_soft;
            else ++unit_neg_soft;
        }
    }
    if (w_gcd == 0) w_gcd = 1;

    bool has_model = false;
    uint64_t ub = std::numeric_limits<uint64_t>::max();
    std::vector<int8_t> best_model;

    NuWLSEngine nuwls(wcnf, w_gcd);

    // 1. Pure MaxSAT (hard == 0): NuWeighting seed + 64-bit Bitboard BnB
    if (wcnf.num_hard() == 0 && !force_lsu) {
        nuwls.search(ub, has_model, best_model, 0.30, 0.08, 0.15, 20271901ULL, 1);
        if (wcnf.orig_vars <= 64) {
            if (!has_model || ub > wcnf.base_cost) {
                solve_bitboard_bnb(wcnf, ub, has_model, best_model);
            }
            std::printf("s OPTIMUM FOUND\n");
            print_model(best_model, wcnf.orig_vars);
            return 0;
        }
    }

    size_t nh = wcnf.num_hard();
    bool allow_init_elim = (wcnf.hard_lits.size() <= 150000ULL) && (wcnf.orig_vars <= 40000);
    bool heavy_formula = (wcnf.hard_lits.size() > 350000ULL) || (wcnf.orig_vars > 80000);
    bool ultra_heavy = (wcnf.orig_vars > 250000) || (wcnf.hard_lits.size() > 3000000ULL) || (nh > 1500000);
    bool use_neg_default_phase = (unit_neg_soft >= unit_pos_soft) && !ultra_heavy;

    CaDiCaL::Solver solver;
    if (use_neg_default_phase) {
        solver.set("phase", 0);
    }
    CaDiCaL::GlassBox::configure_maxsat(solver, allow_init_elim);

    int next_var = wcnf.orig_vars + 1;

    // 2. Stream hard clauses from flat CSR into CaDiCaL
    for (size_t i = 0; i < nh; ++i) {
        for (uint32_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
            solver.add(wcnf.hard_lits[idx]);
        }
        solver.add(0);
    }

    // 3. Load soft clauses, normalize weights by w_gcd, and snapshot exact initial objective for LSU
    uint64_t lb_scaled = 0;
    auto real_lb = [&]() -> uint64_t {
        return wcnf.base_cost + lb_scaled * w_gcd;
    };

    std::unordered_map<int, uint64_t> active_w;
    active_w.reserve(wcnf.soft_clauses.size() * 2 + 16);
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
            lit_to_softs[b].push_back(i);
            add_obj_lit(b, sw);
        } else {
            int r = next_var++;
            for (int l : sc.lits) solver.add(l);
            solver.add(r);
            solver.add(0);
            lit_to_softs[r].push_back(i);
            add_obj_lit(r, sw);
        }
    }

    // Exact initial objective snapshot (for sound Top-Down LSU Totalizer & Weighted Adder!)
    const uint64_t init_lb_scaled = lb_scaled;
    std::vector<std::pair<uint64_t, int>> init_obj;
    bool all_init_unit = true;
    init_obj.reserve(active_w.size());
    for (const auto& kv : active_w) {
        init_obj.push_back({kv.second, kv.first});
        if (kv.second != 1) all_init_unit = false;
    }
    std::sort(init_obj.begin(), init_obj.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });

    if (allow_init_elim) {
        for (const auto& kv : active_w) {
            solver.freeze(std::abs(kv.first));
        }
    }

    // Set soft saved phases on ALL objective vars; cap pre-INITSAT VSIDS bias to <=30k top-weight lits
    {
        std::vector<int> obj_lits;
        obj_lits.reserve(active_w.size());
        for (const auto& kv : active_w) obj_lits.push_back(kv.first);
        CaDiCaL::GlassBox::set_saved_objective_phases(solver, obj_lits);

        if ((ultra_heavy || active_w.size() > 50000) && nh <= 2500000) {
            size_t lim = std::min<size_t>(30000, init_obj.size());
            std::vector<int> blits;
            std::vector<uint64_t> bwts;
            blits.reserve(lim);
            bwts.reserve(lim);
            for (size_t i = 0; i < lim; ++i) {
                blits.push_back(init_obj[i].second);
                bwts.push_back(init_obj[i].first);
            }
            CaDiCaL::GlassBox::bias_objective_variables(solver, blits, bwts);
        }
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

    // 4. Stage 1: 4-Shot INITSAT (Optimistic -> Fallback -> Industrial Rescue -> Full Inprocessing Feasibility Loop)
    if (!has_model && nh > 0) {
        int init_res = 0;

        if (active_w.size() <= 50000 && !ultra_heavy) {
            for (const auto& kv : active_w) solver.phase(-kv.first);
            WallClockTerminator term(heavy_formula ? 0.35 : 0.55);
            solver.connect_terminator(&term);
            solver.limit("conflicts", heavy_formula ? 2000 : 3500);
            init_res = solver.solve();
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
            for (const auto& kv : active_w) solver.unphase(kv.first);
        }

        if (init_res == 0) {
            if (active_w.size() <= 50000) {
                std::vector<int> obj_lits;
                obj_lits.reserve(active_w.size());
                for (const auto& kv : active_w) obj_lits.push_back(kv.first);
                CaDiCaL::GlassBox::set_saved_objective_phases(solver, obj_lits);
            }
            int conf_b = ultra_heavy ? 1200 : (heavy_formula ? 2000 : 3500);
            WallClockTerminator term(ultra_heavy ? 1.80 : (heavy_formula ? 0.85 : 1.20));
            solver.connect_terminator(&term);
            solver.limit("conflicts", conf_b);
            init_res = solver.solve();
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
        }

        if (init_res == 0 && use_neg_default_phase) {
            solver.set("phase", 1);
            std::vector<int> obj_lits;
            obj_lits.reserve(active_w.size());
            for (const auto& kv : active_w) obj_lits.push_back(kv.first);
            CaDiCaL::GlassBox::set_saved_objective_phases(solver, obj_lits);
            WallClockTerminator term(0.90);
            solver.connect_terminator(&term);
            solver.limit("conflicts", 2000);
            init_res = solver.solve();
            solver.limit("conflicts", -1);
            solver.disconnect_terminator();
        }

        // Shot 1D: Enable CaDiCaL's industrial simplification (probe/vivify/lucky/walk + safe BVE on tiny softs)
        if (init_res == 0) {
            solver.set("lucky", 1);
            solver.set("probe", 1);
            solver.set("vivify", 1);
            solver.set("walk", 1);
            if (!allow_init_elim && active_w.size() <= 500 && nh <= 3000000) {
                for (const auto& kv : active_w) solver.freeze(std::abs(kv.first));
                solver.set("elim", 1);
            }

            int slice_conf = 20000;
            for (int round = 0; init_res == 0; ++round) {
                int target_phase = (unit_neg_soft >= unit_pos_soft) ? (round % 2) : ((round + 1) % 2);
                solver.set("phase", target_phase);
                if (round < 4) {
                    solver.limit("conflicts", slice_conf);
                    init_res = solver.solve();
                    solver.limit("conflicts", -1);
                    slice_conf *= 2;
                } else {
                    init_res = solver.solve();
                    break;
                }
            }

            solver.set("elim", 0);
            solver.set("probe", 0);
            solver.set("vivify", 0);
            solver.set("lucky", 0);
            solver.set("walk", 0);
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
    } else if (!has_model && nh == 0) {
        int init_res = solver.solve();
        if (init_res == 10) {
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

    // Stage 2: Sprint Exact-soft_mult NuWeighting + Discounted-Reward BandMaxSAT
    if (!force_lsu && has_model && ub > real_lb() && nuwls.eligible()) {
        double max_ls = ultra_heavy ? 2.20 : (heavy_formula ? 2.60 : 3.25);
        double cold_ls = heavy_formula ? 0.22 : 0.24;
        double hot_ls = (nh <= 300000) ? 1.15 : (heavy_formula ? 0.75 : 0.90);
        nuwls.search(ub, has_model, best_model, max_ls, cold_ls, hot_ls, 20271902ULL, 1);
    }

    if (!ultra_heavy && active_w.size() <= 50000) {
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

    // Reusable MRS-Beaver + Photo-Finish Sweeper
    auto run_mrs_beaver_wave = [&](double bv_max, double bv_stag, int max_iters, int start_conf,
                                   int max_calls_iter, uint64_t seed_salt) -> uint64_t {
        if (!use_beaver || !has_model || active_w.empty() || ub <= real_lb()) return 0;

        uint64_t drops_this_wave = 0;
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
        int base_conf = start_conf;
        std::mt19937_64 bv_rng(1971603567ULL ^ seed_salt);

        for (int iter = 0; iter < max_iters; ++iter) {
            if (elapsed_sec(t_bv) > bv_max || ub <= real_lb()) break;
            if (iter > 0 && elapsed_sec(t_bv_imp) > bv_stag) break;

            std::vector<int> order;
            order.reserve(work.size());

            if (iter % 2 == 0) {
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
                                ++drops_this_wave;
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
            base_conf = std::min(2000, base_conf + 100);
        }

        if (!ultra_heavy && ub > real_lb() && ((ub - real_lb()) / w_gcd) <= 25) {
            auto t_pf = std::chrono::steady_clock::now();
            CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
            for (const auto& [w, b] : work) {
                if (elapsed_sec(t_pf) > 0.25 || ub <= real_lb()) break;
                if (!active_w.count(b) || lit_satisfied_in_model(b, best_model)) continue;
                solver.assume(-b);
                solver.limit("conflicts", 250);
                int r = solver.solve();
                solver.limit("conflicts", -1);
                if (r == 10) {
                    auto m = extract_model();
                    uint64_t cost = 0;
                    if (wcnf.verify_and_eval(m, cost) && cost < ub) {
                        ub = cost;
                        best_model = std::move(m);
                        ++beaver_drops;
                        ++drops_this_wave;
                        std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                        std::fflush(stdout);
                        CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
                    }
                }
            }
        }

        for (const auto& [w, b] : work) solver.unphase(b);
        return drops_this_wave;
    };

    // Stage 3: Initial Sprint MRS-Beaver Pass
    if (!force_lsu) {
        double bv_max = ultra_heavy ? 0.30 : (heavy_formula ? 0.85 : 1.45);
        double bv_stag = ultra_heavy ? 0.12 : (heavy_formula ? 0.24 : 0.38);
        int max_iters = ultra_heavy ? 2 : (heavy_formula ? 5 : 10);
        int base_conf = heavy_formula ? 120 : 260;
        int max_calls_iter = heavy_formula ? 45 : 130;
        uint64_t drops = run_mrs_beaver_wave(bv_max, bv_stag, max_iters, base_conf, max_calls_iter, 0ULL);
        if (drops > 0 && ub > real_lb() && nuwls.eligible()) {
            nuwls.search(ub, has_model, best_model, 0.45, 0.10, 0.22, 20271903ULL, 1);
        }
    }

    std::vector<Totalizer> tots;
    std::unordered_map<int, TotRef> tot_owner;
    uint64_t hardened_units = 0;
    uint64_t exhausted_steps = 0;

    // Persistent Top-Down LSU state (gated by lsu_act so OLL stays 100% isolated!)
    int lsu_act = 0;
    std::unique_ptr<Totalizer> lsu_tot;
    WeightedAdder lsu_adder;
    uint64_t lsu_last_bound_K = std::numeric_limits<uint64_t>::max();
    bool lsu_eligible_uw = all_init_unit && init_obj.size() >= 2 && init_obj.size() <= 4000;
    bool lsu_eligible_w = !all_init_unit && init_obj.size() >= 2 && init_obj.size() <= 3000 &&
                          WeightedAdder::estimate_bits(init_obj) <= 16000;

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
    if (!force_lsu && !active_w.empty() && (!has_model || real_lb() < ub)) {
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
    double next_anytime_wave_t = force_lsu ? 0.0 : 4.25;
    int anytime_wave_id = 0;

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

    // Persistent Top-Down LSU Slice (returns true iff optimality was proven!)
    auto run_lsu_slice = [&](double lsu_budget) -> bool {
        if (!has_model || ub <= real_lb()) return false;
        if (!lsu_eligible_uw && !lsu_eligible_w) return false;

        if (lsu_act == 0) lsu_act = next_var++;
        if (lsu_eligible_uw && !lsu_tot) {
            std::vector<int> ulits;
            ulits.reserve(init_obj.size());
            for (const auto& [w, b] : init_obj) ulits.push_back(b);
            lsu_tot = std::make_unique<Totalizer>(ulits);
        } else if (lsu_eligible_w && !lsu_adder.built) {
            lsu_adder.build(solver, next_var, init_obj);
        }

        auto t_lsu = std::chrono::steady_clock::now();
        CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
        for (const auto& [w, b] : init_obj) solver.phase(-b);

        bool proved_opt = false;
        while (ub > real_lb() && elapsed_sec(t_lsu) < lsu_budget) {
            uint64_t target_ub_scaled = (ub - wcnf.base_cost) / w_gcd;
            if (target_ub_scaled <= init_lb_scaled) {
                proved_opt = true;
                break;
            }
            uint64_t K = target_ub_scaled - init_lb_scaled - 1;
            if (K < lsu_last_bound_K) {
                if (lsu_eligible_uw) {
                    if (K + 1 <= static_cast<uint64_t>(lsu_tot->size())) {
                        int out_k = lsu_tot->get_output(solver, next_var, static_cast<int>(K + 1));
                        solver.add(-lsu_act);
                        solver.add(-out_k);
                        solver.add(0);
                    }
                } else {
                    lsu_adder.add_leq_gated(solver, lsu_act, K);
                }
                lsu_last_bound_K = K;
            }

            solver.assume(lsu_act);
            ++sat_calls;
            double rem = lsu_budget - elapsed_sec(t_lsu);
            if (rem <= 0.05) {
                solver.reset_assumptions();
                break;
            }
            WallClockTerminator lsu_term(rem);
            solver.connect_terminator(&lsu_term);
            int lres = solver.solve();
            solver.disconnect_terminator();

            if (lres == 20) {
                proved_opt = true;
                break;
            } else if (lres == 10) {
                auto m = extract_model();
                uint64_t cost = 0;
                if (!wcnf.verify_and_eval(m, cost) || cost >= ub) {
                    std::fprintf(stderr, "FATAL: LSU model violation! cost=%llu ub=%llu\n",
                                 static_cast<unsigned long long>(cost),
                                 static_cast<unsigned long long>(ub));
                    std::exit(2);
                }
                ub = cost;
                best_model = std::move(m);
                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                std::fflush(stdout);
                CaDiCaL::GlassBox::set_saved_model_phases(solver, best_model, wcnf.orig_vars);
            } else {
                break;
            }
        }

        for (const auto& [w, b] : init_obj) solver.unphase(b);
        return proved_opt;
    };

    // 7. Complete Core-Guided OLL + Progressive Long-Horizon Anytime Escalation (NuWLS + MRS-Beaver + Persistent LSU)
    while (true) {
        harden_above_gap();

        if (has_model && real_lb() >= ub) {
            print_done("oll");
            return 0;
        }

        if (has_model && ub > real_lb() && elapsed_sec(t_start) >= next_anytime_wave_t) {
            ++anytime_wave_id;
            uint64_t ub_before = ub;

            // Wave A: Deep Multi-Restart O(1)-soft_mult NuWeighting + BandMaxSAT
            if (!force_lsu && nuwls.eligible()) {
                double ls_budget = std::min(12.0, 3.0 + 1.8 * anytime_wave_id);
                nuwls.search(ub, has_model, best_model,
                             ls_budget, 0.45, 1.60,
                             20271910ULL + static_cast<uint64_t>(anytime_wave_id) * 97ULL,
                             8);
                harden_above_gap();
                if (real_lb() >= ub) {
                    print_done("oll");
                    return 0;
                }
            }

            // Wave B: Deep MRS-Beaver Upper-Bound Tightening Wave
            if (!force_lsu && !active_w.empty() && ub > real_lb()) {
                double bv_budget = std::min(6.5, 2.0 + 0.9 * anytime_wave_id);
                uint64_t bdrops = run_mrs_beaver_wave(
                    bv_budget, 0.75, 12, 500 + anytime_wave_id * 300, 180,
                    static_cast<uint64_t>(anytime_wave_id) * 1337ULL);
                if (bdrops > 0 && ub > real_lb() && nuwls.eligible()) {
                    nuwls.search(ub, has_model, best_model,
                                 1.8, 0.30, 0.70,
                                 20271999ULL + static_cast<uint64_t>(anytime_wave_id), 3);
                }
                harden_above_gap();
                if (real_lb() >= ub) {
                    print_done("oll");
                    return 0;
                }
            }

            // Wave C: Persistent Gated Top-Down LSU (Unweighted Totalizer OR Exact Weighted Binary Adder!)
            if (ub > real_lb() && (lsu_eligible_uw || lsu_eligible_w)) {
                double lsu_budget = force_lsu ? 10.0 : std::min(14.0, 3.5 + 2.5 * anytime_wave_id);
                if (run_lsu_slice(lsu_budget)) {
                    print_done(lsu_eligible_uw ? "lsu_tot_opt" : "lsu_adder_opt");
                    return 0;
                }
                harden_above_gap();
                if (real_lb() >= ub) {
                    print_done("oll");
                    return 0;
                }
            }

            double oll_slice = (ub < ub_before) ? 2.0 : std::min(8.0, 3.0 + 1.0 * anytime_wave_id);
            next_anytime_wave_t = elapsed_sec(t_start) + oll_slice;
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
            if (has_model && ub > real_lb() && elapsed_sec(t_start) >= next_anytime_wave_t) {
                break;
            }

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
            int res = 0;
            // Strict WallClockTerminator on ALL OLL calls when has_model (prevents pre-4s calls from blocking waves!)
            if (has_model && ub > real_lb()) {
                double rem = next_anytime_wave_t - t_call;
                if (rem <= 0.02) {
                    solver.reset_assumptions();
                    break;
                }
                WallClockTerminator slice_term(rem);
                solver.connect_terminator(&slice_term);
                res = solver.solve();
                solver.disconnect_terminator();
            } else {
                res = solver.solve();
            }

            if (trace) {
                std::fprintf(stderr, "[t=%.3f] call=%llu dt=%.3fs res=%d assump=%zu lb=%llu ub=%llu active=%zu tots=%zu strat=%llu\n",
                             elapsed_sec(t_start), static_cast<unsigned long long>(sat_calls),
                             elapsed_sec(t_start) - t_call, res, round_assump.size(),
                             static_cast<unsigned long long>(real_lb()),
                             has_model ? static_cast<unsigned long long>(ub) : 0ULL,
                             active_w.size(), tots.size(), static_cast<unsigned long long>(strat_thresh));
            }

            if (res == 0) {
                break;
            } else if (res == 10) {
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
                        nuwls.search(ub, has_model, best_model, 0.30, 0.05, 0.14, 20271905ULL + sat_calls, 1);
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
                    if (has_model) { print_done("oll"); return 0; }
                    std::printf("s UNSATISFIABLE\n");
                    return 0;
                }

                minimize_core(core);
                if (core.empty()) {
                    if (has_model) { print_done("oll"); return 0; }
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
