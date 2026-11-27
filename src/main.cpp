#include <algorithm>
#include <bit>
#include <chrono>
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

// NuWeighting-style Clause-Weighted Local Search with BMS sampling & flip-age tabu tie-breaking
static void run_nuweighting_ls(const WCNF& wcnf, uint64_t w_gcd,
                               uint64_t& ub, bool& has_model,
                               std::vector<int8_t>& best_model,
                               double time_cap_sec, int max_restarts) {
    int n = wcnf.orig_vars;
    size_t nh = wcnf.num_hard();
    size_t ns = wcnf.soft_clauses.size();
    if (n <= 0 || ns == 0) return;
    if (nh > 0 && !has_model) return;  // On partial MaxSAT, always seed from a feasible SAT model
    if (n > 100000 || (wcnf.hard_lits.size() + ns * 3) > 1000000) return;

    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<size_t>> h_pos(n + 1), h_neg(n + 1);
    for (size_t i = 0; i < nh; ++i) {
        for (uint32_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
            int l = wcnf.hard_lits[idx];
            if (l > 0) h_pos[l].push_back(i);
            else h_neg[-l].push_back(i);
        }
    }

    std::vector<std::vector<size_t>> s_pos(n + 1), s_neg(n + 1);
    std::vector<uint64_t> base_soft_dw(ns, 1);
    uint64_t max_scaled_w = 1;
    for (size_t i = 0; i < ns; ++i) {
        uint64_t sw = std::max<uint64_t>(1, wcnf.soft_clauses[i].weight / w_gcd);
        if (sw > 1000000ULL) sw = 1000000ULL;
        base_soft_dw[i] = sw;
        if (sw > max_scaled_w) max_scaled_w = sw;
        for (int l : wcnf.soft_clauses[i].lits) {
            if (l > 0) s_pos[l].push_back(i);
            else s_neg[-l].push_back(i);
        }
    }

    std::mt19937_64 rng(20271001ULL);
    std::vector<int8_t> val(n + 1, 0);
    std::vector<int> h_sat(nh, 0), s_sat(ns, 0);
    std::vector<size_t> unsat_h, unsat_s;
    std::vector<int> pos_h(nh, -1), pos_s(ns, -1);
    std::vector<uint64_t> soft_dw = base_soft_dw;
    std::vector<uint32_t> last_flip(n + 1, 0);

    auto add_h = [&](size_t ci) {
        if (pos_h[ci] == -1) {
            pos_h[ci] = static_cast<int>(unsat_h.size());
            unsat_h.push_back(ci);
        }
    };
    auto rem_h = [&](size_t ci) {
        int idx = pos_h[ci];
        if (idx != -1) {
            size_t last = unsat_h.back();
            unsat_h[idx] = last;
            pos_h[last] = idx;
            unsat_h.pop_back();
            pos_h[ci] = -1;
        }
    };
    auto add_s = [&](size_t ci) {
        if (pos_s[ci] == -1) {
            pos_s[ci] = static_cast<int>(unsat_s.size());
            unsat_s.push_back(ci);
        }
    };
    auto rem_s = [&](size_t ci) {
        int idx = pos_s[ci];
        if (idx != -1) {
            size_t last = unsat_s.back();
            unsat_s[idx] = last;
            pos_s[last] = idx;
            unsat_s.pop_back();
            pos_s[ci] = -1;
        }
    };

    for (int restart = 0; restart < max_restarts; ++restart) {
        if (elapsed_sec(t0) > time_cap_sec) break;

        std::fill(h_sat.begin(), h_sat.end(), 0);
        std::fill(s_sat.begin(), s_sat.end(), 0);
        std::fill(pos_h.begin(), pos_h.end(), -1);
        std::fill(pos_s.begin(), pos_s.end(), -1);
        std::fill(last_flip.begin(), last_flip.end(), 0);
        unsat_h.clear();
        unsat_s.clear();
        soft_dw = base_soft_dw;
        uint64_t hard_dw = max_scaled_w * 8ULL + 20ULL;

        if (has_model && static_cast<int>(best_model.size()) > n) {
            val = best_model;
            if (restart > 0) {
                // Small feasible-neighborhood perturbation
                int flips = std::max(1, std::min(12, n / 40));
                for (int k = 0; k < flips; ++k) {
                    int v = 1 + static_cast<int>(rng() % static_cast<uint64_t>(n));
                    val[v] ^= 1;
                }
            }
        } else if (restart == 0) {
            for (int v = 1; v <= n; ++v) {
                uint64_t pw = 0, nw = 0;
                for (size_t ci : s_pos[v]) pw += base_soft_dw[ci];
                for (size_t ci : s_neg[v]) nw += base_soft_dw[ci];
                val[v] = (pw >= nw) ? 1 : 0;
            }
        } else {
            for (int v = 1; v <= n; ++v) val[v] = static_cast<int8_t>(rng() & 1ULL);
        }

        for (size_t i = 0; i < nh; ++i) {
            int sc = 0;
            for (uint32_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
                int l = wcnf.hard_lits[idx];
                int v = std::abs(l);
                if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) ++sc;
            }
            h_sat[i] = sc;
            if (sc == 0) add_h(i);
        }

        uint64_t cur_cost = wcnf.base_cost;
        for (size_t i = 0; i < ns; ++i) {
            int sc = 0;
            for (int l : wcnf.soft_clauses[i].lits) {
                int v = std::abs(l);
                if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) ++sc;
            }
            s_sat[i] = sc;
            if (sc == 0) {
                cur_cost += wcnf.soft_clauses[i].weight;
                add_s(i);
            }
        }

        if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
            uint64_t verified = 0;
            if (wcnf.verify_and_eval(val, verified) && (!has_model || verified < ub)) {
                ub = verified;
                best_model = val;
                has_model = true;
                std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                std::fflush(stdout);
            }
        }

        int max_flips = std::min<int>(35000, std::max<int>(4000, n * 150));
        for (int step = 1; step <= max_flips; ++step) {
            if ((step & 255) == 0 && elapsed_sec(t0) > time_cap_sec) break;
            if (unsat_h.empty() && unsat_s.empty()) break;

            bool pick_hard = !unsat_h.empty();
            int chosen_v = -1;
            int64_t best_delta = std::numeric_limits<int64_t>::max();
            uint32_t best_flip_age = std::numeric_limits<uint32_t>::max();

            auto eval_var = [&](int v) -> int64_t {
                int64_t delta = 0;
                const auto& h_lose = (val[v] == 1) ? h_pos[v] : h_neg[v];
                const auto& h_gain = (val[v] == 1) ? h_neg[v] : h_pos[v];
                for (size_t idx : h_lose) if (h_sat[idx] == 1) delta += static_cast<int64_t>(hard_dw);
                for (size_t idx : h_gain) if (h_sat[idx] == 0) delta -= static_cast<int64_t>(hard_dw);

                const auto& s_lose = (val[v] == 1) ? s_pos[v] : s_neg[v];
                const auto& s_gain = (val[v] == 1) ? s_neg[v] : s_pos[v];
                for (size_t idx : s_lose) if (s_sat[idx] == 1) delta += static_cast<int64_t>(soft_dw[idx]);
                for (size_t idx : s_gain) if (s_sat[idx] == 0) delta -= static_cast<int64_t>(soft_dw[idx]);
                return delta;
            };

            if (pick_hard) {
                size_t ci = unsat_h[rng() % unsat_h.size()];
                uint32_t beg = wcnf.hard_offsets[ci], end = wcnf.hard_offsets[ci + 1];
                if (beg == end) break;
                uint32_t len = end - beg;
                chosen_v = std::abs(wcnf.hard_lits[beg + (rng() % len)]);
                if ((rng() % 100) >= 12) {
                    uint32_t samples = std::min<uint32_t>(len, 24U);
                    for (uint32_t k = 0; k < samples; ++k) {
                        uint32_t off = (len <= 24U) ? k : static_cast<uint32_t>(rng() % len);
                        int v = std::abs(wcnf.hard_lits[beg + off]);
                        int64_t d = eval_var(v);
                        if (d < best_delta || (d == best_delta && last_flip[v] < best_flip_age)) {
                            best_delta = d;
                            best_flip_age = last_flip[v];
                            chosen_v = v;
                        }
                    }
                }
            } else {
                size_t ci = unsat_s[rng() % unsat_s.size()];
                const auto& cl = wcnf.soft_clauses[ci].lits;
                if (cl.empty()) continue;
                uint32_t len = static_cast<uint32_t>(cl.size());
                chosen_v = std::abs(cl[rng() % len]);
                if ((rng() % 100) >= 15) {
                    uint32_t samples = std::min<uint32_t>(len, 24U);
                    for (uint32_t k = 0; k < samples; ++k) {
                        uint32_t off = (len <= 24U) ? k : static_cast<uint32_t>(rng() % len);
                        int v = std::abs(cl[off]);
                        int64_t d = eval_var(v);
                        if (d < best_delta || (d == best_delta && last_flip[v] < best_flip_age)) {
                            best_delta = d;
                            best_flip_age = last_flip[v];
                            chosen_v = v;
                        }
                    }
                }
            }

            // NuWeighting dynamic weight smoothing on local minima
            if (best_delta >= 0) {
                if (!unsat_h.empty()) {
                    hard_dw += max_scaled_w * 2ULL + 5ULL;
                } else {
                    size_t bump_cnt = std::min<size_t>(10, unsat_s.size());
                    for (size_t k = 0; k < bump_cnt; ++k) {
                        size_t uci = unsat_s[rng() % unsat_s.size()];
                        soft_dw[uci] += std::max<uint64_t>(1, base_soft_dw[uci]);
                    }
                }
            }

            const auto& h_lose = (val[chosen_v] == 1) ? h_pos[chosen_v] : h_neg[chosen_v];
            const auto& h_gain = (val[chosen_v] == 1) ? h_neg[chosen_v] : h_pos[chosen_v];
            for (size_t idx : h_lose) if (--h_sat[idx] == 0) add_h(idx);
            for (size_t idx : h_gain) if (++h_sat[idx] == 1) rem_h(idx);

            const auto& s_lose = (val[chosen_v] == 1) ? s_pos[chosen_v] : s_neg[chosen_v];
            const auto& s_gain = (val[chosen_v] == 1) ? s_neg[chosen_v] : s_pos[chosen_v];
            for (size_t idx : s_lose) {
                if (--s_sat[idx] == 0) {
                    cur_cost += wcnf.soft_clauses[idx].weight;
                    add_s(idx);
                }
            }
            for (size_t idx : s_gain) {
                if (++s_sat[idx] == 1) {
                    cur_cost -= wcnf.soft_clauses[idx].weight;
                    rem_s(idx);
                }
            }
            val[chosen_v] ^= 1;
            last_flip[chosen_v] = static_cast<uint32_t>(step);

            if (unsat_h.empty() && (!has_model || cur_cost < ub)) {
                uint64_t verified = 0;
                if (wcnf.verify_and_eval(val, verified) && (!has_model || verified < ub)) {
                    ub = verified;
                    best_model = val;
                    has_model = true;
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                    std::fflush(stdout);
                }
            }
        }
    }
}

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
    bool use_linearsu = true;
    bool trace = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (std::strcmp(argv[i], "--no-exhaust") == 0) use_exhaust = false;
        else if (std::strcmp(argv[i], "--no-linearsu") == 0) use_linearsu = false;
        else if (std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if (argv[i][0] != '-') wcnf_path = argv[i];
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] [--no-exhaust] [--no-linearsu] [--trace] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v1.0 | vars=%d hard=%zu soft=%zu base_cost=%llu parse=%.3fs\n",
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

    // 1. Pure MaxSAT (hard == 0): NuWeighting LS seed + 64-bit Bitboard BnB
    if (wcnf.num_hard() == 0) {
        run_nuweighting_ls(wcnf, w_gcd, ub, has_model, best_model, 0.10, 6);
        if (wcnf.orig_vars <= 64) {
            if (!has_model || ub > wcnf.base_cost) {
                solve_bitboard_bnb(wcnf, ub, has_model, best_model);
            }
            std::printf("s OPTIMUM FOUND\n");
            print_model(best_model, wcnf.orig_vars);
            return 0;
        }
    }

    bool allow_init_elim = (wcnf.hard_lits.size() <= 1500000ULL) && (wcnf.orig_vars <= 150000);
    bool heavy_formula = (wcnf.hard_lits.size() > 350000ULL) || (wcnf.orig_vars > 80000);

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

    // 3. Load soft clauses, normalize weights by w_gcd, and freeze objective variables
    uint64_t lb_scaled = 0;
    auto real_lb = [&]() -> uint64_t {
        return wcnf.base_cost + lb_scaled * w_gcd;
    };

    std::unordered_map<int, uint64_t> active_w;
    active_w.reserve(wcnf.soft_clauses.size() * 2 + 16);
    std::vector<int> soft_obj_lit;
    soft_obj_lit.reserve(wcnf.soft_clauses.size());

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

    for (const auto& sc : wcnf.soft_clauses) {
        uint64_t sw = sc.weight / w_gcd;
        if (sc.lits.size() == 1) {
            int b = -sc.lits[0];
            soft_obj_lit.push_back(b);
            add_obj_lit(b, sw);
        } else {
            int r = next_var++;
            for (int l : sc.lits) solver.add(l);
            solver.add(r);
            solver.add(0);
            soft_obj_lit.push_back(r);
            add_obj_lit(r, sw);
        }
    }

    if (allow_init_elim) {
        for (const auto& kv : active_w) {
            solver.freeze(std::abs(kv.first));
        }
    }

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

    auto extract_model = [&]() -> std::vector<int8_t> {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        int svars = solver.vars();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            if (v <= svars) m[v] = (solver.val(v) > 0) ? 1 : 0;
        }
        return m;
    };

    // 4. Stage 1: INITSAT feasibility solve -> Feasibility-Seeded NuWeighting Local Search
    if (!has_model && nh > 0) {
        solver.limit("conflicts", heavy_formula ? 1200 : 2500);
        int init_res = solver.solve();
        solver.limit("conflicts", -1);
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
                // Seed NuWeighting LS directly from the verified SAT model (unsat_h == 0)!
                run_nuweighting_ls(wcnf, w_gcd, ub, has_model, best_model,
                                   heavy_formula ? 0.12 : 0.25,
                                   heavy_formula ? 3 : 6);
            }
        }
    }

    // Lock out heavy inprocessing permanently before incremental search
    CaDiCaL::GlassBox::set_phase(solver, CaDiCaL::GlassPhase::CORE_EXTRACT);

    // Native C++ 2-Watched-Literal Totalizer LINEARSU UB Descent (zero virtual callback overhead!)
    uint64_t linearsu_drops = 0;
    bool initial_all_unit = true;
    for (const auto& kv : active_w) {
        if (kv.second != 1) { initial_all_unit = false; break; }
    }

    if (use_linearsu && has_model && initial_all_unit && ub > real_lb() &&
        active_w.size() >= 2 && active_w.size() <= 900) {
        uint64_t gap0 = (ub - real_lb()) / w_gcd;
        if (gap0 >= 1 && gap0 <= 450) {
            std::vector<int> root_lits;
            root_lits.reserve(active_w.size());
            for (const auto& kv : active_w) root_lits.push_back(kv.first);
            std::sort(root_lits.begin(), root_lits.end());

            Totalizer root_tot(root_lits);
            auto t_lsu = std::chrono::steady_clock::now();
            double lsu_cap = heavy_formula ? 0.20 : 0.45;
            int lsu_budget = heavy_formula ? 120 : 250;

            while (elapsed_sec(t_lsu) < lsu_cap && ub > real_lb()) {
                uint64_t cur_gap = (ub - real_lb()) / w_gcd;
                if (cur_gap == 0) break;

                // Permanently forbid cost > ub (100% sound: best_model satisfies sum <= cur_gap)
                if (cur_gap < static_cast<uint64_t>(root_tot.size())) {
                    int out_keep = root_tot.get_output(solver, next_var, static_cast<int>(cur_gap + 1));
                    solver.add(-out_keep);
                    solver.add(0);
                }

                // Assume sum <= cur_gap - 1 (cost < ub)
                int out_strict = root_tot.get_output(solver, next_var, static_cast<int>(cur_gap));
                solver.assume(-out_strict);
                for (int v = 1; v <= wcnf.orig_vars; ++v) {
                    solver.phase(best_model[v] == 1 ? v : -v);
                }
                solver.limit("conflicts", lsu_budget);
                int lres = solver.solve();
                solver.limit("conflicts", -1);

                if (lres == 10) {
                    auto m = extract_model();
                    uint64_t cost = 0;
                    if (wcnf.verify_and_eval(m, cost) && cost < ub) {
                        ub = cost;
                        best_model = std::move(m);
                        ++linearsu_drops;
                        std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                        std::fflush(stdout);
                    } else {
                        break;
                    }
                } else if (lres == 20) {
                    std::printf("c stats mode=linearsu_exact lsu_drops=%llu t=%.3fs\n",
                                static_cast<unsigned long long>(linearsu_drops), elapsed_sec(t_start));
                    std::printf("s OPTIMUM FOUND\n");
                    print_model(best_model, wcnf.orig_vars);
                    return 0;
                } else {
                    break;
                }
            }
        }
    }

    // Fast Clause-Aware Trim-SAT when LINEARSU didn't run (e.g., weighted instances)
    if (has_model && !active_w.empty() && !heavy_formula && ub > real_lb() && linearsu_drops == 0) {
        auto clause_sat_in_best = [&](size_t idx) -> bool {
            for (int lit : wcnf.soft_clauses[idx].lits) {
                int v = std::abs(lit);
                if (v <= wcnf.orig_vars) {
                    bool tv = (lit > 0) ? (best_model[v] == 1) : (best_model[v] == 0);
                    if (tv) return true;
                }
            }
            return false;
        };

        std::unordered_set<int> locked_set;
        std::vector<int> locked;
        std::unordered_set<int> cand_seen;
        std::vector<std::pair<uint64_t, int>> cand;

        for (size_t i = 0; i < wcnf.soft_clauses.size(); ++i) {
            int b = soft_obj_lit[i];
            auto it = active_w.find(b);
            if (it == active_w.end()) continue;
            if (clause_sat_in_best(i)) {
                if (locked_set.insert(b).second) locked.push_back(-b);
            } else {
                if (cand_seen.insert(b).second) cand.push_back({it->second, b});
            }
        }
        std::sort(cand.begin(), cand.end(), std::greater<>());
        if (cand.size() > 60) cand.resize(60);

        auto t_trim = std::chrono::steady_clock::now();
        for (const auto& [w, b] : cand) {
            if (elapsed_sec(t_trim) > 0.16 || ub <= real_lb()) break;
            if (locked_set.count(b)) continue;
            for (int l : locked) solver.assume(l);
            solver.assume(-b);
            solver.limit("conflicts", 100);
            int tres = solver.solve();
            solver.limit("conflicts", -1);
            if (tres == 10) {
                locked_set.insert(b);
                locked.push_back(-b);
                auto m = extract_model();
                uint64_t cost = 0;
                if (wcnf.verify_and_eval(m, cost) && cost < ub) {
                    ub = cost;
                    best_model = std::move(m);
                    std::printf("o %llu\n", static_cast<unsigned long long>(ub));
                    std::fflush(stdout);
                }
            }
        }
    }

    std::vector<Totalizer> tots;
    std::unordered_map<int, TotRef> tot_owner;
    uint64_t hardened_units = 0;
    uint64_t forced_units = 0;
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
    if (!active_w.empty()) {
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

        if (nh <= 50000 && active_w.size() <= 250 && (!has_model || real_lb() < ub)) {
            std::vector<int> bb_lits;
            bb_lits.reserve(active_w.size());
            for (const auto& kv : active_w) bb_lits.push_back(kv.first);
            std::sort(bb_lits.begin(), bb_lits.end(), [&](int a, int b) {
                return active_w[a] > active_w[b];
            });
            for (int b : bb_lits) {
                if (elapsed_sec(t_probe) > 0.25 || (has_model && real_lb() >= ub)) break;
                auto it = active_w.find(b);
                if (it == active_w.end()) continue;
                solver.assume(-b);
                solver.limit("conflicts", 60);
                int bres = solver.solve();
                solver.limit("conflicts", -1);
                if (bres == 20) {
                    lb_scaled += it->second;
                    active_w.erase(it);
                    solver.add(b);
                    solver.add(0);
                    ++forced_units;
                } else if (bres == 10) {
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
            }
        }
        harden_above_gap();
    }

    if (has_model && real_lb() >= ub) {
        std::printf("c stats mode=preproc sat_calls=0 cores=0 lsu=%llu forced=%llu hard_u=%llu t=%.3fs\n",
                    static_cast<unsigned long long>(linearsu_drops),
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
        std::printf("c stats mode=%s sat_calls=%llu cores=%llu lsu=%llu exhaust=%llu amo=%llu forced=%llu hard_u=%llu tot=%zu gcd=%llu t=%.3fs\n",
                    mode,
                    static_cast<unsigned long long>(sat_calls),
                    static_cast<unsigned long long>(cores_found),
                    static_cast<unsigned long long>(linearsu_drops),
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

    // 7. Hybrid Core-Guided OLL + Exact Exhaustion + Tight Loandra Residual Switch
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
                    // Quick 25ms NuWeighting polish on every new OLL model!
                    run_nuweighting_ls(wcnf, w_gcd, ub, has_model, best_model, 0.025, 2);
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
