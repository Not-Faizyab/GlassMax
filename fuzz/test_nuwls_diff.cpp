#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "v3_nuwls.hpp"
#include "v3_prep.hpp"
#include "wcnf.hpp"

struct MockCoord {
    const glassmax::WCNF& wcnf;
    bool has_model = false;
    __uint128_t ub = 0;
    std::vector<int8_t> best_model;
    explicit MockCoord(const glassmax::WCNF& w) : wcnf(w) {}
    bool optimal_by_bounds() const { return false; }
    bool try_model(const std::vector<int8_t>& m) {
        __uint128_t c = 0;
        if (!wcnf.verify_and_eval(m, c)) return false;
        if (!has_model || c < ub) {
            has_model = true;
            ub = c;
            best_model = m;
            return true;
        }
        return false;
    }
};

static bool check_nuwls_invariants(const glassmax_v3::NuWLSEngine& eng, const glassmax::WCNF& wcnf, const char* tag) {
    if (!eng.state_init) return true;

    std::vector<double> exp_hs(eng.n + 1, 0.0);
    for (uint32_t ci = 0; ci < eng.nh; ++ci) {
        int32_t sat = 0, x = 0;
        for (uint32_t idx = eng.h_cl_off[ci]; idx < eng.h_cl_off[ci + 1]; ++idx) {
            int l = eng.h_cl_lits[idx];
            int v = std::abs(l);
            if ((l > 0) ? (eng.val[v] == 1) : (eng.val[v] == 0)) { ++sat; x ^= v; }
        }
        if (sat != eng.h_sat[ci] || x != eng.h_xor[ci]) {
            std::fprintf(stderr, "DIFF [%s]: hard sat/xor mismatch ci=%u (%d vs %d, %d vs %d)\n",
                         tag, ci, sat, eng.h_sat[ci], x, eng.h_xor[ci]);
            return false;
        }
        if (sat == 0) {
            if (eng.pos_h[ci] < 0) {
                std::fprintf(stderr, "DIFF [%s]: unsat_h missing ci=%u\n", tag, ci);
                return false;
            }
            for (uint32_t idx = eng.h_cl_off[ci]; idx < eng.h_cl_off[ci + 1]; ++idx)
                exp_hs[std::abs(eng.h_cl_lits[idx])] += eng.h_w[ci];
        } else {
            if (eng.pos_h[ci] >= 0) {
                std::fprintf(stderr, "DIFF [%s]: sat ci=%u in unsat_h\n", tag, ci);
                return false;
            }
            if (sat == 1 && x > 0 && x <= eng.n) exp_hs[x] -= eng.h_w[ci];
        }
    }

    __uint128_t exp_cost = wcnf.base_cost;
    std::vector<double> exp_bs(eng.n + 1, 0.0);
    const auto& swv = (eng.nh > 0) ? eng.tuned_soft_w : eng.s_w_np;
    for (uint32_t ci = 0; ci < eng.ns; ++ci) {
        int32_t sat = 0, x = 0;
        for (uint32_t idx = eng.s_cl_off[ci]; idx < eng.s_cl_off[ci + 1]; ++idx) {
            int l = eng.s_cl_lits[idx];
            int v = std::abs(l);
            if ((l > 0) ? (eng.val[v] == 1) : (eng.val[v] == 0)) { ++sat; x ^= v; }
        }
        if (sat != eng.s_sat[ci] || x != eng.s_xor[ci]) {
            std::fprintf(stderr, "DIFF [%s]: soft sat/xor mismatch ci=%u\n", tag, ci);
            return false;
        }
        if (sat == 0) {
            exp_cost += static_cast<__uint128_t>(eng.s_real_w[ci]);
            if (eng.pos_s[ci] < 0) {
                std::fprintf(stderr, "DIFF [%s]: unsat_s missing ci=%u\n", tag, ci);
                return false;
            }
            for (uint32_t idx = eng.s_cl_off[ci]; idx < eng.s_cl_off[ci + 1]; ++idx)
                exp_bs[std::abs(eng.s_cl_lits[idx])] += swv[ci];
        } else {
            if (eng.pos_s[ci] >= 0) {
                std::fprintf(stderr, "DIFF [%s]: sat ci=%u in unsat_s\n", tag, ci);
                return false;
            }
            if (sat == 1 && x > 0 && x <= eng.n) exp_bs[x] -= swv[ci];
        }
    }
    if (exp_cost != eng.cur_cost) {
        std::fprintf(stderr, "DIFF [%s]: cost mismatch!\n", tag);
        return false;
    }

    for (int v = 1; v <= eng.n; ++v) {
        double th = std::max(1.0, std::abs(exp_hs[v])) * 1e-7;
        double ts = std::max(1.0, std::abs(exp_bs[v])) * 1e-7;
        if (std::abs(eng.h_score[v] - exp_hs[v]) > th || !std::isfinite(eng.h_score[v])) {
            std::fprintf(stderr, "DIFF [%s]: h_score[%d] mismatch (%.6g vs %.6g)\n",
                         tag, v, eng.h_score[v], exp_hs[v]);
            return false;
        }
        if (std::abs(eng.base_s_score[v] - exp_bs[v]) > ts || !std::isfinite(eng.base_s_score[v])) {
            std::fprintf(stderr, "DIFF [%s]: base_s_score[%d] mismatch (%.6g vs %.6g)\n",
                         tag, v, eng.base_s_score[v], exp_bs[v]);
            return false;
        }
        bool exp_good = (eng.unit_fixed[v] == 0) && (eng.tot_score(v) > 1e-9);
        bool got_good = (eng.pos_good[v] >= 0);
        if (eng.unit_fixed[v] == 0 && std::abs(eng.tot_score(v) - 1e-9) > 1e-11 && exp_good != got_good) {
            std::fprintf(stderr, "DIFF [%s]: good_vars[%d] mismatch (tot=%.6g exp=%d got=%d)\n",
                         tag, v, eng.tot_score(v), exp_good ? 1 : 0, got_good ? 1 : 0);
            return false;
        }
        if (eng.unit_fixed[v] != 0 && got_good) {
            std::fprintf(stderr, "DIFF [%s]: fixed var %d in good_vars\n", tag, v);
            return false;
        }
    }
    return true;
}

int main() {
    std::mt19937 rng(20271213U);
    for (int tc = 0; tc < 30; ++tc) {
        glassmax::WCNF wcnf;
        int n = 10 + (tc % 12);
        wcnf.orig_vars = n;
        bool pure_soft = (tc % 5 == 0);
        bool weighted = (tc % 2 == 1);
        if (!pure_soft) {
            for (int i = 0; i < n * 2; ++i) {
                int len = 1 + (i % 5);
                std::vector<int> cl;
                for (int j = 0; j < len; ++j) cl.push_back(((rng() & 1) ? 1 : -1) * (1 + static_cast<int>(rng() % n)));
                if (i == 1) cl = {1, -1, 2};
                wcnf.add_hard(cl);
            }
        }
        for (int i = 0; i < n * 3; ++i) {
            int len = 1 + (i % 4);
            std::vector<int> cl;
            for (int j = 0; j < len; ++j) cl.push_back(((rng() & 1) ? 1 : -1) * (1 + static_cast<int>(rng() % n)));
            if (i % 7 == 0 && n >= 2) cl = {1, 2};
            uint64_t w = weighted ? (1ULL + (rng() % 500ULL)) : 1ULL;
            wcnf.add_soft(w, cl);
        }
        if (!pure_soft) {
            wcnf.add_hard({1});
            wcnf.add_soft(5, {-1});
        }

        glassmax_v3::preprocess_wcnf(wcnf, [] { return false; });
        if (wcnf.unsat_hard) continue;

        MockCoord coord(wcnf);
        glassmax_v3::NuWLSEngine eng(wcnf, 1, [] { return false; });
        eng.ensure_built();
        if (!eng.ready) continue;

        eng.decimation_fill(nullptr);
        if (!check_nuwls_invariants(eng, wcnf, "after_decim")) return 1;

        for (int step = 0; step < 50; ++step) {
            std::vector<int> unfixed;
            for (int v = 1; v <= eng.n; ++v) if (eng.unit_fixed[v] == 0) unfixed.push_back(v);
            if (!unfixed.empty()) {
                int fv = unfixed[rng() % unfixed.size()];
                eng.flip_var_exact(fv);
                if (!check_nuwls_invariants(eng, wcnf, "after_flip")) return 1;
            }
            if (step == 20 && !unfixed.empty()) {
                eng.import_fixed_lit((rng() & 1) ? unfixed[0] : -unfixed[0]);
                if (!check_nuwls_invariants(eng, wcnf, "after_import_fixed")) return 1;
            }
        }

        eng.search(coord, 3000ULL, 0.2, false);
        if (!check_nuwls_invariants(eng, wcnf, "after_search")) return 1;

        if (eng.nh > 0) {
            eng.s_mult = 2e9;
            std::fill(eng.h_w.begin(), eng.h_w.end(), 1.0);
            eng.rebuild_eval_keeping_weights();
            eng.search(coord, 5000ULL, 0.2, false);
            if (!check_nuwls_invariants(eng, wcnf, "after_forced_rescale")) return 1;
        }
    }

    {
        glassmax::WCNF wcnf;
        wcnf.orig_vars = 4;
        wcnf.add_hard({1, 2});
        wcnf.add_hard({3, 4});
        wcnf.add_soft(10, {-3, -4});
        wcnf.add_hard({1});
        wcnf.add_soft(5, {-1});
        glassmax_v3::preprocess_wcnf(wcnf, [] { return false; });
        MockCoord coord(wcnf);
        glassmax_v3::NuWLSEngine eng(wcnf, 1, [] { return false; });
        eng.ensure_built();
        eng.decimation_fill(nullptr);
        eng.val[2] = 1; eng.val[3] = 1; eng.val[4] = 1;
        eng.s_mult = 2e9;
        std::fill(eng.h_w.begin(), eng.h_w.end(), 0.5);
        eng.rebuild_eval_keeping_weights();
        eng.search(coord, 2000ULL, 0.2, false);
        if (!check_nuwls_invariants(eng, wcnf, "rescale_and_fixed_soft_direct")) return 1;
        if (!coord.has_model || coord.ub > wcnf.base_cost + 5ULL) {
            std::fprintf(stderr, "DIFF: NuWLS exited prematurely on fixed soft clause! ub=%llu\n",
                         static_cast<unsigned long long>(coord.ub));
            return 1;
        }
    }
    std::printf("ALL NUWLS DIFFERENTIAL CHECKS PASSED!\n");
    return 0;
}
