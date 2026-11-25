#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cadical.hpp"
#include "totalizer.hpp"
#include "wcnf.hpp"

using namespace glassmax;

struct TotRef {
    size_t tot_id;
    int bound_1idx;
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

int main(int argc, char** argv) {
    std::string wcnf_path;
    bool incremental_cfg = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-incr") == 0) {
            incremental_cfg = false;
        } else if (argv[i][0] != '-') {
            wcnf_path = argv[i];
        }
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-incr] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v0.1 | vars=%d hard=%zu soft=%zu base_cost=%llu\n",
                wcnf.orig_vars, wcnf.hard_clauses.size(), wcnf.soft_clauses.size(),
                static_cast<unsigned long long>(wcnf.base_cost));
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        std::printf("s UNSATISFIABLE\n");
        return 0;
    }

    CaDiCaL::Solver solver;
    if (incremental_cfg) {
        solver.set("walk", 0);
        solver.set("lucky", 0);
        solver.set("factor", 0);
    }

    int next_var = wcnf.orig_vars + 1;

    for (const auto& cl : wcnf.hard_clauses) {
        for (int l : cl) solver.add(l);
        solver.add(0);
    }

    uint64_t lb_offset = wcnf.base_cost;
    std::unordered_map<int, uint64_t> active_w;
    active_w.reserve(wcnf.soft_clauses.size() * 2 + 16);

    auto add_obj_lit = [&](int b, uint64_t w) {
        if (w == 0) return;
        auto opp = active_w.find(-b);
        if (opp != active_w.end()) {
            uint64_t cancel = std::min(w, opp->second);
            lb_offset += cancel;
            w -= cancel;
            opp->second -= cancel;
            if (opp->second == 0) active_w.erase(opp);
        }
        if (w > 0) active_w[b] += w;
    };

    for (const auto& sc : wcnf.soft_clauses) {
        if (sc.lits.size() == 1) {
            add_obj_lit(-sc.lits[0], sc.weight);
        } else {
            int r = next_var++;
            for (int l : sc.lits) solver.add(l);
            solver.add(r);
            solver.add(0);
            add_obj_lit(r, sc.weight);
        }
    }

    std::vector<Totalizer> tots;
    std::unordered_map<int, TotRef> tot_owner;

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

    auto extract_model = [&]() -> std::vector<int8_t> {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        int svars = solver.vars();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            if (v <= svars) m[v] = (solver.val(v) > 0) ? 1 : 0;
        }
        return m;
    };

    uint64_t strat_thresh = 1;
    for (const auto& kv : active_w) {
        if (kv.second > strat_thresh) strat_thresh = kv.second;
    }

    bool has_model = false;
    uint64_t ub = std::numeric_limits<uint64_t>::max();
    std::vector<int8_t> best_model;

    uint64_t sat_calls = 0;
    uint64_t cores_found = 0;

    while (true) {
        std::vector<int> stratum;
        stratum.reserve(active_w.size());
        for (const auto& kv : active_w) {
            if (kv.second >= strat_thresh) stratum.push_back(kv.first);
        }
        std::sort(stratum.begin(), stratum.end());

        for (int b : stratum) solver.assume(-b);

        ++sat_calls;
        int res = solver.solve();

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
            }

            if (lb_offset > ub) {
                std::fprintf(stderr, "FATAL: lb_offset (%llu) > ub (%llu)!\n",
                             static_cast<unsigned long long>(lb_offset),
                             static_cast<unsigned long long>(ub));
                return 3;
            }

            if (lb_offset == ub || stratum.size() == active_w.size()) {
                if (ub != lb_offset) {
                    std::fprintf(stderr, "FATAL: Full SAT with ub (%llu) != lb (%llu)!\n",
                                 static_cast<unsigned long long>(ub),
                                 static_cast<unsigned long long>(lb_offset));
                    return 4;
                }
                std::printf("c stats sat_calls=%llu cores=%llu totalizers=%zu\n",
                            static_cast<unsigned long long>(sat_calls),
                            static_cast<unsigned long long>(cores_found),
                            tots.size());
                std::printf("s OPTIMUM FOUND\n");
                print_model(best_model, wcnf.orig_vars);
                return 0;
            }

            uint64_t max_below = 0;
            for (const auto& kv : active_w) {
                if (kv.second < strat_thresh && kv.second > max_below) {
                    max_below = kv.second;
                }
            }
            strat_thresh = std::max<uint64_t>(1, std::min(max_below, strat_thresh / 2));

        } else if (res == 20) {
            std::vector<int> core;
            for (int b : stratum) {
                if (solver.failed(-b)) core.push_back(b);
            }

            if (core.empty()) {
                std::printf("s UNSATISFIABLE\n");
                return 0;
            }

            ++cores_found;

            if (core.size() == 1) {
                int b = core[0];
                uint64_t w = active_w[b];
                lb_offset += w;
                active_w.erase(b);
                solver.add(b);
                solver.add(0);
                advance_if_totalizer(b, w);
            } else {
                uint64_t w_min = std::numeric_limits<uint64_t>::max();
                for (int b : core) {
                    uint64_t wb = active_w[b];
                    if (wb < w_min) w_min = wb;
                }

                lb_offset += w_min;

                for (int b : core) {
                    auto it = active_w.find(b);
                    it->second -= w_min;
                    if (it->second == 0) active_w.erase(it);
                    advance_if_totalizer(b, w_min);
                }

                size_t new_tid = tots.size();
                tots.emplace_back(core);
                int out2 = tots.back().get_output(solver, next_var, 2);
                active_w[out2] += w_min;
                tot_owner[out2] = {new_tid, 2};
            }

            if (has_model && lb_offset >= ub) {
                if (lb_offset > ub) {
                    std::fprintf(stderr, "FATAL: lb_offset (%llu) > ub (%llu) after core!\n",
                                 static_cast<unsigned long long>(lb_offset),
                                 static_cast<unsigned long long>(ub));
                    return 5;
                }
                std::printf("c stats sat_calls=%llu cores=%llu totalizers=%zu\n",
                            static_cast<unsigned long long>(sat_calls),
                            static_cast<unsigned long long>(cores_found),
                            tots.size());
                std::printf("s OPTIMUM FOUND\n");
                print_model(best_model, wcnf.orig_vars);
                return 0;
            }
        } else {
            std::printf("s UNKNOWN\n");
            return 1;
        }
    }
}
