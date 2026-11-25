#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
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
    bool use_min = true;
    bool use_amo = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (argv[i][0] != '-') wcnf_path = argv[i];
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v0.2 | vars=%d hard=%zu soft=%zu base_cost=%llu\n",
                wcnf.orig_vars, wcnf.hard_clauses.size(), wcnf.soft_clauses.size(),
                static_cast<unsigned long long>(wcnf.base_cost));
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        std::printf("s UNSATISFIABLE\n");
        return 0;
    }

    CaDiCaL::Solver solver;
    CaDiCaL::GlassBox::configure_maxsat(solver);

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

    // 1. Intrinsic AtMost1 (mutex) detection via unit propagation
    std::unordered_map<int, std::unordered_set<int>> mutex_adj;
    uint64_t forced_units = 0;
    if (use_amo && !active_w.empty()) {
        std::vector<int> probe_lits;
        probe_lits.reserve(active_w.size());
        for (const auto& kv : active_w) probe_lits.push_back(kv.first);
        std::sort(probe_lits.begin(), probe_lits.end(), [&](int a, int b) {
            uint64_t wa = active_w[a], wb = active_w[b];
            return (wa != wb) ? (wa > wb) : (a < b);
        });
        if (probe_lits.size() > 1500) probe_lits.resize(1500);

        std::vector<int> imp;
        for (int b : probe_lits) {
            if (active_w.find(b) == active_w.end()) continue;
            solver.assume(b);
            int pres = solver.propagate();
            if (pres == 20) {
                // Violating b is impossible under hard clauses -> -b is a forced unit
                solver.add(-b);
                solver.add(0);
                active_w.erase(b);
                ++forced_units;
            } else {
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
        }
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

    // 2. Conflict-budgeted core minimization
    auto minimize_core = [&](std::vector<int>& core) {
        if (!use_min || core.size() <= 2) return;
        std::sort(core.begin(), core.end(), [&](int a, int b) {
            uint64_t wa = active_w.count(a) ? active_w[a] : 0;
            uint64_t wb = active_w.count(b) ? active_w[b] : 0;
            return (wa != wb) ? (wa < wb) : (a < b);
        });

        size_t i = 0;
        while (i < core.size() && core.size() > 2) {
            int drop_lit = core[i];
            for (size_t j = 0; j < core.size(); ++j) {
                if (j != i) solver.assume(-core[j]);
            }
            solver.limit("conflicts", 150);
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
                i = 0;  // restart scan on tightened core
            } else {
                (void)drop_lit;
                ++i;
            }
        }
        std::sort(core.begin(), core.end());
    };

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
    uint64_t amo_cores = 0;

    while (true) {
        std::vector<int> stratum;
        stratum.reserve(active_w.size());
        for (const auto& kv : active_w) {
            if (kv.second >= strat_thresh) stratum.push_back(kv.first);
        }
        std::sort(stratum.begin(), stratum.end());

        // Disjoint core extraction pass over the current stratum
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

            CaDiCaL::GlassBox::set_phase(
                solver, round_assump.empty() ? CaDiCaL::GlassPhase::SAT_SEARCH
                                             : CaDiCaL::GlassPhase::CORE_EXTRACT);

            for (int b : round_assump) solver.assume(-b);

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

                if (has_model && lb_offset == ub) {
                    std::printf("c stats sat_calls=%llu cores=%llu amo_cores=%llu forced_units=%llu totalizers=%zu\n",
                                static_cast<unsigned long long>(sat_calls),
                                static_cast<unsigned long long>(cores_found),
                                static_cast<unsigned long long>(amo_cores),
                                static_cast<unsigned long long>(forced_units),
                                tots.size());
                    std::printf("s OPTIMUM FOUND\n");
                    print_model(best_model, wcnf.orig_vars);
                    return 0;
                }

                if (!extracted_any_core) {
                    // Full stratum is SAT!
                    if (stratum.size() == active_w.size()) {
                        if (ub != lb_offset) {
                            std::fprintf(stderr, "FATAL: Full SAT ub (%llu) != lb (%llu)\n",
                                         static_cast<unsigned long long>(ub),
                                         static_cast<unsigned long long>(lb_offset));
                            return 4;
                        }
                        std::printf("c stats sat_calls=%llu cores=%llu amo_cores=%llu forced_units=%llu totalizers=%zu\n",
                                    static_cast<unsigned long long>(sat_calls),
                                    static_cast<unsigned long long>(cores_found),
                                    static_cast<unsigned long long>(amo_cores),
                                    static_cast<unsigned long long>(forced_units),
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
                }
                break;  // Rebuild stratum (either refreshed after cores or lowered threshold)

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

                ++cores_found;
                extracted_any_core = true;
                for (int b : core) excluded.insert(b);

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

                    if (is_amo_clique(core)) {
                        ++amo_cores;
                        for (int b : core) solver.add(b);
                        solver.add(0);
                    } else {
                        size_t new_tid = tots.size();
                        tots.emplace_back(core);
                        int out2 = tots.back().get_output(solver, next_var, 2);
                        active_w[out2] += w_min;
                        tot_owner[out2] = {new_tid, 2};
                    }
                }

                if (has_model && lb_offset >= ub) {
                    if (lb_offset > ub) {
                        std::fprintf(stderr, "FATAL: lb_offset (%llu) > ub (%llu) after core!\n",
                                     static_cast<unsigned long long>(lb_offset),
                                     static_cast<unsigned long long>(ub));
                        return 5;
                    }
                    std::printf("c stats sat_calls=%llu cores=%llu amo_cores=%llu forced_units=%llu totalizers=%zu\n",
                                static_cast<unsigned long long>(sat_calls),
                                static_cast<unsigned long long>(cores_found),
                                static_cast<unsigned long long>(amo_cores),
                                static_cast<unsigned long long>(forced_units),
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
}
