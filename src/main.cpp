#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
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

// Fast WalkSAT / greedy local search for pure MaxSAT (hard == 0) to seed a near-optimal UB in <3ms
static void seed_walksat_pure_maxsat(const WCNF& wcnf, uint64_t& ub, bool& has_model,
                                     std::vector<int8_t>& best_model) {
    if (wcnf.num_hard() != 0 || wcnf.orig_vars <= 0 || wcnf.soft_clauses.empty()) return;
    int n = wcnf.orig_vars;
    size_t m = wcnf.soft_clauses.size();

    std::vector<std::vector<size_t>> pos_occ(n + 1), neg_occ(n + 1);
    for (size_t i = 0; i < m; ++i) {
        for (int l : wcnf.soft_clauses[i].lits) {
            if (l > 0) pos_occ[l].push_back(i);
            else neg_occ[-l].push_back(i);
        }
    }

    std::mt19937_64 rng(20270515ULL);
    std::vector<int8_t> val(n + 1, 0);
    std::vector<int> sat_cnt(m, 0);
    std::vector<size_t> unsat_list;
    std::vector<int> pos_in_unsat(m, -1);

    auto add_unsat = [&](size_t ci) {
        if (pos_in_unsat[ci] == -1) {
            pos_in_unsat[ci] = static_cast<int>(unsat_list.size());
            unsat_list.push_back(ci);
        }
    };
    auto rem_unsat = [&](size_t ci) {
        int idx = pos_in_unsat[ci];
        if (idx != -1) {
            size_t last = unsat_list.back();
            unsat_list[idx] = last;
            pos_in_unsat[last] = idx;
            unsat_list.pop_back();
            pos_in_unsat[ci] = -1;
        }
    };

    for (int restarts = 0; restarts < 4; ++restarts) {
        std::fill(sat_cnt.begin(), sat_cnt.end(), 0);
        std::fill(pos_in_unsat.begin(), pos_in_unsat.end(), -1);
        unsat_list.clear();

        uint64_t cur_cost = wcnf.base_cost;
        for (int v = 1; v <= n; ++v) {
            if (restarts == 0) {
                uint64_t pw = 0, nw = 0;
                for (size_t ci : pos_occ[v]) pw += wcnf.soft_clauses[ci].weight;
                for (size_t ci : neg_occ[v]) nw += wcnf.soft_clauses[ci].weight;
                val[v] = (pw >= nw) ? 1 : 0;
            } else {
                val[v] = static_cast<int8_t>(rng() & 1ULL);
            }
        }

        for (size_t i = 0; i < m; ++i) {
            int sc = 0;
            for (int l : wcnf.soft_clauses[i].lits) {
                int v = std::abs(l);
                if ((l > 0 && val[v] == 1) || (l < 0 && val[v] == 0)) ++sc;
            }
            sat_cnt[i] = sc;
            if (sc == 0) {
                cur_cost += wcnf.soft_clauses[i].weight;
                add_unsat(i);
            }
        }

        if (!has_model || cur_cost < ub) {
            ub = cur_cost;
            best_model = val;
            has_model = true;
        }

        int max_flips = std::min<int>(25000, std::max<int>(2000, n * 150));
        for (int step = 0; step < max_flips && !unsat_list.empty(); ++step) {
            size_t ci = unsat_list[rng() % unsat_list.size()];
            const auto& cl = wcnf.soft_clauses[ci].lits;
            if (cl.empty()) continue;

            int chosen_v = std::abs(cl[rng() % cl.size()]);
            if ((rng() % 100) >= 25) {
                int64_t best_delta = std::numeric_limits<int64_t>::max();
                for (int l : cl) {
                    int v = std::abs(l);
                    int64_t delta = 0;
                    const auto& sat_now = (val[v] == 1) ? pos_occ[v] : neg_occ[v];
                    const auto& unsat_now = (val[v] == 1) ? neg_occ[v] : pos_occ[v];
                    for (size_t idx : sat_now) {
                        if (sat_cnt[idx] == 1) delta += static_cast<int64_t>(wcnf.soft_clauses[idx].weight);
                    }
                    for (size_t idx : unsat_now) {
                        if (sat_cnt[idx] == 0) delta -= static_cast<int64_t>(wcnf.soft_clauses[idx].weight);
                    }
                    if (delta < best_delta) {
                        best_delta = delta;
                        chosen_v = v;
                    }
                }
            }

            // Flip chosen_v
            const auto& losing = (val[chosen_v] == 1) ? pos_occ[chosen_v] : neg_occ[chosen_v];
            const auto& gaining = (val[chosen_v] == 1) ? neg_occ[chosen_v] : pos_occ[chosen_v];
            for (size_t idx : losing) {
                if (--sat_cnt[idx] == 0) {
                    cur_cost += wcnf.soft_clauses[idx].weight;
                    add_unsat(idx);
                }
            }
            for (size_t idx : gaining) {
                if (++sat_cnt[idx] == 1) {
                    cur_cost -= wcnf.soft_clauses[idx].weight;
                    rem_unsat(idx);
                }
            }
            val[chosen_v] ^= 1;

            if (cur_cost < ub) {
                ub = cur_cost;
                best_model = val;
                has_model = true;
            }
        }
    }
}

// Native White-Box Trail-Cost Pruning + Cost Unit Propagation + Dynamic UB Tightening
class TrailCostPropagator : public CaDiCaL::ExternalPropagator {
public:
    CaDiCaL::Solver& solver;
    const WCNF& wcnf;

    uint64_t lb_offset = 0;
    uint64_t& ub;
    bool& has_model;
    std::vector<int8_t>& best_model;
    bool sis_reject_models = false;

    uint64_t trail_cost = 0;
    uint64_t prunes_triggered = 0;
    uint64_t cost_units_propagated = 0;

    std::vector<int> trail;
    std::vector<size_t> level_starts;
    std::vector<int> violated_on_trail;
    std::vector<int8_t> var_sign;  // 0 = unassigned, 1 = positive, -1 = negative

    // Dense literal weight lookup: idx = (lit > 0) ? 2*v : 2*v + 1
    std::vector<uint64_t> lit_weights;
    std::vector<uint8_t> observed_vars;

    struct WeightedLit {
        int lit;
        uint64_t w;
    };
    std::vector<WeightedLit> active_sorted;
    size_t prop_cursor = 0;

    std::vector<int> pending_conflict;
    size_t conflict_idx = 0;
    bool has_pending_conflict = false;

    std::unordered_map<int, std::vector<int>> reason_clauses;
    int active_reason_var = 0;
    size_t reason_idx = 0;

    TrailCostPropagator(CaDiCaL::Solver& s, const WCNF& w, uint64_t& ub_ref,
                        bool& has_m_ref, std::vector<int8_t>& best_m_ref)
        : solver(s), wcnf(w), ub(ub_ref), has_model(has_m_ref), best_model(best_m_ref) {
        is_lazy = false;
        are_reasons_forgettable = true;
    }

    void ensure_var_capacity(int v) {
        size_t need_v = static_cast<size_t>(v) + 2;
        if (var_sign.size() < need_v) var_sign.resize(need_v, 0);
        if (observed_vars.size() < need_v) observed_vars.resize(need_v, 0);
        size_t need_l = need_v * 2;
        if (lit_weights.size() < need_l) lit_weights.resize(need_l, 0);
    }

    inline size_t lit_idx(int lit) const {
        int v = std::abs(lit);
        return static_cast<size_t>(v) * 2 + (lit < 0 ? 1 : 0);
    }

    inline uint64_t weight_of(int lit) const {
        size_t idx = lit_idx(lit);
        return (idx < lit_weights.size()) ? lit_weights[idx] : 0;
    }

    void observe_literal(int lit) {
        int v = std::abs(lit);
        ensure_var_capacity(v);
        if (!observed_vars[v]) {
            observed_vars[v] = 1;
            solver.add_observed_var(v);
        }
    }

    void sync_weights(uint64_t new_lb, const std::unordered_map<int, uint64_t>& active_w) {
        lb_offset = new_lb;
        std::fill(lit_weights.begin(), lit_weights.end(), 0);
        active_sorted.clear();
        active_sorted.reserve(active_w.size());

        for (const auto& kv : active_w) {
            if (kv.second == 0) continue;
            observe_literal(kv.first);
            lit_weights[lit_idx(kv.first)] = kv.second;
            active_sorted.push_back({kv.first, kv.second});
        }

        std::sort(active_sorted.begin(), active_sorted.end(), [](const WeightedLit& a, const WeightedLit& b) {
            return (a.w != b.w) ? (a.w > b.w) : (a.lit < b.lit);
        });

        // Recompute exact trail_cost from current trail literals
        trail_cost = 0;
        violated_on_trail.clear();
        for (int lit : trail) {
            uint64_t w = weight_of(lit);
            if (w > 0) {
                trail_cost += w;
                violated_on_trail.push_back(lit);
            }
        }
        prop_cursor = 0;
        has_pending_conflict = false;
        reason_clauses.clear();
    }

    void notify_assignment(const std::vector<int>& lits) override {
        for (int lit : lits) {
            int v = std::abs(lit);
            ensure_var_capacity(v);
            var_sign[v] = (lit > 0) ? 1 : -1;
            trail.push_back(lit);
            uint64_t w = weight_of(lit);
            if (w > 0) {
                trail_cost += w;
                violated_on_trail.push_back(lit);
            }
        }
    }

    void notify_new_decision_level() override {
        level_starts.push_back(trail.size());
    }

    void notify_backtrack(size_t new_level) override {
        if (new_level >= level_starts.size()) return;
        size_t target = level_starts[new_level];
        while (trail.size() > target) {
            int lit = trail.back();
            trail.pop_back();
            int v = std::abs(lit);
            if (v < static_cast<int>(var_sign.size())) var_sign[v] = 0;
            if (!violated_on_trail.empty() && violated_on_trail.back() == lit) {
                trail_cost -= weight_of(lit);
                violated_on_trail.pop_back();
            }
        }
        level_starts.resize(new_level);
        prop_cursor = 0;
        has_pending_conflict = false;
    }

    bool cb_has_external_clause(bool& is_forgettable) override {
        if (has_pending_conflict) {
            is_forgettable = true;
            return true;
        }
        if (has_model && (lb_offset + trail_cost >= ub)) {
            pending_conflict.clear();
            pending_conflict.reserve(violated_on_trail.size());
            for (int b : violated_on_trail) pending_conflict.push_back(-b);
            conflict_idx = 0;
            has_pending_conflict = true;
            ++prunes_triggered;
            is_forgettable = true;
            return true;
        }
        return false;
    }

    int cb_add_external_clause_lit() override {
        if (!has_pending_conflict) return 0;
        if (conflict_idx < pending_conflict.size()) {
            return pending_conflict[conflict_idx++];
        }
        has_pending_conflict = false;
        return 0;
    }

    int cb_propagate() override {
        if (!has_model) return 0;
        if (lb_offset + trail_cost >= ub) return 0;  // Let cb_has_external_clause fire conflict

        uint64_t slack = ub - (lb_offset + trail_cost);
        while (prop_cursor < active_sorted.size()) {
            const auto& wl = active_sorted[prop_cursor];
            if (wl.w < slack) break;  // Sorted descending: no remaining literal can trigger!
            ++prop_cursor;

            int v = std::abs(wl.lit);
            if (v < static_cast<int>(var_sign.size()) && var_sign[v] == 0) {
                // Setting wl.lit = true would push cost >= ub -> force -wl.lit!
                std::vector<int> rclause;
                rclause.reserve(violated_on_trail.size() + 1);
                rclause.push_back(-wl.lit);
                for (int b : violated_on_trail) rclause.push_back(-b);
                reason_clauses[v] = std::move(rclause);
                ++cost_units_propagated;
                return -wl.lit;
            }
        }
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated_lit) override {
        int v = std::abs(propagated_lit);
        if (active_reason_var != v) {
            active_reason_var = v;
            reason_idx = 0;
        }
        auto it = reason_clauses.find(v);
        if (it == reason_clauses.end()) {
            active_reason_var = 0;
            return 0;
        }
        if (reason_idx < it->second.size()) {
            return it->second[reason_idx++];
        }
        active_reason_var = 0;
        reason_idx = 0;
        return 0;
    }

    bool cb_check_found_model(const std::vector<int>& model) override {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        for (int lit : model) {
            int v = std::abs(lit);
            if (v >= 1 && v <= wcnf.orig_vars) {
                m[v] = (lit > 0) ? 1 : 0;
            }
        }
        uint64_t actual_cost = 0;
        if (!wcnf.verify_and_eval(m, actual_cost)) {
            std::fprintf(stderr, "FATAL: Propagator checked invalid model!\n");
            std::abort();
        }
        if (!has_model || actual_cost < ub) {
            ub = actual_cost;
            best_model = std::move(m);
            has_model = true;
            prop_cursor = 0;
            std::printf("o %llu\n", static_cast<unsigned long long>(ub));
            std::fflush(stdout);
        }
        if (sis_reject_models) {
            // Returning false triggers cb_has_external_clause on next step since cost >= new ub
            return false;
        }
        return true;
    }
};

int main(int argc, char** argv) {
    std::string wcnf_path;
    bool use_min = true;
    bool use_amo = true;
    bool use_pruning = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (std::strcmp(argv[i], "--no-prune") == 0) use_pruning = false;
        else if (argv[i][0] != '-') wcnf_path = argv[i];
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] [--no-prune] <instance.wcnf[.gz|.xz]>\n", argv[0]);
        return 1;
    }

    WCNF wcnf = parse_wcnf(wcnf_path);
    std::printf("c GlassMax v0.3 | vars=%d hard=%zu soft=%zu base_cost=%llu\n",
                wcnf.orig_vars, wcnf.num_hard(), wcnf.soft_clauses.size(),
                static_cast<unsigned long long>(wcnf.base_cost));
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        std::printf("s UNSATISFIABLE\n");
        return 0;
    }

    bool huge_formula = (wcnf.hard_lits.size() > 8000000ULL) || (wcnf.orig_vars > 500000);

    CaDiCaL::Solver solver;
    CaDiCaL::GlassBox::configure_maxsat(solver, huge_formula);

    int next_var = wcnf.orig_vars + 1;

    // 1. Stream hard clauses from flat CSR into CaDiCaL
    size_t nh = wcnf.num_hard();
    for (size_t i = 0; i < nh; ++i) {
        for (uint32_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
            solver.add(wcnf.hard_lits[idx]);
        }
        solver.add(0);
    }

    // 2. Load soft clauses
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

    // Bias EVSIDS variable activities & saved phases by objective weight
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

    bool has_model = false;
    uint64_t ub = std::numeric_limits<uint64_t>::max();
    std::vector<int8_t> best_model;

    // 3. Fast WalkSAT UB seed when pure MaxSAT (hard == 0)
    if (nh == 0) {
        seed_walksat_pure_maxsat(wcnf, ub, has_model, best_model);
        if (has_model) {
            std::printf("o %llu\n", static_cast<unsigned long long>(ub));
            std::fflush(stdout);
        }
    }

    // 4. Attach Native TrailCostPropagator
    TrailCostPropagator prop(solver, wcnf, ub, has_model, best_model);
    if (use_pruning) {
        solver.connect_external_propagator(&prop);
        prop.sync_weights(lb_offset, active_w);
    }

    auto extract_model = [&]() -> std::vector<int8_t> {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        int svars = solver.vars();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            if (v <= svars) m[v] = (solver.val(v) > 0) ? 1 : 0;
        }
        return m;
    };

    // 5. Dense pure MaxSAT fast-path: Solution-Improving Search (SIS) with TrailCostPropagator
    // Avoids Totalizer cascade explosion on dense small-variable Max-kSAT (e.g., vars=45, soft=330)
    bool dense_pure_maxsat = (nh == 0 && wcnf.orig_vars <= 250 && wcnf.soft_clauses.size() > static_cast<size_t>(wcnf.orig_vars) * 2);
    if (dense_pure_maxsat && use_pruning) {
        if (has_model && lb_offset == ub) {
            solver.disconnect_external_propagator();
            std::printf("c stats mode=sis_walksat prunes=%llu cost_units=%llu\n",
                        static_cast<unsigned long long>(prop.prunes_triggered),
                        static_cast<unsigned long long>(prop.cost_units_propagated));
            std::printf("s OPTIMUM FOUND\n");
            print_model(best_model, wcnf.orig_vars);
            return 0;
        }
        prop.sis_reject_models = true;
        CaDiCaL::GlassBox::set_phase(solver, CaDiCaL::GlassPhase::SAT_SEARCH);
        int res = solver.solve();
        solver.disconnect_external_propagator();
        if (res == 20 && has_model) {
            std::printf("c stats mode=sis_bnb prunes=%llu cost_units=%llu\n",
                        static_cast<unsigned long long>(prop.prunes_triggered),
                        static_cast<unsigned long long>(prop.cost_units_propagated));
            std::printf("s OPTIMUM FOUND\n");
            print_model(best_model, wcnf.orig_vars);
            return 0;
        }
        std::printf("s UNKNOWN\n");
        return 1;
    }

    // 6. Initial hard-feasibility + anytime UB check before OLL (only when not in assumption mode)
    if (!has_model && nh > 0 && !huge_formula) {
        CaDiCaL::GlassBox::set_phase(solver, CaDiCaL::GlassPhase::SAT_SEARCH);
        solver.limit("conflicts", 2000);
        int init_res = solver.solve();
        solver.limit("conflicts", -1);
        if (init_res == 20) {
            if (use_pruning) solver.disconnect_external_propagator();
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
                if (use_pruning) prop.sync_weights(lb_offset, active_w);
            }
        }
    }

    if (has_model && lb_offset == ub) {
        if (use_pruning) solver.disconnect_external_propagator();
        std::printf("s OPTIMUM FOUND\n");
        print_model(best_model, wcnf.orig_vars);
        return 0;
    }

    // 7. Intrinsic AtMost1 (mutex) detection
    std::unordered_map<int, std::unordered_set<int>> mutex_adj;
    uint64_t forced_units = 0;
    if (use_amo && !active_w.empty() && !huge_formula) {
        std::vector<int> probe_lits;
        probe_lits.reserve(active_w.size());
        for (const auto& kv : active_w) probe_lits.push_back(kv.first);
        std::sort(probe_lits.begin(), probe_lits.end(), [&](int a, int b) {
            uint64_t wa = active_w[a], wb = active_w[b];
            return (wa != wb) ? (wa > wb) : (a < b);
        });
        if (probe_lits.size() > 1000) probe_lits.resize(1000);

        std::vector<int> imp;
        for (int b : probe_lits) {
            if (active_w.find(b) == active_w.end()) continue;
            solver.assume(b);
            int pres = solver.propagate();
            if (pres == 20) {
                active_w.erase(b);
                if (use_pruning) prop.sync_weights(lb_offset, active_w);
                solver.add(-b);
                solver.add(0);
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

    // 8. Conflict-budgeted core minimization
    auto minimize_core = [&](std::vector<int>& core) {
        if (!use_min || core.size() <= 2) return;
        std::sort(core.begin(), core.end(), [&](int a, int b) {
            uint64_t wa = active_w.count(a) ? active_w[a] : 0;
            uint64_t wb = active_w.count(b) ? active_w[b] : 0;
            return (wa != wb) ? (wa < wb) : (a < b);
        });

        size_t i = 0;
        while (i < core.size() && core.size() > 2) {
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
                i = 0;
            } else {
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

    uint64_t strat_thresh = 1;
    for (const auto& kv : active_w) {
        if (kv.second > strat_thresh) strat_thresh = kv.second;
    }

    uint64_t sat_calls = 0;
    uint64_t cores_found = 0;
    uint64_t amo_cores = 0;

    while (true) {
        if (use_pruning) prop.sync_weights(lb_offset, active_w);

        std::vector<int> stratum;
        stratum.reserve(active_w.size());
        for (const auto& kv : active_w) {
            if (kv.second >= strat_thresh) stratum.push_back(kv.first);
        }
        std::sort(stratum.begin(), stratum.end());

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

            if (!huge_formula) {
                CaDiCaL::GlassBox::set_phase(
                    solver, round_assump.empty() ? CaDiCaL::GlassPhase::SAT_SEARCH
                                                 : CaDiCaL::GlassPhase::CORE_EXTRACT);
            }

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
                    if (use_pruning) prop.sync_weights(lb_offset, active_w);
                }

                if (has_model && lb_offset == ub) {
                    if (use_pruning) solver.disconnect_external_propagator();
                    std::printf("c stats sat_calls=%llu cores=%llu amo=%llu prunes=%llu cost_units=%llu tot=%zu\n",
                                static_cast<unsigned long long>(sat_calls),
                                static_cast<unsigned long long>(cores_found),
                                static_cast<unsigned long long>(amo_cores),
                                static_cast<unsigned long long>(prop.prunes_triggered),
                                static_cast<unsigned long long>(prop.cost_units_propagated),
                                tots.size());
                    std::printf("s OPTIMUM FOUND\n");
                    print_model(best_model, wcnf.orig_vars);
                    return 0;
                }

                if (!extracted_any_core) {
                    if (stratum.size() == active_w.size()) {
                        if (use_pruning) solver.disconnect_external_propagator();
                        std::printf("c stats sat_calls=%llu cores=%llu amo=%llu prunes=%llu cost_units=%llu tot=%zu\n",
                                    static_cast<unsigned long long>(sat_calls),
                                    static_cast<unsigned long long>(cores_found),
                                    static_cast<unsigned long long>(amo_cores),
                                    static_cast<unsigned long long>(prop.prunes_triggered),
                                    static_cast<unsigned long long>(prop.cost_units_propagated),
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
                break;

            } else if (res == 20) {
                std::vector<int> core;
                for (int b : round_assump) {
                    if (solver.failed(-b)) core.push_back(b);
                }

                if (core.empty()) {
                    if (use_pruning) solver.disconnect_external_propagator();
                    if (has_model) {
                        // Cost bound lb_offset + trail_cost >= ub proved no model strictly below ub exists!
                        std::printf("c stats sat_calls=%llu cores=%llu amo=%llu prunes=%llu cost_units=%llu tot=%zu\n",
                                    static_cast<unsigned long long>(sat_calls),
                                    static_cast<unsigned long long>(cores_found),
                                    static_cast<unsigned long long>(amo_cores),
                                    static_cast<unsigned long long>(prop.prunes_triggered),
                                    static_cast<unsigned long long>(prop.cost_units_propagated),
                                    tots.size());
                        std::printf("s OPTIMUM FOUND\n");
                        print_model(best_model, wcnf.orig_vars);
                        return 0;
                    }
                    std::printf("s UNSATISFIABLE\n");
                    return 0;
                }

                minimize_core(core);
                if (core.empty()) {
                    if (use_pruning) solver.disconnect_external_propagator();
                    if (has_model) {
                        std::printf("s OPTIMUM FOUND\n");
                        print_model(best_model, wcnf.orig_vars);
                        return 0;
                    }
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
                    advance_if_totalizer(b, w);
                    if (use_pruning) prop.sync_weights(lb_offset, active_w);
                    solver.add(b);
                    solver.add(0);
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
                        if (use_pruning) prop.sync_weights(lb_offset, active_w);
                        for (int b : core) solver.add(b);
                        solver.add(0);
                    } else {
                        size_t new_tid = tots.size();
                        tots.emplace_back(core);
                        int out2 = tots.back().get_output(solver, next_var, 2);
                        active_w[out2] += w_min;
                        tot_owner[out2] = {new_tid, 2};
                        if (use_pruning) prop.sync_weights(lb_offset, active_w);
                    }
                }

                if (has_model && lb_offset >= ub) {
                    if (use_pruning) solver.disconnect_external_propagator();
                    std::printf("c stats sat_calls=%llu cores=%llu amo=%llu prunes=%llu cost_units=%llu tot=%zu\n",
                                static_cast<unsigned long long>(sat_calls),
                                static_cast<unsigned long long>(cores_found),
                                static_cast<unsigned long long>(amo_cores),
                                static_cast<unsigned long long>(prop.prunes_triggered),
                                static_cast<unsigned long long>(prop.cost_units_propagated),
                                tots.size());
                    std::printf("s OPTIMUM FOUND\n");
                    print_model(best_model, wcnf.orig_vars);
                    return 0;
                }
            } else {
                if (use_pruning) solver.disconnect_external_propagator();
                std::printf("s UNKNOWN\n");
                return 1;
            }
        }
    }
}
