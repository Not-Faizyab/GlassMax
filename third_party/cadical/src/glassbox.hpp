#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace CaDiCaL {

class Solver;

struct ForcedPhaseSnapshot {
    // Stores (external variable id > 0, previous external-sign forced phase) so
    // pop_forced_phases stays identity-safe across CaDiCaL compact/elim/restore.
    std::vector<std::pair<int, signed char>> prev;
};

struct GlassBox {
    static void configure_maxsat(Solver& s, bool allow_init_elim);
    // Note: set_stabilize_only(s, true) immediately enables stable mode & swaps averages if initialized.
    // set_stabilize_only(s, false) clears opts.stabilizeonly; internal->stable returns to unstable at next init_solve().
    static void set_stabilize_only(Solver& s, bool on);
    static bool is_stable(const Solver& s);
    static void set_chrono(Solver& s, bool on);
    // Keep the trail of assumptions that the next call repeats in the same order.
    static void set_reuse_assumptions(Solver& s, bool on);
    // Bring back clauses that simplification removed around these variables, so that
    // a propagator may watch them. Returns false if the formula became unsatisfiable.
    static bool restore_around(Solver& s, const std::vector<int>& lits);
    static void set_phase_option(Solver& s, int phase_val);
    static void set_search_inproc(Solver& s, bool lucky, bool walk, bool elim, bool probe, bool vivify);
    static void disable_heavy_inproc(Solver& s);
    static void set_saved_objective_phases(Solver& s, const std::vector<int>& obj_lits);
    static void bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                         const std::vector<uint64_t>& weights);
    static void set_saved_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    // Forget the longest trails seen so far, so that they no longer steer decisions.
    static void forget_target_phases(Solver& s);
    // Copy the clauses and witnesses of 's' into the new solver 'to', which keeps its own options.
    static void copy_formula(const Solver& s, Solver& to);
    // Drops eliminated and fixed variables for good. The solver would do so itself, but only
    // after 2000 conflicts. Until then every solution assigns all of them once more.
    static bool compact(Solver& s);
    // Value of 'lit' in the solution just found, without completing it for eliminated
    // variables: 1 true, -1 false, 0 if that would be needed.
    static int raw_value(const Solver& s, int lit);
    // Completes a solution of the remaining formula (see Solver::traverse_clauses) to one of
    // the original formula. Values are indexed by external variable, 1 means true.
    static void extend_solution(Solver& s, std::vector<int8_t>& values);
    static uint64_t conflicts(const Solver& s);
    static uint64_t propagations(const Solver& s);
    static void bump_core_literals_weighted(Solver& s, const std::vector<int>& core, double lb_share_ratio);
    // Every decision uses the model's value until clear_forced_phases, whatever the search saved.
    static void force_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    // The same for the solution just found, without completing it for eliminated variables.
    // Variables above 'orig_vars' that stand for a penalty prefer to avoid it.
    static void hold_solution(Solver& s, const std::vector<std::pair<__uint128_t, int>>& penalties, int orig_vars);
    static void set_torc_targets(Solver& s, const std::vector<int>& obj_lits);
    static void set_torc_enabled(Solver& s, bool enabled);
    static void set_optimistic_aux_phases(Solver& s, int var_beg, int var_end, bool also_opt);
    static void push_aperture_torc(Solver& s, const std::vector<int>& obj_lits,
                                   const std::vector<int8_t>& model, int orig_vars,
                                   ForcedPhaseSnapshot& snap);
    static void pop_forced_phases(Solver& s, ForcedPhaseSnapshot& snap);
    static void clear_forced_phases(Solver& s, int max_var = 0);
    static void update_torc_cons_from_solver(Solver& s);
    static void update_torc_cons_from_model(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    static void apply_tsb(Solver& s, const std::vector<int>& falsified_asc,
                          const std::vector<double>& wnorm_asc, double tsb_mult);
};

}  // namespace CaDiCaL
