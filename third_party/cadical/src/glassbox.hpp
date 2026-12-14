#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace CaDiCaL {

class Solver;

enum class GlassPhase {
    SAT_SEARCH,
    CORE_EXTRACT
};

struct ForcedPhaseSnapshot {
    // Stores (external variable id > 0, previous external-sign forced phase) so
    // pop_forced_phases stays identity-safe across CaDiCaL compact/elim/restore.
    std::vector<std::pair<int, signed char>> prev;
};

struct GlassBox {
    static void configure_maxsat(Solver& s, bool allow_init_elim);
    static void set_phase(Solver& s, GlassPhase phase);
    // Note: set_stabilize_only(s, true) immediately enables stable mode & swaps averages if initialized.
    // set_stabilize_only(s, false) clears opts.stabilizeonly; internal->stable returns to unstable at next init_solve().
    static void set_stabilize_only(Solver& s, bool on);
    static bool is_stable(const Solver& s);
    static void set_chrono(Solver& s, bool on);
    static void set_phase_option(Solver& s, int phase_val);
    static void set_search_inproc(Solver& s, bool lucky, bool walk, bool elim, bool probe, bool vivify);
    static void disable_heavy_inproc(Solver& s);
    static int trail_size(const Solver& s);
    static void set_saved_objective_phases(Solver& s, const std::vector<int>& obj_lits);
    static void bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                         const std::vector<uint64_t>& weights);
    static void bump_core_literals(Solver& s, const std::vector<int>& core);
    static void set_saved_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    static uint64_t conflicts(const Solver& s);
    static uint64_t propagations(const Solver& s);
    static void bump_core_literals_weighted(Solver& s, const std::vector<int>& core, double lb_share_ratio);
    static void set_torc_targets(Solver& s, const std::vector<int>& obj_lits, bool relax_targets);
    static void set_torc_enabled(Solver& s, bool enabled);
    static void set_torc_force_targets(Solver& s, bool force);
    static void set_optimistic_aux_phases(Solver& s, int var_beg, int var_end, bool also_opt);
    static void reset_target_phases(Solver& s);
    static void seed_nontarget_saved_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    static void apply_aperture_torc(Solver& s, const std::vector<int>& obj_lits,
                                    const std::vector<int8_t>& model, int orig_vars);
    static void push_aperture_torc(Solver& s, const std::vector<int>& obj_lits,
                                   const std::vector<int8_t>& model, int orig_vars,
                                   ForcedPhaseSnapshot& snap);
    static void pop_forced_phases(Solver& s, ForcedPhaseSnapshot& snap);
    static void clear_forced_phases(Solver& s, int max_var = 0);
    static void update_torc_cons_from_solver(Solver& s);
    static void update_torc_cons_from_model(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    static void prepare_torc_call(Solver& s, uint64_t c_strict);
    static void apply_tsb(Solver& s, const std::vector<int>& falsified_asc,
                          const std::vector<double>& wnorm_asc, double tsb_mult);
};

}  // namespace CaDiCaL
