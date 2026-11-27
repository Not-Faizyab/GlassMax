#pragma once

#include <cstdint>
#include <vector>

namespace CaDiCaL {

class Solver;

enum class GlassPhase {
    SAT_SEARCH,
    CORE_EXTRACT
};

struct GlassBox {
    static void configure_maxsat(Solver& s, bool allow_init_elim);
    static void set_phase(Solver& s, GlassPhase phase);
    static int trail_size(const Solver& s);
    static void set_saved_objective_phases(Solver& s, const std::vector<int>& obj_lits);
    static void bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                         const std::vector<uint64_t>& weights);
    static void bump_core_literals(Solver& s, const std::vector<int>& core);
    static void set_saved_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars);
    static uint64_t conflicts(const Solver& s);
    static uint64_t propagations(const Solver& s);
    static void bump_core_literals_weighted(Solver& s, const std::vector<int>& core, double lb_share_ratio);
};

}  // namespace CaDiCaL
