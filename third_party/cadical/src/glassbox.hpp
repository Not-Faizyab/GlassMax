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
    static void bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                         const std::vector<uint64_t>& weights);
    static void bump_core_literals(Solver& s, const std::vector<int>& core);
};

}  // namespace CaDiCaL
