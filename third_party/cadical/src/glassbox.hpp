#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace CaDiCaL {

class Solver;

enum class GlassPhase {
    CORE_EXTRACT,
    SAT_SEARCH
};

class GlassBox {
public:
    static void configure_maxsat(Solver& s, bool huge_formula);
    static void set_phase(Solver& s, GlassPhase phase);
    static int trail_size(const Solver& s);
    static void bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                         const std::vector<uint64_t>& weights);
};

}  // namespace CaDiCaL
