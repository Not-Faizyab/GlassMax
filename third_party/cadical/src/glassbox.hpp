#pragma once

#include <cstddef>
#include <cstdint>

namespace CaDiCaL {

class Solver;

enum class GlassPhase {
    CORE_EXTRACT,
    SAT_SEARCH
};

class GlassBox {
public:
    static void configure_maxsat(Solver& s);
    static void set_phase(Solver& s, GlassPhase phase);
    static int trail_size(const Solver& s);
    static void scale_objective_scores(Solver& s, double multiplier);
};

}  // namespace CaDiCaL
