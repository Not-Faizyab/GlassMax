#include "glassbox.hpp"
#include "cadical.hpp"
#include "internal.hpp"

namespace CaDiCaL {

void GlassBox::configure_maxsat(Solver& s) {
    Internal* in = s.internal;
    in->opts.walk = false;
    in->opts.lucky = false;
    in->opts.factor = false;
    in->opts.elim = false;
    in->opts.vivify = false;
    in->opts.probe = false;
}

void GlassBox::set_phase(Solver& s, GlassPhase phase) {
    Internal* in = s.internal;
    if (phase == GlassPhase::CORE_EXTRACT) {
        in->opts.vivify = false;
        in->opts.probe = false;
        in->opts.subsume = false;
    } else {
        in->opts.vivify = true;
        in->opts.probe = true;
        in->opts.subsume = true;
    }
}

int GlassBox::trail_size(const Solver& s) {
    return s.internal->get_trail_size();
}

void GlassBox::scale_objective_scores(Solver& s, double multiplier) {
    Internal* in = s.internal;
    for (int idx = 1; idx <= in->max_var; ++idx) {
        in->stab[idx] *= multiplier;
    }
}

}  // namespace CaDiCaL
