#include "glassbox.hpp"
#include <algorithm>
#include <cmath>
#include "cadical.hpp"
#include "internal.hpp"

namespace CaDiCaL {

void GlassBox::configure_maxsat(Solver& s, bool huge_formula) {
    Internal* in = s.internal;
    in->opts.walk = false;
    in->opts.lucky = false;
    in->opts.factor = false;
    if (huge_formula) {
        in->opts.elim = false;
        in->opts.probe = false;
        in->opts.vivify = false;
    }
}

void GlassBox::set_phase(Solver& s, GlassPhase phase) {
    Internal* in = s.internal;
    if (phase == GlassPhase::CORE_EXTRACT) {
        in->opts.vivify = false;
        in->opts.probe = false;
    } else {
        in->opts.vivify = true;
        in->opts.probe = true;
    }
}

int GlassBox::trail_size(const Solver& s) {
    return s.internal->get_trail_size();
}

void GlassBox::bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                        const std::vector<uint64_t>& weights) {
    Internal* in = s.internal;
    if (obj_lits.empty()) return;

    uint64_t max_w = 1;
    for (uint64_t w : weights) {
        if (w > max_w) max_w = w;
    }

    for (size_t i = 0; i < obj_lits.size(); ++i) {
        int elit = obj_lits[i];
        int ilit = s.external->internalize(elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx > in->max_var) continue;

        if (idx < static_cast<int>(in->phases.saved.size())) {
            in->phases.saved[idx] = (ilit > 0) ? -1 : 1;
        }

        double ratio = static_cast<double>(weights[i]) / static_cast<double>(max_w);
        int bumps = 1 + static_cast<int>(std::round(4.0 * std::sqrt(ratio)));
        for (int b = 0; b < bumps; ++b) {
            in->bump_variable_score(ilit);
        }
    }
}

}  // namespace CaDiCaL
