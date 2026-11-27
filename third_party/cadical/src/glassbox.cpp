#include "glassbox.hpp"
#include <algorithm>
#include <cmath>
#include "cadical.hpp"
#include "internal.hpp"

namespace CaDiCaL {

void GlassBox::configure_maxsat(Solver& s, bool allow_init_elim) {
    Internal* in = s.internal;
    in->opts.walk = false;
    in->opts.lucky = false;
    in->opts.factor = false;
    in->opts.probe = false;
    in->opts.vivify = false;
    in->opts.elim = allow_init_elim;
}

void GlassBox::set_phase(Solver& s, GlassPhase phase) {
    Internal* in = s.internal;
    if (phase == GlassPhase::CORE_EXTRACT) {
        in->opts.elim = false;
        in->opts.vivify = false;
        in->opts.probe = false;
    }
}

int GlassBox::trail_size(const Solver& s) {
    return s.internal->get_trail_size();
}

void GlassBox::set_saved_objective_phases(Solver& s, const std::vector<int>& obj_lits) {
    Internal* in = s.internal;
    int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int elit : obj_lits) {
        int ilit = s.external->internalize(elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx > 0 && idx < saved_sz) {
            in->phases.saved[idx] = (ilit > 0) ? -1 : 1;
        }
    }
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

void GlassBox::bump_core_literals(Solver& s, const std::vector<int>& core) {
    Internal* in = s.internal;
    if (core.empty() || core.size() > 16) return;
    for (int elit : core) {
        int ilit = s.external->internalize(elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx > in->max_var) continue;
        in->bump_variable_score(ilit);
        if (idx < static_cast<int>(in->phases.saved.size())) {
            in->phases.saved[idx] = (ilit > 0) ? -1 : 1;
        }
    }
}

void GlassBox::set_saved_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars) {
    Internal* in = s.internal;
    int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int v = 1; v <= lim; ++v) {
        int ilit = s.external->internalize(v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= saved_sz) continue;
        int8_t want = (model[v] == 1) ? 1 : -1;
        in->phases.saved[idx] = (ilit > 0) ? want : static_cast<int8_t>(-want);
    }
}

}  // namespace CaDiCaL
