#include "glassbox.hpp"
#include <algorithm>
#include <cmath>
#include "cadical.hpp"
#include "internal.hpp"

namespace CaDiCaL {

static inline int lookup_active_ilit(External* ext, Internal* in, int elit) {
    if (!elit || !ext || !in) return 0;
    const int eidx = std::abs(elit);
    if (eidx <= 0 || eidx > ext->max_var) return 0;
    int ilit = ext->e2i.find(eidx).second;
    if (!ilit) return 0;
    if (elit < 0) ilit = -ilit;
    const int idx = std::abs(ilit);
    if (idx <= 0 || idx > in->max_var) return 0;
    if (in->flags(ilit).status != Flags::ACTIVE) return 0;
    return ilit;
}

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
    External* ext = s.external;
    Internal* in = s.internal;
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int elit : obj_lits) {
        int ilit = lookup_active_ilit(ext, in, elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx > 0 && idx < saved_sz) {
            in->phases.saved[idx] = (ilit > 0) ? -1 : 1;
        }
    }
}

void GlassBox::bias_objective_variables(Solver& s, const std::vector<int>& obj_lits,
                                        const std::vector<uint64_t>& weights) {
    External* ext = s.external;
    Internal* in = s.internal;
    if (obj_lits.empty()) return;

    uint64_t max_w = 1;
    for (uint64_t w : weights) {
        if (w > max_w) max_w = w;
    }

    const int saved_sz = static_cast<int>(in->phases.saved.size());
    for (size_t i = 0; i < obj_lits.size(); ++i) {
        int ilit = lookup_active_ilit(ext, in, obj_lits[i]);
        if (!ilit) continue;
        int idx = std::abs(ilit);

        if (idx > 0 && idx < saved_sz) {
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
    External* ext = s.external;
    Internal* in = s.internal;
    if (core.empty()) return;
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    const size_t limit = std::min<size_t>(core.size(), 64);
    const int bumps = (core.size() <= 8) ? 3 : ((core.size() <= 24) ? 2 : 1);
    for (size_t i = 0; i < limit; ++i) {
        int ilit = lookup_active_ilit(ext, in, core[i]);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        for (int b = 0; b < bumps; ++b) {
            in->bump_variable_score(ilit);
        }
        if (idx > 0 && idx < saved_sz) {
            in->phases.saved[idx] = (ilit > 0) ? -1 : 1;
        }
    }
}

void GlassBox::set_saved_model_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int v = 1; v <= lim; ++v) {
        int ilit = lookup_active_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= saved_sz) continue;
        int8_t want = (model[v] == 1) ? 1 : -1;
        in->phases.saved[idx] = (ilit > 0) ? want : static_cast<int8_t>(-want);
    }
}

}  // namespace CaDiCaL
