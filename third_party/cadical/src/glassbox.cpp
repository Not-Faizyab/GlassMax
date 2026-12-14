#include "glassbox.hpp"
#include <algorithm>
#include <cmath>
#include "cadical.hpp"
#include "internal.hpp"

namespace CaDiCaL {

static inline int lookup_live_ilit(External* ext, Internal* in, int elit) {
    if (!elit || !ext || !in) return 0;
    const int eidx = std::abs(elit);
    if (eidx <= 0 || eidx > ext->max_var) return 0;
    int ilit = ext->e2i.find(eidx).second;
    if (!ilit) return 0;
    if (elit < 0) ilit = -ilit;
    const int idx = std::abs(ilit);
    if (idx <= 0 || idx > in->max_var) return 0;
    const auto st = in->flags(ilit).status;
    if (st != Flags::ACTIVE && st != Flags::DECLARED) return 0;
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

void GlassBox::set_stabilize_only(Solver& s, bool on) {
    Internal* in = s.internal;
    if (!in->lim.initialized) {
        in->opts.stabilizeonly = on ? 1 : 0;
        return;
    }
    if (on) {
        in->opts.stabilizeonly = 1;
        if (in->opts.stabilize && !in->stable) {
            in->stable = true;
            in->swap_averages();
        }
    } else {
        in->opts.stabilizeonly = 0;
    }
}

bool GlassBox::is_stable(const Solver& s) {
    return s.internal->stable;
}

void GlassBox::set_chrono(Solver& s, bool on) {
    s.internal->opts.chrono = on ? 1 : 0;
}

void GlassBox::set_phase_option(Solver& s, int phase_val) {
    s.internal->opts.phase = phase_val ? 1 : 0;
}

void GlassBox::set_search_inproc(Solver& s, bool lucky, bool walk, bool elim, bool probe, bool vivify) {
    Internal* in = s.internal;
    in->opts.lucky = lucky ? 1 : 0;
    in->opts.walk = walk ? 1 : 0;
    in->opts.elim = elim ? 1 : 0;
    in->opts.probe = probe ? 1 : 0;
    in->opts.vivify = vivify ? 1 : 0;
}

void GlassBox::disable_heavy_inproc(Solver& s) {
    Internal* in = s.internal;
    in->opts.fastelim = 0;
    in->opts.congruence = 0;
    in->opts.sweep = 0;
    in->opts.backbone = 0;
    in->opts.ternary = 0;
    in->opts.condition = 0;
}

int GlassBox::trail_size(const Solver& s) {
    return s.internal->get_trail_size();
}

uint64_t GlassBox::conflicts(const Solver& s) {
    return static_cast<uint64_t>(std::max<int64_t>(0, s.internal->stats.conflicts));
}

uint64_t GlassBox::propagations(const Solver& s) {
    return static_cast<uint64_t>(std::max<int64_t>(0, s.internal->stats.propagations));
}

void GlassBox::set_saved_objective_phases(Solver& s, const std::vector<int>& obj_lits) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int elit : obj_lits) {
        int ilit = lookup_live_ilit(ext, in, elit);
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
        int ilit = lookup_live_ilit(ext, in, obj_lits[i]);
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
    bump_core_literals_weighted(s, core, core.empty() ? 0.0 : (1.0 / static_cast<double>(core.size())));
}

void GlassBox::bump_core_literals_weighted(Solver& s, const std::vector<int>& core, double lb_share_ratio) {
    External* ext = s.external;
    Internal* in = s.internal;
    if (core.empty()) return;
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    const int bumps = std::clamp(static_cast<int>(std::round(1.0 + 4.0 * std::sqrt(std::max(0.0, lb_share_ratio)))), 1, 5);
    const size_t limit = std::min<size_t>(core.size(), 96);
    for (size_t i = 0; i < limit; ++i) {
        int ilit = lookup_live_ilit(ext, in, core[i]);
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
        int ilit = lookup_live_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= saved_sz) continue;
        int8_t want = (model[v] == 1) ? 1 : -1;
        in->phases.saved[idx] = (ilit > 0) ? want : static_cast<int8_t>(-want);
    }
}


void GlassBox::set_torc_targets(Solver& s, const std::vector<int>& obj_lits, bool relax_targets) {
    External* ext = s.external;
    Internal* in = s.internal;
    in->torc_relax_targets = relax_targets;
    std::fill(in->phases.opt.begin(), in->phases.opt.end(), static_cast<signed char>(0));
    const int opt_sz = static_cast<int>(in->phases.opt.size());
    for (int elit : obj_lits) {
        int ilit = lookup_live_ilit(ext, in, elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx > 0 && idx < opt_sz) {
            // Penalty literal elit should be FALSE -> ilit FALSE!
            in->phases.opt[idx] = (ilit > 0) ? static_cast<signed char>(-1) : static_cast<signed char>(1);
        }
    }
}

void GlassBox::set_torc_enabled(Solver& s, bool enabled) {
    s.internal->torc_enabled = enabled;
}

void GlassBox::set_torc_force_targets(Solver& s, bool force) {
    s.internal->torc_force_targets = force;
}

void GlassBox::set_optimistic_aux_phases(Solver& s, int var_beg, int var_end, bool also_opt) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    const int opt_sz = static_cast<int>(in->phases.opt.size());
    const int tgt_sz = static_cast<int>(in->phases.target.size());
    const int best_sz = static_cast<int>(in->phases.best.size());
    for (int v = var_beg; v <= var_end; ++v) {
        int ilit = lookup_live_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        signed char neg_ph = (ilit > 0) ? static_cast<signed char>(-1) : static_cast<signed char>(1);
        if (idx > 0 && idx < saved_sz) in->phases.saved[idx] = neg_ph;
        if (idx > 0 && idx < tgt_sz) in->phases.target[idx] = neg_ph;
        if (idx > 0 && idx < best_sz) in->phases.best[idx] = neg_ph;
        if (also_opt && idx > 0 && idx < opt_sz) in->phases.opt[idx] = neg_ph;
    }
}

void GlassBox::reset_target_phases(Solver& s) {
    s.internal->target_assigned = 0;
    s.internal->best_assigned = 0;
}

void GlassBox::seed_nontarget_saved_phases(Solver& s, const std::vector<int8_t>& model, int orig_vars) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    const int opt_sz = static_cast<int>(in->phases.opt.size());
    for (int v = 1; v <= lim; ++v) {
        int ilit = lookup_live_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= saved_sz) continue;
        if (idx < opt_sz && in->phases.opt[idx]) continue;
        int8_t want = (model[v] == 1) ? 1 : -1;
        in->phases.saved[idx] = (ilit > 0) ? want : static_cast<int8_t>(-want);
    }
}

void GlassBox::push_aperture_torc(Solver& s, const std::vector<int>& obj_lits,
                                   const std::vector<int8_t>& model, int orig_vars,
                                   ForcedPhaseSnapshot& snap) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int forced_sz = static_cast<int>(in->phases.forced.size());
    const int ext_lim = std::max(0, ext ? ext->max_var : 0);
    std::vector<uint8_t> recorded(static_cast<size_t>(ext_lim) + 1ULL, 0);
    for (const auto& kv : snap.prev) {
        if (kv.first > 0 && kv.first <= ext_lim) recorded[static_cast<size_t>(kv.first)] = 1;
    }
    auto set_forced_ext = [&](int ext_v, int pos_ilit, signed char new_int_ph) {
        if (!pos_ilit || ext_v <= 0 || ext_v > ext_lim) return;
        int idx = std::abs(pos_ilit);
        if (idx <= 0 || idx >= forced_sz) return;
        if (!recorded[static_cast<size_t>(ext_v)]) {
            recorded[static_cast<size_t>(ext_v)] = 1;
            signed char cur_int = in->phases.forced[idx];
            signed char cur_ext = (pos_ilit > 0) ? cur_int : static_cast<signed char>(-cur_int);
            snap.prev.push_back({ext_v, cur_ext});
        }
        in->phases.forced[idx] = new_int_ph;
    };
    const int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    for (int v = 1; v <= lim; ++v) {
        int pos_ilit = lookup_live_ilit(ext, in, v);
        if (!pos_ilit) continue;
        signed char want = (model[v] == 1) ? static_cast<signed char>(1) : static_cast<signed char>(-1);
        set_forced_ext(v, pos_ilit, (pos_ilit > 0) ? want : static_cast<signed char>(-want));
    }
    for (int elit : obj_lits) {
        int ext_v = std::abs(elit);
        int pos_ilit = lookup_live_ilit(ext, in, ext_v);
        if (!pos_ilit) continue;
        int obj_ilit = (elit > 0) ? pos_ilit : -pos_ilit;
        set_forced_ext(ext_v, pos_ilit, (obj_ilit > 0) ? static_cast<signed char>(-1) : static_cast<signed char>(1));
    }
}

void GlassBox::pop_forced_phases(Solver& s, ForcedPhaseSnapshot& snap) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int forced_sz = static_cast<int>(in->phases.forced.size());
    for (size_t i = snap.prev.size(); i-- > 0;) {
        int ext_v = snap.prev[i].first;
        signed char prev_ext = snap.prev[i].second;
        int pos_ilit = lookup_live_ilit(ext, in, ext_v);
        if (!pos_ilit) continue;
        int cur_idx = std::abs(pos_ilit);
        if (cur_idx > 0 && cur_idx < forced_sz) {
            in->phases.forced[cur_idx] = (pos_ilit > 0) ? prev_ext : static_cast<signed char>(-prev_ext);
        }
    }
    snap.prev.clear();
}

void GlassBox::apply_aperture_torc(Solver& s, const std::vector<int>& obj_lits,
                                   const std::vector<int8_t>& model, int orig_vars) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int forced_sz = static_cast<int>(in->phases.forced.size());
    const int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    // 1) Fix non-target (conservative) polarities to incumbent model
    for (int v = 1; v <= lim; ++v) {
        int ilit = lookup_live_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= forced_sz) continue;
        signed char want = (model[v] == 1) ? static_cast<signed char>(1) : static_cast<signed char>(-1);
        in->phases.forced[idx] = (ilit > 0) ? want : static_cast<signed char>(-want);
    }
    // 2) Override all target literals to optimistic (-b -> 0 penalty)
    for (int elit : obj_lits) {
        int ilit = lookup_live_ilit(ext, in, elit);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0 || idx >= forced_sz) continue;
        in->phases.forced[idx] = (ilit > 0) ? static_cast<signed char>(-1) : static_cast<signed char>(1);
    }
}

void GlassBox::clear_forced_phases(Solver& s, int max_var) {
    (void)max_var;
    Internal* in = s.internal;
    std::fill(in->phases.forced.begin(), in->phases.forced.end(), static_cast<signed char>(0));
}

void GlassBox::update_torc_cons_from_solver(Solver& s) {
    Internal* in = s.internal;
    const size_t sz = std::min(in->phases.cons.size(), in->phases.saved.size());
    for (size_t i = 1; i < sz; ++i) {
        if (in->phases.saved[i]) in->phases.cons[i] = in->phases.saved[i];
    }
}

void GlassBox::update_torc_cons_from_model(Solver& s, const std::vector<int8_t>& model, int orig_vars) {
    External* ext = s.external;
    Internal* in = s.internal;
    const int lim = std::min<int>(orig_vars, static_cast<int>(model.size()) - 1);
    const int cons_sz = static_cast<int>(in->phases.cons.size());
    const int saved_sz = static_cast<int>(in->phases.saved.size());
    for (int v = 1; v <= lim; ++v) {
        int ilit = lookup_live_ilit(ext, in, v);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (idx <= 0) continue;
        signed char want = (model[v] == 1) ? static_cast<signed char>(1) : static_cast<signed char>(-1);
        signed char ph = (ilit > 0) ? want : static_cast<signed char>(-want);
        if (idx < cons_sz) in->phases.cons[idx] = ph;
        if (idx < saved_sz && !(idx < static_cast<int>(in->phases.opt.size()) && in->phases.opt[idx])) {
            in->phases.saved[idx] = ph;
        }
    }
}

void GlassBox::prepare_torc_call(Solver& s, uint64_t seed_saved) {
    Internal* in = s.internal;
    // seed_saved != 0 ONLY when incumbent UB actually improved (never wipe warm state on stalled resumes!)
    if (seed_saved != 0) {
        const size_t sz = std::min(in->phases.saved.size(),
                                   std::min(in->phases.cons.size(), in->phases.opt.size()));
        for (size_t i = 1; i < sz; ++i) {
            if (in->phases.opt[i]) in->phases.saved[i] = in->phases.opt[i];
            else if (in->phases.cons[i]) in->phases.saved[i] = in->phases.cons[i];
        }
        in->target_assigned = 0;
        in->best_assigned = 0;
    }
}

void GlassBox::apply_tsb(Solver& s, const std::vector<int>& falsified_asc,
                         const std::vector<double>& wnorm_asc, double tsb_mult) {
    External* ext = s.external;
    Internal* in = s.internal;
    const size_t m = std::min(falsified_asc.size(), wnorm_asc.size());
    for (size_t i = 0; i < m; ++i) {
        int ilit = lookup_live_ilit(ext, in, falsified_asc[i]);
        if (!ilit) continue;
        int idx = std::abs(ilit);
        if (in->flags(ilit).status != Flags::ACTIVE) continue;
        // 1. VMTF queue: ascending weight order puts heaviest falsified target at queue front!
        in->bump_queue(idx);
        // 2. EVSIDS score: scaled bump with safe rescale detection
        double mult = std::min(1e6, std::max(1.0, tsb_mult * wnorm_asc[i]));
        double base_inc = in->score_inc;
        double scaled = base_inc * mult;
        if (scaled > 0.0 && scaled < 1e140) {
            in->score_inc = scaled;
            in->bump_variable_score(ilit);
            if (in->score_inc == scaled) in->score_inc = base_inc;
            else in->score_inc = std::max(1.0, in->score_inc / mult);
        } else {
            in->bump_variable_score(ilit);
        }
    }
}

}  // namespace CaDiCaL

