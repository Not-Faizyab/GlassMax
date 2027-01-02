#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <functional>
#include <new>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <sys/time.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cadical.hpp"
#include "glassbox.hpp"
#include "totalizer.hpp"
#include "v3_engine.hpp"
#include "v3_weighted.hpp"
#include "v3_prep.hpp"
#include "v3_nuwls.hpp"
#include "v3_cliques.hpp"
#include "v3_heavy_softs.hpp"
#include "v3_ub_prover.hpp"
#include "v3_order_init.hpp"
#include "v3_soft_search.hpp"
#include "v3_oll_prop.hpp"
#include "v3_count_bound.hpp"
#include "v3_goal_pass.hpp"
#include "v3_flip_pass.hpp"
#include "v3_swap_pass.hpp"
#include "v3_reduced_search.hpp"
#include "v3_step_search.hpp"
#include "wcnf.hpp"

using namespace glassmax;

static double elapsed_sec(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static inline double solver_work_units(const CaDiCaL::Solver& s) {
    return static_cast<double>(CaDiCaL::GlassBox::conflicts(s)) +
           static_cast<double>(CaDiCaL::GlassBox::propagations(s)) / 250.0;
}

static inline int u128_bit_width(__uint128_t x) {
    uint64_t hi = static_cast<uint64_t>(x >> 64);
    if (hi != 0) return 64 + static_cast<int>(std::bit_width(hi));
    return static_cast<int>(std::bit_width(static_cast<uint64_t>(x)));
}

static volatile sig_atomic_t g_stop_requested = 0;
static std::atomic<CaDiCaL::Solver*> g_active_solver{nullptr};
static bool g_has_global_deadline = false;
static std::chrono::steady_clock::time_point g_global_deadline;
static double seconds_to_deadline() {
    return std::chrono::duration<double>(g_global_deadline - std::chrono::steady_clock::now()).count();
}
static bool g_strict_mode = false;
static constexpr size_t kHugeLiterals = 45000000;
static constexpr size_t kMemoryPercent = 72;  // With a solution in hand, stop above this share of the memory.

// Exit codes required by the MaxSAT Evaluation. Input errors return 1 and
// failed internal checks return 2.
enum ExitCode : int { EXIT_UNKNOWN = 0, EXIT_SAT = 10, EXIT_UNSAT = 20, EXIT_OPTIMUM = 30 };

static bool g_test_inject_overshoot = false;
static std::atomic<bool> g_terminal_overshoot{false};

struct SnapSlot {
    const char* o_ptr = nullptr;
    size_t o_len = 0;
    const char* sv_ptr = nullptr;
    size_t sv_len = 0;
    std::atomic<int> o_emitted{0};
};

enum class TestAbortStage {
    NONE = 0,
    PARSE,
    AFTER_FIRST_O,
    MID_PUBLISH,
    IN_SOLVE,
    HANG_IN_SOLVE,
    HANG_AFTER_ARM
};

static std::string g_snap_buf[2];
static std::string g_snap_obuf[2];
static SnapSlot g_snap_view[2];
static std::atomic<int> g_snap_active{-1};
static std::atomic<int> g_stdout_exiting{0};
static std::atomic<int> g_alarm_armed{0};
static std::atomic<int> g_stop_timer_armed{0};
static sigset_t g_stop_sigmask;
static bool g_stop_sigmask_init = false;
static TestAbortStage g_test_abort_stage = TestAbortStage::NONE;
static std::atomic<int> g_test_abort_fired{0};
static std::atomic<uint32_t> g_ram_tick{0};

struct TelemetryStats {
    bool enabled = false;
    glassmax_v3::NuWLSEngine::DiversificationStats diversification;
    glassmax_v3::WindowLnsStats cardinality_windows, weighted_windows;
    double t_parse = 0.0;
    double t_prep = 0.0;
    double t_init_sat = 0.0;
    double t_dual = 0.0;
    double t_s2 = 0.0;
    double t_loop = 0.0;
    double t_verify = 0.0;
    uint64_t verify_calls = 0;
    uint64_t cost_rejects = 0;
    uint64_t verify_feas = 0;
    uint64_t verify_imp = 0;
    glassmax_v3::MutationStats mutations;
    glassmax_v3::TierOrder tiers;
    uint64_t enc_refusals = 0;
    uint64_t arm_calls[5] = {};
    uint64_t arm_imp[5] = {};
    double arm_sec[5] = {};
    // Only the anytime unit-objective loop sets the parent epoch.
    struct {
        int epoch = 0;
        unsigned long long chunks = 0, short_unknown = 0, stalled_pairs = 0;
        unsigned long long sat_gains = 0, polish_gains = 0, raised_calls = 0;
        unsigned long long modes[3] = {};
        double solve = 0, polish = 0, verify = 0;
        bool prev_short = false;
        uint64_t prev_k = 0;
        int prev_mode = -1;
        __uint128_t prev_ub = 0;
    } lsu;

    enum VerifyCaller : unsigned {
        VC_OTHER = 0, VC_INITSAT, VC_NUWLS, VC_BEAVER, VC_OBV, VC_OLL,
        VC_REPAIR, VC_WINDOW, VC_POLOSAT, VC_LSU, VC_BMO, VC_NUM
    };
    VerifyCaller verify_caller = VC_OTHER;
    struct VerifyCallerStats {
        uint64_t calls = 0, feas = 0, imp = 0, rejected = 0, exact_dup_best = 0;
        double sec = 0.0, dup_cmp_sec = 0.0;
    };
    VerifyCallerStats vcaller[VC_NUM] = {};

    struct InitShot {
        const char* name = "";
        int phase = -1;
        int res = 0;
        uint64_t confs = 0, props = 0;
        double dt = 0.0;
        bool got_model = false;
        __uint128_t cost = 0;
    };
    static constexpr size_t kMaxInitShots = 12;
    InitShot init_shots[kMaxInitShots] = {};
    size_t init_shot_count = 0;

    uint64_t beaver_lock_appends = 0, beaver_lock_dups = 0, beaver_lock_cap_hits = 0;
    uint64_t repair_calls = 0, repair_sat = 0, repair_unsat = 0, repair_unknown = 0;
    uint64_t repair_imp = 0, repair_stale_cost = 0;
    double repair_sec = 0.0;
    uint64_t uw_preflight_calls = 0, uw_preflight_refusals = 0;
    double uw_preflight_sec = 0.0, uw_build_sec = 0.0;
    uint64_t w_preflight_calls = 0, w_preflight_refusals = 0;
    double w_preflight_sec = 0.0, w_build_sec = 0.0;

    struct WBackendStats {
        uint64_t calls = 0, imp = 0;
        double sec = 0.0;
    };
    enum WBackend : unsigned { WB_BMO = 0, WB_EXACT = 1, WB_OBV_FB = 2, WB_WIN_HEAVY = 3, WB_WIN_OBV = 4, WB_NUM = 5 };
    WBackendStats wback[WB_NUM] = {};

    uint64_t arm_entered[5] = {};
    uint64_t arm_returned[5] = {};
    bool nuwls_pending_disagree = false;
    bool nuwls_pending_from_polish = false;
    int obs_uw_first_orig = -1;
    int obs_uw_first_shadow = -1;
    bool obs_uw_recorded = false;
    bool obs_uw_warmup_imp[5] = {};
    bool obs_uw_warmup_ran[5] = {};

    struct ActionRec {
        const char* kind = "";
        int parent = -1;
        double t_enter = 0.0, t_exit = 0.0;
        uint64_t ub_start_lo = 0, ub_end_lo = 0;
        bool ub_start_valid = false, ub_end_valid = false;
        bool ub_start_hi = false, ub_end_hi = false;
        uint64_t lb_start_lo = 0, lb_end_lo = 0;
        const char* lb_scope = "";
        uint64_t enc_gen = 0;
        bool perm_bound = false;
        uint64_t accepted = 0;
        uint64_t confs = 0, props = 0;
        uint64_t moves = 0, sync_flips = 0;
        const char* reason = "open";
        bool closed = false;
    };
    static constexpr size_t kMaxActions = 128;
    ActionRec actions[kMaxActions] = {};
    size_t action_count = 0;
    int open_action_idx = -1;

    static size_t peak_rss_mb() {
        struct rusage ru{};
        if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
            return static_cast<size_t>(ru.ru_maxrss) / 1024ULL;
        }
        return glassmax::current_rss_mb();
    }

    enum class Phase { Startup, Initial, Dual, Second, Loop };
    Phase phase = Phase::Startup;
    std::chrono::steady_clock::time_point origin, phase_start;
    double t_startup = 0, t_initial = 0;
    uint64_t accepted[5] = {};

    void enter(Phase next) {
        if (!enabled) return;
        const auto now = std::chrono::steady_clock::now();
        double* durations[] = {&t_startup, &t_initial, &t_dual, &t_s2, &t_loop};
        *durations[static_cast<unsigned>(phase)] += std::chrono::duration<double>(now - phase_start).count();
        phase = next;
        phase_start = now;
    }

    void dump() {
        if (enabled) {
            enter(phase);
            std::fprintf(stderr, "c cost_rejects=%llu\n", static_cast<unsigned long long>(cost_rejects));
            std::fprintf(stderr, "c phases startup=%.6f initial=%.6f dual=%.6f second=%.6f loop=%.6f total=%.6f",
                         t_startup, t_initial, t_dual, t_s2, t_loop, elapsed_sec(origin));
            for (unsigned i = 0; i < 5; ++i)
                std::fprintf(stderr, " accepted%u=%llu", i, static_cast<unsigned long long>(accepted[i]));
            std::fputc('\n', stderr);
        }
        if (!enabled) return;
        if (lsu.epoch)
            std::fprintf(stderr,
                "c v44 epochs=%d chunks=%llu modes=%llu,%llu,%llu short_unknown=%llu "
                "stalled_pairs=%llu raised_calls=%llu sat_gains=%llu polish_gains=%llu "
                "solve=%.6f polish=%.6f verify=%.6f\n",
                lsu.epoch, lsu.chunks, lsu.modes[0], lsu.modes[1], lsu.modes[2],
                lsu.short_unknown, lsu.stalled_pairs, lsu.raised_calls,
                lsu.sat_gains, lsu.polish_gains, lsu.solve, lsu.polish, lsu.verify);
        std::fprintf(stderr,
            "c telemetry parse=%.3f prep=%.3f init=%.3f dual=%.3f s2=%.3f loop=%.3f ver=%.3f "
            "vcalls=%llu vfeas=%llu vimp=%llu encref=%llu peak_rss=%zuM cur_rss=%zuM "
            "arms=[%llu/%llu:%.2f,%llu/%llu:%.2f,%llu/%llu:%.2f,%llu/%llu:%.2f,%llu/%llu:%.2f]\n",
            t_parse, t_prep, t_init_sat, t_dual, t_s2, t_loop, t_verify,
            static_cast<unsigned long long>(verify_calls),
            static_cast<unsigned long long>(verify_feas),
            static_cast<unsigned long long>(verify_imp),
            static_cast<unsigned long long>(enc_refusals),
            peak_rss_mb(), glassmax::current_rss_mb(),
            static_cast<unsigned long long>(arm_imp[0]), static_cast<unsigned long long>(arm_calls[0]), arm_sec[0],
            static_cast<unsigned long long>(arm_imp[1]), static_cast<unsigned long long>(arm_calls[1]), arm_sec[1],
            static_cast<unsigned long long>(arm_imp[2]), static_cast<unsigned long long>(arm_calls[2]), arm_sec[2],
            static_cast<unsigned long long>(arm_imp[3]), static_cast<unsigned long long>(arm_calls[3]), arm_sec[3],
            static_cast<unsigned long long>(arm_imp[4]), static_cast<unsigned long long>(arm_calls[4]), arm_sec[4]);
        std::fflush(stderr);
        std::fprintf(stderr, "c tiers waves=%llu blocks=%llu\n",
                     static_cast<unsigned long long>(tiers.waves),
                     static_cast<unsigned long long>(tiers.tied_blocks));
        const auto& m = mutations;
        std::fprintf(stderr, "c mutation eligible=%llu queries=%llu locks=%llu sat=%llu unsat=%llu "
                     "unknown=%llu accepted=%llu fallback=%llu\n",
                     static_cast<unsigned long long>(m.eligible), static_cast<unsigned long long>(m.queries),
                     static_cast<unsigned long long>(m.locks), static_cast<unsigned long long>(m.sat),
                     static_cast<unsigned long long>(m.unsat), static_cast<unsigned long long>(m.unknown),
                     static_cast<unsigned long long>(m.accepted), static_cast<unsigned long long>(m.fallback));
        const auto& d = diversification;
        std::fprintf(stderr, "c tie_cost ties=%llu overrides=%llu evaluations=%llu occurrences=%llu\n",
                     static_cast<unsigned long long>(d.ties), static_cast<unsigned long long>(d.overrides),
                     static_cast<unsigned long long>(d.evaluations), static_cast<unsigned long long>(d.occurrences));
        std::fprintf(stderr, "c search_cost pending=%llu redundant=%llu wall=%llu futile=%llu patience=%llu stalled=%llu\n",
                     static_cast<unsigned long long>(d.pending),
                     static_cast<unsigned long long>(d.redundant),
                     static_cast<unsigned long long>(d.wall),
                     static_cast<unsigned long long>(d.futile),
                     static_cast<unsigned long long>(d.patience),
                     static_cast<unsigned long long>(d.stalled));
        std::fprintf(stderr,
            "c nuwls_diversification calls=%llu productive=%llu later=%llu later_productive=%llu "
            "restarts=%llu restart_productive=%llu blocked=%llu recovered=%llu synced=%llu "
            "restart_changed=%llu restart_sampled=%llu incumbent_changed=%llu incumbent_sampled=%llu "
            "incumbent_pairs=%llu repeated_soft=%llu later_seconds=%.6f restart_seconds=%.6f repair_seconds=%.6f\n",
            static_cast<unsigned long long>(d.calls), static_cast<unsigned long long>(d.productive_calls),
            static_cast<unsigned long long>(d.later_calls), static_cast<unsigned long long>(d.later_productive_calls),
            static_cast<unsigned long long>(d.restarts), static_cast<unsigned long long>(d.productive_restarts),
            static_cast<unsigned long long>(d.blocked_restarts), static_cast<unsigned long long>(d.restart_recovered),
            static_cast<unsigned long long>(d.restart_syncs), static_cast<unsigned long long>(d.restart_changed),
            static_cast<unsigned long long>(d.restart_sampled), static_cast<unsigned long long>(d.incumbent_changed),
            static_cast<unsigned long long>(d.incumbent_sampled), static_cast<unsigned long long>(d.incumbent_pairs),
            static_cast<unsigned long long>(d.repeated_soft_samples), d.later_seconds, d.restart_seconds, d.repair_seconds);
        auto dump_windows = [](const char* kind, const glassmax_v3::WindowLnsStats& w) {
            std::fprintf(stderr,
                "c lns_%s windows=%llu definition_clauses=%llu queries=%llu unsat=%llu unknown=%llu "
                "unsat_with_locks=%llu failed_lock_queries=%llu failed_locks_sampled=%llu small_cost=%llu "
                "incompatible_gcd=%llu with_retry_budget=%llu retried=%llu unlocked=%llu "
                "improvements=%llu retry_improvements=%llu\n",
                kind, static_cast<unsigned long long>(w.windows), static_cast<unsigned long long>(w.definition_clauses),
                static_cast<unsigned long long>(w.queries), static_cast<unsigned long long>(w.unsat),
                static_cast<unsigned long long>(w.unknown), static_cast<unsigned long long>(w.unsat_with_locks),
                static_cast<unsigned long long>(w.failed_lock_queries), static_cast<unsigned long long>(w.failed_locks_sampled),
                static_cast<unsigned long long>(w.failed_below_cost_cutoff), static_cast<unsigned long long>(w.failed_incompatible_gcd),
                static_cast<unsigned long long>(w.with_retry_budget), static_cast<unsigned long long>(w.retried),
                static_cast<unsigned long long>(w.unlocked), static_cast<unsigned long long>(w.improvements),
                static_cast<unsigned long long>(w.retry_improvements));
        };
        dump_windows("cardinality", cardinality_windows);
        dump_windows("weighted", weighted_windows);
        // Stage 0 v4.5 diagnostics (zero behavioral effect)
        std::fprintf(stderr,
            "c v45_nuwls_acct move_flips=%llu sync_flips=%llu import_flips=%llu cross_ucb=%llu "
            "decim_sec=%.6f sync_sec=%.6f flush_sec=%.6f polish_calls=%llu polish_prod=%llu "
            "disagree=%llu disagree_polish=%llu disagree_full=%llu consumed=%llu deferred_sync=%llu "
            "blocked=%llu same_dec=%llu pending_end=%d pending_from_polish=%d\n",
            static_cast<unsigned long long>(d.move_flips),
            static_cast<unsigned long long>(d.sync_flips),
            static_cast<unsigned long long>(d.import_flips),
            static_cast<unsigned long long>(d.cross_handoff_ucb),
            d.decimation_sec, d.sync_sec, d.flush_sec,
            static_cast<unsigned long long>(d.polish_calls),
            static_cast<unsigned long long>(d.polish_productive),
            static_cast<unsigned long long>(d.restart_disagreements),
            static_cast<unsigned long long>(d.restart_disagree_polish),
            static_cast<unsigned long long>(d.restart_disagree_full),
            static_cast<unsigned long long>(d.restart_disagree_consumed),
            static_cast<unsigned long long>(d.restart_disagree_deferred_sync),
            static_cast<unsigned long long>(d.restart_disagree_blocked),
            static_cast<unsigned long long>(d.restart_disagree_same_decision),
            nuwls_pending_disagree ? 1 : 0, nuwls_pending_from_polish ? 1 : 0);
        for (size_t i = 0; i < init_shot_count; ++i) {
            const auto& sh = init_shots[i];
            std::fprintf(stderr,
                "c init_shot name=%s ph=%d res=%d confs=%llu props=%llu dt=%.6f model=%d cost=%s\n",
                sh.name, sh.phase, sh.res,
                static_cast<unsigned long long>(sh.confs),
                static_cast<unsigned long long>(sh.props),
                sh.dt, sh.got_model ? 1 : 0,
                sh.got_model ? glassmax::u128_to_str(sh.cost).c_str() : "-");
        }
        static const char* kVCNames[VC_NUM] = {
            "other", "initsat", "nuwls", "beaver", "obv", "oll",
            "repair", "window", "polosat", "lsu", "bmo"
        };
        for (unsigned c = 0; c < VC_NUM; ++c) {
            const auto& vc = vcaller[c];
            if (vc.calls == 0) continue;
            std::fprintf(stderr,
                "c verify_caller name=%s calls=%llu feas=%llu imp=%llu rej=%llu dup=%llu sec=%.6f dup_sec=%.6f\n",
                kVCNames[c],
                static_cast<unsigned long long>(vc.calls),
                static_cast<unsigned long long>(vc.feas),
                static_cast<unsigned long long>(vc.imp),
                static_cast<unsigned long long>(vc.rejected),
                static_cast<unsigned long long>(vc.exact_dup_best),
                vc.sec, vc.dup_cmp_sec);
        }
        std::fprintf(stderr,
            "c beaver_locks appends=%llu dups=%llu cap_hits=%llu\n",
            static_cast<unsigned long long>(beaver_lock_appends),
            static_cast<unsigned long long>(beaver_lock_dups),
            static_cast<unsigned long long>(beaver_lock_cap_hits));
        std::fprintf(stderr,
            "c repair_diag calls=%llu sat=%llu unsat=%llu unknown=%llu imp=%llu stale=%llu sec=%.6f\n",
            static_cast<unsigned long long>(repair_calls),
            static_cast<unsigned long long>(repair_sat),
            static_cast<unsigned long long>(repair_unsat),
            static_cast<unsigned long long>(repair_unknown),
            static_cast<unsigned long long>(repair_imp),
            static_cast<unsigned long long>(repair_stale_cost),
            repair_sec);
        std::fprintf(stderr,
            "c preflight_diag uw_calls=%llu uw_ref=%llu uw_sec=%.6f uw_build=%.6f "
            "w_calls=%llu w_ref=%llu w_sec=%.6f w_build=%.6f\n",
            static_cast<unsigned long long>(uw_preflight_calls),
            static_cast<unsigned long long>(uw_preflight_refusals),
            uw_preflight_sec, uw_build_sec,
            static_cast<unsigned long long>(w_preflight_calls),
            static_cast<unsigned long long>(w_preflight_refusals),
            w_preflight_sec, w_build_sec);
        static const char* kWBNames[WB_NUM] = {"bmo", "exact_rem", "obv_fb", "win_heavy", "win_obv"};
        for (unsigned b = 0; b < WB_NUM; ++b) {
            if (wback[b].calls == 0) continue;
            std::fprintf(stderr, "c w_backend name=%s calls=%llu imp=%llu sec=%.6f\n",
                         kWBNames[b],
                         static_cast<unsigned long long>(wback[b].calls),
                         static_cast<unsigned long long>(wback[b].imp),
                         wback[b].sec);
        }
        std::fprintf(stderr, "c arm_parity entered=[%llu,%llu,%llu,%llu,%llu] returned=[%llu,%llu,%llu,%llu,%llu]\n",
            static_cast<unsigned long long>(arm_entered[0]), static_cast<unsigned long long>(arm_entered[1]),
            static_cast<unsigned long long>(arm_entered[2]), static_cast<unsigned long long>(arm_entered[3]),
            static_cast<unsigned long long>(arm_entered[4]),
            static_cast<unsigned long long>(arm_returned[0]), static_cast<unsigned long long>(arm_returned[1]),
            static_cast<unsigned long long>(arm_returned[2]), static_cast<unsigned long long>(arm_returned[3]),
            static_cast<unsigned long long>(arm_returned[4]));
        if (obs_uw_recorded) {
            std::fprintf(stderr, "c obs_shadow first_orig=%d first_shadow=%d ran=[%d,%d,%d,%d,%d] imp=[%d,%d,%d,%d,%d]\n",
                obs_uw_first_orig, obs_uw_first_shadow,
                obs_uw_warmup_ran[0], obs_uw_warmup_ran[1], obs_uw_warmup_ran[2], obs_uw_warmup_ran[3], obs_uw_warmup_ran[4],
                obs_uw_warmup_imp[0], obs_uw_warmup_imp[1], obs_uw_warmup_imp[2], obs_uw_warmup_imp[3], obs_uw_warmup_imp[4]);
        }
        std::fprintf(stderr, "c action_ring count=%zu open=%d\n", action_count, open_action_idx);
        for (size_t i = 0; i < action_count; ++i) {
            const auto& a = actions[i];
            char ub0_buf[32], ub1_buf[32];
            if (!a.ub_start_valid) std::snprintf(ub0_buf, sizeof(ub0_buf), "-");
            else if (a.ub_start_hi) std::snprintf(ub0_buf, sizeof(ub0_buf), ">u64");
            else std::snprintf(ub0_buf, sizeof(ub0_buf), "%llu", static_cast<unsigned long long>(a.ub_start_lo));
            if (!a.ub_end_valid) std::snprintf(ub1_buf, sizeof(ub1_buf), "-");
            else if (a.ub_end_hi) std::snprintf(ub1_buf, sizeof(ub1_buf), ">u64");
            else std::snprintf(ub1_buf, sizeof(ub1_buf), "%llu", static_cast<unsigned long long>(a.ub_end_lo));
            std::fprintf(stderr,
                "c action i=%zu kind=%s p=%d t0=%.4f t1=%.4f closed=%d ub0=%s ub1=%s lb_scope=%s "
                "perm=%d acc=%llu conf=%llu prop=%llu mov=%llu syn=%llu reason=%s\n",
                i, a.kind, a.parent, a.t_enter, a.t_exit, a.closed ? 1 : 0,
                ub0_buf, ub1_buf,
                a.lb_scope, a.perm_bound ? 1 : 0,
                static_cast<unsigned long long>(a.accepted),
                static_cast<unsigned long long>(a.confs),
                static_cast<unsigned long long>(a.props),
                static_cast<unsigned long long>(a.moves),
                static_cast<unsigned long long>(a.sync_flips),
                a.reason);
        }
    }
};
static TelemetryStats g_telemetry;
static bool trace_search = false;

struct ScopedVerifyCaller {
    TelemetryStats::VerifyCaller prev;
    explicit ScopedVerifyCaller(TelemetryStats::VerifyCaller next)
        : prev(g_telemetry.verify_caller) {
        if (g_telemetry.enabled) g_telemetry.verify_caller = next;
    }
    ~ScopedVerifyCaller() {
        if (g_telemetry.enabled) g_telemetry.verify_caller = prev;
    }
};

static void write_all_stdout(const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(STDOUT_FILENO, data + off, len - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}

static void handle_stop_signal(int) {
    g_stop_requested = 1;
    if (auto* s = g_active_solver.load(std::memory_order_acquire)) {
        s->terminate();
    }
    // Evaluations kill the solver shortly after asking it to stop. If it cannot wind down by
    // itself in time, the alarm prints the best solution. This replaces a later alarm.
    if (g_stop_timer_armed.exchange(1, std::memory_order_acq_rel) == 0) {
        g_alarm_armed.store(1, std::memory_order_release);
        struct itimerval soon{};
        soon.it_value.tv_usec = 500000;
        ::setitimer(ITIMER_REAL, &soon, nullptr);
    }
}

static void handle_alarm_signal(int) {
    if (g_stdout_exiting.exchange(1, std::memory_order_acq_rel) != 0) return;
    int code = EXIT_UNKNOWN;
    int idx = g_snap_active.load(std::memory_order_acquire);
    if (idx == 0 || idx == 1) {
        code = EXIT_SAT;
        const SnapSlot& slot = g_snap_view[idx];
        if (slot.o_emitted.load(std::memory_order_acquire) == 0 && slot.o_ptr && slot.o_len > 0) {
            write_all_stdout(slot.o_ptr, slot.o_len);
        }
        if (slot.sv_ptr && slot.sv_len > 0) {
            write_all_stdout(slot.sv_ptr, slot.sv_len);
        }
    } else {
        static const char kUnknown[] = "s UNKNOWN\n";
        write_all_stdout(kUnknown, sizeof(kUnknown) - 1);
    }
    ::_exit(code);
}

// Out of memory, or a failed internal check: the best solution so far has been verified, so
// print it instead of losing it.
static void handle_failure_signal(int sig) {
    static const char note[] = "c failed, printing the best solution found\n";
    if (::write(STDERR_FILENO, note, sizeof(note) - 1) < 0) {}
    const int idx = g_snap_active.load(std::memory_order_acquire);
    if (idx == 0 || idx == 1) handle_alarm_signal(sig);
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}

static void handle_out_of_memory() {
    handle_failure_signal(SIGABRT);
    std::abort();
}

static void install_failure_handlers() {
    static char stack[65536];
    stack_t alternative{};
    alternative.ss_sp = stack;
    alternative.ss_size = sizeof(stack);
    ::sigaltstack(&alternative, nullptr);
    struct sigaction action{};
    action.sa_handler = handle_failure_signal;
    action.sa_flags = SA_ONSTACK | SA_NODEFER;
    for (int sig : {SIGABRT, SIGSEGV, SIGBUS, SIGFPE}) ::sigaction(sig, &action, nullptr);
    std::set_new_handler(handle_out_of_memory);
}

// A single SAT call can go longer than the shutdown reserve without
// polling its terminator. Give cooperative exit 100 ms, then use the
// existing snapshot handler. A separate timer leaves the SIGTERM alarm
// intact, so neither deadline can postpone the other.
static void arm_snapshot_deadline() {
    const auto remaining = g_global_deadline - std::chrono::steady_clock::now();
    const auto ns = std::max<int64_t>(1,
        std::chrono::duration_cast<std::chrono::nanoseconds>(remaining).count() + 100000000);
    struct sigevent event{};
    event.sigev_notify = SIGEV_SIGNAL;
    event.sigev_signo = SIGALRM;
    timer_t timer{};
    struct itimerspec spec{};
    spec.it_value.tv_sec = ns / 1000000000;
    spec.it_value.tv_nsec = ns % 1000000000;
    // One coordinator and one timer per process. The solver exits via
    // _Exit after publishing its final status, releasing the timer.
    // Both alarms can arrive while normal output owns stdout. Keep the
    // handler installed in that case so the second cannot kill the writer.
    struct sigaction action{};
    action.sa_handler = handle_alarm_signal;
    action.sa_mask = g_stop_sigmask;
    if (::sigaction(SIGALRM, &action, nullptr) == 0 &&
        ::timer_create(CLOCK_MONOTONIC, &event, &timer) == 0) {
        if (::timer_settime(timer, 0, &spec, nullptr) == 0) {
            if (g_telemetry.enabled) {
                std::fprintf(stderr, "c snapshot_deadline_armed=1\n");
            }
            return;
        }
        ::timer_delete(timer);
    }
    std::fprintf(stderr, "c snapshot deadline unavailable\n");
}

[[noreturn]] static void emit_unknown_and_exit() {
    if (g_stdout_exiting.exchange(1, std::memory_order_acq_rel) != 0) {
        for (;;) ::pause();
    }
    ::alarm(0);
    g_active_solver.store(nullptr, std::memory_order_release);
    g_telemetry.dump();
    static const char kUnknown[] = "s UNKNOWN\n";
    std::fflush(stdout);
    write_all_stdout(kUnknown, sizeof(kUnknown) - 1);
    std::_Exit(EXIT_UNKNOWN);
}

[[noreturn]] static void emit_unsat_and_exit() {
    if (g_stdout_exiting.exchange(1, std::memory_order_acq_rel) != 0) {
        for (;;) ::pause();
    }
    ::alarm(0);
    g_active_solver.store(nullptr, std::memory_order_release);
    g_telemetry.dump();
    static const char kUnsat[] = "s UNSATISFIABLE\n";
    std::fflush(stdout);
    write_all_stdout(kUnsat, sizeof(kUnsat) - 1);
    std::_Exit(EXIT_UNSAT);
}

static inline bool should_stop() {
    if (g_test_abort_stage == TestAbortStage::IN_SOLVE &&
        g_snap_active.load(std::memory_order_relaxed) >= 0 &&
        !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
        std::raise(SIGTERM);
    }
    if (g_stop_requested || g_terminal_overshoot.load(std::memory_order_relaxed)) {
        if (g_test_abort_stage == TestAbortStage::HANG_IN_SOLVE &&
            g_snap_active.load(std::memory_order_relaxed) >= 0 &&
            g_stop_requested) {
            for (;;) ::pause();
        }
        return true;
    }
    if (g_has_global_deadline && std::chrono::steady_clock::now() >= g_global_deadline) {
        g_stop_requested = 1;
        if (g_alarm_armed.exchange(1, std::memory_order_acq_rel) == 0) {
            ::alarm(2);
        }
        return true;
    }
    if ((g_ram_tick.fetch_add(1, std::memory_order_relaxed) & 2047U) == 0U) {
        const size_t rss = glassmax::current_rss_mb();
        size_t total_mb = 0, avail_mb = 0;
        glassmax::system_ram_mb(total_mb, avail_mb);
        if (g_snap_active.load(std::memory_order_relaxed) >= 0) {
            const size_t min_av = (total_mb > 0 && total_mb < 6144ULL)
                                      ? std::min<size_t>(384ULL, std::max<size_t>(32ULL, total_mb / 8ULL))
                                      : 384ULL;
            if ((total_mb > 0 && rss > (total_mb * kMemoryPercent) / 100ULL) ||
                ((avail_mb > 0 || total_mb > 0) && avail_mb < min_av)) {
                g_stop_requested = 1;
                return true;
            }
        } else if (rss >= 512ULL || (total_mb > 0 && total_mb <= 1024ULL && rss > 64ULL)) {
            const size_t crit_av = (total_mb > 0 && total_mb < 6144ULL)
                                       ? std::min<size_t>(160ULL, std::max<size_t>(24ULL, total_mb / 10ULL))
                                       : 160ULL;
            if ((total_mb > 0 && rss > (total_mb * 80ULL) / 100ULL) ||
                ((avail_mb > 0 || total_mb > 0) && avail_mb < crit_av)) {
                g_stop_requested = 1;
                return true;
            }
        }
    }
    return false;
}

class WallClockTerminator : public CaDiCaL::Terminator {
public:
    explicit WallClockTerminator(double max_sec)
        : deadline_(std::chrono::steady_clock::now() +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(max_sec))) {}

    bool terminate() override {
        if (g_test_abort_stage == TestAbortStage::IN_SOLVE &&
            g_snap_active.load(std::memory_order_relaxed) >= 0 &&
            !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
            std::raise(SIGTERM);
        }
        if (g_stop_requested) {
            if (g_test_abort_stage == TestAbortStage::HANG_IN_SOLVE &&
                g_snap_active.load(std::memory_order_relaxed) >= 0) {
                for (;;) ::pause();
            }
            return true;
        }
        if ((++ticks_ & 31U) != 0) return false;
        if ((ticks_ & 255U) == 0 && should_stop()) return true;
        auto now = std::chrono::steady_clock::now();
        if (g_has_global_deadline && now >= g_global_deadline) {
            g_stop_requested = 1;
            if (g_alarm_armed.exchange(1, std::memory_order_acq_rel) == 0) {
                ::alarm(2);
            }
            return true;
        }
        return now >= deadline_;
    }

private:
    std::chrono::steady_clock::time_point deadline_;
    uint32_t ticks_ = 0;
};

class SignalTerminator : public CaDiCaL::Terminator {
public:
    bool terminate() override {
        if (g_test_abort_stage == TestAbortStage::IN_SOLVE &&
            g_snap_active.load(std::memory_order_relaxed) >= 0 &&
            !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
            std::raise(SIGTERM);
        }
        if (g_stop_requested) {
            if (g_test_abort_stage == TestAbortStage::HANG_IN_SOLVE &&
                g_snap_active.load(std::memory_order_relaxed) >= 0) {
                for (;;) ::pause();
            }
            return true;
        }
        if ((++ticks_ & 31U) != 0) return false;
        return should_stop();
    }
private:
    uint32_t ticks_ = 0;
};

struct ScopedActiveSolver {
    CaDiCaL::Solver* prev;
    explicit ScopedActiveSolver(CaDiCaL::Solver* cur)
        : prev(g_active_solver.exchange(cur, std::memory_order_acq_rel)) {}
    ~ScopedActiveSolver() { g_active_solver.store(prev, std::memory_order_release); }
};

struct ScopedTerminator {
    CaDiCaL::Solver& s;
    ScopedTerminator(CaDiCaL::Solver& solver, CaDiCaL::Terminator* term) : s(solver) {
        s.connect_terminator(term);
    }
    ~ScopedTerminator() {
        s.disconnect_terminator();
    }
};

static void print_status_and_model(const char* status_line, const std::vector<int8_t>& model, int orig_vars) {
    std::fflush(stdout);
    std::string out;
    size_t slen = std::strlen(status_line);
    out.reserve(slen + static_cast<size_t>(orig_vars) + 8);
    out.append(status_line, slen);
    out.push_back('\n');
    out += "v ";
    for (int v = 1; v <= orig_vars; ++v) {
        out.push_back((v < static_cast<int>(model.size()) && model[v] == 1) ? '1' : '0');
    }
    out.push_back('\n');
    write_all_stdout(out.data(), out.size());
}

// Trusted Fail-Closed Coordinator (Invariants I1, I3, I7, I9)
struct Coordinator {
    const WCNF& wcnf;
    uint64_t w_gcd = 1;
    bool arm_on_first_model = false;
    bool has_model = false;
    __uint128_t ub = 0;
    std::vector<int8_t> best_model;
    __uint128_t oll_lb_scaled = 0;       // Exact OLL reformulation offset (I4 only!)
    __uint128_t parked_lb_scaled = 0;    // Offset of the second core-guided proof while it is parked
    bool oll_lb_valid = true;            // Poisoned to false if I4 guard ever trips
    bool terminal_overshoot = false;     // Halts search cleanly in release after emitting feasible incumbent
    __uint128_t dual_orig_lb_scaled = 0; // Independent dual-ascent lower bound (I7 only!)
    std::vector<DualCore> dual_cores;
    const WCNF* audit_wcnf = nullptr;

    const glassmax_v3::NuWLSEngine* local = nullptr;
    const CaDiCaL::Solver* dual = nullptr;
    unsigned search_call = 0;
    uint64_t model_hash = 0, soft_hash = 0;

    void trace(const char* event, int result = -1) {
        if (!trace_search) return;
        if (std::strcmp(event, "published") == 0) {
            model_hash = soft_hash = 14695981039346656037ULL;
            for (int v = 1; v <= wcnf.orig_vars; ++v)
                model_hash = (model_hash ^ (size_t(v) < best_model.size() && best_model[v] == 1)) * 1099511628211ULL;
            for (size_t i = 0; i < wcnf.num_soft(); ++i) {
                bool sat = false;
                for (auto j = wcnf.soft_offsets[i]; j < wcnf.soft_offsets[i+1]; ++j) {
                    int lit = wcnf.soft_lits[j];
                    size_t v = std::abs(lit);
                    if ((v < best_model.size() && best_model[v] == 1) == (lit > 0)) {
                        sat = true;
                        break;
                    }
                }
                if (!sat) soft_hash = (soft_hash ^ i) * 1099511628211ULL;
            }
        }
        auto rng = local->rng;  // Fingerprint without consuming a search draw.
        std::fprintf(stderr, "c trace t=%.6f phase=%u event=%s call=%u flips=%llu conflicts=%llu "
                     "props=%llu ub=%s model=%llx soft=%llx rng=%llx near=%s hard=%u result=%d reason=%s\n",
                     elapsed_sec(g_telemetry.origin), unsigned(g_telemetry.phase), event, search_call,
                     (unsigned long long)local->total_flips,
                     (unsigned long long)(dual ? CaDiCaL::GlassBox::conflicts(*dual) : 0),
                     (unsigned long long)(dual ? CaDiCaL::GlassBox::propagations(*dual) : 0),
                     has_model ? u128_to_str(ub).c_str() : "-",
                     (unsigned long long)model_hash, (unsigned long long)soft_hash,
                     (unsigned long long)rng(), local->has_near_feas ? u128_to_str(local->near_feas_cost).c_str() : "-",
                     local->has_near_feas ? local->near_hard : 0, result, local->exit_reason);
    }

    Coordinator(const WCNF& w, uint64_t gcd) : wcnf(w), w_gcd(gcd) {
        g_snap_active.store(-1, std::memory_order_relaxed);
        size_t cap = static_cast<size_t>(std::max(0, w.orig_vars)) + 32ULL;
        g_snap_buf[0].reserve(cap);
        g_snap_buf[1].reserve(cap);
        g_snap_obuf[0].reserve(64);
        g_snap_obuf[1].reserve(64);
    }

    __uint128_t best_lb_scaled() const {
        __uint128_t o_lb = oll_lb_valid ? std::max(oll_lb_scaled, parked_lb_scaled) : 0;
        return std::max<__uint128_t>(o_lb, dual_orig_lb_scaled);
    }

    __uint128_t real_lb_128() const {
        return wcnf.base_cost + best_lb_scaled() * static_cast<__uint128_t>(w_gcd);
    }

    bool lb_overshoot() const {
        return has_model && real_lb_128() > ub;
    }

    bool optimal_by_bounds() const {
        return has_model && real_lb_128() == ub;
    }

    uint64_t gap_real() const {
        if (!has_model) return std::numeric_limits<uint64_t>::max();
        __uint128_t lb128 = real_lb_128();
        if (lb128 >= ub) return 0;
        __uint128_t diff = ub - lb128;
        return (diff > std::numeric_limits<uint64_t>::max())
                   ? std::numeric_limits<uint64_t>::max()
                   : static_cast<uint64_t>(diff);
    }

    // Strict OLL-only gap for hardening and Loandra residual Totalizer (I4)
    __uint128_t oll_gap_scaled_128() const {
        if (!has_model || !oll_lb_valid) return std::numeric_limits<__uint128_t>::max();
        __uint128_t o_lb128 = wcnf.base_cost + oll_lb_scaled * static_cast<__uint128_t>(w_gcd);
        if (ub <= o_lb128) return 0;
        return (ub - o_lb128) / static_cast<__uint128_t>(w_gcd);
    }

    uint64_t oll_gap_scaled() const {
        __uint128_t g = oll_gap_scaled_128();
        return (g > std::numeric_limits<uint64_t>::max())
                   ? std::numeric_limits<uint64_t>::max()
                   : static_cast<uint64_t>(g);
    }

    // Clean MSE Anytime termination path (prints verified incumbent v-line on SIGTERM/SIGINT/timeout)
    [[noreturn]] void emit_anytime_and_exit() const {
        if (g_stdout_exiting.exchange(1, std::memory_order_acq_rel) != 0) {
            for (;;) ::pause();
        }
        ::alarm(0);
        g_active_solver.store(nullptr, std::memory_order_release);
        g_telemetry.dump();
        std::fflush(stdout);
        if (has_model && !best_model.empty()) {
            int idx = g_snap_active.load(std::memory_order_acquire);
            if (idx == 0 || idx == 1) {
                const SnapSlot& slot = g_snap_view[idx];
                if (slot.o_emitted.load(std::memory_order_acquire) == 0 && slot.o_ptr && slot.o_len > 0) {
                    write_all_stdout(slot.o_ptr, slot.o_len);
                }
                if (slot.sv_ptr && slot.sv_len > 0) {
                    write_all_stdout(slot.sv_ptr, slot.sv_len);
                }
                std::_Exit(EXIT_SAT);
            }
            std::string oline = "o " + glassmax::u128_to_str(ub) + "\n";
            write_all_stdout(oline.data(), oline.size());
            print_status_and_model("s SATISFIABLE", best_model, wcnf.orig_vars);
            std::_Exit(EXIT_SAT);
        }
        static const char kUnknown[] = "s UNKNOWN\n";
        write_all_stdout(kUnknown, sizeof(kUnknown) - 1);
        std::_Exit(EXIT_UNKNOWN);
    }

    // Invariant I1: sole authority that verifies on untouched WCNF and lowers ub
    // A model that costs more than the incumbent is rejected on its cost alone,
    // without scanning the hard clauses, when the caller cannot tell the
    // difference. Everything that is accepted still gets the full check.
    template <typename Vec>
    bool try_model_core(Vec&& m, __uint128_t* out_cost = nullptr, bool* out_feas = nullptr,
                        bool worse_is_infeasible = false) {
        if (out_feas) *out_feas = false;
        if (has_model && audit_wcnf == nullptr && (worse_is_infeasible || (!out_cost && !out_feas))) {
            __uint128_t quick = 0;
            if (!wcnf.eval_cost(m, quick) || quick > ub) {
                if (g_telemetry.enabled) ++g_telemetry.cost_rejects;
                return false;
            }
        }
        std::chrono::steady_clock::time_point vt0;
        const unsigned vc_id = static_cast<unsigned>(g_telemetry.verify_caller);
        bool is_exact_dup = false;
        if (g_telemetry.enabled) {
            ++g_telemetry.verify_calls;
            ++g_telemetry.vcaller[vc_id].calls;
            if (has_model && m.size() == best_model.size()) {
                auto dt0 = std::chrono::steady_clock::now();
                is_exact_dup = (m == best_model);
                g_telemetry.vcaller[vc_id].dup_cmp_sec += elapsed_sec(dt0);
                if (is_exact_dup) ++g_telemetry.vcaller[vc_id].exact_dup_best;
            }
            vt0 = std::chrono::steady_clock::now();
        }
        __uint128_t cost = 0;
        bool ok_v = wcnf.verify_and_eval(m, cost);
        if (!ok_v) {
            if (g_telemetry.enabled) {
                const double vdt = elapsed_sec(vt0);
                g_telemetry.t_verify += vdt;
                g_telemetry.vcaller[vc_id].sec += vdt;
                ++g_telemetry.vcaller[vc_id].rejected;
            }
            return false;
        }
        if (audit_wcnf != nullptr) {
            __uint128_t orig_cost = 0;
            if (!audit_wcnf->verify_and_eval(m, orig_cost)) {
                if (g_telemetry.enabled) {
                    const double vdt = elapsed_sec(vt0);
                    g_telemetry.t_verify += vdt;
                    g_telemetry.vcaller[vc_id].sec += vdt;
                    ++g_telemetry.vcaller[vc_id].rejected;
                }
                return false;
            }
            if (g_strict_mode && orig_cost != cost) {
                std::fprintf(stderr, "FATAL [PREP]: prep_cost=%s != orig_cost=%s\n",
                             glassmax::u128_to_str(cost).c_str(),
                             glassmax::u128_to_str(orig_cost).c_str());
                std::exit(2);
            }
            cost = orig_cost;
        }
        if (g_telemetry.enabled) {
            const double vdt = elapsed_sec(vt0);
            ++g_telemetry.verify_feas;
            g_telemetry.t_verify += vdt;
            g_telemetry.vcaller[vc_id].sec += vdt;
            ++g_telemetry.vcaller[vc_id].feas;
        }
        if (out_feas) *out_feas = true;
        if (out_cost) *out_cost = cost;
        if (!has_model || cost < ub) {
            if (g_telemetry.enabled) {
                ++g_telemetry.verify_imp;
                ++g_telemetry.vcaller[vc_id].imp;
                ++g_telemetry.accepted[static_cast<unsigned>(g_telemetry.phase)];
            }
            ub = cost;
            best_model = std::forward<Vec>(m);
            has_model = true;
            if (g_test_inject_overshoot) {
                g_test_inject_overshoot = false;
                oll_lb_valid = true;
                __uint128_t target_lb = (ub >= wcnf.base_cost)
                                            ? ((ub - wcnf.base_cost) / static_cast<__uint128_t>(w_gcd) + 1)
                                            : 1;
                if (oll_lb_scaled <= target_lb) oll_lb_scaled = target_lb;
            }
            const bool overshoot_now = lb_overshoot();
            if (overshoot_now) {
                std::fprintf(stderr, "FATAL [I3]: LB overshoot detected in try_model (lb=%s > ub=%s)!\n",
                             glassmax::u128_to_str(real_lb_128()).c_str(),
                             glassmax::u128_to_str(ub).c_str());
#ifndef NDEBUG
                std::exit(2);
#endif
                if (g_strict_mode) std::exit(2);
                terminal_overshoot = true;
                g_terminal_overshoot.store(true, std::memory_order_release);
                oll_lb_valid = false;
                dual_orig_lb_scaled = 0;
            }
            // Publish double-buffered snapshot + emit o-line atomically under signal mask
            // so SIGALRM/SIGTERM never separates an o-line from its matching model!
            int next = (g_snap_active.load(std::memory_order_relaxed) == 0) ? 1 : 0;
            std::string& dst = g_snap_buf[next];
            dst.clear();
            dst.append("s SATISFIABLE\nv ");
            for (int v = 1; v <= wcnf.orig_vars; ++v) {
                dst.push_back((v < static_cast<int>(best_model.size()) && best_model[v] == 1) ? '1' : '0');
            }
            dst.push_back('\n');
            std::string& odst = g_snap_obuf[next];
            odst = "o " + glassmax::u128_to_str(ub) + "\n";

            SnapSlot& slot = g_snap_view[next];
            slot.o_ptr = odst.data();
            slot.o_len = odst.size();
            slot.sv_ptr = dst.data();
            slot.sv_len = dst.size();
            slot.o_emitted.store(0, std::memory_order_relaxed);

            sigset_t oldmask;
            if (g_stop_sigmask_init) {
                sigprocmask(SIG_BLOCK, &g_stop_sigmask, &oldmask);
            }
            if (g_stdout_exiting.load(std::memory_order_acquire) != 0) {
                if (g_stop_sigmask_init) sigprocmask(SIG_SETMASK, &oldmask, nullptr);
                for (;;) ::pause();
            }
            std::atomic_signal_fence(std::memory_order_release);
            g_snap_active.store(next, std::memory_order_release);

            if (g_test_abort_stage == TestAbortStage::MID_PUBLISH &&
                !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
                if (g_stop_sigmask_init) sigprocmask(SIG_SETMASK, &oldmask, nullptr);
                std::raise(SIGALRM);
            }

            std::fflush(stdout);
            write_all_stdout(slot.o_ptr, slot.o_len);
            slot.o_emitted.store(1, std::memory_order_release);
            if (g_stop_sigmask_init) {
                sigprocmask(SIG_SETMASK, &oldmask, nullptr);
            }
            if (arm_on_first_model) {
                arm_on_first_model = false;
                arm_snapshot_deadline();
            }
            if (g_test_abort_stage == TestAbortStage::HANG_AFTER_ARM &&
                !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
                for (;;) ::pause();
            }
            trace("published");
            if (overshoot_now) {
                emit_anytime_and_exit();
            }
            if (g_test_abort_stage == TestAbortStage::AFTER_FIRST_O &&
                !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
                std::raise(SIGTERM);
            }
            return true;
        }
        return false;
    }

    bool try_model(const std::vector<int8_t>& m, __uint128_t* out_cost = nullptr, bool* out_feas = nullptr) {
        return try_model_core(m, out_cost, out_feas);
    }
    bool try_model(std::vector<int8_t>&& m, __uint128_t* out_cost = nullptr, bool* out_feas = nullptr) {
        return try_model_core(std::move(m), out_cost, out_feas);
    }

    // For callers that only use a rejected model when it ties the incumbent.
    // out_feas is false for every model that costs more.
    bool try_model_or_tie(const std::vector<int8_t>& m, __uint128_t* out_cost, bool* out_feas) {
        return try_model_core(m, out_cost, out_feas, true);
    }

    // Invariant I3: fail-closed OPTIMUM FOUND certification
    [[noreturn]] void claim_optimum(const char* mode, bool primal_unsat_proof,
                                    const char* stats_line) const {
        (void)mode;
        if (!has_model) {
            std::fprintf(stderr, "FATAL [I3]: OPTIMUM claimed without verified incumbent!\n");
            std::exit(2);
        }
        const WCNF& chk = audit_wcnf ? *audit_wcnf : wcnf;
        __uint128_t verified = 0;
        if (!chk.verify_and_eval(best_model, verified) || verified != ub) {
            std::fprintf(stderr, "FATAL [I1]: Incumbent verification failed at claim_optimum!\n");
            std::exit(2);
        }
        if (terminal_overshoot || lb_overshoot()) {
            std::fprintf(stderr, "FATAL [I3]: LB overshoot at claim_optimum (lb=%s > ub=%s)!\n",
                         glassmax::u128_to_str(real_lb_128()).c_str(),
                         glassmax::u128_to_str(ub).c_str());
#ifndef NDEBUG
            std::exit(2);
#endif
            if (g_strict_mode) std::exit(2);
            emit_anytime_and_exit();
        }
        if (!optimal_by_bounds() && !primal_unsat_proof) {
            std::fprintf(stderr, "FATAL [I3]: Fail-closed guard blocked unproved OPTIMUM (lb=%s ub=%s)!\n",
                         glassmax::u128_to_str(real_lb_128()).c_str(),
                         glassmax::u128_to_str(ub).c_str());
            if (g_strict_mode) std::exit(2);
            emit_anytime_and_exit();
        }
        if (g_stdout_exiting.exchange(1, std::memory_order_acq_rel) != 0) {
            for (;;) ::pause();
        }
        ::alarm(0);
        g_active_solver.store(nullptr, std::memory_order_release);
        g_telemetry.dump();
        std::fflush(stdout);
        std::string out;
        out.reserve(static_cast<size_t>(wcnf.orig_vars) + 256ULL);
        if (stats_line && stats_line[0]) {
            out.append(stats_line);
            out.push_back('\n');
        }
        out.append("s OPTIMUM FOUND\nv ");
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            out.push_back((v < static_cast<int>(best_model.size()) && best_model[v] == 1) ? '1' : '0');
        }
        out.push_back('\n');
        write_all_stdout(out.data(), out.size());
        std::_Exit(EXIT_OPTIMUM);
    }
};

// Exact Monotonic Binary Adder Tree (overflow-checked I9, ungated in primal_solver I6)
struct WeightedAdder {
    std::vector<int> out_bits;
    __uint128_t max_sum = 0;
    bool built = false;

    static size_t estimate_clauses(const std::vector<std::pair<__uint128_t, int>>& wlits,
                                   bool& fits_63bit) {
        __uint128_t total_w = 0;
        size_t total_bits = 0;
        fits_63bit = true;
        for (const auto& [w, lit] : wlits) {
            (void)lit;
            total_w += w;
            total_bits += static_cast<size_t>(std::popcount(static_cast<uint64_t>(w))) +
                          static_cast<size_t>(std::popcount(static_cast<uint64_t>(w >> 64)));
            if (total_w >= (static_cast<__uint128_t>(1) << 63)) {
                fits_63bit = false;
                return std::numeric_limits<size_t>::max();
            }
        }
        return total_bits * 4ULL;  // ~3.5-4 clauses per input bit
    }

    template <typename WType>
    void build(CaDiCaL::Solver& solver, int& next_var,
               const std::vector<std::pair<WType, int>>& wlits) {
        if (built) return;
        built = true;
        max_sum = 0;
        std::vector<std::vector<int>> buckets;
        for (const auto& [w, lit] : wlits) {
            __uint128_t rem = static_cast<__uint128_t>(w);
            max_sum += rem;
            int bit = 0;
            while (rem) {
                if ((rem & 1) != 0) {
                    if (static_cast<size_t>(bit) >= buckets.size()) buckets.resize(bit + 1);
                    buckets[bit].push_back(lit);
                }
                rem >>= 1;
                ++bit;
            }
        }
        auto add3 = [&](int a, int b2, int d) {
            solver.add(a); solver.add(b2); solver.add(d); solver.add(0);
        };
        auto add4 = [&](int a, int b2, int d, int e) {
            solver.add(a); solver.add(b2); solver.add(d); solver.add(e); solver.add(0);
        };
        for (size_t b = 0; b < buckets.size(); ++b) {
            size_t head = 0;
            while (buckets[b].size() - head >= 2) {
                if (buckets[b].size() - head >= 3) {
                    int x = buckets[b][head++];
                    int y = buckets[b][head++];
                    int z = buckets[b][head++];
                    int s = next_var++;
                    int c = next_var++;
                    add3(-x, c, s);
                    add3(-y, c, s);
                    add3(-z, c, s);
                    add3(-x, -y, c);
                    add3(-x, -z, c);
                    add3(-y, -z, c);
                    add4(-x, -y, -z, s);
                    buckets[b].push_back(s);
                    if (b + 1 >= buckets.size()) buckets.resize(b + 2);
                    buckets[b + 1].push_back(c);
                } else {
                    int x = buckets[b][head++];
                    int y = buckets[b][head++];
                    int s = next_var++;
                    int c = next_var++;
                    add3(-x, c, s);
                    add3(-y, c, s);
                    add3(-x, -y, c);
                    buckets[b].push_back(s);
                    if (b + 1 >= buckets.size()) buckets.resize(b + 2);
                    buckets[b + 1].push_back(c);
                }
            }
            out_bits.push_back((head < buckets[b].size()) ? buckets[b][head] : 0);
        }
    }

    void add_leq(CaDiCaL::Solver& solver, int act_lit, uint64_t K) const {
        if (out_bits.empty()) return;
        if (out_bits.size() < 64 && (K >> out_bits.size()) != 0) return;
        std::vector<int> higher_ones;
        higher_ones.reserve(64);
        for (int i = static_cast<int>(out_bits.size()) - 1; i >= 0; --i) {
            bool k_bit = (i < 64) ? (((K >> i) & 1ULL) != 0) : false;
            int bi = out_bits[i];
            if (k_bit) {
                if (bi == 0) break;
                higher_ones.push_back(bi);
            } else if (bi != 0) {
                if (act_lit != 0) solver.add(-act_lit);
                solver.add(-bi);
                for (int hj : higher_ones) solver.add(-hj);
                solver.add(0);
            }
        }
    }
};

// Persistent Stateful Flat-CSR NuWeighting + Max-Bandit Class UCB + Elite Pool + Near-Feasible Handoff
using glassmax_v3::NuWLSEngine;

// 64-bit Bitboard BnB (hard == 0, vars <= 64)
static void solve_bitboard_bnb(const WCNF& wcnf, Coordinator& coord) {
    int n = wcnf.orig_vars;
    uint64_t all_vars = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);

    struct BitClause { uint64_t pos, neg, w; };
    std::vector<BitClause> clauses;
    const size_t ns = wcnf.num_soft();
    clauses.reserve(ns);
    std::vector<uint64_t> var_weight(n, 0), pos_w(n, 0), neg_w(n, 0);

    for (size_t i = 0; i < ns; ++i) {
        const uint64_t sw = wcnf.soft_weights[i];
        uint64_t pm = 0, nm = 0;
        for (uint64_t idx = wcnf.soft_offsets[i]; idx < wcnf.soft_offsets[i + 1]; ++idx) {
            int l = wcnf.soft_lits[idx];
            int b = std::abs(l) - 1;
            if (l > 0) { pm |= (1ULL << b); pos_w[b] += sw; }
            else { nm |= (1ULL << b); neg_w[b] += sw; }
            var_weight[b] += sw;
        }
        clauses.push_back({pm, nm, sw});
    }
    std::sort(clauses.begin(), clauses.end(),
              [](const BitClause& a, const BitClause& b) { return a.w > b.w; });

    uint64_t nodes = 0;
    bool aborted = false;
    auto dfs = [&](auto& self, uint64_t fixed, uint64_t assign) -> void {
        if (aborted) return;
        if ((++nodes & 4095ULL) == 0 && should_stop()) { aborted = true; return; }
        __uint128_t base = wcnf.base_cost;
        __uint128_t cur_cost = base;
        __uint128_t req_pos[64] = {}, req_neg[64] = {};

        while (true) {
            bool changed = false;
            cur_cost = base;
            for (int b = 0; b < n; ++b) { req_pos[b] = 0; req_neg[b] = 0; }
            uint64_t unfixed = (~fixed) & all_vars;
            for (const auto& c : clauses) {
                uint64_t sat = ((c.pos & assign) | (c.neg & ~assign)) & fixed;
                if (sat != 0) continue;
                uint64_t rem = (c.pos | c.neg) & unfixed;
                if (rem == 0) {
                    cur_cost += static_cast<__uint128_t>(c.w);
                    if (coord.has_model && cur_cost >= coord.ub) return;
                } else if ((rem & (rem - 1)) == 0) {
                    int b = std::countr_zero(rem);
                    if ((c.pos & rem) != 0) req_pos[b] += static_cast<__uint128_t>(c.w);
                    else req_neg[b] += static_cast<__uint128_t>(c.w);
                }
            }
            __uint128_t unit_lb = 0;
            uint64_t u = unfixed;
            while (u) {
                int b = std::countr_zero(u); u &= (u - 1);
                __uint128_t rp = req_pos[b], rn = req_neg[b], m = std::min(rp, rn);
                unit_lb += m;
                if (coord.has_model && cur_cost + unit_lb >= coord.ub) return;
                uint64_t bit = 1ULL << b;
                bool f0 = (coord.has_model && cur_cost + rp >= coord.ub);
                bool f1 = (coord.has_model && cur_cost + rn >= coord.ub);
                if (f0 && f1) return;
                if (f0) { fixed |= bit; assign |= bit; changed = true; }
                else if (f1) { fixed |= bit; assign &= ~bit; changed = true; }
            }
            if (!changed) break;
        }

        uint64_t unfixed = (~fixed) & all_vars;
        if (unfixed == 0) {
            if (!coord.has_model || cur_cost < coord.ub) {
                std::vector<int8_t> m(static_cast<size_t>(n) + 1, 0);
                for (int b = 0; b < n; ++b) m[b + 1] = ((assign >> b) & 1ULL) ? 1 : 0;
                coord.try_model(std::move(m));
            }
            return;
        }

        __uint128_t lb = cur_cost, rem_pos[64] = {}, rem_neg[64] = {};
        uint64_t u = unfixed;
        while (u) {
            int b = std::countr_zero(u); u &= (u - 1);
            __uint128_t m = std::min(req_pos[b], req_neg[b]);
            lb += m; rem_pos[b] = req_pos[b] - m; rem_neg[b] = req_neg[b] - m;
        }
        if (coord.has_model && lb >= coord.ub) return;

        for (const auto& c : clauses) {
            uint64_t sat = ((c.pos & assign) | (c.neg & ~assign)) & fixed;
            if (sat != 0) continue;
            uint64_t rem = (c.pos | c.neg) & unfixed;
            if (std::popcount(rem) == 2) {
                int b1 = std::countr_zero(rem), b2 = std::countr_zero(rem & (rem - 1));
                __uint128_t& c1 = ((c.pos >> b1) & 1ULL) ? rem_neg[b1] : rem_pos[b1];
                __uint128_t& c2 = ((c.pos >> b2) & 1ULL) ? rem_neg[b2] : rem_pos[b2];
                __uint128_t d = std::min({static_cast<__uint128_t>(c.w), c1, c2});
                if (d > 0) { c1 -= d; c2 -= d; lb += d; if (coord.has_model && lb >= coord.ub) return; }
            }
        }

        int best_b = -1; __uint128_t best_score = 0; u = unfixed;
        while (u) {
            int b = std::countr_zero(u); u &= (u - 1);
            __uint128_t sc = (req_pos[b] + req_neg[b]) * 8ULL + static_cast<__uint128_t>(var_weight[b]) + 1ULL;
            if (sc > best_score) { best_score = sc; best_b = b; }
        }
        uint64_t bit = 1ULL << best_b;
        bool pref_one = (req_pos[best_b] > req_neg[best_b]) ||
                        (req_pos[best_b] == req_neg[best_b] && pos_w[best_b] >= neg_w[best_b]);
        if (pref_one) { self(self, fixed | bit, assign | bit); self(self, fixed | bit, assign & ~bit); }
        else { self(self, fixed | bit, assign & ~bit); self(self, fixed | bit, assign | bit); }
    };

    dfs(dfs, 0ULL, 0ULL);
    if (aborted || should_stop()) coord.emit_anytime_and_exit();
    char buf[128];
    std::snprintf(buf, sizeof(buf), "c stats mode=bitboard_bnb nodes=%llu", static_cast<unsigned long long>(nodes));
    coord.claim_optimum("bitboard_bnb", true, buf);
}

static constexpr char solver_version[] = "GlassMax";

static bool parse_seconds(const char* arg, double& out) {
    char* endptr = nullptr;
    const double v = std::strtod(arg, &endptr);
    if (endptr == arg || *endptr != '\0' || !std::isfinite(v) || v <= 0.0) return false;
    out = v;
    return true;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        std::puts(solver_version);
        return 0;
    }
    auto t_start = std::chrono::steady_clock::now();
    g_telemetry.origin = g_telemetry.phase_start = t_start;
    std::string wcnf_path;
    bool use_min = true;
    bool use_amo = true;
    bool use_exhaust = true;
    bool use_beaver = true;
    bool force_lsu = false;
    bool nuwls_incumbent_first = false;
    bool snapshot_deadline = true;
    bool w_init_r0_wall = false;
    bool simplify_first = false;
    bool allow_reduced = true;
    double lead_share = 0.0, walk_persistence = 0.0;
    bool walk_growth = false;
    bool allow_step = true;       // --no-step
    bool force_step = false;      // --test-step: no local search before it, so it has more to do
    bool step_weighted = true;    // --no-step-weighted
    bool step_sums = true;        // --no-step-sums: on weighted formulas, count in two digits instead of one output per sum
    bool step_hold = true;        // --no-step-hold: on weighted formulas, do not keep the counter at the last solution's values
    bool step_switch = false;     // --step-switch: change that each time it gets stuck
    int step_renew = 2;           // --step-renew N: after N turns without success, start again with the other counter (0: never)
    bool step_race = true;        // --no-step-race: on weighted formulas, one long first turn for it
    double step_opening = 0.3;    // --step-opening X: largest share of the time that is left for its first turn.
    double step_patience = 1.0;   // --step-patience: how much longer its turns go on without success
    bool reuse_trail = false;
    uint64_t replay_sprint = 0;
    bool force_native_prop = false;
    bool force_dual_split = false;
    bool force_tight_bound = false;
    bool force_switch_proof = false;
    bool force_huge = false;
    bool force_count_bound = false;
    bool force_goals = false;
    bool allow_flips = true;
    bool allow_swaps = true;
    bool unit_swaps = false;
    bool compact_vars = true;
    bool force_bound_prover = false;
    bool force_bnb = false;
    bool force_v3_cblsu = false;
    bool force_v3_bmo_w = false;
    bool exact_track = false;
    bool trace = false;
    double time_limit_sec = 0.0;
    double external_timeout_sec = 0.0;  // Second positional argument: <instance> <timeout>

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-min") == 0) use_min = false;
        else if (std::strcmp(argv[i], "--no-amo") == 0) use_amo = false;
        else if (std::strcmp(argv[i], "--no-exhaust") == 0) use_exhaust = false;
        else if (std::strcmp(argv[i], "--no-beaver") == 0) use_beaver = false;
        else if (std::strcmp(argv[i], "--test-lsu") == 0) force_lsu = true;
        else if (std::strcmp(argv[i], "--test-native-prop") == 0) force_native_prop = true;
        else if (std::strcmp(argv[i], "--test-dual-split") == 0) force_dual_split = true;
        else if (std::strcmp(argv[i], "--test-tight-bound") == 0) force_tight_bound = true;
        else if (std::strcmp(argv[i], "--test-bound-prover") == 0) force_bound_prover = true;
        else if (std::strcmp(argv[i], "--test-huge") == 0) force_huge = true;
        else if (std::strcmp(argv[i], "--test-count-bound") == 0) force_count_bound = true;
        else if (std::strcmp(argv[i], "--test-goals") == 0) force_goals = true;
        else if (std::strcmp(argv[i], "--no-flips") == 0) allow_flips = false;
        else if (std::strcmp(argv[i], "--no-swaps") == 0) allow_swaps = false;
        else if (std::strcmp(argv[i], "--unit-swaps") == 0) unit_swaps = true;
        else if (std::strcmp(argv[i], "--no-compact") == 0) compact_vars = false;
        else if (std::strcmp(argv[i], "--test-switch-proof") == 0) force_switch_proof = true;
        else if (std::strcmp(argv[i], "--test-bnb") == 0) force_bnb = true;
        else if (std::strcmp(argv[i], "--test-v3-cblsu") == 0) force_v3_cblsu = true;
        else if (std::strcmp(argv[i], "--test-v3-bmo-w") == 0) force_v3_bmo_w = true;
        else if (std::strcmp(argv[i], "--strict") == 0) g_strict_mode = true;
        else if (std::strcmp(argv[i], "--test-inject-overshoot") == 0) g_test_inject_overshoot = true;
        else if (std::strcmp(argv[i], "--test-abort-stage") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --test-abort-stage\n");
                return 1;
            }
            const char* stg = argv[++i];
            if (std::strcmp(stg, "parse") == 0) g_test_abort_stage = TestAbortStage::PARSE;
            else if (std::strcmp(stg, "after-first-o") == 0) g_test_abort_stage = TestAbortStage::AFTER_FIRST_O;
            else if (std::strcmp(stg, "mid-publish") == 0) g_test_abort_stage = TestAbortStage::MID_PUBLISH;
            else if (std::strcmp(stg, "in-solve") == 0) g_test_abort_stage = TestAbortStage::IN_SOLVE;
            else if (std::strcmp(stg, "hang-in-solve") == 0) g_test_abort_stage = TestAbortStage::HANG_IN_SOLVE;
            else if (std::strcmp(stg, "hang-after-arm") == 0) g_test_abort_stage = TestAbortStage::HANG_AFTER_ARM;
            else {
                std::fprintf(stderr, "Invalid --test-abort-stage: %s\n", stg);
                return 1;
            }
        }
        else if (std::strcmp(argv[i], "--time-limit") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --time-limit\n");
                return 1;
            }
            const char* arg = argv[++i];
            if (!parse_seconds(arg, time_limit_sec)) {
                std::fprintf(stderr, "Invalid --time-limit value: %s\n", arg);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--track") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --track\n");
                return 1;
            }
            const char* tr = argv[++i];
            if (std::strcmp(tr, "exact") == 0) exact_track = true;
            else if (std::strcmp(tr, "anytime") == 0) exact_track = false;
            else {
                std::fprintf(stderr, "Invalid --track value: %s (expected anytime or exact)\n", tr);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if (std::strcmp(argv[i], "--trace-search") == 0) trace_search = g_telemetry.enabled = true;
        else if (std::strcmp(argv[i], "--telemetry") == 0) g_telemetry.enabled = true;
        else if (std::strcmp(argv[i], "--replay-sprint") == 0) {
            if (++i >= argc) return 1;
            const char* end = argv[i] + std::strlen(argv[i]);
            auto parsed = std::from_chars(argv[i], end, replay_sprint);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !replay_sprint) {
                std::fprintf(stderr, "Expected a positive flip count for --replay-sprint\n");
                return 1;
            }
        }
        else if (std::strcmp(argv[i], "--nuwls-incumbent-first") == 0) nuwls_incumbent_first = true;
        else if (std::strcmp(argv[i], "--no-snapshot-deadline") == 0) snapshot_deadline = false;
        else if (std::strcmp(argv[i], "--w-init-r0-wall") == 0) w_init_r0_wall = true;
        else if (std::strcmp(argv[i], "--simplify") == 0) simplify_first = true;
        else if (std::strcmp(argv[i], "--reuse-trail") == 0) reuse_trail = true;
        else if (std::strcmp(argv[i], "--no-reduced") == 0) allow_reduced = false;
        else if (std::strcmp(argv[i], "--walk-persistence") == 0 && i + 1 < argc) walk_persistence = std::clamp(std::atof(argv[++i]), 0.0, 100.0);
        else if (std::strcmp(argv[i], "--walk-growth") == 0) walk_growth = true;
        else if (std::strcmp(argv[i], "--lead-share") == 0 && i + 1 < argc) lead_share = std::clamp(std::atof(argv[++i]), 0.0, 0.9);
        else if (std::strcmp(argv[i], "--no-step") == 0) allow_step = false;
        else if (std::strcmp(argv[i], "--test-step") == 0) force_step = true;
        else if (std::strcmp(argv[i], "--no-step-weighted") == 0) step_weighted = false;
        else if (std::strcmp(argv[i], "--no-step-sums") == 0) step_sums = false;
        else if (std::strcmp(argv[i], "--no-step-hold") == 0) step_hold = false;
        else if (std::strcmp(argv[i], "--step-switch") == 0) step_switch = true;
        else if (std::strcmp(argv[i], "--step-renew") == 0 && i + 1 < argc) step_renew = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-step-race") == 0) step_race = false;
        else if (std::strcmp(argv[i], "--step-opening") == 0 && i + 1 < argc) step_opening = std::clamp(std::atof(argv[++i]), 0.0, 1.0);
        else if (std::strcmp(argv[i], "--step-patience") == 0 && i + 1 < argc) step_patience = std::clamp(std::atof(argv[++i]), 0.1, 100.0);
        else if (argv[i][0] == '-') {
            std::fprintf(stderr, "Unknown CLI option: %s\n", argv[i]);
            return 1;
        } else {
            if (wcnf_path.empty()) {
                wcnf_path = argv[i];
            } else if (external_timeout_sec > 0.0 || !parse_seconds(argv[i], external_timeout_sec)) {
                std::fprintf(stderr, "Expected <instance> [timeout in seconds], got extra argument: %s\n", argv[i]);
                return 1;
            }
        }
    }

    // Install MSE Anytime SIGTERM / SIGINT / SIGALRM handlers so verified incumbent v-line always flushes on timeout!
    {
        sigemptyset(&g_stop_sigmask);
        sigaddset(&g_stop_sigmask, SIGTERM);
        sigaddset(&g_stop_sigmask, SIGINT);
        sigaddset(&g_stop_sigmask, SIGALRM);
        g_stop_sigmask_init = true;

        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_handler = handle_stop_signal;
        sa.sa_mask = g_stop_sigmask;
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT, &sa, nullptr);

        struct sigaction sa_alrm;
        std::memset(&sa_alrm, 0, sizeof(sa_alrm));
        sa_alrm.sa_handler = handle_alarm_signal;
        sa_alrm.sa_mask = g_stop_sigmask;
        sa_alrm.sa_flags = SA_RESETHAND;
        sigaction(SIGALRM, &sa_alrm, nullptr);
        install_failure_handlers();
    }
    // The evaluation passes its own limit. Stop half a second earlier to leave room
    // for the final output. An explicit --time-limit is used exactly as given.
    if (time_limit_sec <= 0.0 && external_timeout_sec > 0.0) {
        time_limit_sec = std::max(external_timeout_sec - 0.5, 0.5 * external_timeout_sec);
    }
    if (time_limit_sec > 0.0) {
        g_has_global_deadline = true;
        g_global_deadline = t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                          std::chrono::duration<double>(time_limit_sec));
    }

    if (wcnf_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--no-min] [--no-amo] [--no-exhaust] [--no-beaver] [--test-lsu] [--test-native-prop] [--test-dual-split] [--trace] <instance.wcnf> [timeout]\n", argv[0]);
        return 1;
    }

    WCNF wcnf;
    try {
        wcnf = parse_wcnf(wcnf_path, should_stop);
        if (g_test_abort_stage == TestAbortStage::PARSE &&
            !g_test_abort_fired.exchange(1, std::memory_order_acq_rel)) {
            std::raise(SIGTERM);
        }
    } catch (const glassmax::ParseStoppedException&) {
        emit_unknown_and_exit();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Input error: %s\n", ex.what());
        return 1;
    }
    g_telemetry.t_parse = elapsed_sec(t_start);
    if (should_stop()) {
        emit_unknown_and_exit();
    }
    // Check before simplification and GCD scaling can erase weight differences.
    // A smaller formula speeds up every later SAT call, and proofs need many of them.
    if (exact_track) simplify_first = true;
    std::unique_ptr<WCNF> audit_owner;
    if (g_strict_mode) audit_owner = std::make_unique<WCNF>(wcnf);
    // Files without hard clauses often hide them as very heavy soft clauses.
    if (exact_track || wcnf.num_hard() == 0) {
        const auto t_heavy = std::chrono::steady_clock::now();
        WallClockTerminator term(g_has_global_deadline ? 0.10 * seconds_to_deadline() : 60.0);
        const size_t moved = glassmax_v3::promote_heavy_softs(wcnf, term);
        if (moved > 0 && g_telemetry.enabled) {
            std::fprintf(stderr, "c heavy softs made hard=%zu seconds=%.3f\n", moved, elapsed_sec(t_heavy));
        }
        if (should_stop()) emit_unknown_and_exit();
    }
    const bool timed_uw = g_has_global_deadline && nuwls_incumbent_first && !exact_track &&
        !replay_sprint && !force_lsu && !force_native_prop && !force_dual_split &&
        !force_bnb && !force_v3_cblsu && !force_v3_bmo_w;
    const bool timed_w = g_has_global_deadline && !nuwls_incumbent_first && !exact_track &&
        !replay_sprint && !force_lsu && !force_native_prop && !force_dual_split &&
        !force_bnb && !force_v3_cblsu && !force_v3_bmo_w;
    // Check original non-empty positive soft clauses before preprocessing,
    // duplicate aggregation, or GCD scaling. Avoid scanning when flags are off.
    const bool original_weighted =
        (w_init_r0_wall || g_telemetry.enabled) &&
        timed_w && wcnf.num_hard() && wcnf.num_soft() &&
        std::any_of(wcnf.soft_weights.begin(), wcnf.soft_weights.end(),
                    [](uint64_t weight) { return weight != 1; });
    glassmax_v3::PrepStats prep_st;
    if (g_strict_mode || wcnf.hard_lits.size() <= 10000000ULL) {
        auto t_p0 = std::chrono::steady_clock::now();
        prep_st = glassmax_v3::preprocess_wcnf(wcnf, should_stop);
        g_telemetry.t_prep = elapsed_sec(t_p0);
        auto shrink_ex = [](auto& vec) {
            if (vec.capacity() > vec.size() + (vec.size() >> 3) + 1024ULL) vec.shrink_to_fit();
        };
        shrink_ex(wcnf.hard_lits);
        shrink_ex(wcnf.hard_offsets);
        shrink_ex(wcnf.soft_lits);
        shrink_ex(wcnf.soft_offsets);
        shrink_ex(wcnf.soft_weights);
    }
    const size_t ns_total = wcnf.num_soft();
    std::printf("c %s | vars=%d hard=%zu soft=%zu base_cost=%s prep_up=%zu prep_sdrop=%zu prep_smerge=%zu parse=%.3fs rss=%zuM\n",
                solver_version, wcnf.orig_vars, wcnf.num_hard(), ns_total,
                glassmax::u128_to_str(wcnf.base_cost).c_str(),
                prep_st.units_propagated, prep_st.soft_sat_dropped, prep_st.soft_merged,
                elapsed_sec(t_start), glassmax::current_rss_mb());
    std::fflush(stdout);

    if (wcnf.unsat_hard) {
        emit_unsat_and_exit();
    }

    uint64_t w_gcd = 0;
    size_t unit_pos_soft = 0, unit_neg_soft = 0, non_unit_softs = 0;
    for (size_t i = 0; i < ns_total; ++i) {
        const uint64_t sw = wcnf.soft_weights[i];
        w_gcd = (w_gcd == 0) ? sw : std::gcd(w_gcd, sw);
        const uint64_t sbeg = wcnf.soft_offsets[i], send = wcnf.soft_offsets[i + 1];
        if (send - sbeg == 1) {
            if (wcnf.soft_lits[sbeg] > 0) ++unit_pos_soft; else ++unit_neg_soft;
        } else {
            ++non_unit_softs;
        }
    }
    if (w_gcd == 0) w_gcd = 1;

    Coordinator coord(wcnf, w_gcd);
    // Some steps on large formulas go for seconds without looking at the clock. With a
    // solution in hand, a timer ends every timed run at its limit.
    coord.arm_on_first_model = snapshot_deadline && (timed_uw || timed_w) && ns_total;
    if (g_telemetry.enabled) {
        std::fprintf(stderr, "c w_scope original_weighted=%d snapshot_opt=%d init_r0_opt=%d arm_on_first_model=%d\n",
                     original_weighted ? 1 : 0,
                     snapshot_deadline ? 1 : 0,
                     w_init_r0_wall ? 1 : 0,
                     coord.arm_on_first_model ? 1 : 0);
    }
    if (g_strict_mode && audit_owner) {
        coord.audit_wcnf = audit_owner.get();
    }
    NuWLSEngine nuwls(wcnf, w_gcd, should_stop);
    coord.local = &nuwls;
    // Without hard clauses the timed tracks have a search of their own for small formulas.
    // It keeps most of the time for as long as it holds the best solution.
    glassmax_v3::SoftOnlySearch soft_search(20270801ULL);
    bool soft_search_leads = false;
    double soft_search_seconds = 0.0;
    auto run_soft_search = [&](double seconds) -> uint64_t {
        ScopedVerifyCaller vc(TelemetryStats::VC_NUWLS);
        const auto start = std::chrono::steady_clock::now();
        const bool had_model = coord.has_model;
        const __uint128_t before = coord.ub;
        const uint64_t flips = soft_search.run(coord, seconds, [&]() { return should_stop(); });
        if (coord.has_model && (!had_model || coord.ub < before)) soft_search_leads = true;
        soft_search_seconds += elapsed_sec(start);
        if (trace) std::fprintf(stderr, "[t=%.3f] soft search flips=%llu rounds=%llu ub=%s\n", elapsed_sec(t_start),
                                static_cast<unsigned long long>(flips), static_cast<unsigned long long>(soft_search.rounds()),
                                glassmax::u128_to_str(coord.ub).c_str());
        return flips;
    };
    __uint128_t soft_search_ub = 0;
    auto soft_search_turns = [&]() {
        if (!soft_search.ready()) return;
        if (coord.ub < soft_search_ub) soft_search_leads = false;  // Another search found something better.
        while (soft_search_seconds < (soft_search_leads ? 0.80 : 0.15) * elapsed_sec(t_start) &&
               !should_stop() && !coord.optimal_by_bounds()) {
            run_soft_search(g_has_global_deadline ? std::clamp(0.05 * seconds_to_deadline(), 0.2, 10.0) : 3.0);
        }
        soft_search_ub = coord.ub;
    };
    // Local search on the simplified formula. It takes the place of the search above on timed
    // tracks as soon as there is a first solution.
    glassmax_v3::ReducedSearch reduced(20270802ULL);
    reduced.settings.persistence = walk_persistence;
    reduced.settings.growing_patience = walk_growth;
    std::unique_ptr<CaDiCaL::Solver> reducer;  // simplifies for local search alone
    std::function<bool(int, const std::vector<int8_t>&)> penalty_avoided;
    // The other local search helps where this one finds nothing. On weighted formulas it costs
    // more than it brings at first, unless this one is too slow for the formula to get anywhere.
    // It joins there after a minute, once this one has stopped finding better solutions.
    bool both_engines = false;
    double reduced_visit_seconds = 0.0;
    __uint128_t reduced_mark = ~static_cast<__uint128_t>(0);  // the last better cost it found
    auto run_reduced = [&](const char* why, double seconds, double quiet, uint64_t moves) -> uint64_t {
        ScopedVerifyCaller vc(TelemetryStats::VC_NUWLS);
        const auto start = std::chrono::steady_clock::now();
        const auto before = coord.ub;
        const uint64_t done = reduced.run(coord, seconds, quiet, moves, penalty_avoided, [&]() { return should_stop(); });
        const double spent = elapsed_sec(start);
        if (coord.ub < before) reduced_mark = coord.ub;
        if (trace) std::fprintf(stderr, "[t=%.3f] reduced %s: %.2fs moves=%llu rounds=%llu rejected=%llu ub=%s\n", elapsed_sec(t_start), why, spent,
                                static_cast<unsigned long long>(done), static_cast<unsigned long long>(reduced.rounds()),
                                static_cast<unsigned long long>(reduced.rejected()), glassmax::u128_to_str(coord.ub).c_str());
        return done;
    };
    auto local_search = [&](uint64_t max_flips, double max_seconds, bool polish, auto... rest) -> uint64_t {
        const bool other_engine = both_engines && !polish && max_flips > 500000ULL;
        if (reduced.ready() && !other_engine) {
            // After every better solution of the SAT search there is a short visit. Setting up
            // a large formula each time would cost more than it brings.
            const bool visit = polish || max_flips <= 500000ULL;
            if (visit && (reduced_visit_seconds > 0.04 * elapsed_sec(t_start) ||
                          max_flips * 2 < static_cast<uint64_t>(reduced.num_vars()))) return 0;
            const auto start = std::chrono::steady_clock::now();
            const uint64_t moves = run_reduced(visit ? "visit" : "turn", std::min(max_seconds, 1.0), 1.0, max_flips);
            if (visit) reduced_visit_seconds += elapsed_sec(start);
            return moves;
        }
        if (trace_search) {
            ++coord.search_call;
            coord.trace("begin");
        }
        ScopedVerifyCaller vc(TelemetryStats::VC_NUWLS);
        const int prev_open = g_telemetry.open_action_idx;
        int my_idx = -1;
        uint64_t acc0 = g_telemetry.verify_imp;
        if (g_telemetry.enabled && g_telemetry.action_count < TelemetryStats::kMaxActions) {
            my_idx = static_cast<int>(g_telemetry.action_count++);
            auto& ar = g_telemetry.actions[my_idx];
            ar.kind = "nuwls";
            ar.parent = prev_open;
            ar.t_enter = elapsed_sec(g_telemetry.origin);
            ar.ub_start_valid = coord.has_model;
            ar.ub_start_hi = coord.ub > std::numeric_limits<uint64_t>::max();
            ar.ub_start_lo = static_cast<uint64_t>(coord.ub);
            ar.lb_scope = coord.oll_lb_valid ? "oll+dual" : "dual";
            ar.closed = false;
            g_telemetry.open_action_idx = my_idx;
        }
        auto flips = nuwls.search(coord, max_flips, max_seconds, polish, rest...);
        if (g_telemetry.enabled) {
            g_telemetry.nuwls_pending_disagree = nuwls.pending_restart_disagree;
            g_telemetry.nuwls_pending_from_polish = nuwls.pending_disagree_from_polish;
            if (my_idx >= 0) {
                auto& ar = g_telemetry.actions[my_idx];
                ar.t_exit = elapsed_sec(g_telemetry.origin);
                ar.ub_end_valid = coord.has_model;
                ar.ub_end_hi = coord.ub > std::numeric_limits<uint64_t>::max();
                ar.ub_end_lo = static_cast<uint64_t>(coord.ub);
                ar.accepted = g_telemetry.verify_imp - acc0;
                ar.moves = nuwls.last_call_moves;
                ar.sync_flips = nuwls.last_call_syncs;
                ar.reason = nuwls.exit_reason;
                ar.closed = true;
                g_telemetry.open_action_idx = prev_open;
            }
        }
        coord.trace("end");
        return flips;
    };
    if (g_telemetry.enabled) nuwls.diversification_stats = &g_telemetry.diversification;

    // 1. Pure MaxSAT (hard == 0): Persistent NuWLS seed + 64-bit Bitboard BnB
    if (wcnf.num_hard() == 0 && !force_lsu && !force_native_prop && !force_dual_split) {
        if (!force_bnb) {
            if (wcnf.orig_vars > 64) {
                glassmax_v3::OrderPropagation order(wcnf);
                for (const auto& [ascending, phase] : {std::pair<bool, int8_t>{true, 0}, {true, 1}, {false, 0}}) {
                    if (should_stop()) break;
                    auto model = order.build(ascending, phase, [&]() { return should_stop(); });
                    if (model.empty()) break;
                    // Only a nearly satisfying start helps. Otherwise local search does
                    // better from its own starting point.
                    __uint128_t cost = 0, total = 0;
                    for (const auto& w : wcnf.soft_weights) total += static_cast<__uint128_t>(w);
                    if (!wcnf.eval_cost(model, cost) || (cost - wcnf.base_cost) > total / 20) continue;
                    const bool better = coord.try_model(std::move(model));
                    if (trace) std::fprintf(stderr, "[t=%.3f] order init ascending=%d phase=%d cost=%s better=%d ub=%s\n", elapsed_sec(t_start),
                                            ascending ? 1 : 0, phase, glassmax::u128_to_str(cost).c_str(), better ? 1 : 0, glassmax::u128_to_str(coord.ub).c_str());
                }
            }
            local_search(250000ULL, 0.30, false);
            if (!exact_track && !should_stop() && soft_search.build(wcnf)) {
                // Tiny formulas go on to a complete search that needs only a good start.
                run_soft_search(wcnf.orig_vars <= 64 ? 0.2 : g_has_global_deadline ? std::clamp(0.05 * seconds_to_deadline(), 0.5, 10.0) : 3.0);
            }
        }
        if (should_stop()) coord.emit_anytime_and_exit();
        if (wcnf.orig_vars <= 64) {
            if (!coord.optimal_by_bounds()) solve_bitboard_bnb(wcnf, coord);
            coord.claim_optimum("bitboard_bnb", true, nullptr);
        }
    }

    // Loading a huge formula into the SAT solver can take a third of a short time limit.
    // Local search needs only the clauses, so let it go first while it makes progress.
    const bool huge_formula = force_huge || wcnf.hard_lits.size() > kHugeLiterals;
    if (huge_formula && !exact_track && !force_lsu && !force_native_prop && !force_dual_split && nuwls.eligible() && !should_stop()) {
        const double left = g_has_global_deadline ? seconds_to_deadline() : 300.0;
        nuwls.open_with_softs = true;
        local_search(std::numeric_limits<uint64_t>::max(), 0.5 * left, false, std::min(15.0, 0.12 * left), std::min(6.0, 0.1 * left));
        if (trace) std::fprintf(stderr, "[t=%.3f] opening local search ub=%s reason=%s\n", elapsed_sec(t_start), coord.has_model ? glassmax::u128_to_str(coord.ub).c_str() : "-", nuwls.exit_reason);
        // Both may not fit into memory. Then local search keeps going while it finds
        // something, and makes room for the SAT solver afterwards.
        const size_t sat_mb = (wcnf.num_hard() * 64 + wcnf.hard_lits.size() * 16) >> 20;
        size_t total_mb = 0, avail_mb = 0;
        const size_t rss = glassmax::current_rss_mb();
        glassmax::system_ram_mb(total_mb, avail_mb, rss);
        if (force_huge || (total_mb > 0 && (rss + sat_mb > total_mb * kMemoryPercent / 100 || sat_mb + 512 > avail_mb))) {
            for (bool improved = coord.has_model; improved && !should_stop();) {
                const __uint128_t before = coord.ub;
                const double wait = std::min(20.0, 0.2 * (g_has_global_deadline ? seconds_to_deadline() : 100.0));
                local_search(std::numeric_limits<uint64_t>::max(), 1e6, false, wait, wait);
                improved = coord.ub < before;
            }
            if (!should_stop()) nuwls.release();
            if (trace) std::fprintf(stderr, "[t=%.3f] made room for the SAT solver: %zu MB of %zu\n", elapsed_sec(t_start), sat_mb, total_mb);
        }
        if (should_stop()) {
            if (coord.has_model) coord.emit_anytime_and_exit();
            emit_unknown_and_exit();
        }
    }

    // Scale-invariant formula properties (seed initial arm weights & effort bounds — no brittle walls!)
    const size_t nh = wcnf.num_hard();
    const double relax_overhead = static_cast<double>(non_unit_softs) / static_cast<double>(std::max(1, wcnf.orig_vars));
    const double size_scale = std::max(1.0, static_cast<double>(wcnf.hard_lits.size() + ns_total) / 250000.0);
    const bool use_neg_default_phase = (unit_neg_soft >= unit_pos_soft);

    // DUAL SOLVER (strictly bottom-up OLL + native effort-proportional inprocessing!)
    CaDiCaL::Solver dual_solver;
    coord.dual = &dual_solver;
    if (use_neg_default_phase) dual_solver.set("phase", 0);
    dual_solver.set("terminateint", 1);
    // Without hard clauses every query assumes almost all soft clauses. Keep the shared
    // part of the assumptions assigned between calls instead of redoing it each time.
    const bool soft_only = wcnf.num_hard() == 0 && non_unit_softs > 0;
    if (soft_only || reuse_trail) dual_solver.set("ilb", 1);
    CaDiCaL::GlassBox::configure_maxsat(dual_solver, false);
    g_active_solver.store(&dual_solver, std::memory_order_relaxed);
    struct ActiveSolverGuard {
        ~ActiveSolverGuard() { g_active_solver.store(nullptr, std::memory_order_relaxed); }
    } active_solver_guard;

    const auto t_hard_load = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
    int dual_next_var = wcnf.orig_vars + 1;
    for (size_t i = 0; i < nh; ++i) {
        if ((i & 8191U) == 0 && should_stop()) {
            if (coord.has_model) coord.emit_anytime_and_exit();  // local search may have been first
            emit_unknown_and_exit();
        }
        for (uint64_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
            dual_solver.add(wcnf.hard_lits[idx]);
        }
        dual_solver.add(0);
    }

    const auto t_soft_setup = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
    std::unordered_map<int, __uint128_t> active_w;
    const size_t max_active_keys = std::min<size_t>(ns_total, static_cast<size_t>(wcnf.orig_vars) * 2ULL + non_unit_softs);
    active_w.reserve(max_active_keys * 2ULL + 16ULL);
    std::vector<size_t> reif_soft_idx;
    reif_soft_idx.reserve(non_unit_softs);

    std::vector<int> file_order;  // penalties as the formula lists them
    file_order.reserve(ns_total);
    auto add_obj_lit = [&](int b, __uint128_t sw) {
        if (sw == 0) return;
        auto opp = active_w.find(-b);
        if (opp != active_w.end()) {
            __uint128_t cancel = std::min<__uint128_t>(sw, opp->second);
            coord.oll_lb_scaled += cancel;
            sw -= cancel;
            opp->second -= cancel;
            if (opp->second == 0) active_w.erase(opp);
        }
        if (sw > 0 && (active_w[b] += sw) == sw) file_order.push_back(b);
    };

    for (size_t i = 0; i < ns_total; ++i) {
        if ((i & 8191U) == 0 && should_stop()) {
            if (coord.has_model) coord.emit_anytime_and_exit();  // local search may have been first
            emit_unknown_and_exit();
        }
        const __uint128_t sw = static_cast<__uint128_t>(wcnf.soft_weights[i] / w_gcd);
        const uint64_t sbeg = wcnf.soft_offsets[i], send = wcnf.soft_offsets[i + 1];
        if (send - sbeg == 1) {
            int b = -wcnf.soft_lits[sbeg];
            add_obj_lit(b, sw);
        } else {
            int r = dual_next_var++;
            for (uint64_t idx = sbeg; idx < send; ++idx) dual_solver.add(wcnf.soft_lits[idx]);
            dual_solver.add(r);
            dual_solver.add(0);
            reif_soft_idx.push_back(i);
            add_obj_lit(r, sw);
        }
    }

    const int init_max_var = dual_next_var - 1;
    const __uint128_t init_lb_scaled = coord.oll_lb_scaled;
    coord.dual_orig_lb_scaled = init_lb_scaled;
    std::vector<std::pair<__uint128_t, int>> init_obj;
    std::unordered_map<int, __uint128_t> init_w_map;
    std::unordered_map<int, __uint128_t> orig_used_w;
    __uint128_t dual_lb_orig = init_lb_scaled;
    bool all_init_unit = true;

    init_obj.reserve(active_w.size());
    init_w_map.reserve(active_w.size() * 2 + 16);
    orig_used_w.reserve(active_w.size() * 2 + 16);
    for (const auto& kv : active_w) {
        init_obj.push_back({kv.second, kv.first});
        init_w_map[kv.first] = kv.second;
        if (kv.second != 1) all_init_unit = false;
    }
    std::sort(init_obj.begin(), init_obj.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });

    // Lightweight var -> init_obj incidence for relevance-neighbor Beaver & LNS (Rule 4!)
    const auto t_incidence = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
    std::vector<std::vector<int>> var_to_obj;
    const size_t est_v2o_mb = ((static_cast<size_t>(std::max(0, wcnf.orig_vars)) * 32ULL) >> 20) + 16ULL;
    if (use_beaver && wcnf.orig_vars > 0 && wcnf.orig_vars <= 500000 && init_obj.size() <= 150000 &&
        glassmax::rss_budget_ok(est_v2o_mb, 900)) {
        var_to_obj.resize(static_cast<size_t>(wcnf.orig_vars) + 1);
        for (const auto& [w, b] : init_obj) {
            if (std::abs(b) <= wcnf.orig_vars) {
                auto& vec = var_to_obj[std::abs(b)];
                if (vec.size() < 32) vec.push_back(b);
            } else if (b > wcnf.orig_vars) {
                size_t k = static_cast<size_t>(b - wcnf.orig_vars - 1);
                if (k < reif_soft_idx.size()) {
                    size_t sidx = reif_soft_idx[k];
                    for (uint64_t idx = wcnf.soft_offsets[sidx]; idx < wcnf.soft_offsets[sidx + 1]; ++idx) {
                        int v = std::abs(wcnf.soft_lits[idx]);
                        if (v > 0 && v <= wcnf.orig_vars && var_to_obj[v].size() < 32) {
                            var_to_obj[v].push_back(b);
                        }
                    }
                }
            }
        }
    }

    // Seed saved objective phases & top-weight VSIDS bias before INITSAT (read-only lookup_live_ilit!)
    const auto t_phase_setup = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
    {
        std::vector<int> obj_lits;
        obj_lits.reserve(init_obj.size());
        for (const auto& [w, b] : init_obj) obj_lits.push_back(b);
        CaDiCaL::GlassBox::set_saved_objective_phases(dual_solver, obj_lits);

        size_t lim = std::min<size_t>(30000, init_obj.size());
        std::vector<int> blits; blits.reserve(lim);
        std::vector<uint64_t> bwts; bwts.reserve(lim);
        const __uint128_t max_u64 = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < lim; ++i) {
            blits.push_back(init_obj[i].second);
            bwts.push_back((init_obj[i].first > max_u64) ? std::numeric_limits<uint64_t>::max()
                                                        : static_cast<uint64_t>(init_obj[i].first));
        }
        CaDiCaL::GlassBox::bias_objective_variables(dual_solver, blits, bwts);
    }

    auto extract_model_from = [&](CaDiCaL::Solver& s) -> std::vector<int8_t> {
        std::vector<int8_t> m(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        int svars = s.vars();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            if (v <= svars) m[v] = (s.val(v) > 0) ? 1 : 0;
        }
        return m;
    };

    auto lit_satisfied_in_model = [&](int b, const std::vector<int8_t>& m) -> bool {
        if (std::abs(b) <= wcnf.orig_vars) {
            int v = std::abs(b);
            return (b > 0) ? (m[v] == 0) : (m[v] == 1);
        }
        if (b <= wcnf.orig_vars) return false;
        size_t k = static_cast<size_t>(b - wcnf.orig_vars - 1);
        if (k >= reif_soft_idx.size()) return false;
        size_t sidx = reif_soft_idx[k];
        for (uint64_t idx = wcnf.soft_offsets[sidx]; idx < wcnf.soft_offsets[sidx + 1]; ++idx) {
            int lit = wcnf.soft_lits[idx];
            int v = std::abs(lit);
            if (v <= wcnf.orig_vars && ((lit > 0 && m[v] == 1) || (lit < 0 && m[v] == 0))) {
                return true;
            }
        }
        return false;
    };

    // 4. Stage 1: Conflict-Budgeted 4-Shot INITSAT (preserves our +5.0 first-model edge!)
    auto t_init0 = std::chrono::steady_clock::now();
    double first_model_work = 0.0;
    auto record_init_shot = [&](const char* name, int ph, int res, uint64_t c0, uint64_t p0,
                                std::chrono::steady_clock::time_point st0, bool got_m) {
        if (!g_telemetry.enabled || g_telemetry.init_shot_count >= TelemetryStats::kMaxInitShots) return;
        auto& sh = g_telemetry.init_shots[g_telemetry.init_shot_count++];
        sh.name = name;
        sh.phase = ph;
        sh.res = res;
        sh.confs = CaDiCaL::GlassBox::conflicts(dual_solver) - c0;
        sh.props = CaDiCaL::GlassBox::propagations(dual_solver) - p0;
        sh.dt = elapsed_sec(st0);
        sh.got_model = got_m;
        sh.cost = got_m ? coord.ub : 0;
    };
    // Without hard clauses any assignment is feasible, so the opening local search
    // always has a model. A SAT call that tries to satisfy all soft clauses at once
    // is still worth it: such formulas are often satisfiable up to a few clauses.
    if ((!coord.has_model && nh > 0) || soft_only) {
        ScopedVerifyCaller vc_init(TelemetryStats::VC_INITSAT);
        double w0 = solver_work_units(dual_solver);
        int init_res = 0;

        if (init_obj.size() <= 50000) {
            for (const auto& [w, b] : init_obj) dual_solver.phase(-b);
            WallClockTerminator term(2.00);
            dual_solver.connect_terminator(&term);
            dual_solver.limit("conflicts", 3000);
            const auto st0 = std::chrono::steady_clock::now();
            const uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
            const uint64_t p0 = CaDiCaL::GlassBox::propagations(dual_solver);
            init_res = dual_solver.solve();
            dual_solver.limit("conflicts", -1);
            dual_solver.disconnect_terminator();
            bool got_m = false;
            if (init_res == 10) {
                got_m = coord.try_model(extract_model_from(dual_solver));
            }
            record_init_shot("1A_forced", use_neg_default_phase ? 0 : 1, init_res, c0, p0, st0, got_m);
            for (const auto& [w, b] : init_obj) dual_solver.unphase(b);
        }

        if (init_res == 0) {
            std::vector<int> obj_lits; obj_lits.reserve(std::min<size_t>(50000, init_obj.size()));
            for (size_t i = 0; i < std::min<size_t>(50000, init_obj.size()); ++i) obj_lits.push_back(init_obj[i].second);
            CaDiCaL::GlassBox::set_saved_objective_phases(dual_solver, obj_lits);
            WallClockTerminator term(3.00);
            dual_solver.connect_terminator(&term);
            dual_solver.limit("conflicts", 16000);
            const auto st0 = std::chrono::steady_clock::now();
            const uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
            const uint64_t p0 = CaDiCaL::GlassBox::propagations(dual_solver);
            init_res = dual_solver.solve();
            dual_solver.limit("conflicts", -1);
            dual_solver.disconnect_terminator();
            record_init_shot("1B_saved", use_neg_default_phase ? 0 : 1, init_res, c0, p0, st0, false);
        }

        if (init_res == 0 && use_neg_default_phase) {
            CaDiCaL::GlassBox::set_phase_option(dual_solver, 1);
            WallClockTerminator term(2.00);
            dual_solver.connect_terminator(&term);
            dual_solver.limit("conflicts", 2000);
            const auto st0 = std::chrono::steady_clock::now();
            const uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
            const uint64_t p0 = CaDiCaL::GlassBox::propagations(dual_solver);
            init_res = dual_solver.solve();
            dual_solver.limit("conflicts", -1);
            dual_solver.disconnect_terminator();
            record_init_shot("1C_pos", 1, init_res, c0, p0, st0, false);
        }

        // Shot 1D: Enable CaDiCaL's effort-proportional industrial simplification (bounded by formula size for fast SIGTERM response)
        if (init_res == 0) {
            bool allow_heavy_init = (nh <= 2500000ULL && wcnf.hard_lits.size() <= 10000000ULL && wcnf.orig_vars <= 800000);
            bool allow_elim = allow_heavy_init && (init_obj.size() <= 20000);
            if (allow_elim) {
                for (const auto& [w, b] : init_obj) dual_solver.freeze(std::abs(b));
            }
            CaDiCaL::GlassBox::set_search_inproc(dual_solver, true, allow_heavy_init, allow_elim, allow_heavy_init, allow_heavy_init);
            int slice_conf = 20000;
            static const char* k1DNames[5] = {"1D_r0", "1D_r1", "1D_r2", "1D_r3", "1D_r4"};
            for (int round = 0; init_res == 0; ++round) {
                int target_phase = (unit_neg_soft >= unit_pos_soft) ? (round % 2) : ((round + 1) % 2);
                CaDiCaL::GlassBox::set_phase_option(dual_solver, target_phase);
                if (should_stop()) break;
                const bool cap_r0 = (w_init_r0_wall && original_weighted && round == 0);
                SignalTerminator sig_t;
                WallClockTerminator r0_term(12.0);
                dual_solver.connect_terminator(cap_r0 ? static_cast<CaDiCaL::Terminator*>(&r0_term)
                                                      : static_cast<CaDiCaL::Terminator*>(&sig_t));
                const auto st0 = std::chrono::steady_clock::now();
                const uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
                const uint64_t p0 = CaDiCaL::GlassBox::propagations(dual_solver);
                if (round < 4) {
                    dual_solver.limit("conflicts", slice_conf);
                    init_res = dual_solver.solve();
                    dual_solver.limit("conflicts", -1);
                    if (g_telemetry.enabled && round == 0) {
                        std::fprintf(stderr, "c init_r0_cap active=%d res=%d dt=%.6f\n",
                                     cap_r0 ? 1 : 0, init_res,
                                     std::chrono::duration<double>(std::chrono::steady_clock::now() - st0).count());
                    }
                    record_init_shot(k1DNames[round], target_phase, init_res, c0, p0, st0, false);
                    slice_conf *= 2;
                } else {
                    init_res = dual_solver.solve();
                    dual_solver.disconnect_terminator();
                    record_init_shot(k1DNames[4], target_phase, init_res, c0, p0, st0, false);
                    break;
                }
                dual_solver.disconnect_terminator();
            }
            if (init_res == 10 && !coord.has_model) {
                const bool got_m = coord.try_model(extract_model_from(dual_solver));
                if (got_m && g_telemetry.enabled && g_telemetry.init_shot_count > 0) {
                    auto& last_sh = g_telemetry.init_shots[g_telemetry.init_shot_count - 1];
                    last_sh.got_model = true;
                    last_sh.cost = coord.ub;
                }
            }
            CaDiCaL::GlassBox::set_search_inproc(dual_solver, false, false, false, false, false);
        }

        first_model_work = std::max(1.0, solver_work_units(dual_solver) - w0);

        if (init_res == 20) {
            emit_unsat_and_exit();
        } else if (init_res == 10 && !coord.has_model) {
            const bool got_m = coord.try_model(extract_model_from(dual_solver));
            if (got_m && g_telemetry.enabled && g_telemetry.init_shot_count > 0) {
                auto& last_sh = g_telemetry.init_shots[g_telemetry.init_shot_count - 1];
                last_sh.got_model = true;
                last_sh.cost = coord.ub;
            }
        }
    } else if (!coord.has_model && nh == 0) {
        SignalTerminator sig_t;
        ScopedTerminator guard(dual_solver, &sig_t);
        if (dual_solver.solve() == 10) coord.try_model(extract_model_from(dual_solver));
    }

    if (should_stop()) coord.emit_anytime_and_exit();

    // Scale guard: prevent multi-second uninterrupted CaDiCaL inprobe passes on multi-million-clause formulas
    if (nh > 2500000ULL || wcnf.hard_lits.size() > 10000000ULL || wcnf.orig_vars > 800000) {
        CaDiCaL::GlassBox::disable_heavy_inproc(dual_solver);
    }
    g_telemetry.t_init_sat = elapsed_sec(t_init0);
    if (g_telemetry.enabled) {
        using Seconds = std::chrono::duration<double>;
        std::fprintf(stderr, "c startup hard=%.6f soft_setup=%.6f incidence=%.6f phases=%.6f init_sat=%.6f\n",
                     Seconds(t_soft_setup - t_hard_load).count(), Seconds(t_incidence - t_soft_setup).count(),
                     Seconds(t_phase_setup - t_incidence).count(), Seconds(t_init0 - t_phase_setup).count(),
                     g_telemetry.t_init_sat);
    }

    // Restore CaDiCaL post-INITSAT settings (keep walk=0; leave heavy inprobe passes untouched for nh <= 2.5M)
    CaDiCaL::GlassBox::set_search_inproc(dual_solver, false, false, false, false, false);

    // Shrink the formula once, before the long search. Variable elimination
    // removes most of a circuit-like encoding, and every later SAT call then
    // works on the smaller clause set. Objective literals are frozen because
    // encodings, assumptions and hardening keep referring to them. Eliminated
    // variables get their values back when a model is extended.
    if (simplify_first && coord.has_model && nh > 0 && !coord.optimal_by_bounds() && !should_stop()) {
        const auto t_simp = std::chrono::steady_clock::now();
        const double remaining = g_has_global_deadline
            ? std::chrono::duration<double>(g_global_deadline - t_simp).count()
            : 600.0;
        const int64_t clauses_before = dual_solver.irredundant();
        for (const auto& [w, b] : init_obj) {
            (void)w;
            dual_solver.freeze(std::abs(b));
        }
        // Local search does better with these clauses as they are.
        if (allow_reduced && !exact_track)
            for (size_t i : reif_soft_idx)
                for (uint64_t k = wcnf.soft_offsets[i]; k < wcnf.soft_offsets[i + 1]; ++k)
                    dual_solver.freeze(std::abs(wcnf.soft_lits[k]));
        int res = 0;
        {
            WallClockTerminator term(std::clamp(0.15 * remaining, 0.05, 60.0));
            ScopedTerminator guard(dual_solver, &term);
            CaDiCaL::GlassBox::set_search_inproc(dual_solver, false, false, true, true, true);
            res = dual_solver.simplify(2);
            CaDiCaL::GlassBox::set_search_inproc(dual_solver, false, false, false, false, false);
        }
        if (res == 20) {
            std::fprintf(stderr, "FATAL: simplification refuted a formula with a verified model!\n");
            std::exit(2);
        }
        if (g_telemetry.enabled) {
            std::fprintf(stderr, "c simplify seconds=%.3f clauses=%lld->%lld active=%d\n", elapsed_sec(t_simp),
                         static_cast<long long>(clauses_before),
                         static_cast<long long>(dual_solver.irredundant()), dual_solver.active());
        }
        if (should_stop()) coord.emit_anytime_and_exit();
    }
    // On the anytime tracks the main search did worse with renumbered variables. There, only the
    // copy for the searches around the best solution drops them, because it solves most often.
    if (compact_vars && exact_track) {
        const int before = dual_solver.active();
        const bool done = CaDiCaL::GlassBox::compact(dual_solver);
        if (trace) std::fprintf(stderr, "[t=%.3f] compact done=%d vars=%d active=%d\n", elapsed_sec(t_start), done, wcnf.orig_vars, before);
    }

    penalty_avoided = lit_satisfied_in_model;
    const double time_limit = g_has_global_deadline
        ? std::chrono::duration<double>(g_global_deadline - t_start).count() : 60.0;
    if (allow_reduced && !exact_track && !force_lsu && !force_native_prop && !force_dual_split && !force_v3_cblsu &&
        !force_v3_bmo_w && !replay_sprint && nh > 0 && !huge_formula && !init_obj.empty() && coord.has_model &&
        !coord.optimal_by_bounds() && !should_stop()) {
        const auto start = std::chrono::steady_clock::now();
        const double left = g_has_global_deadline ? seconds_to_deadline() : 60.0;
        CaDiCaL::Solver* source = &dual_solver;
        if (!simplify_first && glassmax::rss_budget_ok((nh * 64 + wcnf.hard_lits.size() * 16) >> 20)) {
            reducer = std::make_unique<CaDiCaL::Solver>();
            reducer->set("factor", 0);
            reducer->set("terminateint", 1);
            for (size_t i = 0; i < nh; ++i) {
                for (uint64_t k = wcnf.hard_offsets[i]; k < wcnf.hard_offsets[i + 1]; ++k) reducer->add(wcnf.hard_lits[k]);
                reducer->add(0);
            }
            for (size_t k = 0; k < reif_soft_idx.size(); ++k) {
                const size_t i = reif_soft_idx[k];
                const int b = wcnf.orig_vars + 1 + static_cast<int>(k);
                for (uint64_t j = wcnf.soft_offsets[i]; j < wcnf.soft_offsets[i + 1]; ++j) reducer->add(wcnf.soft_lits[j]);
                reducer->add(b);
                reducer->add(0);
                for (uint64_t j = wcnf.soft_offsets[i]; j < wcnf.soft_offsets[i + 1]; ++j) reducer->freeze(std::abs(wcnf.soft_lits[j]));
            }
            for (const auto& p : init_obj) reducer->freeze(std::abs(p.second));
            WallClockTerminator term(std::clamp(0.10 * left, 0.05, 30.0));
            ScopedTerminator guard(*reducer, &term);
            reducer->simplify(2);
            source = reducer.get();
        }
        const double simplified = elapsed_sec(start);
        if (glassmax::rss_budget_ok((nh * 40 + wcnf.hard_lits.size() * 12) >> 20))
            reduced.load(*source, init_obj, wcnf.orig_vars, 60000000, [&]() { return should_stop(); });
        if (!reduced.ready()) reducer.reset();
        if (trace || g_telemetry.enabled)
            std::fprintf(stderr, "[t=%.3f] reduced search ready=%d clauses=%zu->%zu vars=%d->%d simplify=%.2fs load=%.2fs\n",
                         elapsed_sec(t_start), reduced.ready(), nh, reduced.num_clauses(), wcnf.orig_vars, reduced.num_vars(),
                         simplified, elapsed_sec(start) - simplified);
        if (should_stop()) coord.emit_anytime_and_exit();
    }
    // Goes on as long as it finds better solutions, up to a share of the time that is left.
    const double reduced_unit = std::clamp(time_limit / 60.0, 0.3, 4.0);
    auto reduced_while_gaining = [&](const char* why, double share) {
        const auto start = std::chrono::steady_clock::now();
        const double most = share * (g_has_global_deadline ? seconds_to_deadline() : 60.0);
        double last = 0.0;
        for (double now = 0.0; now < most && (now - last < std::max(0.8 * reduced_unit, 0.35 * last) || (reduced.warming_up() && now < 0.4 * most)) &&
                               !should_stop() && reduced.ready() && !coord.optimal_by_bounds(); now = elapsed_sec(start)) {
            const auto before = coord.ub;
            if (!run_reduced(why, std::min(0.4 * reduced_unit, most - now), 1e9, ~0ULL)) break;  // nothing left to improve
            if (coord.ub < before) last = elapsed_sec(start);
        }
    };
    // Short turns in the main loop. The pause after a turn without success gets longer.
    double reduced_next = 0.0, reduced_ended = 0.0, reduced_pause = 3.0 * reduced_unit;
    int reduced_barren = 0;  // turns without success since the last one with it
    // It stays short, though, while the search under a cost limit finds nothing either.
    // And as long as no other search has improved on its last solution, this one is the best
    // choice there is: it keeps a fixed share of the time, in turns that get longer.
    double reduced_turn = 0.7 * reduced_unit;
    auto reduced_turns = [&](bool limit_stalled, auto&& tighten) {
        const bool leads = lead_share > 0.0 && coord.ub == reduced_mark;
        if (!leads) reduced_turn = 0.7 * reduced_unit;
        else reduced_next = std::min(reduced_next, reduced_ended + reduced_turn * (1.0 / lead_share - 1.0));
        if (limit_stalled) reduced_next = std::min(reduced_next, reduced_ended + 3.0 * reduced_unit);
        while (reduced.ready() && !should_stop() && !coord.optimal_by_bounds() && elapsed_sec(t_start) >= reduced_next) {
            const auto before = coord.ub;
            run_reduced("loop", reduced_turn, 1e9, ~0ULL);
            reduced_ended = elapsed_sec(t_start);
            if (coord.ub < before) {
                tighten();
                reduced_barren = 0;
                reduced_pause = 3.0 * reduced_unit;
                reduced_next = elapsed_sec(t_start) + (0.5 / 0.7) * reduced_turn;
            } else {
                reduced_next = elapsed_sec(t_start) + reduced_pause;
                ++reduced_barren;
                if (!reduced.warming_up() || reduced_barren > 3) reduced_pause *= 1.6;
                if (leads) reduced_turn = std::min(2.0 * reduced_turn, 5.0 * reduced_unit);
            }
        }
    };

    // The exact track proves upper bounds on a solver of its own. Copy the simplified
    // formula now, before the core-guided search adds its counters to it.
    std::unique_ptr<glassmax_v3::UpperBoundProver> ub_prover;
    bool ub_prover_ready = false;
    if (exact_track && !init_obj.empty() && coord.has_model && !coord.optimal_by_bounds() &&
        glassmax::rss_budget_ok(static_cast<size_t>(dual_solver.irredundant() * 160 >> 20) + 64)) {
        ub_prover = std::make_unique<glassmax_v3::UpperBoundProver>(dual_solver, init_obj);
    }

    // Harvest U-valid level-0 units from INITSAT
    std::vector<int> shared_u_units;
    {
        int lim = std::min(wcnf.orig_vars, dual_solver.vars());
        for (int v = 1; v <= lim; ++v) {
            int fx = dual_solver.fixed(v);
            if (fx != 0) shared_u_units.push_back(fx > 0 ? v : -v);
        }
    }

    // PRIMAL SOLVER (lazily built AFTER initial sprint; clean H + init_obj + permanent ungated bound!)
    std::unique_ptr<NativeBoundPropagator> native_prop;
    std::unique_ptr<CaDiCaL::Solver> primal_solver;
    int primal_next_var = init_max_var + 1;
    std::unique_ptr<Totalizer> primal_tot;
    WeightedAdder primal_adder;
    bool primal_uses_tot = false;
    bool primal_uses_adder = false;
    bool primal_uses_native = false;
    bool primal_has_installed_K = false;
    __uint128_t primal_last_bound_K = 0;
    std::unordered_set<int> primal_fixed_obj;
    bool primal_allowed = (wcnf.hard_lits.size() <= 16000000ULL);
    size_t beaver_cursor = 0;
    size_t lns_cursor = 0;
    int lns_free_target = std::clamp(wcnf.orig_vars / 12, 48, 1200);

    // Predicted-Cost Encoding Admission (NativeBoundPropagator is the universal fallback!)
    const size_t live_clauses_est = std::max<size_t>(50000, nh + ns_total);
    bool adder_fits_63 = false;
    const bool adder_candidate = !force_native_prop && !all_init_unit &&
                                 init_obj.size() >= 2 && init_obj.size() <= 3500;
    const size_t est_adder_cl = adder_candidate
        ? WeightedAdder::estimate_clauses(init_obj, adder_fits_63) : 0;
    const __uint128_t init_max_w = init_obj.empty() ? static_cast<__uint128_t>(1) : init_obj[0].first;
    bool admit_adder = adder_candidate && adder_fits_63 &&
                       est_adder_cl <= std::max<size_t>(180000, live_clauses_est);

    enum class BoundStatus {
        INSTALLED,
        ALREADY_SUFFICIENT,
        CLOSED_GAP,
        WIDE_UNAVAILABLE,
        NOT_CONFIGURED
    };

    auto bound_status_name = [](BoundStatus st) -> const char* {
        switch (st) {
            case BoundStatus::INSTALLED: return "INSTALLED";
            case BoundStatus::ALREADY_SUFFICIENT: return "ALREADY_SUFFICIENT";
            case BoundStatus::CLOSED_GAP: return "CLOSED_GAP";
            case BoundStatus::WIDE_UNAVAILABLE: return "WIDE_UNAVAILABLE";
            case BoundStatus::NOT_CONFIGURED: return "NOT_CONFIGURED";
        }
        return "UNKNOWN";
    };

    auto sync_primal_bound = [&]() -> BoundStatus {
        if (!primal_solver || !coord.has_model) return BoundStatus::NOT_CONFIGURED;
        if (!primal_uses_tot && !primal_uses_adder && !primal_uses_native) return BoundStatus::NOT_CONFIGURED;

        const __uint128_t base_real_lb =
            wcnf.base_cost + init_lb_scaled * static_cast<__uint128_t>(w_gcd);
        if (coord.ub <= base_real_lb) return BoundStatus::CLOSED_GAP;

        const __uint128_t rem_real = coord.ub - base_real_lb;
        const __uint128_t K128 = (rem_real - 1) / static_cast<__uint128_t>(w_gcd);
        if (primal_has_installed_K && K128 >= primal_last_bound_K) {
            return BoundStatus::ALREADY_SUFFICIENT;
        }

        BoundStatus st = BoundStatus::WIDE_UNAVAILABLE;
        if (primal_uses_tot) {
            if (K128 + 1 <= static_cast<__uint128_t>(primal_tot->size())) {
                int out_k = checked_tot_output(*primal_tot, *primal_solver, primal_next_var, static_cast<int>(K128 + 1));
                primal_solver->add(-out_k);
                primal_solver->add(0);
                primal_has_installed_K = true;
                primal_last_bound_K = K128;
                st = BoundStatus::INSTALLED;
            }
        } else if (primal_uses_adder) {
            if (K128 <= static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max()) &&
                K128 < primal_adder.max_sum) {
                primal_adder.add_leq(*primal_solver, 0, static_cast<uint64_t>(K128));
                primal_has_installed_K = true;
                primal_last_bound_K = K128;
                st = BoundStatus::INSTALLED;
            }
        } else if (primal_uses_native && native_prop) {
            native_prop->tighten_budget(K128);
            primal_has_installed_K = true;
            primal_last_bound_K = K128;
            st = BoundStatus::INSTALLED;
        }
        if (trace) {
            std::fprintf(stderr, "c bound_sync status=%s K=%s ub=%s\n",
                         bound_status_name(st),
                         glassmax::u128_to_str(K128).c_str(),
                         glassmax::u128_to_str(coord.ub).c_str());
        }
        return st;
    };

    auto push_b_valid_orig_fixing = [&](int b) {
        if (primal_fixed_obj.insert(b).second) {
            if (primal_solver) {
                primal_solver->add(-b);
                primal_solver->add(0);
            }
            if (std::abs(b) <= wcnf.orig_vars) nuwls.import_fixed_lit(-b);
        }
    };

    auto ensure_primal_built = [&]() -> bool {
        if (primal_solver) return true;
        if (!primal_allowed || !coord.has_model) return false;
        size_t est_primal_mb =
            ((wcnf.hard_lits.size() * 24ULL + wcnf.soft_lits.size() * 24ULL +
              (nh + ns_total) * 48ULL + static_cast<size_t>(wcnf.orig_vars) * 128ULL) >> 20) + 32ULL;
        if (admit_adder) est_primal_mb += ((est_adder_cl * 80ULL) >> 20);
        if (!glassmax::rss_budget_ok(est_primal_mb)) {
            primal_allowed = false;
            return false;
        }

        primal_solver = std::make_unique<CaDiCaL::Solver>();
        if (use_neg_default_phase) primal_solver->set("phase", 0);
        primal_solver->set("terminateint", 1);
        CaDiCaL::GlassBox::configure_maxsat(*primal_solver, false);

        for (size_t i = 0; i < nh; ++i) {
            if ((i & 4095U) == 0 && should_stop()) { primal_solver.reset(); primal_allowed = false; return false; }
            for (uint64_t idx = wcnf.hard_offsets[i]; idx < wcnf.hard_offsets[i + 1]; ++idx) {
                primal_solver->add(wcnf.hard_lits[idx]);
            }
            primal_solver->add(0);
        }
        for (size_t k = 0; k < reif_soft_idx.size(); ++k) {
            if ((k & 4095U) == 0 && should_stop()) { primal_solver.reset(); primal_allowed = false; return false; }
            const size_t sidx = reif_soft_idx[k];
            const int obj_lit = wcnf.orig_vars + 1 + static_cast<int>(k);
            for (uint64_t idx = wcnf.soft_offsets[sidx]; idx < wcnf.soft_offsets[sidx + 1]; ++idx) {
                primal_solver->add(wcnf.soft_lits[idx]);
            }
            primal_solver->add(obj_lit);
            primal_solver->add(0);
        }
        for (int u : shared_u_units) { primal_solver->add(u); primal_solver->add(0); }
        for (int b : primal_fixed_obj) { primal_solver->add(-b); primal_solver->add(0); }

        __uint128_t ub_sc_now = (coord.ub >= wcnf.base_cost) ? ((coord.ub - wcnf.base_cost) / static_cast<__uint128_t>(w_gcd)) : 0;
        __uint128_t cur_K = (ub_sc_now > init_lb_scaled) ? (ub_sc_now - init_lb_scaled - 1) : 0;
        __uint128_t actual_tot_cl = static_cast<__uint128_t>(init_obj.size()) *
                                    std::min<__uint128_t>(init_obj.size(), std::max<__uint128_t>(1, cur_K)) * 2;
        bool tot_fits_actual_K = !force_native_prop && all_init_unit && init_obj.size() >= 2 &&
                                 actual_tot_cl <= static_cast<__uint128_t>(std::max<size_t>(300000, live_clauses_est * 2));

        if (tot_fits_actual_K) {
            std::vector<int> ulits; ulits.reserve(init_obj.size());
            for (const auto& [w, b] : init_obj) ulits.push_back(b);
            primal_tot = std::make_unique<Totalizer>(ulits);
            primal_uses_tot = true;
        } else if (admit_adder) {
            primal_adder.build(*primal_solver, primal_next_var, init_obj);
            primal_uses_adder = true;
        } else if (!init_obj.empty()) {
            // Universal fallback: Core-Boosted NativeBoundPropagator (Rule 3!)
            native_prop = std::make_unique<NativeBoundPropagator>();
            native_prop->init(*primal_solver, init_obj);
            native_prop->sync_dual_cores(coord.dual_cores);
            primal_uses_native = true;
        }

        sync_primal_bound();

        CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
        size_t lim = std::min<size_t>(30000, init_obj.size());
        std::vector<int> blits; blits.reserve(lim);
        std::vector<uint64_t> bwts; bwts.reserve(lim);
        const __uint128_t max_u64 = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < lim; ++i) {
            blits.push_back(init_obj[i].second);
            bwts.push_back((init_obj[i].first > max_u64) ? std::numeric_limits<uint64_t>::max()
                                                        : static_cast<uint64_t>(init_obj[i].first));
        }
        CaDiCaL::GlassBox::bias_objective_variables(*primal_solver, blits, bwts);
        return true;
    };

    g_telemetry.enter(TelemetryStats::Phase::Initial);
    coord.trace("phase");
    const double log_obj = init_obj.empty() ? 0.0 : std::log2(static_cast<double>(init_obj.size()) + 1.0);
    const double sls_cost_ratio = static_cast<double>(nh + init_obj.size()) / 2000000.0;

    double s2_sls_wall = all_init_unit
        ? std::clamp(log_obj * 0.55 + sls_cost_ratio * 0.40, 2.0, 5.5)
        : std::clamp(log_obj * 1.10 + sls_cost_ratio * 0.60, 3.5, 14.0);
    uint64_t s2_sls_flips = all_init_unit ? 15000000ULL : 30000000ULL;
    double s2_sls_fut = std::clamp(0.35 * s2_sls_wall, 1.2, 3.5);
    double s2_sls_pat = std::clamp(0.45 * s2_sls_wall, 1.5, 4.0);
    auto second_slice = [&]() {
        if (reduced.ready()) {
            const auto before = coord.ub;
            reduced_while_gaining("second", 0.12);
            if (!both_engines || coord.ub < before || should_stop() || coord.optimal_by_bounds()) return;
        }
        const auto start = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
        const auto before = coord.ub;
        const auto flips = local_search(s2_sls_flips, s2_sls_wall, false, s2_sls_fut, s2_sls_pat);
        if (g_telemetry.enabled)
            std::fprintf(stderr, "c second_slice early=%d seconds=%.6f flips=%llu improved=%d\n",
                         g_telemetry.phase == TelemetryStats::Phase::Initial, elapsed_sec(start),
                         static_cast<unsigned long long>(flips), coord.ub < before);
    };

    // Stage 2: Initial Sprint Persistent NuWLS (progress-gated: fast futility exit on stall, extend modestly while descending)
    const auto ub_before_opening = coord.ub;
    if (reduced.ready()) {
        reduced_while_gaining("opening", 0.15);
        both_engines = all_init_unit || (coord.ub == ub_before_opening && reduced.warming_up());
    }
    if (force_step || (reduced.ready() && (!both_engines || coord.ub < ub_before_opening || should_stop()))) {
        // The new search does its job here.
    } else if (!force_lsu && !force_native_prop && coord.has_model && !coord.optimal_by_bounds()) {
        if (nuwls.eligible()) {
            if (trace) std::fprintf(stderr, "[t=%.3f] enter Stage 2 NuWLS\n", elapsed_sec(t_start));
            const auto t_build = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
            nuwls.ensure_built();
            if (nuwls.build_state == NuWLSEngine::BuildState::REFUSED_BUDGET) {
                ++g_telemetry.enc_refusals;
            }
            for (int u : shared_u_units) nuwls.import_fixed_lit(u);
            uint64_t sprint_flips = (size_scale > 4.0) ? 2500000ULL : 10000000ULL;
            double sprint_wall = (size_scale > 4.0) ? 2.20 : 4.50;
            const auto t_sprint = g_telemetry.enabled ? std::chrono::steady_clock::now() : t_start;
            const __uint128_t before_sprint = coord.ub;
            glassmax_v3::NuWLSEngine::InitialSearchStats initial_stats;
            // Diagnostic replay changes only the initial sprint. Retain both safety ceilings.
            if (replay_sprint) sprint_flips = std::min(sprint_flips, replay_sprint);
            const uint64_t flips = local_search(sprint_flips, sprint_wall, false,
                                                replay_sprint ? 0.0 : 1.50, replay_sprint ? 0.0 : 1.20,
                                                nuwls_incumbent_first,
                                                g_telemetry.enabled ? &initial_stats : nullptr);
            if (g_telemetry.enabled) {
                std::fprintf(stderr, "c nuwls_initial ready=%d hard=%u seeded=%d rejected=%d initially_feasible=%d "
                             "decimation_improved=%d delayed_sync=%d build=%.6f sprint=%.6f "
                             "flips=%llu feasible_flips=%llu before=%s after=%s "
                             "weight_opportunities=%llu weight_extra=%llu weight_skipped=%llu weight_updates=%llu "
                             "weight_refresh=%.6f\n",
                             nuwls.ready, nuwls.nh, initial_stats.seeded, initial_stats.seed_rejected,
                             initial_stats.initially_feasible, initial_stats.decimation_improved,
                             initial_stats.delayed_sync, std::chrono::duration<double>(t_sprint - t_build).count(),
                             elapsed_sec(t_sprint), static_cast<unsigned long long>(flips),
                             static_cast<unsigned long long>(initial_stats.feasible_flips),
                             glassmax::u128_to_str(before_sprint).c_str(), glassmax::u128_to_str(coord.ub).c_str(),
                             static_cast<unsigned long long>(initial_stats.weight_update_opportunities),
                             static_cast<unsigned long long>(initial_stats.weight_extra_updates),
                             static_cast<unsigned long long>(initial_stats.weight_skipped_updates),
                             static_cast<unsigned long long>(initial_stats.soft_weight_updates),
                             initial_stats.soft_weight_refresh_seconds);
            }
        } else if (ns_total > 0) {
            ++g_telemetry.enc_refusals;
        }
    }

    // A second search under a falling cost limit, with an engine and a counter of its own. It
    // takes turns with the one in the main loop: each gets stuck where the other goes on.
    glassmax_v3::StepSearch step;
    if (all_init_unit || !step_sums) step_renew = 0;
    bool step_refused = !allow_step || exact_track || huge_formula || (!all_init_unit && !step_weighted) || !wcnf.num_hard() || force_lsu ||
                        force_native_prop || force_dual_split || force_v3_cblsu || !g_has_global_deadline;
    bool step_tried = false;
    __uint128_t step_tried_at = 0;
    int step_stale = 0;  // Turns without success since it was loaded.
    auto step_load = [&](bool sums) -> bool {
        const auto start = std::chrono::steady_clock::now();
        const bool ok = step.build(wcnf, coord.ub, 2000000ULL, should_stop, sums);
        // Two digits leave the search more room if their variables are free as well.
        step.hold_counter(step_hold && !all_init_unit && (step.by_sums() || !step_sums));
        step_stale = 0;
        if (trace) std::fprintf(stderr, "[t=%.3f] step search ready=%d sums=%d counter=%zu MB=%zu build=%.2fs ub=%s\n", elapsed_sec(t_start), ok, step.by_sums(),
                                step.counter_clauses(), step.megabytes(), elapsed_sec(start), glassmax::u128_to_str(coord.ub).c_str());
        return ok;
    };
    // The two counters get stuck in different places, and a new one is as small as the cost
    // now allows. So a search that stays stuck starts again with the other one.
    auto step_change = [&]() -> bool {
        const bool sums = !step.by_sums();
        if (step_load(sums)) {
            if (step.by_sums() != sums) step_renew = 0;  // Too many sums: there is only one counter.
            return true;
        }
        if (step.finished() || should_stop()) return false;
        step_renew = 0;
        return step_load(!sums);
    };
    auto step_available = [&]() -> bool {
        if (step.ready() && (step_renew <= 0 || step_stale < step_renew || coord.optimal_by_bounds() || should_stop() || !glassmax::rss_budget_ok(64, 1024))) return true;
        if (step.ready()) return step_change();
        if (step_refused || !coord.has_model || coord.optimal_by_bounds() || should_stop()) return false;
        // The counter gets smaller with the cost. Try again once that has halved.
        if (step_tried && (step.finished() || coord.ub - wcnf.base_cost > step_tried_at / 2)) return false;
        step_tried = true;
        step_tried_at = coord.ub - wcnf.base_cost;
        const size_t mb = (wcnf.hard_lits.size() * 4 + wcnf.num_hard() * 48 + static_cast<size_t>(wcnf.orig_vars) * 256) >> 20;
        if (!glassmax::rss_budget_ok(mb + 64, 1024)) return false;
        return step_load(step_sums && !all_init_unit);
    };
    // One turn. It ends after 'seconds', or earlier if 'quiet' seconds pass without a better
    // solution, or longer if it took longer to find the last one.
    auto step_turn = [&](const char* why, double seconds, double quiet, double grow) -> bool {
        if (!step_available()) return false;
        const auto start = std::chrono::steady_clock::now();
        const auto before = coord.ub;
        const int64_t conflicts = step.conflicts();
        double last = 0.0;
        uint64_t refused = 0;
        bool stuck = false;
        const uint64_t found = step.run(coord.best_model, coord.ub,
            [&]() {
                const double now = elapsed_sec(start);
                stuck = now - last > std::max(step_patience * quiet, grow * last);
                return now >= seconds || stuck || should_stop();
            },
            [&](std::vector<int8_t>&& m) -> __uint128_t {
                if (!coord.try_model(std::move(m))) ++refused;
                last = elapsed_sec(start);
                return coord.optimal_by_bounds() ? ~static_cast<__uint128_t>(0) : coord.ub;
            });
        if (trace) std::fprintf(stderr, "[t=%.3f] step %s: %.2fs found=%llu refused=%llu conflicts=%lld last=%.2f hold=%d finished=%d ub=%s\n", elapsed_sec(t_start), why,
                                elapsed_sec(start), static_cast<unsigned long long>(found), static_cast<unsigned long long>(refused), static_cast<long long>(step.conflicts() - conflicts), last,
                                step.holds_counter(), step.finished(), glassmax::u128_to_str(coord.ub).c_str());
        if (step_switch && stuck) step.hold_counter(!step.holds_counter());
        return coord.ub < before;
    };
    // Many formulas are better served by other searches. So this one has to earn its time: after
    // n turns in a row without success the others get 2n times as long as the last one took.
    // The turns of the others can be very short, so counting them would not do.
    int step_barren = 0, step_streak = 0;
    double step_rest_until = 0.0;
    double main_gain = 0.0, step_gain = 0.0;  // Of the last turn of each, see gain_since().
    auto step_rested = [&]() { return elapsed_sec(t_start) >= step_rest_until; };
    // How fast the cost falls: halvings per second.
    auto gain_since = [&](__uint128_t before, std::chrono::steady_clock::time_point start) -> double {
        if (!(coord.ub < before)) return 0.0;
        return std::log2((static_cast<double>(before - wcnf.base_cost) + 1.0) / (static_cast<double>(coord.ub - wcnf.base_cost) + 1.0)) /
               std::max(0.01, elapsed_sec(start));
    };
    // One turn in the main loop. True if the next one should be for this search as well: only
    // while it gains at least as fast as the main solver did, which gets every fourth turn.
    auto step_in_loop = [&](double seconds) -> bool {
        const auto start = std::chrono::steady_clock::now();
        const auto before = coord.ub;
        const bool found = step_turn("turn", seconds, std::max(2.0 * reduced_unit, (step_barren > 0 ? 0.25 : 0.5) * seconds), 0.6);
        step_barren = found ? 0 : step_barren + 1;
        step_stale = found ? 0 : step_stale + 1;
        step_rest_until = found ? 0.0 : elapsed_sec(t_start) + 2.0 * step_barren * elapsed_sec(start);
        step_streak = found ? step_streak + 1 : 0;
        step_gain = gain_since(before, start);
        return found && step_streak % 3 != 0 && step_gain >= main_gain;
    };
    // At first this search and the local search both find better solutions, and which one is
    // faster depends on the formula. So they take short turns. The local search goes on for as
    // long as it gains at least as fast as this one did in its last turn.
    auto step_opens = [&]() -> bool {
        const double most = step_opening * seconds_to_deadline();
        if (!step_race || all_init_unit || !reduced.ready()) return step_turn("opening", most, 2.0 * reduced_unit, 0.6);
        const auto start = std::chrono::steady_clock::now();
        auto going = [&]() { return elapsed_sec(start) < most && !should_stop() && !coord.optimal_by_bounds(); };
        bool gained = false;
        for (int failed = 0; going();) {
            auto turn = std::chrono::steady_clock::now();
            auto before = coord.ub;
            step_turn("opening", std::min(3.0 * reduced_unit, most - elapsed_sec(start)), 2.0 * reduced_unit, 0.6);
            const double own = gain_since(before, turn);
            if (own > 0.0) gained = true;
            if (!step.ready()) break;  // too large a counter, or nothing better exists
            bool other_gained = false;
            for (bool again = true; again && going() && reduced.ready();) {
                turn = std::chrono::steady_clock::now();
                before = coord.ub;
                run_reduced("race", 0.7 * reduced_unit, 1e9, ~0ULL);
                const double other = gain_since(before, turn);
                other_gained = other_gained || other > 0.0;
                again = other > 0.0 && other >= own;
            }
            failed = own > 0.0 ? 0 : failed + 1;
            if (failed > 1 || (failed > 0 && !other_gained)) break;
        }
        return gained;
    };
    // With very many penalties the goal pass and its relatives gain faster at first.
    if (!step_refused && (init_obj.size() > 4000 || !step_opens())) step_barren = 1;
    if (should_stop()) coord.emit_anytime_and_exit();

    uint64_t sat_calls = 0;
    uint64_t cores_found = 0;
    uint64_t amo_cores = 0;
    uint64_t lifted_cliques = 0;
    uint64_t forced_units = 0;
    uint64_t hardened_units = 0;
    uint64_t rc_fixed_units = 0;
    uint64_t beaver_drops = 0;
    uint64_t lns_drops = 0;
    uint64_t exhausted_steps = 0;
    std::vector<Totalizer> tots;
    std::unordered_map<int, TotRef> tot_owner;
    std::unordered_set<int> hardened_lits;

    auto format_stats = [&](const char* mode) -> std::string {
        char buf[352];
        std::snprintf(buf, sizeof(buf),
                      "c stats mode=%s sat_calls=%llu cores=%llu cliques=%llu beaver=%llu lns=%llu exhaust=%llu amo=%llu forced=%llu hard_u=%llu rc_u=%llu tot=%zu native=%d gcd=%llu t=%.3fs",
                      mode,
                      static_cast<unsigned long long>(sat_calls),
                      static_cast<unsigned long long>(cores_found),
                      static_cast<unsigned long long>(lifted_cliques),
                      static_cast<unsigned long long>(beaver_drops),
                      static_cast<unsigned long long>(lns_drops),
                      static_cast<unsigned long long>(exhausted_steps),
                      static_cast<unsigned long long>(amo_cores),
                      static_cast<unsigned long long>(forced_units),
                      static_cast<unsigned long long>(hardened_units),
                      static_cast<unsigned long long>(rc_fixed_units),
                      tots.size(), primal_uses_native ? 1 : 0,
                      static_cast<unsigned long long>(w_gcd), elapsed_sec(t_start));
        return std::string(buf);
    };

    // Coordinate Dual Ascent over stored U-valid cores + Reduced-Cost Fixing (Invariant I7!)
    auto dual_ascent_and_rc_fix = [&]() {
        if (!coord.has_model) return;

        // 2-pass fast dual ascent: push any residual weight into stored U-valid cores with zero SAT calls!
        bool lifted = false;
        for (int pass = 0; pass < 2 && !coord.dual_cores.empty(); ++pass) {
            bool moved = false;
            const __uint128_t MAX_U128 = std::numeric_limits<__uint128_t>::max();
            for (auto& dc : coord.dual_cores) {
                __uint128_t slack = MAX_U128;
                for (int b : dc.lits) {
                    auto wit = init_w_map.find(b);
                    if (wit == init_w_map.end()) { slack = 0; break; }
                    __uint128_t used = orig_used_w.count(b) ? orig_used_w[b] : static_cast<__uint128_t>(0);
                    slack = std::min<__uint128_t>(slack, (wit->second > used) ? (wit->second - used) : static_cast<__uint128_t>(0));
                }
                if (slack > 0 && slack < MAX_U128) {
                    dc.y += slack;
                    dual_lb_orig += slack;
                    for (int b : dc.lits) orig_used_w[b] += slack;
                    moved = true;
                    lifted = true;
                }
            }
            if (!moved) break;
        }

        if (dual_lb_orig > coord.dual_orig_lb_scaled) {
            coord.dual_orig_lb_scaled = dual_lb_orig;
        }
        if (lifted && primal_uses_native && native_prop) {
            native_prop->sync_dual_cores(coord.dual_cores);
        }

        __uint128_t base_orig_lb = wcnf.base_cost + dual_lb_orig * static_cast<__uint128_t>(w_gcd);
        if (base_orig_lb >= coord.ub) return;
        __uint128_t orig_gap_scaled = (coord.ub - base_orig_lb) / static_cast<__uint128_t>(w_gcd);

        for (const auto& [w, b] : init_obj) {
            if (w < orig_gap_scaled) break;
            if (primal_fixed_obj.count(b)) continue;
            __uint128_t used = orig_used_w.count(b) ? orig_used_w[b] : static_cast<__uint128_t>(0);
            if (used > w) continue;
            __uint128_t rc = w - used;
            if (base_orig_lb + rc * static_cast<__uint128_t>(w_gcd) >= coord.ub) {
                push_b_valid_orig_fixing(b);
                ++rc_fixed_units;
            }
        }
    };

    // Relevance-Ordered Rotating-Cursor MRS-Beaver (Rule 4 — starts with EMPTY locked_A for full trade-offs!)
    // Runs on `target_solver` (warm clean dual_solver pre-OLL during sprint, then isolated primal_solver!)
    auto run_beaver_wave = [&](CaDiCaL::Solver& target_solver, bool is_primal,
                               int conf_budget_total, double safety_wall, uint64_t seed_salt) -> uint64_t {
        if (!use_beaver || !coord.has_model || init_obj.empty() || coord.optimal_by_bounds()) return 0;
        if (is_primal) sync_primal_bound();
        ScopedVerifyCaller vc_bv(TelemetryStats::VC_BEAVER);

        uint64_t drops = 0;
        auto t_bv = std::chrono::steady_clock::now();
        std::mt19937_64 bv_rng(1971603567ULL ^ seed_salt);

        // Rule 4: Falsified original softs FIRST + their variable-neighbors, rotating cursor across ALL init_obj!
        std::vector<int> falsified;
        std::vector<int> sat_pool;
        std::unordered_set<int> selected_set;
        falsified.reserve(std::min<size_t>(init_obj.size(), 4096));
        sat_pool.reserve(std::min<size_t>(init_obj.size(), 8192));

        const size_t N = init_obj.size();
        const size_t scan_lim = std::min<size_t>(N, 65536);
        for (size_t k = 0; k < scan_lim; ++k) {
            size_t pos = (beaver_cursor + k) % N;
            int b = init_obj[pos].second;
            if (primal_fixed_obj.count(b)) continue;
            if (!lit_satisfied_in_model(b, coord.best_model)) {
                if (selected_set.insert(b).second) falsified.push_back(b);
            } else if (sat_pool.size() < 8192) {
                sat_pool.push_back(b);
            }
        }
        beaver_cursor = (beaver_cursor + scan_lim) % N;
        if (falsified.empty()) return 0;

        // Collect variable-neighbors of falsified softs for structured trade-off ordering
        std::vector<int> neighbors;
        if (!var_to_obj.empty()) {
            neighbors.reserve(std::min<size_t>(falsified.size() * 4, 4096));
            for (int b : falsified) {
                if (neighbors.size() >= 4096) break;
                auto add_var_nbs = [&](int v) {
                    if (v > 0 && v < static_cast<int>(var_to_obj.size())) {
                        for (int nb : var_to_obj[v]) {
                            if (selected_set.insert(nb).second && !primal_fixed_obj.count(nb)) {
                                neighbors.push_back(nb);
                                if (neighbors.size() >= 4096) break;
                            }
                        }
                    }
                };
                if (std::abs(b) <= wcnf.orig_vars) add_var_nbs(std::abs(b));
                else if (b > wcnf.orig_vars) {
                    size_t k = static_cast<size_t>(b - wcnf.orig_vars - 1);
                    if (k < reif_soft_idx.size()) {
                        size_t sidx = reif_soft_idx[k];
                        for (uint64_t idx = wcnf.soft_offsets[sidx]; idx < wcnf.soft_offsets[sidx + 1]; ++idx) {
                            add_var_nbs(std::abs(wcnf.soft_lits[idx]));
                        }
                    }
                }
            }
        }

        std::vector<int> sat_rest;
        sat_rest.reserve(sat_pool.size());
        for (int b : sat_pool) {
            if (selected_set.insert(b).second) sat_rest.push_back(b);
        }

        if (all_init_unit) {
            std::shuffle(falsified.begin(), falsified.end(), bv_rng);
            std::shuffle(neighbors.begin(), neighbors.end(), bv_rng);
            std::shuffle(sat_rest.begin(), sat_rest.end(), bv_rng);
        } else {
            auto wcmp = [&](int a, int b) { return init_w_map[a] > init_w_map[b]; };
            std::stable_sort(falsified.begin(), falsified.end(), wcmp);
            std::stable_sort(neighbors.begin(), neighbors.end(), wcmp);
            std::stable_sort(sat_rest.begin(), sat_rest.end(), wcmp);
        }

        std::vector<int> order;
        order.reserve(falsified.size() + neighbors.size() + sat_rest.size());
        for (int b : falsified) order.push_back(b);
        for (int b : neighbors) order.push_back(b);
        for (int b : sat_rest) order.push_back(b);

        // If SLS found a near-feasible lower-cost assignment, try seeding phases from it on alternating waves!
        if (is_primal && nuwls.has_near_feas && (seed_salt & 1ULL)) {
            coord.trace("hint");
            CaDiCaL::GlassBox::set_saved_model_phases(target_solver, nuwls.near_feas_model, wcnf.orig_vars);
        } else {
            CaDiCaL::GlassBox::set_saved_model_phases(target_solver, coord.best_model, wcnf.orig_vars);
        }

        size_t phase_lim = std::min<size_t>(order.size(), 4096);
        std::vector<int> phased_lits(order.begin(), order.begin() + phase_lim);
        for (int pl : phased_lits) target_solver.phase(-pl);
        struct UnphaseGuard {
            CaDiCaL::Solver& s;
            const std::vector<int>& lits;
            ~UnphaseGuard() { for (int pl : lits) s.unphase(pl); }
        } bv_unphase_guard{target_solver, phased_lits};

        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(target_solver);
        int base_call_conf = std::clamp(conf_budget_total / 20, 80, 1200);
        int max_iters = (conf_budget_total <= 4000) ? 3 : 6;

        for (int iter = 0; iter < max_iters; ++iter) {
            if (static_cast<int>(CaDiCaL::GlassBox::conflicts(target_solver) - conf_start) >= conf_budget_total) break;
            if (should_stop() || elapsed_sec(t_bv) >= safety_wall || coord.optimal_by_bounds()) break;

            if (iter > 0) {
                if (all_init_unit) std::shuffle(order.begin(), order.end(), bv_rng);
                else {
                    std::shuffle(order.begin(), order.end(), bv_rng);
                    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                        return u128_bit_width(init_w_map[a]) > u128_bit_width(init_w_map[b]);
                    });
                }
            }

            std::vector<int8_t> cur_m = coord.best_model;
            // CRITICAL FIX: Start EVERY Beaver trajectory with EMPTY locked_A so SAT can trade softs freely!
            std::vector<int> locked_A;
            std::unordered_set<int> locked_seen_diag;
            locked_A.reserve(std::min<size_t>(order.size(), 4096));
            auto push_bv_lock = [&](int lk) {
                if (locked_A.size() < 4096) {
                    if (g_telemetry.enabled) {
                        ++g_telemetry.beaver_lock_appends;
                        if (!locked_seen_diag.insert(lk).second) ++g_telemetry.beaver_lock_dups;
                    }
                    locked_A.push_back(lk);
                } else if (g_telemetry.enabled) {
                    ++g_telemetry.beaver_lock_cap_hits;
                }
            };

            size_t idx = 0;
            while (idx < order.size()) {
                if (static_cast<int>(CaDiCaL::GlassBox::conflicts(target_solver) - conf_start) >= conf_budget_total) break;
                if (should_stop() || elapsed_sec(t_bv) >= safety_wall || coord.optimal_by_bounds()) break;

                int b = order[idx];
                if (lit_satisfied_in_model(b, cur_m)) {
                    push_bv_lock(-b);
                    ++idx;
                    continue;
                }

                std::vector<int> chunk;
                size_t max_chunk = all_init_unit ? 8 : 4;
                for (size_t scan = idx; scan < order.size() && chunk.size() < max_chunk; ++scan) {
                    int cb = order[scan];
                    if (!lit_satisfied_in_model(cb, cur_m)) chunk.push_back(cb);
                }

                size_t csz = chunk.size();
                while (csz >= 1) {
                    if (static_cast<int>(CaDiCaL::GlassBox::conflicts(target_solver) - conf_start) >= conf_budget_total) break;
                    if (should_stop() || elapsed_sec(t_bv) >= safety_wall || coord.optimal_by_bounds()) break;

                    for (int l : locked_A) target_solver.assume(l);
                    for (size_t k = 0; k < csz; ++k) target_solver.assume(-chunk[k]);
                    double rem_bv = safety_wall - elapsed_sec(t_bv);
                    if (should_stop() || rem_bv <= 0.02) { target_solver.reset_assumptions(); break; }
                    WallClockTerminator bv_term(rem_bv);
                    ScopedTerminator bv_guard(target_solver, &bv_term);
                    ScopedActiveSolver bv_act(&target_solver);
                    int call_lim = (csz > 1) ? std::max(40, base_call_conf / 2) : base_call_conf;
                    target_solver.limit("conflicts", call_lim);
                    int r = target_solver.solve();
                    target_solver.limit("conflicts", -1);
                    ++sat_calls;

                    if (r == 10) {
                        auto m = extract_model_from(target_solver);
                        __uint128_t cost128 = 0;
                        bool m_feas = false;
                        if (coord.try_model(m, &cost128, &m_feas)) {
                            cur_m = coord.best_model;
                            ++beaver_drops;
                            ++drops;
                            if (is_primal) sync_primal_bound();
                            CaDiCaL::GlassBox::set_saved_model_phases(target_solver, coord.best_model, wcnf.orig_vars);
                            if (nuwls.eligible() && !coord.optimal_by_bounds()) {
                                // Run polish to local optimality (no fixed duration!)
                                local_search(80000ULL, 0.20, true);
                                if (is_primal) sync_primal_bound();
                            }
                        } else if (m_feas) {
                            cur_m = std::move(m);
                        }
                        for (size_t k = 0; k < csz; ++k) push_bv_lock(-chunk[k]);
                        break;
                    } else if (r == 20 && csz == 1 && locked_A.empty()) {
                        // Pure U-valid/B-valid unit core!
                        int forced_b = chunk[0];
                        if (!is_primal) {
                            auto it1 = active_w.find(forced_b);
                            if (it1 != active_w.end()) {
                                coord.oll_lb_scaled += it1->second;
                                dual_lb_orig += it1->second;
                                coord.dual_orig_lb_scaled = std::max<__uint128_t>(coord.dual_orig_lb_scaled, dual_lb_orig);
                                orig_used_w[forced_b] += it1->second;
                                active_w.erase(it1);
                                target_solver.add(forced_b);
                                target_solver.add(0);
                                ++forced_units;
                            }
                        } else {
                            target_solver.add(forced_b);
                            target_solver.add(0);
                        }
                        break;
                    }
                    if (csz == 1) break;
                    csz /= 2;
                }
                ++idx;
            }
            base_call_conf = std::min(2500, base_call_conf + 120);
        }

        return drops;
    };

    // Adaptive SAT-Completed Large Neighborhood Search (LNS) on clean primal_solver
    auto run_primal_lns = [&](int conf_budget_total, double safety_wall, uint64_t seed_salt) -> uint64_t {
        if (!coord.has_model || init_obj.empty() || coord.optimal_by_bounds()) return 0;
        if (!ensure_primal_built()) return 0;
        sync_primal_bound();

        auto t_lns = std::chrono::steady_clock::now();
        std::mt19937_64 lns_rng(987654321ULL ^ seed_salt);
        uint64_t drops = 0;

        std::vector<int> falsified;
        falsified.reserve(2048);
        const size_t N = init_obj.size();
        const size_t scan_lim = std::min<size_t>(N, 65536);
        for (size_t k = 0; k < scan_lim; ++k) {
            size_t pos = (lns_cursor + k) % N;
            int b = init_obj[pos].second;
            if (!primal_fixed_obj.count(b) && !lit_satisfied_in_model(b, coord.best_model)) {
                falsified.push_back(b);
            }
        }
        lns_cursor = (lns_cursor + scan_lim) % N;
        if (falsified.empty()) return 0;

        std::vector<uint8_t> is_free(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
        std::vector<int> free_list;
        free_list.reserve(static_cast<size_t>(lns_free_target) + 64);

        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(*primal_solver);
        int rounds = 0;
        while (static_cast<int>(CaDiCaL::GlassBox::conflicts(*primal_solver) - conf_start) < conf_budget_total &&
               !should_stop() && elapsed_sec(t_lns) < safety_wall && !coord.optimal_by_bounds() && rounds < 12) {
            ++rounds;
            for (int v : free_list) is_free[v] = 0;
            free_list.clear();

            auto mark_free = [&](int v) {
                if (v > 0 && v <= wcnf.orig_vars && !is_free[v]) {
                    is_free[v] = 1;
                    free_list.push_back(v);
                }
            };

            int seed_softs = std::min<int>(static_cast<int>(falsified.size()), 1 + static_cast<int>(lns_rng() % 12ULL));
            int anchor_b = falsified[lns_rng() % falsified.size()];
            std::vector<int> targets;
            targets.push_back(anchor_b);
            for (int s = 1; s < seed_softs; ++s) targets.push_back(falsified[lns_rng() % falsified.size()]);

            for (int b : targets) {
                if (std::abs(b) <= wcnf.orig_vars) mark_free(std::abs(b));
                else if (b > wcnf.orig_vars) {
                    size_t k = static_cast<size_t>(b - wcnf.orig_vars - 1);
                    if (k < reif_soft_idx.size()) {
                        size_t sidx = reif_soft_idx[k];
                        for (uint64_t idx = wcnf.soft_offsets[sidx]; idx < wcnf.soft_offsets[sidx + 1]; ++idx) {
                            mark_free(std::abs(wcnf.soft_lits[idx]));
                        }
                    }
                }
            }

            if (nuwls.elite_pool.size() >= 2) {
                const auto& e0 = nuwls.elite_pool[0].model;
                const auto& e1 = nuwls.elite_pool[1 + (lns_rng() % (nuwls.elite_pool.size() - 1))].model;
                int stride = std::max(1, wcnf.orig_vars / (lns_free_target * 2 + 1));
                for (int v = 1; v <= wcnf.orig_vars && static_cast<int>(free_list.size()) < lns_free_target; v += stride) {
                    if (e0[v] != e1[v]) mark_free(v);
                }
            }
            int tries = 0;
            while (static_cast<int>(free_list.size()) < lns_free_target && tries < lns_free_target * 3) {
                ++tries;
                mark_free(1 + static_cast<int>(lns_rng() % static_cast<uint64_t>(wcnf.orig_vars)));
            }

            CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
            for (int v = 1; v <= wcnf.orig_vars; ++v) {
                if (!is_free[v]) primal_solver->assume(coord.best_model[v] ? v : -v);
            }

            double rem_lns = safety_wall - elapsed_sec(t_lns);
            if (should_stop() || rem_lns <= 0.02) { primal_solver->reset_assumptions(); break; }
            WallClockTerminator lns_term(rem_lns);
            ScopedTerminator lns_guard(*primal_solver, &lns_term);
            ScopedActiveSolver lns_act(primal_solver.get());
            int call_conf = std::max(300, conf_budget_total / 5);
            primal_solver->limit("conflicts", call_conf);
            int r = primal_solver->solve();
            primal_solver->limit("conflicts", -1);
            ++sat_calls;

            if (r == 10) {
                auto m = extract_model_from(*primal_solver);
                if (coord.try_model(std::move(m))) {
                    ++lns_drops;
                    ++drops;
                    sync_primal_bound();
                    if (nuwls.eligible() && !coord.optimal_by_bounds()) {
                        local_search(80000ULL, 0.20, true);
                        sync_primal_bound();
                    }
                    falsified.erase(std::remove_if(falsified.begin(), falsified.end(), [&](int b) {
                        return lit_satisfied_in_model(b, coord.best_model);
                    }), falsified.end());
                    if (falsified.empty()) break;
                }
            } else if (r == 20) {
                lns_free_target = std::min(std::max(64, wcnf.orig_vars / 2),
                                           static_cast<int>(lns_free_target * 1.45) + 16);
            } else {
                lns_free_target = std::max(32, static_cast<int>(lns_free_target * 0.72));
            }
        }
        return drops;
    };

    // Unassumed Top-Down LSU on primal_solver (Totalizer OR WeightedAdder OR Core-Boosted NativeBoundPropagator!)
    auto run_primal_lsu = [&](int conf_budget_total, double safety_wall) -> bool {
        if (!coord.has_model || coord.optimal_by_bounds()) return false;
        if (!ensure_primal_built()) return false;
        if (!primal_uses_tot && !primal_uses_adder && !primal_uses_native) return false;
        BoundStatus init_bs = sync_primal_bound();
        if (init_bs == BoundStatus::CLOSED_GAP) return true;
        if (init_bs != BoundStatus::INSTALLED && init_bs != BoundStatus::ALREADY_SUFFICIENT) {
            return false;
        }
        if (primal_uses_native && native_prop) native_prop->sync_dual_cores(coord.dual_cores);

        auto t_lsu = std::chrono::steady_clock::now();
        if (nuwls.has_near_feas) {
            coord.trace("hint");
            CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, nuwls.near_feas_model, wcnf.orig_vars);
            nuwls.has_near_feas = false;
        } else {
            CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
        }
        size_t phase_lim = std::min<size_t>(init_obj.size(), 4000);
        std::vector<int> phased_lits;
        phased_lits.reserve(phase_lim);
        for (size_t i = 0; i < phase_lim; ++i) {
            phased_lits.push_back(init_obj[i].second);
            primal_solver->phase(-init_obj[i].second);
        }
        struct UnphaseGuard {
            CaDiCaL::Solver& s;
            const std::vector<int>& lits;
            ~UnphaseGuard() { for (int pl : lits) s.unphase(pl); }
        } lsu_unphase_guard{*primal_solver, phased_lits};

        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(*primal_solver);
        bool proved_opt = false;

        while (!should_stop() && !coord.optimal_by_bounds() && elapsed_sec(t_lsu) < safety_wall) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(*primal_solver) - conf_start);
            if (used >= conf_budget_total) break;

            BoundStatus step_bs = sync_primal_bound();
            if (step_bs == BoundStatus::CLOSED_GAP) { proved_opt = true; break; }
            if (step_bs != BoundStatus::INSTALLED && step_bs != BoundStatus::ALREADY_SUFFICIENT) {
                break;
            }
            if (!primal_has_installed_K) break;

            double rem_sec = safety_wall - elapsed_sec(t_lsu);
            if (rem_sec <= 0.04) break;
            WallClockTerminator term(rem_sec);
            primal_solver->connect_terminator(&term);
            ScopedActiveSolver lsu_act(primal_solver.get());
            primal_solver->limit("conflicts", std::max(500, conf_budget_total - used));
            int r = primal_solver->solve();
            primal_solver->limit("conflicts", -1);
            primal_solver->disconnect_terminator();
            ++sat_calls;

            if (r == 20) {
                // Completed UNSAT with ZERO assumptions under verified cost <= ub-1 -> OPTIMUM FOUND (I3)
                proved_opt = true;
                break;
            } else if (r == 10) {
                auto m = extract_model_from(*primal_solver);
                __uint128_t cost = 0;
                if (!coord.try_model(std::move(m), &cost)) {
                    std::fprintf(stderr, "FATAL [I6]: Primal LSU returned non-improving model cost=%s ub=%s!\n",
                                 glassmax::u128_to_str(cost).c_str(),
                                 glassmax::u128_to_str(coord.ub).c_str());
                    std::exit(2);
                }
                sync_primal_bound();
                CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
                if (nuwls.eligible() && !coord.optimal_by_bounds()) {
                    local_search(80000ULL, 0.20, true);
                    sync_primal_bound();
                }
            } else {
                break;
            }
        }

        return proved_opt;
    };

    size_t polosat_cursor = 0;

    // Gated Quantized-Weight Tier LSU (closes weighted primal cliff on 10^15 and >3500-soft weighted formulas!)
    __uint128_t q_lsu_scale = std::max<__uint128_t>(static_cast<__uint128_t>(1), init_max_w / static_cast<__uint128_t>(255));
    auto run_quantized_lsu = [&](int conf_budget_total, double safety_wall) -> uint64_t {
        if (all_init_unit || !coord.has_model || coord.optimal_by_bounds() || init_obj.empty()) return 0;
        if (!ensure_primal_built()) return 0;
        sync_primal_bound();

        auto t_ql = std::chrono::steady_clock::now();
        uint64_t drops = 0;

        std::vector<std::pair<uint64_t, int>> q_wlits;
        q_wlits.reserve(2048);
        uint64_t cur_q_cost = 0;

        // Find highest non-zero quantized tier (zooming down automatically when a tier hits 0)
        for (int tries = 0; tries < 8; ++tries) {
            q_wlits.clear();
            cur_q_cost = 0;
            for (const auto& [w, b] : init_obj) {
                if (primal_fixed_obj.count(b)) continue;
                __uint128_t qw128 = w / q_lsu_scale;
                if (qw128 == 0) break;  // init_obj is sorted descending by w!
                uint64_t qw_cap = static_cast<uint64_t>(std::min<__uint128_t>(qw128, static_cast<__uint128_t>(1023)));
                q_wlits.push_back({qw_cap, b});
                if (!lit_satisfied_in_model(b, coord.best_model)) cur_q_cost += qw_cap;
                if (q_wlits.size() >= 2048) break;
            }
            if (cur_q_cost > 0 && q_wlits.size() >= 2) break;
            if (q_lsu_scale <= 1) return 0;
            q_lsu_scale = std::max<__uint128_t>(static_cast<__uint128_t>(1), q_lsu_scale / 4);
        }
        if (cur_q_cost == 0 || q_wlits.size() < 2) return 0;

        WeightedAdder q_adder;
        q_adder.build(*primal_solver, primal_next_var, q_wlits);
        int act = primal_next_var++;

        CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(*primal_solver);

        while (!should_stop() && !coord.optimal_by_bounds() && elapsed_sec(t_ql) < safety_wall && cur_q_cost > 0) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(*primal_solver) - conf_start);
            if (used >= conf_budget_total) break;

            q_adder.add_leq(*primal_solver, act, cur_q_cost - 1);

            double rem_s = safety_wall - elapsed_sec(t_ql);
            if (rem_s <= 0.03) break;
            WallClockTerminator qt(rem_s);
            ScopedTerminator qg(*primal_solver, &qt);

            primal_solver->assume(act);
            primal_solver->limit("conflicts", std::max(400, conf_budget_total - used));
            int r = primal_solver->solve();
            primal_solver->limit("conflicts", -1);
            ++sat_calls;

            if (r == 10) {
                auto m = extract_model_from(*primal_solver);
                if (coord.try_model(std::move(m))) {
                    ++drops;
                    sync_primal_bound();
                    if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                        local_search(60000ULL, 0.15, true);
                        sync_primal_bound();
                    }
                    CaDiCaL::GlassBox::set_saved_model_phases(*primal_solver, coord.best_model, wcnf.orig_vars);
                }
                uint64_t new_q = 0;
                for (const auto& [qw, b] : q_wlits) {
                    if (!lit_satisfied_in_model(b, coord.best_model)) new_q += qw;
                }
                cur_q_cost = (new_q < cur_q_cost) ? new_q : (cur_q_cost - 1);
            } else if (r == 20) {
                // Current quantized tier exhausted -> zoom resolution 4x finer next wave!
                q_lsu_scale = std::max<__uint128_t>(static_cast<__uint128_t>(1), q_lsu_scale / 4);
                break;
            } else {
                break;
            }
        }

        // Permanently deactivate gated quantized adder clauses (zero residual pollution!)
        primal_solver->add(-act);
        primal_solver->add(0);
        return drops;
    };

    g_telemetry.enter(TelemetryStats::Phase::Dual);
    coord.trace("phase");
    // Stage 3: Fast Sprint MRS-Beaver on WARM CLEAN dual_solver BEFORE OLL adds a single Totalizer!
    // (Zero solver copy overhead in 0-4s -> protects dev30 5s sprint AND keeps primal/dual isolated afterwards!)
    if (!force_lsu && !force_native_prop && coord.has_model && !coord.optimal_by_bounds()) {
        int sprint_conf = (size_scale > 4.0) ? 1600 : 6000;
        double sprint_wall = (size_scale > 4.0) ? 0.50 : 1.15;
        uint64_t drops = run_beaver_wave(dual_solver, false, sprint_conf, sprint_wall, 0ULL);
        coord.trace("beaver");
        if (drops > 0 && !coord.optimal_by_bounds() && nuwls.eligible()) {
            local_search(350000ULL, 0.35, false);
        }
    }

    auto preflight_tot_advance = [&](int b, std::unordered_set<int>* batch_dests = nullptr) -> bool {
        return OllResidualBook::preflight_tot_advance(
            b, dual_solver, dual_next_var, tots, tot_owner, active_w,
            hardened_lits, primal_fixed_obj, batch_dests);
    };

    auto advance_if_totalizer = [&](int b, __uint128_t delta) -> bool {
        return OllResidualBook::advance_if_totalizer(
            b, delta, dual_solver, dual_next_var, tots, tot_owner, active_w,
            hardened_lits, primal_fixed_obj);
    };

    __uint128_t last_harden_gap = std::numeric_limits<__uint128_t>::max();
    bool dual_halted_safely = false;
    bool oll_residual_complete = true;
    auto abandon_oll_residual = [&](const char* reason) {
        oll_residual_complete = false;
        dual_halted_safely = true;
        coord.oll_lb_valid = false;
        if (trace) std::fprintf(stderr, "c OLL residual disabled (%s)\n", reason);
    };
    auto harden_above_gap = [&]() {
        if (!coord.has_model || coord.optimal_by_bounds()) return;
        if (!coord.oll_lb_valid || !oll_residual_complete || dual_halted_safely) {
            dual_ascent_and_rc_fix();
            return;
        }
        __uint128_t g_scaled = coord.oll_gap_scaled_128();
        if (g_scaled < init_max_w && g_scaled < last_harden_gap) {
            last_harden_gap = g_scaled;
            std::vector<int> to_harden;
            for (const auto& kv : active_w) {
                if (kv.second > g_scaled) to_harden.push_back(kv.first);
            }
            for (int b : to_harden) {
                auto it = active_w.find(b);
                if (it == active_w.end()) continue;
                active_w.erase(it);
                hardened_lits.insert(b);
                dual_solver.add(-b);
                dual_solver.add(0);
                if (init_w_map.count(b)) push_b_valid_orig_fixing(b);
                ++hardened_units;
            }
        }
        dual_ascent_and_rc_fix();
    };

    // 5. Pre-OLL Purely U-Valid Probing: Free Units + AtMost1 Mutexes + Conflict Clique Lifting (I2/I7)
    std::unordered_map<int, std::unordered_set<int>> mutex_adj;
    // Soft clauses too heavy to be violated act as hard clauses in the probing below.
    if (exact_track) harden_above_gap();
    if (!force_lsu && !force_native_prop && !active_w.empty() && !coord.optimal_by_bounds()) {
        auto t_probe = std::chrono::steady_clock::now();
        std::vector<int> probe_lits;
        probe_lits.reserve(active_w.size());
        for (const auto& kv : active_w) probe_lits.push_back(kv.first);
        std::sort(probe_lits.begin(), probe_lits.end(), [&](int a, int b) {
            __uint128_t wa = active_w[a], wb = active_w[b];
            return (wa != wb) ? (wa > wb) : (a < b);
        });

        size_t max_up_probes = (size_scale > 3.0) ? 450 : 2200;
        double max_up_seconds = 0.16;
        if (exact_track) {
            max_up_probes = 8000;
            max_up_seconds = 2.0;
        }
        if (probe_lits.size() > max_up_probes) probe_lits.resize(max_up_probes);

        std::unordered_map<int, std::unordered_set<int>> conflict_adj;
        std::vector<int> imp;

        for (int b : probe_lits) {
            if (should_stop() || elapsed_sec(t_probe) > max_up_seconds) break;
            auto it = active_w.find(b);
            if (it == active_w.end()) continue;

            dual_solver.assume(b);
            int pres = dual_solver.propagate();
            if (pres == 20) {
                dual_solver.reset_assumptions();
                active_w.erase(it);
                dual_solver.add(-b);
                dual_solver.add(0);
                shared_u_units.push_back(-b);
                if (primal_solver) { primal_solver->add(-b); primal_solver->add(0); }
                if (std::abs(b) <= wcnf.orig_vars) nuwls.import_fixed_lit(-b);
                ++forced_units;
                continue;
            }
            if (use_amo && (size_scale <= 3.0 || exact_track)) {
                imp.clear();
                dual_solver.implied(imp);
                for (int lit : imp) {
                    int other = -lit;
                    if (other != b && active_w.find(other) != active_w.end()) {
                        mutex_adj[b].insert(other);
                        mutex_adj[other].insert(b);
                    }
                }
            }
            dual_solver.reset_assumptions();

            dual_solver.assume(-b);
            int sprop = dual_solver.propagate();
            if (sprop == 20) {
                dual_solver.reset_assumptions();
                __uint128_t w = it->second;
                coord.oll_lb_scaled += w;
                dual_lb_orig += w;
                coord.dual_orig_lb_scaled = std::max<__uint128_t>(coord.dual_orig_lb_scaled, dual_lb_orig);
                orig_used_w[b] += w;
                active_w.erase(it);
                dual_solver.add(b);
                dual_solver.add(0);
                shared_u_units.push_back(b);
                if (primal_solver) { primal_solver->add(b); primal_solver->add(0); }
                if (std::abs(b) <= wcnf.orig_vars) nuwls.import_fixed_lit(b);
                ++forced_units;
                continue;
            }
            if (use_amo && (size_scale <= 3.0 || exact_track)) {
                imp.clear();
                dual_solver.implied(imp);
                for (int other : imp) {
                    if (other != b && active_w.find(other) != active_w.end()) {
                        conflict_adj[b].insert(other);
                        conflict_adj[other].insert(b);
                    }
                }
            }
            dual_solver.reset_assumptions();
        }

        if (!conflict_adj.empty() && !coord.optimal_by_bounds()) {
            std::vector<int> cands;
            cands.reserve(conflict_adj.size());
            for (const auto& kv : conflict_adj) {
                if (active_w.count(kv.first)) cands.push_back(kv.first);
            }
            std::sort(cands.begin(), cands.end(), [&](int a, int b) {
                size_t da = conflict_adj[a].size(), db = conflict_adj[b].size();
                if (da != db) return da > db;
                __uint128_t wa = active_w.count(a) ? active_w[a] : static_cast<__uint128_t>(0);
                __uint128_t wb = active_w.count(b) ? active_w[b] : static_cast<__uint128_t>(0);
                return (wa != wb) ? (wa > wb) : (a < b);
            });

            // The exact track searches for a good clique cover first and then takes
            // its cliques in order. Otherwise each seed grows one greedy clique.
            std::vector<std::vector<int>> planned;
            if (exact_track) {
                std::vector<glassmax_v3::CliqueCover::Weight> weights;
                std::unordered_map<int, int> index;
                std::sort(cands.begin(), cands.end());
                for (int b : cands) { index[b] = static_cast<int>(weights.size()); weights.push_back(active_w[b]); }
                glassmax_v3::CliqueCover cover(std::move(weights));
                for (int b : cands) {
                    for (int nb : conflict_adj[b]) {
                        auto it = index.find(nb);
                        if (it != index.end()) cover.add_edge(index[b], it->second);
                    }
                }
                const __uint128_t gap = coord.has_model ? coord.oll_gap_scaled_128() : std::numeric_limits<__uint128_t>::max();
                for (const auto& c : cover.solve(1.0, gap, 12345, [&]() { return should_stop(); })) {
                    planned.emplace_back();
                    for (int v : c.members) planned.back().push_back(cands[static_cast<size_t>(v)]);
                }
                cands.assign(planned.size(), 0);
            }
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                if (coord.optimal_by_bounds()) break;
                std::vector<int> clique;
                if (exact_track) {
                    for (int b : planned[ci]) if (active_w.count(b)) clique.push_back(b);
                } else {
                    const int seed = cands[ci];
                    if (!active_w.count(seed)) continue;
                    clique.push_back(seed);
                    for (int nb : conflict_adj[seed]) {
                        if (!active_w.count(nb)) continue;
                        bool fits = true;
                        for (int m : clique) {
                            if (conflict_adj[nb].find(m) == conflict_adj[nb].end()) { fits = false; break; }
                        }
                        if (fits) clique.push_back(nb);
                    }
                }
                if (clique.size() < 2) continue;

                __uint128_t w_min = std::numeric_limits<__uint128_t>::max();
                for (int b : clique) w_min = std::min<__uint128_t>(w_min, active_w[b]);
                if (w_min == 0) continue;

                coord.oll_lb_scaled += static_cast<__uint128_t>(clique.size() - 1) * w_min;
                for (int b : clique) {
                    auto it = active_w.find(b);
                    it->second -= w_min;
                    if (it->second == 0) active_w.erase(it);
                }
                int q = dual_next_var++;
                for (int b : clique) dual_solver.add(-b);
                dual_solver.add(q);
                dual_solver.add(0);
                active_w[q] += w_min;
                ++lifted_cliques;

                // Record clique edges as U-valid dual cores for dual ascent & NativeBoundPropagator!
                __uint128_t d_orig = w_min;
                for (int b : clique) {
                    auto wit = init_w_map.find(b);
                    if (wit == init_w_map.end()) { d_orig = 0; break; }
                    __uint128_t used = orig_used_w.count(b) ? orig_used_w[b] : static_cast<__uint128_t>(0);
                    d_orig = std::min<__uint128_t>(d_orig, (wit->second > used) ? (wit->second - used) : static_cast<__uint128_t>(0));
                }
                if (d_orig > 0) {
                    dual_lb_orig += static_cast<__uint128_t>(clique.size() - 1) * d_orig;
                    coord.dual_orig_lb_scaled = std::max<__uint128_t>(coord.dual_orig_lb_scaled, dual_lb_orig);
                    for (int b : clique) orig_used_w[b] += d_orig;
                    if (clique.size() == 2 && coord.dual_cores.size() < 512) {
                        coord.dual_cores.push_back({clique, d_orig});
                    }
                }
            }
        }
    }

    harden_above_gap();
    if (coord.optimal_by_bounds()) {
        coord.claim_optimum("preproc", false, format_stats("preproc").c_str());
    }

    auto is_amo_clique = [&](const std::vector<int>& core) -> bool {
        if (!use_amo || core.size() < 2) return false;
        for (size_t i = 0; i < core.size(); ++i) {
            auto it = mutex_adj.find(core[i]);
            if (it == mutex_adj.end()) return false;
            for (size_t j = i + 1; j < core.size(); ++j) {
                if (it->second.find(core[j]) == it->second.end()) return false;
            }
        }
        return true;
    };

    // 6. Shuffled Trimming + Single-Pass Deletion Minimization
    std::mt19937 trim_rng(20270801U);
    double minimize_seconds = 0.0, core_seconds = 0.0;
    // Shrinking and exhaustion ask whether a query fails quickly. Without this limit, a
    // query that does not fail ends in a full assignment, which is slow on large formulas.
    constexpr int kCheckDecisions = 1000;
    const bool cheap_checks = exact_track && nh > 100000;
    auto minimize_core = [&](std::vector<int>& core, uint64_t core_confs) {
        if (!use_min || core.size() <= 1 || should_stop()) return;
        SignalTerminator min_term;
        ScopedTerminator min_guard(dual_solver, &min_term);
        const auto min_start = std::chrono::steady_clock::now();
        struct Charge {
            double& total;
            std::chrono::steady_clock::time_point since;
            ~Charge() { total += elapsed_sec(since); }
        } charge{minimize_seconds, min_start};
        auto limited_solve = [&](int confs) {
            dual_solver.limit("conflicts", confs);
            if (cheap_checks) dual_solver.limit("decisions", kCheckDecisions);
            const int res = dual_solver.solve();
            dual_solver.limit("conflicts", -1);
            if (cheap_checks) dual_solver.limit("decisions", -1);
            return res;
        };
        
        int trim_budget = std::clamp(static_cast<int>(core_confs / 4 + 35), 40, 180);
        for (int tr = 0; tr < 4 && core.size() > 1 && !should_stop(); ++tr) {
            if (tr == 0) std::reverse(core.begin(), core.end());
            else std::shuffle(core.begin(), core.end(), trim_rng);

            for (int b : core) dual_solver.assume(-b);
            int tres = limited_solve(trim_budget);
            if (tres == 20) {
                std::vector<int> shrunk; shrunk.reserve(core.size());
                for (int b : core) if (dual_solver.failed(-b)) shrunk.push_back(b);
                if (shrunk.empty()) { core.clear(); return; }
                bool improved = (shrunk.size() < core.size());
                core = std::move(shrunk);
                if (!improved && tr >= 1) break;
            } else {
                break;
            }
        }

        // Drop what unit propagation alone proves unnecessary. This never builds a full
        // assignment, so it stays cheap on large formulas and for large cores.
        if (exact_track && core.size() > 2) {
            std::sort(core.begin(), core.end(), [&](int a, int b) {
                auto ia = active_w.find(a), ib = active_w.find(b);
                const __uint128_t wa = ia == active_w.end() ? 0 : ia->second, wb = ib == active_w.end() ? 0 : ib->second;
                return (wa != wb) ? (wa < wb) : (a < b);
            });
            size_t tries = std::min<size_t>(core.size(), 200000 / core.size() + 1);
            for (size_t i = 0; i < core.size() && core.size() > 2 && tries > 0 && !should_stop(); --tries) {
                for (size_t j = 0; j < core.size(); ++j) if (j != i) dual_solver.assume(-core[j]);
                const bool conflict = dual_solver.propagate() == 20;
                if (conflict) core.erase(core.begin() + static_cast<std::ptrdiff_t>(i));
                else ++i;
                dual_solver.reset_assumptions();
            }
        }

        if (core.size() <= 2 || core.size() > 128) {
            std::sort(core.begin(), core.end());
            return;
        }

        std::sort(core.begin(), core.end(), [&](int a, int b) {
            __uint128_t wa = active_w.count(a) ? active_w[a] : static_cast<__uint128_t>(0);
            __uint128_t wb = active_w.count(b) ? active_w[b] : static_cast<__uint128_t>(0);
            return (wa != wb) ? (wa < wb) : (a < b);
        });

        int conf_budget = std::clamp(static_cast<int>(core_confs / 6 + 20), 25, 90);
        if (core.size() > 20) {
            size_t chunk = std::max<size_t>(4, core.size() / 8);
            size_t pos = 0;
            while (pos < core.size() && core.size() > 12 && !should_stop()) {
                size_t end = std::min(core.size(), pos + chunk);
                for (size_t j = 0; j < core.size(); ++j) {
                    if (j < pos || j >= end) dual_solver.assume(-core[j]);
                }
                int mres = limited_solve(conf_budget);
                if (mres == 20) {
                    std::vector<int> shrunk; shrunk.reserve(core.size() - (end - pos));
                    for (size_t j = 0; j < core.size(); ++j) {
                        if ((j < pos || j >= end) && dual_solver.failed(-core[j])) shrunk.push_back(core[j]);
                    }
                    if (shrunk.empty()) { core.clear(); return; }
                    core = std::move(shrunk);
                    chunk = std::max<size_t>(2, core.size() / 8);
                } else {
                    pos = end;
                }
            }
        }

        std::unordered_set<int> essential;
        int attempts = 0;
        int undecided = 0;  // Checks in a row that ran out of budget: the rest rarely do better.
        size_t i = 0;
        while (i < core.size() && core.size() > 2 && attempts < 24 && !should_stop() &&
               !(cheap_checks && undecided >= 3)) {
            int cand = core[i];
            if (essential.count(cand)) { ++i; continue; }
            ++attempts;
            for (size_t j = 0; j < core.size(); ++j) if (j != i) dual_solver.assume(-core[j]);
            int mres = limited_solve(conf_budget);
            undecided = mres == 0 ? undecided + 1 : 0;
            if (mres == 20) {
                std::vector<int> shrunk; shrunk.reserve(core.size() - 1);
                for (size_t j = 0; j < core.size(); ++j) {
                    if (j != i && dual_solver.failed(-core[j])) shrunk.push_back(core[j]);
                }
                if (shrunk.empty()) { core.clear(); return; }
                core = std::move(shrunk);
                if (i >= core.size()) break;
            } else {
                if (mres == 10) essential.insert(cand);
                ++i;
            }
        }
        std::sort(core.begin(), core.end());
    };

    __uint128_t strat_thresh = 1;
    __uint128_t max_active_w = 1;
    for (const auto& kv : active_w) {
        if (kv.second > strat_thresh) strat_thresh = kv.second;
    }
    max_active_w = strat_thresh;

    // The exact track keeps two core-guided proofs on one solver: one lowers the weights
    // level by level, the other mixes them early. Which one closes the gap depends on the
    // formula. Counters only define new variables and all units hold for every solution
    // that is no worse than the incumbent, so what one proof learns is valid in the other.
    struct ParkedProof {
        decltype(active_w) weights;
        std::vector<Totalizer> tots;
        std::unordered_map<int, TotRef> owner;
        __uint128_t threshold, harden_gap;
    };
    bool mix_weights = false, levels_matter = false;
    std::optional<ParkedProof> parked;
    if (exact_track && tots.empty() && (!all_init_unit || force_switch_proof)) {
        parked.emplace(ParkedProof{active_w, {}, {}, strat_thresh, last_harden_gap});
        coord.parked_lb_scaled = coord.oll_lb_scaled;
    }

    // Separable Lexicographic + Diversity-Aware Stratification
    auto lower_strat = [&]() {
        std::vector<__uint128_t> wts;
        wts.reserve(active_w.size());
        for (const auto& kv : active_w) {
            if (kv.second < strat_thresh) wts.push_back(kv.second);
        }
        if (wts.empty()) { strat_thresh = 1; return; }
        std::sort(wts.begin(), wts.end(), std::greater<__uint128_t>());

        __uint128_t total_below = 0;
        for (__uint128_t w : wts) total_below += w;
        __uint128_t prefix_sum = 0;
        __uint128_t lexicographic = 0;
        for (size_t i = 0; i < wts.size(); ) {
            __uint128_t w = wts[i];
            size_t j = i;
            while (j < wts.size() && wts[j] == w) { prefix_sum += wts[j]; ++j; }
            __uint128_t suffix_sum = total_below - prefix_sum;
            if (w > suffix_sum && j < wts.size()) {
                if (exact_track && !mix_weights) { lexicographic = w; break; }
                strat_thresh = w;  // Exact lexicographic tier!
                return;
            }
            i = j;
        }
        // Diversity-aware lowering: include enough distinct weights per stratum
        size_t distinct_cnt = 1;
        __uint128_t cand = wts[0];
        for (size_t i = 1; i < wts.size(); ++i) {
            if (wts[i] != wts[i - 1]) {
                ++distinct_cnt;
                cand = wts[i];
                if (distinct_cnt >= 3 && i >= wts.size() / 6) break;
            }
        }
        // A lexicographic tier far down the list would skip every level above it, and
        // cores of mixed weights raise the bound only by their lightest member.
        strat_thresh = std::max<__uint128_t>({1, lexicographic, std::min<__uint128_t>(wts[0], std::max<__uint128_t>(cand, strat_thresh / 2))});
        if (lexicographic > 0 && strat_thresh > lexicographic) levels_matter = true;
    };

    double exhaust_hit_rate = 0.5;

    // Reversible Gated Loandra Residual Switch (admitted by predicted clause size, Rule 3!)
    auto try_reversible_loandra = [&](int conf_budget) -> bool {
        if (dual_halted_safely || !coord.has_model || coord.optimal_by_bounds()) return false;
        if (!coord.oll_lb_valid || !oll_residual_complete) return false;
        bool all_unit = true;
        for (const auto& kv : active_w) if (kv.second != 1) { all_unit = false; break; }
        __uint128_t g_scaled = coord.oll_gap_scaled_128();
        if (!all_unit || g_scaled == 0 || g_scaled > 32) return false;

        int gap_init = static_cast<int>(g_scaled);
        std::vector<int> res_lits;
        res_lits.reserve(active_w.size() * 2);
        std::unordered_set<int> res_seen;
        std::unordered_set<size_t> seen_tids;
        for (const auto& kv : active_w) {
            int b = kv.first;
            auto it = tot_owner.find(b);
            if (it == tot_owner.end()) {
                if (!res_seen.insert(b).second) return false;
                res_lits.push_back(b);
            } else {
                size_t tid = it->second.tot_id;
                if (!seen_tids.insert(tid).second) return false;
                int start_k = it->second.bound_1idx;
                int end_k = std::min(tots[tid].size(), start_k + gap_init - 1);
                for (int bk = start_k; bk <= end_k; ++bk) {
                    int olit = checked_tot_output(tots[tid], dual_solver, dual_next_var, bk);
                    if (!res_seen.insert(olit).second) return false;
                    res_lits.push_back(olit);
                }
            }
        }
        size_t pred_cl = res_lits.size() * static_cast<size_t>(gap_init) * 2ULL;
        if (res_lits.size() < 2 || pred_cl > std::max<size_t>(60000, live_clauses_est / 3)) return false;

        std::sort(res_lits.begin(), res_lits.end());
        Totalizer res_tot(res_lits);
        int loandra_act = dual_next_var++;
        glassmax_v3::ActRetireGuard loandra_guard(dual_solver, loandra_act);

        uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
        while (!coord.optimal_by_bounds()) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(dual_solver) - c0);
            if (used >= conf_budget) break;
            int k = static_cast<int>(coord.oll_gap_scaled());
            if (k <= 0) return true;
            if (k > res_tot.size()) break;
            int out_k = checked_tot_output(res_tot, dual_solver, dual_next_var, k);
            dual_solver.add(-loandra_act);
            dual_solver.add(-out_k);
            dual_solver.add(0);

            if (should_stop()) return false;
            SignalTerminator sig_t;
            dual_solver.connect_terminator(&sig_t);
            dual_solver.assume(loandra_act);
            dual_solver.limit("conflicts", std::max(500, conf_budget - used));
            ++sat_calls;
            int sres = dual_solver.solve();
            dual_solver.limit("conflicts", -1);
            dual_solver.disconnect_terminator();

            if (sres == 20) return true;
            else if (sres == 10) {
                auto m = extract_model_from(dual_solver);
                if (!coord.try_model(std::move(m))) {
                    std::fprintf(stderr, "FATAL [I6]: Reversible Loandra returned non-improving model!\n");
                    std::exit(2);
                }
                sync_primal_bound();
            } else {
                break;
            }
        }
        return coord.optimal_by_bounds();
    };

    // Single Work-Budgeted OLL Dual Slice (real conflict tracking + native CaDiCaL probe/vivify)
    bool dual_inproc_enabled = false;
    // Every window consumer uses the original objective size, even after peeling.
    const bool window_eligible = !exact_track && init_obj.size() <= 100000;
    std::vector<int> hot_core_lits;
    std::unordered_set<int> hot_core_seen;

    // A long call that assumes every penalty away hints that the lower bound is already
    // exact. Assumptions keep the solver from simplifying with them, so also solve a copy
    // that has the penalties fixed to false. A model of the copy costs exactly the lower
    // bound. Beyond a short first try, the copy gets no more time than the long calls took.
    // It carries on where it stopped until a new core changes the penalties.
    double stalled_seconds = 0.0, tight_seconds = 0.0;
    double tight_credit = g_has_global_deadline ? std::clamp(0.05 * seconds_to_deadline(), 0.0, 10.0) : 10.0;
    std::unique_ptr<CaDiCaL::Solver> tight_copy;
    uint64_t tight_cores = 0, tight_refuted_cores = std::numeric_limits<uint64_t>::max();
    auto try_tight_bound = [&]() -> void {
        const double limit = std::min(tight_credit + stalled_seconds - tight_seconds,
                                      g_has_global_deadline ? seconds_to_deadline() : 1e9);
        if (tight_refuted_cores == cores_found || limit < 0.05 || !glassmax::rss_budget_ok(256, 1024)) return;
        const auto t_tight = std::chrono::steady_clock::now();
        if (!tight_copy || tight_cores != cores_found) {
            tight_copy = std::make_unique<CaDiCaL::Solver>();
            CaDiCaL::GlassBox::copy_formula(dual_solver, *tight_copy);
            tight_cores = cores_found;
        }
        CaDiCaL::Solver& copy = *tight_copy;
        __uint128_t w_min = std::numeric_limits<__uint128_t>::max();
        for (const auto& [b, w] : active_w) {
            w_min = std::min<__uint128_t>(w_min, w);
            if (copy.fixed(b) == -1) continue;
            copy.add(-b);
            copy.add(0);
        }
        WallClockTerminator term(limit);
        copy.connect_terminator(&term);
        const int res = copy.solve();
        copy.disconnect_terminator();
        tight_seconds += elapsed_sec(t_tight);
        if (g_telemetry.enabled) {
            std::fprintf(stderr, "c tight bound t=%.3f limit=%.3f seconds=%.3f result=%d cores=%llu\n", elapsed_sec(t_start),
                         limit, elapsed_sec(t_tight), res, static_cast<unsigned long long>(cores_found));
        }
        if (res == 10) {
            coord.try_model(extract_model_from(copy));
            sync_primal_bound();
        } else if (res == 20) {
            tight_refuted_cores = cores_found;
            tight_copy.reset();
            // Any solution pays at least one more penalty than the lower bound counts.
            if (coord.oll_gap_scaled_128() <= w_min) {
                coord.claim_optimum("tight_bound", true, format_stats("tight_bound").c_str());
            }
        }
    };

    auto switch_proof = [&]() {
        std::swap(active_w, parked->weights);
        std::swap(tots, parked->tots);
        std::swap(tot_owner, parked->owner);
        std::swap(strat_thresh, parked->threshold);
        std::swap(last_harden_gap, parked->harden_gap);
        std::swap(coord.oll_lb_scaled, coord.parked_lb_scaled);
        mix_weights = !mix_weights;
        tight_copy.reset();
        tight_refuted_cores = std::numeric_limits<uint64_t>::max();
        if (trace) std::fprintf(stderr, "[t=%.3f] switch proof: mixed=%d\n", elapsed_sec(t_start), mix_weights);
    };

    auto run_dual_oll_slice = [&](int conf_budget, double safety_wall) -> void {
        if (dual_halted_safely || !oll_residual_complete || !coord.oll_lb_valid || coord.optimal_by_bounds()) return;
        ScopedVerifyCaller vc_oll(TelemetryStats::VC_OLL);

        // Restore CaDiCaL's effort-proportional probe & vivify during deep dual search
        if (!dual_inproc_enabled && cores_found >= 4 && nh <= 3000000) {
            CaDiCaL::GlassBox::set_search_inproc(dual_solver, false, false, false, true, true);
            dual_inproc_enabled = true;
        }

        auto t_slice = std::chrono::steady_clock::now();
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(dual_solver);

        while (!should_stop() && !dual_halted_safely && oll_residual_complete && coord.oll_lb_valid &&
               !coord.optimal_by_bounds() && elapsed_sec(t_slice) < safety_wall) {
            int used_conf = static_cast<int>(CaDiCaL::GlassBox::conflicts(dual_solver) - conf_start);
            if (used_conf >= conf_budget) return;

            if (force_switch_proof && parked) switch_proof();
            harden_above_gap();
            if (coord.optimal_by_bounds()) return;

            if (active_w.empty()) {
                if (!coord.has_model) {
                    SignalTerminator st;
                    ScopedTerminator sg(dual_solver, &st);
                    int r0 = dual_solver.solve();
                    if (r0 == 10) coord.try_model(extract_model_from(dual_solver));
                    else if (r0 == 20) { emit_unsat_and_exit(); }
                    else return;
                }
                if (coord.optimal_by_bounds()) return;
                dual_halted_safely = true;
                return;
            }

            if (coord.oll_lb_valid && cores_found >= 25 && tots.size() >= 15 && coord.oll_gap_scaled_128() <= 24) {
                if (try_reversible_loandra(std::max(3000, conf_budget / 2))) {
                    coord.claim_optimum("loandra_res_ub", true, format_stats("loandra_res_ub").c_str());
                }
                if (elapsed_sec(t_slice) >= safety_wall) return;
            }

            std::vector<int> stratum;
            stratum.reserve(active_w.size());
            if (all_init_unit && strat_thresh <= 1ULL) {
                // O(N) linear partition (zero hash-lookup sort!) — puts original softs before Totalizer outputs
                std::vector<int> tot_lits_tmp;
                tot_lits_tmp.reserve(tots.size() + 16);
                for (const auto& kv : active_w) {
                    if (tot_owner.find(kv.first) == tot_owner.end()) stratum.push_back(kv.first);
                    else tot_lits_tmp.push_back(kv.first);
                }
                stratum.insert(stratum.end(), tot_lits_tmp.begin(), tot_lits_tmp.end());
            } else {
                struct StratEntry { uint8_t is_tot; __uint128_t w; int lit; };
                std::vector<StratEntry> entries;
                entries.reserve(active_w.size());
                for (const auto& kv : active_w) {
                    if (kv.second >= strat_thresh) {
                        uint8_t ist = (tot_owner.find(kv.first) != tot_owner.end()) ? 1U : 0U;
                        entries.push_back({ist, kv.second, kv.first});
                    }
                }
                if (entries.empty() && strat_thresh > 1) { lower_strat(); continue; }
                std::sort(entries.begin(), entries.end(), [](const StratEntry& a, const StratEntry& b) {
                    if (a.is_tot != b.is_tot) return a.is_tot < b.is_tot;
                    if (a.w != b.w) return a.w > b.w;
                    return a.lit < b.lit;
                });
                for (const auto& e : entries) stratum.push_back(e.lit);
            }

            std::unordered_set<int> excluded;
            bool extracted_any_core = false;

            while (!should_stop() && !dual_halted_safely && oll_residual_complete && coord.oll_lb_valid &&
                   elapsed_sec(t_slice) < safety_wall && !coord.optimal_by_bounds()) {
                int rem_conf = conf_budget - static_cast<int>(CaDiCaL::GlassBox::conflicts(dual_solver) - conf_start);
                if (rem_conf <= 0) return;

                std::vector<int> round_assump;
                round_assump.reserve(stratum.size());
                for (int b : stratum) {
                    if (!excluded.count(b) && active_w.count(b)) round_assump.push_back(b);
                }
                if (round_assump.empty() && extracted_any_core) break;
                if (force_tight_bound && coord.has_model && round_assump.size() == active_w.size()) {
                    stalled_seconds += 1.0;
                    try_tight_bound();
                    if (coord.optimal_by_bounds()) return;
                }

                for (int b : round_assump) dual_solver.assume(-b);

                ++sat_calls;
                uint64_t call_c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
                double t_call = elapsed_sec(t_start);
                int res = 0;

                if (coord.has_model) {
                    double rem_w = safety_wall - elapsed_sec(t_slice);
                    if (rem_w <= 0.02) { dual_solver.reset_assumptions(); return; }
                    WallClockTerminator slice_term(rem_w);
                    dual_solver.connect_terminator(&slice_term);
                    dual_solver.limit("conflicts", rem_conf);
                    res = dual_solver.solve();
                    dual_solver.limit("conflicts", -1);
                    dual_solver.disconnect_terminator();
                } else {
                    SignalTerminator nm_t;
                    ScopedTerminator nm_g(dual_solver, &nm_t);
                    res = dual_solver.solve();
                }

                uint64_t core_confs = CaDiCaL::GlassBox::conflicts(dual_solver) - call_c0;
                core_seconds += elapsed_sec(t_start) - t_call;

                if (trace) {
                    std::fprintf(stderr, "[t=%.3f] call=%llu dt=%.3fs conf=%llu res=%d assump=%zu lb=%s ub=%s active=%zu tots=%zu strat=%s\n",
                                 elapsed_sec(t_start), static_cast<unsigned long long>(sat_calls),
                                 elapsed_sec(t_start) - t_call, static_cast<unsigned long long>(core_confs),
                                 res, round_assump.size(),
                                 glassmax::u128_to_str(coord.real_lb_128()).c_str(),
                                 coord.has_model ? glassmax::u128_to_str(coord.ub).c_str() : "0",
                                 active_w.size(), tots.size(), glassmax::u128_to_str(strat_thresh).c_str());
                }

                if (res == 0) {
                    if (exact_track && coord.has_model && round_assump.size() == active_w.size() && !should_stop()) {
                        stalled_seconds += elapsed_sec(t_start) - t_call;
                        try_tight_bound();
                    }
                    return;  // I8: interrupted call yields nothing
                } else if (res == 10) {
                    auto model = extract_model_from(dual_solver);
                    bool feas = false;
                    bool imp = coord.try_model(std::move(model), nullptr, &feas);
                    if (!feas) {
                        std::fprintf(stderr, "FATAL [I1]: Dual SAT model violates hard clause!\n");
                        std::exit(2);
                    }
                    if (imp) {
                        sync_primal_bound();
                        if (nuwls.eligible() && !coord.optimal_by_bounds()) {
                            local_search(80000ULL, 0.20, true);
                            sync_primal_bound();
                        }
                        harden_above_gap();
                    }

                    if (coord.optimal_by_bounds()) return;

                    if (!extracted_any_core) {
                        if (strat_thresh <= 1) {
                            std::fprintf(stderr, "WARN [I3/I4]: OLL SAT at strat=1 with lb=%s < ub=%s; invalidating OLL bound & halting dual.\n",
                                         glassmax::u128_to_str(coord.real_lb_128()).c_str(),
                                         glassmax::u128_to_str(coord.ub).c_str());
                            abandon_oll_residual("inconsistent bound");
                            if (g_strict_mode) std::exit(2);
                            return;
                        }
                        lower_strat();
                    }
                    break;

                } else if (res == 20) {
                    std::vector<int> core;
                    for (int b : round_assump) {
                        if (dual_solver.failed(-b)) core.push_back(b);
                    }
                    if (core.empty()) {
                        if (coord.has_model) {
                            coord.claim_optimum("oll_b_unsat", true, format_stats("oll_b_unsat").c_str());
                        }
                        emit_unsat_and_exit();
                    }

                    minimize_core(core, core_confs);
                    // Shrinking the core can prove some of its literals false. They add nothing to it.
                    std::erase_if(core, [&](int b) { return hardened_lits.count(b) || dual_solver.fixed(b) == -1; });
                    if (core.empty()) {
                        if (coord.has_model) {
                            coord.claim_optimum("oll_b_unsat", true, format_stats("oll_b_unsat").c_str());
                        }
                        emit_unsat_and_exit();
                    }

                    std::sort(core.begin(), core.end());
                    core.erase(std::unique(core.begin(), core.end()), core.end());
                    __uint128_t w_min = std::numeric_limits<__uint128_t>::max();
                    bool core_valid = true;
                    for (int b : core) {
                        auto itw = active_w.find(b);
                        if (itw == active_w.end() || itw->second == 0) { core_valid = false; break; }
                        w_min = std::min<__uint128_t>(w_min, itw->second);
                    }
                    if (should_stop()) return;
                    if (!core_valid || w_min == 0) {
                        abandon_oll_residual("invalid core");
                        return;
                    }

                    {
                        std::unordered_set<int> batch_dests;
                        batch_dests.reserve(core.size() * 2 + 4);
                        bool pre_ok = true;
                        for (int b : core) {
                            if (!preflight_tot_advance(b, &batch_dests)) { pre_ok = false; break; }
                        }
                        if (!pre_ok) {
                            abandon_oll_residual("totalizer preflight");
                            return;
                        }
                    }

                    const bool amo = (core.size() > 1) && is_amo_clique(core);
                    if (core.size() > 1 && !amo && (cores_found >= 5 || core.size() > 512) &&
                        !glassmax::rss_budget_ok(32, 900)) {
                        dual_halted_safely = true;
                        return;
                    }

                    // Proportional core bumping: share = (w_min / |core|) / max_active_w
                    double lb_share = (static_cast<double>(w_min) / static_cast<double>(core.size())) /
                                      std::max(1.0, static_cast<double>(max_active_w));
                    CaDiCaL::GlassBox::bump_core_literals_weighted(dual_solver, core, lb_share);

                    ++cores_found;
                    extracted_any_core = true;
                    for (int b : core) {
                        excluded.insert(b);
                        if (window_eligible && hot_core_lits.size() < 4096 && init_w_map.count(b) && hot_core_seen.insert(b).second) {
                            hot_core_lits.push_back(b);
                        }
                    }

                    if (trace) {
                        std::fprintf(stderr, "[t=%.3f]   core#%llu sz=%zu wmin=%s shrink=%.2fs find=%.2fs\n",
                                     elapsed_sec(t_start), static_cast<unsigned long long>(cores_found),
                                     core.size(), glassmax::u128_to_str(w_min).c_str(), minimize_seconds, core_seconds);
                    }

                    // Record original-soft core for dual multipliers, dual ascent, and NativeBoundPropagator (I7)
                    {
                        bool all_orig = true;
                        __uint128_t d_orig = std::numeric_limits<__uint128_t>::max();
                        for (int b : core) {
                            auto wit = init_w_map.find(b);
                            if (wit == init_w_map.end()) { all_orig = false; break; }
                            __uint128_t used = orig_used_w.count(b) ? orig_used_w[b] : static_cast<__uint128_t>(0);
                            d_orig = std::min<__uint128_t>(d_orig, (wit->second > used) ? (wit->second - used) : static_cast<__uint128_t>(0));
                        }
                        if (all_orig && core.size() >= 2 && core.size() <= 96 && coord.dual_cores.size() < 512) {
                            if (d_orig > 0) {
                                dual_lb_orig += d_orig;
                                coord.dual_orig_lb_scaled = std::max<__uint128_t>(coord.dual_orig_lb_scaled, dual_lb_orig);
                                for (int b : core) orig_used_w[b] += d_orig;
                            }
                            coord.dual_cores.push_back({core, d_orig});
                        }
                    }

                    bool prev_res_complete = oll_residual_complete;
                    oll_residual_complete = false;
                    if (core.size() == 1) {
                        int b = core[0];
                        __uint128_t w = active_w[b];
                        active_w.erase(b);
                        bool adv_ok = advance_if_totalizer(b, w);
                        coord.oll_lb_scaled += w;
                        dual_solver.add(b);
                        dual_solver.add(0);
                        if (init_w_map.count(b) && primal_solver) {
                            primal_solver->add(b);
                            primal_solver->add(0);
                        }
                        if (std::abs(b) <= wcnf.orig_vars) nuwls.import_fixed_lit(b);
                        if (!adv_ok) {
                            abandon_oll_residual("totalizer advance");
                            return;
                        }
                        oll_residual_complete = prev_res_complete;
                    } else {
                        bool adv_ok = true;
                        for (int b : core) {
                            auto it = active_w.find(b);
                            it->second -= w_min;
                            if (it->second == 0) active_w.erase(it);
                            if (!advance_if_totalizer(b, w_min)) adv_ok = false;
                        }
                        coord.oll_lb_scaled += w_min;
                        if (!adv_ok) {
                            abandon_oll_residual("totalizer advance");
                            return;
                        }

                        if (amo) {
                            ++amo_cores;
                            for (int b : core) dual_solver.add(b);
                            dual_solver.add(0);
                            oll_residual_complete = prev_res_complete;
                        } else {
                            size_t new_tid = tots.size();
                            tots.emplace_back(core);

                            // Core exhaustion proportional to actual core-finding conflicts & success rate!
                            int bound = 2;
                            int exhaust_budget = std::clamp(
                                static_cast<int>((static_cast<double>(core_confs) * 0.25 + 12.0) * (0.3 + exhaust_hit_rate)),
                                10, 400);
                            bool tot_res_added = false;
                            while (bound <= tots[new_tid].size()) {
                                int out_k = checked_tot_output(tots[new_tid], dual_solver, dual_next_var, bound);
                                if (!use_exhaust) {
                                    if (hardened_lits.count(out_k) || dual_solver.fixed(out_k) == -1) {
                                        tot_res_added = true;  // Never costs anything: nothing to track.
                                    } else if (!primal_fixed_obj.count(out_k) &&
                                        tot_owner.find(out_k) == tot_owner.end() &&
                                        active_w.find(out_k) == active_w.end()) {
                                        active_w[out_k] += w_min;
                                        tot_owner[out_k] = {new_tid, bound};
                                        tot_res_added = true;
                                    }
                                    break;
                                }

                                dual_solver.assume(-out_k);
                                int eres = dual_solver.propagate();
                                dual_solver.reset_assumptions();

                                if (eres != 20 && exhaust_budget > 0 && !should_stop() && (bound - 2) < 16) {
                                    SignalTerminator ex_t;
                                    ScopedTerminator ex_g(dual_solver, &ex_t);
                                    dual_solver.assume(-out_k);
                                    dual_solver.limit("conflicts", exhaust_budget);
                                    if (cheap_checks) dual_solver.limit("decisions", kCheckDecisions);
                                    eres = dual_solver.solve();
                                    dual_solver.limit("conflicts", -1);
                                    if (cheap_checks) dual_solver.limit("decisions", -1);
                                }

                                if (eres == 20) {
                                    coord.oll_lb_scaled += w_min;
                                    dual_solver.add(out_k);
                                    dual_solver.add(0);
                                    ++exhausted_steps;
                                    exhaust_hit_rate = 0.85 * exhaust_hit_rate + 0.15;
                                    ++bound;
                                    if (coord.optimal_by_bounds()) break;
                                } else {
                                    exhaust_hit_rate = 0.85 * exhaust_hit_rate;
                                    if (eres == 10) {
                                        if (coord.try_model(extract_model_from(dual_solver))) {
                                            sync_primal_bound();
                                        }
                                    }
                                    if (hardened_lits.count(out_k) || dual_solver.fixed(out_k) == -1) {
                                        tot_res_added = true;  // Never costs anything: nothing to track.
                                    } else if (!primal_fixed_obj.count(out_k) &&
                                        tot_owner.find(out_k) == tot_owner.end() &&
                                        active_w.find(out_k) == active_w.end()) {
                                        active_w[out_k] += w_min;
                                        tot_owner[out_k] = {new_tid, bound};
                                        tot_res_added = true;
                                    }
                                    break;
                                }
                            }
                            if (tot_res_added || bound > tots[new_tid].size()) {
                                oll_residual_complete = prev_res_complete;
                            } else {
                                if (!coord.optimal_by_bounds()) abandon_oll_residual("missing output");
                                else dual_halted_safely = true;
                                return;
                            }
                        }
                    }

                    if (!oll_residual_complete || dual_halted_safely) {
                        dual_halted_safely = true;
                        return;
                    }
                    harden_above_gap();
                    if (coord.optimal_by_bounds()) return;
                } else {
                    return;
                }
            }
        }
    };

    // 7. GlassMax v3.0-3A-full: Complete Single-Warm Core-Boosted Loandra + Backbone Polosat + Connected Windowed LNS
    std::vector<std::vector<int>> var_adj_obj;
    if (window_eligible && init_obj.size() >= 4 && init_max_var <= 600000 &&
        glassmax::rss_budget_ok(((static_cast<size_t>(init_max_var) * 64ULL) >> 20) + 32ULL, 900)) {
        var_adj_obj.resize(static_cast<size_t>(init_max_var) + 1);
        std::vector<std::vector<int>> orig_v_to_obj(static_cast<size_t>(wcnf.orig_vars) + 1);
        std::unordered_map<int, std::vector<int>> reif_seed_vars;
        reif_seed_vars.reserve(std::min<size_t>(reif_soft_idx.size() + 16, init_obj.size()) * 2 + 16);

        for (const auto& [w, b] : init_obj) {
            int bv = std::abs(b);
            if (bv > 0 && bv <= wcnf.orig_vars) {
                if (orig_v_to_obj[bv].size() < 16) orig_v_to_obj[bv].push_back(b);
            } else if (bv > wcnf.orig_vars) {
                size_t rk = static_cast<size_t>(bv - wcnf.orig_vars - 1);
                if (rk < reif_soft_idx.size()) {
                    size_t si = reif_soft_idx[rk];
                    uint64_t sbeg = wcnf.soft_offsets[si], send = wcnf.soft_offsets[si + 1];
                    auto& svs = reif_seed_vars[bv];
                    for (uint64_t idx = sbeg; idx < send && svs.size() < 6; ++idx) {
                        int ov = std::abs(wcnf.soft_lits[idx]);
                        if (ov > 0 && ov <= wcnf.orig_vars) {
                            svs.push_back(ov);
                            if (orig_v_to_obj[ov].size() < 16) orig_v_to_obj[ov].push_back(b);
                        }
                    }
                }
            }
        }

        size_t direct_edges = 0;
        // Connect objectives sharing an original variable (e.g., non-unit reified softs or opposite polarities)
        for (int ov = 1; ov <= wcnf.orig_vars; ++ov) {
            const auto& objs = orig_v_to_obj[ov];
            if (objs.size() < 2) continue;
            for (size_t a = 0; a < objs.size(); ++a) {
                int va = std::abs(objs[a]);
                if (var_adj_obj[va].size() >= 16) continue;
                for (size_t b = 0; b < objs.size(); ++b) {
                    if (a == b || objs[a] == objs[b]) continue;
                    if (var_adj_obj[va].size() >= 16) break;
                    if (std::find(var_adj_obj[va].begin(), var_adj_obj[va].end(), objs[b]) == var_adj_obj[va].end()) {
                        var_adj_obj[va].push_back(objs[b]);
                        ++direct_edges;
                    }
                }
            }
        }
        // Connect objectives linked directly by hard clauses (len <= 12)
        for (size_t i = 0; i < nh; ++i) {
            if ((i & 16383U) == 0 && should_stop()) break;
            uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
            if (end - beg > 12) continue;
            int found[24];
            int fn = 0;
            for (uint64_t idx = beg; idx < end && fn < 24; ++idx) {
                int v = std::abs(wcnf.hard_lits[idx]);
                if (v <= 0 || v > wcnf.orig_vars) continue;
                int picked = 0;
                for (int ob : orig_v_to_obj[v]) {
                    found[fn++] = ob;
                    if (++picked >= 2 || fn >= 24) break;
                }
            }
            for (int a = 0; a < fn; ++a) {
                int va = std::abs(found[a]);
                if (var_adj_obj[va].size() >= 16) continue;
                for (int b = 0; b < fn; ++b) {
                    if (a == b || found[a] == found[b]) continue;
                    if (var_adj_obj[va].size() >= 16) break;
                    if (std::find(var_adj_obj[va].begin(), var_adj_obj[va].end(), found[b]) == var_adj_obj[va].end()) {
                        var_adj_obj[va].push_back(found[b]);
                        ++direct_edges;
                    }
                }
            }
        }
        // Multi-hop BFS over small hard clauses when objective literals sit behind XOR / Tseitin gates!
        const size_t est_hva_mb = ((static_cast<size_t>(std::max(0, wcnf.orig_vars)) * 40ULL) >> 20) + 16ULL;
        if (direct_edges < init_obj.size() && nh <= 1500000 &&
            glassmax::rss_budget_ok(est_hva_mb, 900)) {
            std::vector<std::vector<int>> hard_v_adj(static_cast<size_t>(wcnf.orig_vars) + 1);
            for (size_t i = 0; i < nh; ++i) {
                if ((i & 16383U) == 0 && should_stop()) break;
                uint64_t beg = wcnf.hard_offsets[i], end = wcnf.hard_offsets[i + 1];
                if (end - beg < 2 || end - beg > 5) continue;
                for (uint64_t a = beg; a < end; ++a) {
                    int va = std::abs(wcnf.hard_lits[a]);
                    if (va <= 0 || va > wcnf.orig_vars || hard_v_adj[va].size() >= 16) continue;
                    for (uint64_t b = beg; b < end; ++b) {
                        if (a == b) continue;
                        int vb = std::abs(wcnf.hard_lits[b]);
                        if (vb > 0 && vb <= wcnf.orig_vars && hard_v_adj[va].size() < 16) {
                            hard_v_adj[va].push_back(vb);
                        }
                    }
                }
            }
            std::vector<int> vis_stamp(static_cast<size_t>(wcnf.orig_vars) + 1, 0);
            int cur_stamp = 0;
            int q[64];
            uint8_t d[64];
            for (size_t oi = 0; oi < init_obj.size(); ++oi) {
                if ((oi & 4095U) == 0 && should_stop()) break;
                int s_b = init_obj[oi].second;
                int sv = std::abs(s_b);
                if (sv <= 0 || sv > init_max_var || var_adj_obj[sv].size() >= 12) continue;
                ++cur_stamp;
                int qh = 0, qt = 0;
                if (sv <= wcnf.orig_vars) {
                    vis_stamp[sv] = cur_stamp;
                    q[qt] = sv; d[qt++] = 0;
                } else {
                    auto it_s = reif_seed_vars.find(sv);
                    if (it_s != reif_seed_vars.end()) {
                        for (int ov : it_s->second) {
                            if (qt < 8 && vis_stamp[ov] != cur_stamp) {
                                vis_stamp[ov] = cur_stamp;
                                q[qt] = ov; d[qt++] = 0;
                            }
                        }
                    }
                }
                while (qh < qt && qt < 48 && var_adj_obj[sv].size() < 16) {
                    int u = q[qh];
                    uint8_t du = d[qh++];
                    if (du >= 4) continue;
                    for (int nxt : hard_v_adj[u]) {
                        if (vis_stamp[nxt] == cur_stamp) continue;
                        vis_stamp[nxt] = cur_stamp;
                        for (int ob : orig_v_to_obj[nxt]) {
                            if (ob != s_b) {
                                var_adj_obj[sv].push_back(ob);
                                if (var_adj_obj[sv].size() >= 16) break;
                            }
                        }
                        if (var_adj_obj[sv].size() >= 16) break;
                        if (qt < 48) { q[qt] = nxt; d[qt++] = static_cast<uint8_t>(du + 1); }
                    }
                }
            }
        }
    }

    auto make_wall_term = [](double sec) {
        return std::make_unique<WallClockTerminator>(sec);
    };
    auto extract_cb = [&](CaDiCaL::Solver& s) { return extract_model_from(s); };
    auto lit_sat_cb = [&](int b, const std::vector<int8_t>& m) { return lit_satisfied_in_model(b, m); };
    auto stop_cb = [&]() { return should_stop(); };

    auto repair_query = [&](int budget, double seconds) {
        const auto rt0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (g_telemetry.enabled) {
            ++g_telemetry.repair_calls;
            if (coord.has_model && nuwls.near_feas_cost >= coord.ub) ++g_telemetry.repair_stale_cost;
        }
        WallClockTerminator rt(seconds);
        ScopedTerminator guard(dual_solver, &rt);
        nuwls.has_near_feas = false;
        nuwls.near_feas_cost = ~static_cast<__uint128_t>(0);
        dual_solver.limit("conflicts", budget);
        int res = dual_solver.solve();
        dual_solver.limit("conflicts", -1);
        ++sat_calls;
        if (g_telemetry.enabled) {
            g_telemetry.repair_sec += elapsed_sec(rt0);
            if (res == 10) ++g_telemetry.repair_sat;
            else if (res == 20) ++g_telemetry.repair_unsat;
            else ++g_telemetry.repair_unknown;
        }
        return res;
    };

    // True Core-Boosted Loandra LazyTotalizer on warm dual_solver
    glassmax_v3::LazyTotalizer warm_tot;
    glassmax_v3::CountBound count_bound;  // the same limit without clauses
    bool warm_tot_active = false;
    bool warm_tot_core_boosted = false;
    bool warm_tot_level0_committed = false;
    __uint128_t warm_tot_base_lb = 0;
    uint64_t warm_tot_committed_K = std::numeric_limits<uint64_t>::max();
    uint64_t win_lns_builds = 0;

    auto compute_warm_K = [&](uint64_t& out_K) -> bool {
        if (!coord.has_model) return false;
        __uint128_t lb_base = wcnf.base_cost + warm_tot_base_lb * static_cast<__uint128_t>(w_gcd);
        if (coord.ub <= lb_base) return false;
        __uint128_t diff = coord.ub - lb_base;
        __uint128_t k128 = (diff - 1U) / static_cast<__uint128_t>(w_gcd);
        if (k128 > std::numeric_limits<uint64_t>::max()) return false;
        out_K = static_cast<uint64_t>(k128);
        return true;
    };

    auto sync_warm_tot_bound = [&]() {
        if (!warm_tot_active || exact_track) return;
        uint64_t K = 0;
        if (!compute_warm_K(K)) return;
        if (count_bound.active()) {
            count_bound.set_limit(K);
            return;
        }
        if (K < warm_tot_committed_K && K < warm_tot.root_size()) {
            if (warm_tot.commit_unit_at_most(dual_solver, K)) {
                warm_tot_committed_K = K;
                warm_tot_level0_committed = true;
            }
        }
    };

    // Builds TRUE Core-Boosted Loandra LazyTotalizer (uses OLL residual space when smaller & valid,
    // else falls back to unfixed init_obj!). Zero gap<=24 restriction!
    std::vector<int> init_obj_lits_vec;
    init_obj_lits_vec.reserve(init_obj.size());
    for (const auto& [w, b] : init_obj) init_obj_lits_vec.push_back(b);
    // Switches the unweighted timed search to the clause-free limit.
    auto activate_count_bound = [&]() -> bool {
        if (warm_tot_active || exact_track || !all_init_unit || !coord.has_model ||
            coord.optimal_by_bounds() || should_stop())
            return warm_tot_active;
        if (!CaDiCaL::GlassBox::restore_around(dual_solver, init_obj_lits_vec)) return false;
        __uint128_t base = init_lb_scaled;
        std::vector<int> free;
        free.reserve(init_obj.size());
        for (const auto& [w, b] : init_obj) {
            (void)w;
            const int fx = dual_solver.fixed(b);
            if (fx == 0) free.push_back(b);
            else if (fx == 1) ++base;
        }
        const __uint128_t lb = wcnf.base_cost + base * static_cast<__uint128_t>(w_gcd);
        if (free.empty() || coord.ub <= lb) return false;
        const __uint128_t K = (coord.ub - lb - 1) / static_cast<__uint128_t>(w_gcd);
        // Every explanation has K literals. Beyond a thousand they teach the solver little.
        if (K >= free.size() || (K > 1000 && !force_count_bound)) return false;
        if (!count_bound.connect(dual_solver, free, static_cast<uint64_t>(K))) return false;
        warm_tot_active = warm_tot_level0_committed = true;
        warm_tot_core_boosted = false;
        warm_tot_base_lb = base;
        dual_halted_safely = true;
        if (trace)
            std::fprintf(stderr, "  [t=%.3f] count bound ACTIVE n=%zu K=%llu\n", elapsed_sec(t_start),
                         free.size(), static_cast<unsigned long long>(K));
        return true;
    };

    auto try_activate_warm_tot = [&](uint64_t max_cl_override = 0ULL) -> bool {
        if (force_count_bound && !exact_track && all_init_unit) return activate_count_bound();
        if (warm_tot_active || !all_init_unit || !coord.has_model || coord.optimal_by_bounds()) return warm_tot_active;
        if (should_stop()) return false;
        const auto pf_t0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (g_telemetry.enabled) ++g_telemetry.uw_preflight_calls;

        uint64_t max_cl_budget = (max_cl_override > 0ULL)
            ? max_cl_override
            : std::min<uint64_t>(3500000ULL, std::max<uint64_t>(600000ULL, static_cast<uint64_t>(live_clauses_est) * 2ULL));

        // 1. Check if True Core-Boosted OLL residual space is valid & exact
        bool can_cb = (coord.oll_lb_valid && oll_residual_complete && !dual_halted_safely &&
                       cores_found > 0 && hardened_units == 0 && !active_w.empty());
        if (can_cb) {
            for (const auto& kv : active_w) {
                if (kv.second != 1ULL) { can_cb = false; break; }
            }
        }

        uint64_t cb_est_cl = std::numeric_limits<uint64_t>::max();
        uint64_t cb_K = 0;
        if (can_cb) {
            __uint128_t o_lb128 = wcnf.base_cost + coord.oll_lb_scaled * static_cast<__uint128_t>(w_gcd);
            if (coord.ub <= o_lb128) {
                coord.claim_optimum("v3_cb_bound_opt", true, format_stats("v3_cb_bound").c_str());
            }
            __uint128_t cb_k128 = (coord.ub - o_lb128 - 1) / static_cast<__uint128_t>(w_gcd);
            cb_K = (cb_k128 > std::numeric_limits<uint64_t>::max())
                       ? std::numeric_limits<uint64_t>::max()
                       : static_cast<uint64_t>(cb_k128);
            // Pre-estimate exact residual size BEFORE expanding any OLL Totalizer outputs!
            size_t est_res_n = 0;
            for (const auto& kv : active_w) {
                auto it = tot_owner.find(kv.first);
                if (it == tot_owner.end()) {
                    if (dual_solver.fixed(kv.first) == 0) ++est_res_n;
                } else {
                    size_t tid = it->second.tot_id;
                    int sk = it->second.bound_1idx;
                    int ek = static_cast<int>(std::min<__uint128_t>(
                        static_cast<uint64_t>(tots[tid].size()),
                        static_cast<__uint128_t>(sk) + cb_K));
                    if (ek >= sk) est_res_n += static_cast<size_t>(ek - sk + 1);
                }
            }
            size_t cb_cap = static_cast<size_t>(std::min<__uint128_t>(est_res_n, static_cast<__uint128_t>(cb_K) + 1));
            cb_est_cl = glassmax_v3::LazyTotalizer::estimate_clauses(est_res_n, cb_cap);
        }

        // 2. Estimate raw unfixed init_obj Totalizer for comparison
        size_t raw_unfixed_n = 0;
        __uint128_t raw_fixed_lb = init_lb_scaled;
        for (const auto& [w, b] : init_obj) {
            int fx = dual_solver.fixed(b);
            if (fx == 0) ++raw_unfixed_n;
            else if (fx == 1) ++raw_fixed_lb;
        }
        __uint128_t raw_lb128 = wcnf.base_cost + raw_fixed_lb * static_cast<__uint128_t>(w_gcd);
        if (coord.ub <= raw_lb128) {
            coord.claim_optimum("v3_fixed_opt", true, format_stats("v3_fixed_opt").c_str());
        }
        __uint128_t raw_k128 = (coord.ub - raw_lb128 - 1) / static_cast<__uint128_t>(w_gcd);
        uint64_t raw_K = (raw_k128 > std::numeric_limits<uint64_t>::max())
                             ? std::numeric_limits<uint64_t>::max()
                             : static_cast<uint64_t>(raw_k128);
        size_t raw_cap = static_cast<size_t>(std::min<__uint128_t>(raw_unfixed_n, static_cast<__uint128_t>(raw_K) + 1));
        uint64_t raw_est_cl = glassmax_v3::LazyTotalizer::estimate_clauses(raw_unfixed_n, raw_cap);

        // Pick Core-Boosted residual only when meaningfully smaller (avoid 2-level Totalizer indirection when marginal)
        bool use_cb = can_cb && (force_v3_cblsu || cb_est_cl <= (raw_est_cl * 85ULL) / 100ULL);
        uint64_t chosen_est_cl = use_cb ? cb_est_cl : raw_est_cl;
        const size_t est_chosen_mb = ((chosen_est_cl * 64ULL) >> 20) + 16ULL;
        if (!force_v3_cblsu && (chosen_est_cl > max_cl_budget || !glassmax::rss_budget_ok(est_chosen_mb))) {
            ++g_telemetry.enc_refusals;
            if (g_telemetry.enabled) {
                ++g_telemetry.uw_preflight_refusals;
                g_telemetry.uw_preflight_sec += elapsed_sec(pf_t0);
            }
            return false;
        }

        std::vector<int> tot_lits;
        __uint128_t base_lb = 0;
        uint64_t target_K = 0;
        const int uw_aux_beg = dual_next_var;

        if (use_cb) {
            // Exact Loandra residual collection (expands each active OLL Totalizer up to start_k + cb_K!)
            base_lb = coord.oll_lb_scaled;
            tot_lits.reserve(active_w.size() + 64);
            std::unordered_set<int> seen;
            std::unordered_set<size_t> seen_tids;
            seen.reserve(active_w.size() * 2 + 64);
            seen_tids.reserve(tots.size() + 16);
            bool cb_dup_error = false;
            // The map has no useful order. Sorting puts related penalties next to each other.
            std::vector<int> residual;
            residual.reserve(active_w.size());
            for (const auto& kv : active_w) residual.push_back(kv.first);
            std::sort(residual.begin(), residual.end());
            for (int b : residual) {
                if (should_stop()) return false;
                auto it = tot_owner.find(b);
                if (it == tot_owner.end()) {
                    int fx = dual_solver.fixed(b);
                    if (fx == -1) continue;
                    if (fx == 1) { ++base_lb; continue; }
                    if (!seen.insert(b).second) { cb_dup_error = true; break; }
                    tot_lits.push_back(b);
                } else {
                    size_t tid = it->second.tot_id;
                    if (tid >= tots.size() || !seen_tids.insert(tid).second) { cb_dup_error = true; break; }
                    int sk = it->second.bound_1idx;
                    int ek = static_cast<int>(std::min<__uint128_t>(
                        static_cast<uint64_t>(tots[tid].size()),
                        static_cast<__uint128_t>(sk) + cb_K));
                    for (int bk = sk; bk <= ek; ++bk) {
                        if ((bk & 63) == 0 && should_stop()) return false;
                        int olit = checked_tot_output(tots[tid], dual_solver, dual_next_var, bk);
                        int fx = dual_solver.fixed(olit);
                        if (fx == -1) break;   // Monotonic unary outputs: once out[bk] is false, all higher are false!
                        if (fx == 1) { ++base_lb; continue; }
                        if (!seen.insert(olit).second) { cb_dup_error = true; break; }
                        tot_lits.push_back(olit);
                    }
                    if (cb_dup_error) break;
                }
            }
            if (cb_dup_error) {
                abandon_oll_residual("invalid residual ownership");
                use_cb = false;
                const size_t est_raw_mb = ((raw_est_cl * 64ULL) >> 20) + 16ULL;
                if (raw_est_cl > max_cl_budget || !glassmax::rss_budget_ok(est_raw_mb)) {
                    ++g_telemetry.enc_refusals;
                    return false;
                }
                tot_lits.clear();
                base_lb = raw_fixed_lb;
                tot_lits.reserve(raw_unfixed_n);
                for (const auto& [w, b] : init_obj) {
                    (void)w;
                    if (dual_solver.fixed(b) == 0) tot_lits.push_back(b);
                }
                target_K = raw_K;
            } else {
                __uint128_t lb_now = wcnf.base_cost + base_lb * static_cast<__uint128_t>(w_gcd);
                if (coord.ub <= lb_now) {
                    coord.claim_optimum("v3_cb_fixed_opt", true, format_stats("v3_cb_fixed").c_str());
                }
                __uint128_t k_now128 = (coord.ub - lb_now - 1) / static_cast<__uint128_t>(w_gcd);
                target_K = (k_now128 > std::numeric_limits<uint64_t>::max())
                               ? std::numeric_limits<uint64_t>::max()
                               : static_cast<uint64_t>(k_now128);
            }
        } else {
            base_lb = raw_fixed_lb;
            tot_lits.reserve(raw_unfixed_n);
            for (const auto& [w, b] : init_obj) {
                if (dual_solver.fixed(b) == 0) tot_lits.push_back(b);
            }
            target_K = raw_K;
        }

        if (tot_lits.empty()) return false;
        size_t need_cap = static_cast<size_t>(std::min<__uint128_t>(tot_lits.size(), static_cast<__uint128_t>(target_K) + 1));
        const auto bt0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (g_telemetry.enabled) g_telemetry.uw_preflight_sec += std::chrono::duration<double>(bt0 - pf_t0).count();
        if (!warm_tot.build(dual_solver, dual_next_var, tot_lits, need_cap, stop_cb)) {
            if (g_telemetry.enabled) g_telemetry.uw_build_sec += elapsed_sec(bt0);
            return false;
        }
        if (g_telemetry.enabled) g_telemetry.uw_build_sec += elapsed_sec(bt0);
        if (dual_next_var > uw_aux_beg) {
            CaDiCaL::GlassBox::set_optimistic_aux_phases(dual_solver, uw_aux_beg, dual_next_var - 1, false);
        }

        warm_tot_active = true;
        warm_tot_core_boosted = use_cb;
        warm_tot_base_lb = base_lb;
        warm_tot_committed_K = std::numeric_limits<uint64_t>::max();

        if (trace) {
            std::fprintf(stderr, "  [t=%.3f] v3_warm_tot ACTIVE cb=%d n=%zu K=%llu base_lb=%llu cl=%zu\n",
                         elapsed_sec(t_start), use_cb ? 1 : 0, tot_lits.size(),
                         static_cast<unsigned long long>(target_K),
                         static_cast<unsigned long long>(base_lb), warm_tot.clauses_added);
        }

        // Anytime mode: commit Level-0 unit bound & freeze OLL (max Level-0 BCP + backbone probing!)
        if (!exact_track) {
            dual_halted_safely = true;
            if (target_K < warm_tot.root_size() && warm_tot.commit_unit_at_most(dual_solver, target_K)) {
                warm_tot_level0_committed = true;
                warm_tot_committed_K = target_K;
            }
        }
        return true;
    };

    // Single-Warm LazyTotalizer LSU slice with Alternating Torc (Optimal-Objective Polarity)!
    int uw_lsu_step = 0;

    glassmax_v3::TorcController torc_ctrl;
    torc_ctrl.init(dual_solver, init_obj_lits_vec);

    auto run_warm_tot_lsu = [&](int conf_budget_total, double safety_wall) -> bool {
        if (!warm_tot_active || !coord.has_model || coord.optimal_by_bounds()) return coord.optimal_by_bounds();
        ScopedVerifyCaller vc_lsu(TelemetryStats::VC_LSU);
        auto t_wl = std::chrono::steady_clock::now();
        uint64_t conf_start = CaDiCaL::GlassBox::conflicts(dual_solver);
        glassmax_v3::ScopedStabilizeReset stab_reset(dual_solver);

        if (uw_lsu_step == 0) {
            CaDiCaL::GlassBox::set_saved_model_phases(dual_solver, coord.best_model, wcnf.orig_vars);
        }
        sync_warm_tot_bound();

        while (!should_stop() && !coord.optimal_by_bounds() && elapsed_sec(t_wl) < safety_wall) {
            int used = static_cast<int>(CaDiCaL::GlassBox::conflicts(dual_solver) - conf_start);
            if (used >= conf_budget_total) break;

            uint64_t K = 0;
            if (!compute_warm_K(K)) {
                CaDiCaL::GlassBox::clear_forced_phases(dual_solver);
                return true;
            }
            if (K >= (count_bound.active() ? count_bound.size() : warm_tot.root_size())) break;

            double rem = safety_wall - elapsed_sec(t_wl);
            if (rem <= 0.03) break;

            auto& stats = g_telemetry.lsu;
            const bool measure = stats.epoch != 0;
            const int mode = uw_lsu_step % 3;
            const bool use_torc = (mode != 2);
            CaDiCaL::GlassBox::set_stabilize_only(dual_solver, mode == 0);
            std::unique_ptr<glassmax_v3::ScopedForcedPhases> forced_guard;
            if (use_torc) {
                torc_ctrl.on_new_incumbent(dual_solver, coord.ub, wcnf.orig_vars, init_obj, coord.best_model, lit_sat_cb);
                forced_guard = std::make_unique<glassmax_v3::ScopedForcedPhases>(dual_solver, init_obj_lits_vec, coord.best_model, wcnf.orig_vars);
            } else {
                CaDiCaL::GlassBox::clear_forced_phases(dual_solver);
            }
            int r = 0;
            uint64_t chunk_confs = 0;
            const auto chunk_start = std::chrono::steady_clock::now();
            {
                std::unique_ptr<glassmax_v3::ScopedTorcPhases> torc;
                if (use_torc) torc = std::make_unique<glassmax_v3::ScopedTorcPhases>(dual_solver);

                WallClockTerminator wt(rem);
                ScopedTerminator wg(dual_solver, &wt);
                if (warm_tot_level0_committed) {
                    sync_warm_tot_bound();
                } else {
                    dual_solver.assume(warm_tot.at_most_lit(K));
                }
                dual_solver.limit("conflicts", std::clamp(conf_budget_total - used, 500, 16000));
                auto t_c = std::chrono::steady_clock::now();
                uint64_t c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
                uint64_t p0 = trace ? CaDiCaL::GlassBox::propagations(dual_solver) : 0;
                r = dual_solver.solve();
                if (measure) stats.solve += elapsed_sec(t_c);
                chunk_confs = CaDiCaL::GlassBox::conflicts(dual_solver) - c0;
                dual_solver.limit("conflicts", -1);
                ++sat_calls;
                if (measure) {
                    ++stats.chunks;
                    ++stats.modes[mode];
                    bool short_unknown = r == 0 && chunk_confs < 8000;
                    stats.short_unknown += short_unknown;
                    stats.stalled_pairs += short_unknown && stats.prev_short && use_torc &&
                        stats.prev_mode == mode && stats.prev_k == K && stats.prev_ub == coord.ub;
                    stats.prev_short = short_unknown;
                    stats.prev_mode = mode;
                    stats.prev_k = K;
                    stats.prev_ub = coord.ub;
                }
                if (trace) {
                    std::fprintf(stderr, "c uw_chunk epoch=%d mode=%d stable_after=%d committed=%d props=%llu\n",
                        stats.epoch, mode, CaDiCaL::GlassBox::is_stable(dual_solver), warm_tot_level0_committed,
                        static_cast<unsigned long long>(CaDiCaL::GlassBox::propagations(dual_solver) - p0));
                    std::fprintf(stderr, "  [t=%.3f] warm_lsu torc=%d K=%llu r=%d dc=%llu dt=%.3fs\n",
                                 elapsed_sec(t_start), use_torc ? 1 : 0, static_cast<unsigned long long>(K),
                                 r, static_cast<unsigned long long>(chunk_confs),
                                 elapsed_sec(t_c));
                }
            }
            if (forced_guard) forced_guard->release();

            if (r == 10) {
                auto m = extract_model_from(dual_solver);
                const double verify_start = g_telemetry.t_verify;
                const bool accepted = coord.try_model(std::move(m));
                if (measure) stats.verify += g_telemetry.t_verify - verify_start;
                if (accepted) {
                    if (measure) ++stats.sat_gains;
                    sync_warm_tot_bound();
                    if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                        const auto start = measure ? std::chrono::steady_clock::now() : t_start;
                        const auto before = coord.ub;
                        const double verified = g_telemetry.t_verify;
                        local_search(80000ULL, 0.40, true);
                        if (measure) {
                            const double verification = g_telemetry.t_verify - verified;
                            stats.verify += verification;
                            stats.polish += elapsed_sec(start) - verification;
                            stats.polish_gains += coord.ub < before;
                        }
                        sync_warm_tot_bound();
                    }
                    CaDiCaL::GlassBox::set_saved_model_phases(dual_solver, coord.best_model, wcnf.orig_vars);
                    uw_lsu_step = mode;  // Keep riding whichever mode broke through
                } else {
                    break;
                }
            } else if (r == 20) {
                CaDiCaL::GlassBox::clear_forced_phases(dual_solver);
                return true;  // UNSAT under exact (res_sum <= K) -> PROVEN OPTIMUM!
            } else {
                // Only a real stall changes the mode. On a slow formula it shows in the time.
                if (chunk_confs >= 8000ULL || elapsed_sec(chunk_start) >= glassmax_v3::kStallSeconds) uw_lsu_step = (mode + 1) % 3;
                int used_now = static_cast<int>(CaDiCaL::GlassBox::conflicts(dual_solver) - conf_start);
                if (used_now >= conf_budget_total || elapsed_sec(t_wl) + 0.05 >= safety_wall || should_stop()) {
                    break;
                }
            }
        }
        CaDiCaL::GlassBox::clear_forced_phases(dual_solver);
        return coord.optimal_by_bounds();
    };

    // Single-Warm Weighted Engine (Milestone 3B: GlobalHardener + BMO Peeler + Exact/Clustered Adder + Heavy-Window LNS)
    glassmax_v3::SingleWarmWeightedEngine w_engine;
    w_engine.torc_ctrl = &torc_ctrl;

    // Fuzzer stress mode: --test-v3-bmo-w (exercises GlobalHardener + BMOPeeler + ClusteredWave + ExactAdder + Torc!)
    if (force_v3_bmo_w && coord.has_model && !coord.optimal_by_bounds()) {
        w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
        if (w_engine.run_bmo_slice(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                   1500000ULL, dual_halted_safely, sat_calls, 500000, 10.0,
                                   extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {})) {
            coord.claim_optimum("v3_bmo_opt", true, format_stats("v3_bmo").c_str());
        }
        if (!coord.optimal_by_bounds()) {
            w_engine.run_clustered_wave(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                        sat_calls, 3000, 0.5,
                                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {});
            w_engine.run_heavy_window_lns(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                          sat_calls, 3000, 0.5, 99ULL,
                                          extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {}, nullptr, nullptr,
                                          g_telemetry.enabled ? &g_telemetry.weighted_windows : nullptr);
        }
        bool p_opt = false;
        if (!coord.optimal_by_bounds() &&
            w_engine.try_activate_exact_rem(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                            init_lb_scaled, w_gcd, 2000000ULL, true, dual_halted_safely, stop_cb, p_opt)) {
            if (w_engine.run_exact_rem_lsu(dual_solver, dual_next_var, wcnf, coord, w_gcd,
                                           sat_calls, 500000, 10.0,
                                           extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {})) {
                coord.claim_optimum("v3_w_exact_opt", true, format_stats("v3_w_exact").c_str());
            }
        } else if (p_opt) {
            coord.claim_optimum("v3_w_fixed_opt", true, format_stats("v3_w_fixed").c_str());
        }
    }

    // Fuzzer stress modes (force_v3_cblsu exercises OLL -> Core-Boosted Loandra LazyTotalizer -> Backbone Polosat -> LSU!)
    if (force_v3_cblsu && coord.has_model && !coord.optimal_by_bounds()) {
        run_dual_oll_slice(1500, 0.5);
        if (!coord.optimal_by_bounds() && all_init_unit && try_activate_warm_tot()) {
            bool ps_opt = false;
            glassmax_v3::run_warm_polosat(
                dual_solver, wcnf, coord, init_obj, init_w_map, true, warm_tot_level0_committed,
                polosat_cursor, sat_calls, 1000, 0.25, 33ULL,
                extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() { sync_warm_tot_bound(); }, &ps_opt);
            if (ps_opt || coord.optimal_by_bounds()) {
                coord.claim_optimum("v3_cb_polosat_opt", true, format_stats("v3_cb_polosat").c_str());
            }
            if (run_warm_tot_lsu(500000, 10.0)) {
                coord.claim_optimum(warm_tot_core_boosted ? "v3_cb_tot_opt" : "v3_warm_tot_opt",
                                    true, format_stats("v3_cb_tot").c_str());
            }
        }
    }
    if ((force_lsu || force_native_prop) && coord.has_model && !coord.optimal_by_bounds()) {
        if (run_primal_lsu(500000, 10.0)) {
            coord.claim_optimum(primal_uses_native ? "lsu_native_opt" : (primal_uses_tot ? "lsu_tot_opt" : "lsu_adder_opt"),
                                true, format_stats("lsu_opt").c_str());
        }
    }
    if (force_dual_split && coord.has_model && !coord.optimal_by_bounds()) {
        glassmax_v3::run_warm_polosat(
            dual_solver, wcnf, coord, init_obj, init_w_map, all_init_unit, false,
            polosat_cursor, sat_calls, 4000, 0.5, 55ULL,
            extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() { sync_primal_bound(); });
        if (!should_stop() && !coord.optimal_by_bounds() && ensure_primal_built()) {
            run_beaver_wave(*primal_solver, true, 4000, 0.5, 111ULL);
            run_primal_lns(4000, 0.5, 222ULL);
            if (!all_init_unit && !should_stop()) run_quantized_lsu(4000, 0.5);
        }
        if (nuwls.eligible() && !should_stop() && !coord.optimal_by_bounds()) {
            local_search(50000ULL, 0.2, false);
        }
        if (!should_stop() && !coord.optimal_by_bounds() && ensure_primal_built() && run_primal_lsu(50000, 2.0)) {
            coord.claim_optimum("dual_split_lsu", true, format_stats("dual_split_lsu").c_str());
        }
    }

    // ========================================================================
    // Phase 0.25: Fast Cold-Decimation NuWLS Seed before OBV-BS (0.02s..0.8s)
    //   Replaces poor INITSAT basins (e.g. 4144 -> 1784, 340 -> 202) BEFORE OBV-BS!
    // ========================================================================
    auto export_units_to_nuwls = [&]() {
        if ((reduced.ready() && !both_engines) || !nuwls.eligible()) return;
        nuwls.ensure_built();
        for (int v = 1; v <= wcnf.orig_vars; ++v) {
            int f = dual_solver.fixed(v);
            if (f != 0) nuwls.import_fixed_lit(f > 0 ? v : -v);
        }
    };

    // ========================================================================
    // Phase 0.5: Clause-Free Chunked UMS-OBV-BS (Nadel 2018 / Aperture)
    //   Slashes large UW & multi-tier W costs in < 2.5s with ZERO zombie clauses!
    // ========================================================================
    auto* mutation_stats = g_telemetry.enabled ? &g_telemetry.mutations : nullptr;
    auto* tiers = g_telemetry.enabled ? &g_telemetry.tiers : nullptr;
    size_t obv_wave_id = 0;
    std::vector<std::pair<__uint128_t, int>> goals;  // penalties as the formula lists them
    if (force_goals || !exact_track) {
        goals.reserve(init_obj.size());
        std::unordered_set<int> listed;
        listed.reserve(init_obj.size() * 2);
        for (int b : file_order) {
            const auto it = init_w_map.find(b);
            if (it != init_w_map.end() && listed.insert(b).second) goals.emplace_back(it->second, b);
        }
    }
    // On weighted formulas with few penalties other searches are often stronger, so the goal
    // pass has to find something right away there.
    const bool few_goals = !all_init_unit && !force_goals && goals.size() <= 4000;
    if (!force_lsu && !force_native_prop && !should_stop() && coord.has_model && !coord.optimal_by_bounds()) {
        int obv_waves = all_init_unit ? 1 : 2;
        int obv_conf = all_init_unit ? 8000 : 18000;
        double obv_wall = all_init_unit || !few_goals ? 4.00 : 6.00;
        for (int ow = 0; ow < obv_waves; ++ow) {
            if (should_stop() || coord.optimal_by_bounds()) break;
            __uint128_t ub0 = coord.ub;
            uint64_t drops = 0;
            {
                ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
                drops = glassmax_v3::run_ums_obv_bs(
                    dual_solver, wcnf, coord, init_obj, all_init_unit,
                    sat_calls, obv_conf, obv_wall, 101ULL + static_cast<uint64_t>(obv_wave_id++) * 1009ULL,
                    extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {}, tiers);
            }
            if (g_telemetry.enabled && all_init_unit) {
                g_telemetry.obs_uw_warmup_ran[4] = true;
                if (coord.ub < ub0) g_telemetry.obs_uw_warmup_imp[4] = true;
            }
            coord.trace("obv");
            if (drops > 0 && nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                local_search(150000ULL, 0.25, true);
            }
            if (coord.ub == ub0) break;
        }
    }

    glassmax_v3::GoalPass goal_pass;
    goal_pass.frugal = few_goals;
    double goal_seconds = 0.0;
    // One turn of the goal pass. Returns whether it found a better solution.
    auto goal_turn = [&](double seconds, auto&& tighten) -> bool {
        const auto start = std::chrono::steady_clock::now();
        const auto before = coord.ub;
        {
            ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
            goal_pass.run(dual_solver, coord, wcnf.orig_vars, goals, sat_calls, seconds, extract_cb,
                          lit_sat_cb, stop_cb, make_wall_term, tighten);
        }
        const bool better = coord.ub < before;
        if (better && nuwls.eligible() && !should_stop() && !coord.optimal_by_bounds()) {
            local_search(150000ULL, 0.25, true);
            tighten();
        }
        goal_seconds += elapsed_sec(start);
        if (trace)
            std::fprintf(stderr, "[t=%.3f] goal pass %llu: calls=%llu met=%llu missed=%llu unknown=%llu ub=%s\n",
                         elapsed_sec(t_start), static_cast<unsigned long long>(goal_pass.passes),
                         static_cast<unsigned long long>(goal_pass.calls),
                         static_cast<unsigned long long>(goal_pass.met),
                         static_cast<unsigned long long>(goal_pass.missed),
                         static_cast<unsigned long long>(goal_pass.unknown),
                         glassmax::u128_to_str(coord.ub).c_str());
        return better;
    };
    // The pass moves through solutions that are not better, and the search later insists on
    // better ones. So the pass does most of its work here and goes on while it pays off.
    if (!goals.empty() && (!all_init_unit || force_goals) && !force_lsu && !force_native_prop && coord.has_model) {
        const double turn = g_has_global_deadline ? std::clamp(0.05 * seconds_to_deadline(), 0.2, 6.0) : 1.0;
        // Other searches may be faster even while this one finds something, so it must end.
        const double most = g_has_global_deadline ? 0.2 * seconds_to_deadline() : 20.0;
        int barren = 0;
        uint64_t last_gain = 0;  // pass that found the last better solution
        while (!should_stop() && !coord.optimal_by_bounds() && !goal_pass.too_slow() && goal_seconds < most &&
               (force_goals ? goal_pass.passes < 12 : barren < (few_goals ? 1 : 2) && !goal_pass.idle(coord) && goal_pass.passes < last_gain + 4)) {
            const uint64_t met = goal_pass.met;
            if (goal_turn(turn, [&]() {})) {
                barren = 0;
                last_gain = goal_pass.passes;
            } else {
                barren += goal_pass.met == met ? 2 : 1;
            }
        }
    }
    const auto t_goals = std::chrono::steady_clock::now();
    const double opening_goal_seconds = goal_seconds;
    // Later turns get a small share of the time, less and less while they find nothing.
    int barren_goal_turns = 0;
    auto goal_turns = [&](auto&& tighten) {
        while (!goals.empty() && !should_stop() && coord.has_model && !coord.optimal_by_bounds() &&
               !goal_pass.too_slow() && !goal_pass.idle(coord) &&
               goal_seconds - opening_goal_seconds <= 0.12 / (1.0 + barren_goal_turns) * elapsed_sec(t_goals)) {
            barren_goal_turns = goal_turn(3.0, tighten) ? 0 : barren_goal_turns + 1;
        }
    };

    // Two searches around the best solution. The flip search is for weighted formulas only: on
    // the others the goal pass already keeps close to the solution. Like the step search they
    // have to earn their time, measured by the clock.
    // The main solver soon admits better solutions only, where single changes lead nowhere. So
    // these searches have a copy of the formula from before that.
    glassmax_v3::FlipPass flip_pass;
    glassmax_v3::SwapPass swap_pass;
    std::unique_ptr<CaDiCaL::Solver> near_solver;
    {
        const bool timed = !exact_track && !force_lsu && !force_native_prop && g_has_global_deadline;
        allow_flips = allow_flips && timed && !all_init_unit;
        allow_swaps = allow_swaps && timed && (unit_swaps || !all_init_unit);
    }
    struct NearSearch {
        int barren = 0;  // turns without success since the last one with it
        double rest_until = 0.0;
    };
    NearSearch flips, swaps;
    auto near_turn = [&](NearSearch& which, double seconds, auto&& tighten) -> bool {
        const auto start = std::chrono::steady_clock::now();
        const auto before = coord.ub;
        {
            ScopedVerifyCaller vc_near(TelemetryStats::VC_POLOSAT);
            if (&which == &flips)
                flip_pass.run(*near_solver, coord, wcnf.orig_vars, init_obj, sat_calls, seconds, extract_cb,
                              lit_sat_cb, stop_cb, make_wall_term, tighten);
            else
                swap_pass.run(*near_solver, coord, wcnf.orig_vars, init_obj, sat_calls, seconds, extract_cb,
                              lit_sat_cb, stop_cb, make_wall_term, tighten);
        }
        if (coord.ub < before && nuwls.eligible() && !should_stop() && !coord.optimal_by_bounds()) {
            local_search(150000ULL, 0.25, true);
            tighten();
        }
        const bool better = coord.ub < before;
        which.barren = better ? 0 : which.barren + 1;
        which.rest_until = elapsed_sec(t_start) + (better ? 1.0 : 3.0 * which.barren) * elapsed_sec(start);
        if (trace && &which == &flips)
            std::fprintf(stderr, "[t=%.3f] flip round %llu: %.2fs calls=%llu solved=%llu refuted=%llu unknown=%llu gains=%llu refused=%llu conflicts=%lld ub=%s\n",
                         elapsed_sec(t_start), static_cast<unsigned long long>(flip_pass.rounds), elapsed_sec(start),
                         static_cast<unsigned long long>(flip_pass.calls), static_cast<unsigned long long>(flip_pass.solved),
                         static_cast<unsigned long long>(flip_pass.refuted), static_cast<unsigned long long>(flip_pass.unknown),
                         static_cast<unsigned long long>(flip_pass.gains), static_cast<unsigned long long>(flip_pass.refused),
                         static_cast<long long>(CaDiCaL::GlassBox::conflicts(*near_solver)), glassmax::u128_to_str(coord.ub).c_str());
        if (trace && &which == &swaps)
            std::fprintf(stderr, "[t=%.3f] swaps: %.2fs moves=%llu calls=%llu better=%llu equal=%llu blocked=%llu unknown=%llu refused=%llu conflicts=%lld ub=%s\n",
                         elapsed_sec(t_start), elapsed_sec(start),
                         static_cast<unsigned long long>(swap_pass.moves), static_cast<unsigned long long>(swap_pass.calls),
                         static_cast<unsigned long long>(swap_pass.better), static_cast<unsigned long long>(swap_pass.equal),
                         static_cast<unsigned long long>(swap_pass.blocked), static_cast<unsigned long long>(swap_pass.unknown),
                         static_cast<unsigned long long>(swap_pass.refused),
                         static_cast<long long>(CaDiCaL::GlassBox::conflicts(*near_solver)), glassmax::u128_to_str(coord.ub).c_str());
        return better;
    };
    auto near_ready = [&](const NearSearch& which) {
        if (!near_solver || !coord.has_model || coord.optimal_by_bounds() || should_stop()) return false;
        return &which == &flips ? allow_flips && !flip_pass.too_slow() && !flip_pass.idle(coord)
                                : allow_swaps && !swap_pass.too_slow() && !swap_pass.idle(coord);
    };
    auto near_turns = [&](auto&& tighten) {
        for (NearSearch* which : {&flips, &swaps})
            if (near_ready(*which) && elapsed_sec(t_start) >= which->rest_until)
                near_turn(*which, std::clamp(0.025 * seconds_to_deadline(), 0.2, 4.0), tighten);
    };
    if ((allow_flips || allow_swaps) && coord.has_model && !init_obj.empty() && !coord.optimal_by_bounds() && !should_stop() &&
        glassmax::rss_budget_ok(((wcnf.hard_lits.size() * 4 + wcnf.num_hard() * 48 + static_cast<size_t>(wcnf.orig_vars) * 256) >> 20) + 64, 1024)) {
        const auto start = std::chrono::steady_clock::now();
        near_solver = std::make_unique<CaDiCaL::Solver>();
        if (use_neg_default_phase) near_solver->set("phase", 0);
        near_solver->set("terminateint", 1);
        CaDiCaL::GlassBox::copy_formula(dual_solver, *near_solver);
        CaDiCaL::GlassBox::set_search_inproc(*near_solver, false, false, false, false, false);
        if (trace) std::fprintf(stderr, "[t=%.3f] flip solver copy=%.2fs vars=%d active=%d\n", elapsed_sec(t_start), elapsed_sec(start), near_solver->vars(), near_solver->active());
    }
    if (near_solver) {
        const double turn = std::clamp(0.05 * seconds_to_deadline(), 0.2, 6.0);
        const double most = elapsed_sec(t_start) + 0.2 * seconds_to_deadline();
        for (bool again = true; again && elapsed_sec(t_start) < most;) {
            again = false;
            for (NearSearch* which : {&flips, &swaps}) {
                if (which->barren > 0 || !near_ready(*which)) continue;
                near_turn(*which, which == &swaps ? 0.5 * turn : turn, [&]() {});
                again = true;
            }
        }
    }

    // Returns true once no better solution can exist.
    auto run_ub_prover = [&](double seconds) -> bool {
        const auto start = std::chrono::steady_clock::now();
        const __uint128_t base = wcnf.base_cost + init_lb_scaled * static_cast<__uint128_t>(w_gcd);
        CaDiCaL::GlassBox::set_saved_model_phases(ub_prover->solver(), coord.best_model, wcnf.orig_vars);
        while (!should_stop() && !coord.optimal_by_bounds()) {
            if (coord.ub <= base) return true;
            const __uint128_t limit = (coord.ub - base - 1) / static_cast<__uint128_t>(w_gcd);
            if (!ub_prover_ready) {
                if (!ub_prover->build(limit, 4000000ULL, stop_cb)) { ub_prover.reset(); return false; }
                ub_prover_ready = true;
                if (g_telemetry.enabled) {
                    std::fprintf(stderr, "c bound prover t=%.3f limit=%s counter=%zu\n", elapsed_sec(t_start),
                                 glassmax::u128_to_str(limit).c_str(), ub_prover->counter_clauses());
                }
            }
            ub_prover->tighten(limit);
            for (int b : primal_fixed_obj) ub_prover->forbid(b);
            const double left = seconds - elapsed_sec(start);
            if (left < 0.02) return false;
            CaDiCaL::Solver& s = ub_prover->solver();
            WallClockTerminator term(left);
            ScopedTerminator guard(s, &term);
            ScopedActiveSolver active(&s);
            ++sat_calls;
            const int res = s.solve();
            if (trace) {
                std::fprintf(stderr, "[t=%.3f] bound prover limit=%s res=%d conf=%llu\n", elapsed_sec(t_start),
                             glassmax::u128_to_str(limit).c_str(), res,
                             static_cast<unsigned long long>(CaDiCaL::GlassBox::conflicts(s)));
            }
            if (res == 20) return true;
            if (res != 10) return false;
            coord.try_model(extract_model_from(s));
            sync_primal_bound();
            harden_above_gap();
            CaDiCaL::GlassBox::set_saved_model_phases(s, coord.best_model, wcnf.orig_vars);
        }
        return false;
    };

    if (force_bound_prover && ub_prover && !should_stop() && !coord.optimal_by_bounds() && run_ub_prover(1e6)) {
        coord.claim_optimum("bound_prover", true, format_stats("bound_prover").c_str());
    }

    // S1: Fast Core-Boost OLL Probe (deterministic 2500-conflict cap, adaptive extension when productive!)
    if (!should_stop() && !coord.optimal_by_bounds()) {
        int cb_conf = exact_track
            ? std::clamp(static_cast<int>(first_model_work * 2.0 + 4500.0), 4500, 16000)
            : 2500;
        double cb_wall = exact_track ? 5.00 : 2.50;
        // Few falsified clauses in a soft-only formula mean few cores. One call that
        // satisfies all remaining clauses can then close the whole gap, so let it finish.
        if (soft_only && coord.ub - wcnf.base_cost < static_cast<__uint128_t>(ns_total / 20)) {
            cb_wall = g_has_global_deadline ? std::max(cb_wall, 0.60 * seconds_to_deadline()) : 15.0;
            cb_conf = 1000000;
        }
        uint64_t cores0 = cores_found;
        run_dual_oll_slice(cb_conf, cb_wall);
        coord.trace("oll");
        if (!exact_track && (cores_found - cores0) >= 4ULL && !dual_halted_safely &&
            !should_stop() && !coord.optimal_by_bounds() && glassmax::rss_budget_ok(64, 1024)) {
            run_dual_oll_slice(3500, 3.00);
        }
    }

    g_telemetry.enter(TelemetryStats::Phase::Second);
    coord.trace("phase");
    // S2: Improvement-Extended NuWLS Runway + Connected Windowed LNS + Polosat
    if (!exact_track && !force_lsu && !force_native_prop && !should_stop() &&
        coord.has_model && !coord.optimal_by_bounds()) {
        if (nuwls.eligible()) {
            export_units_to_nuwls();
            const auto s2_ub0 = coord.ub;
            second_slice();
            if (g_telemetry.enabled && all_init_unit) {
                g_telemetry.obs_uw_warmup_ran[2] = true;
                if (coord.ub < s2_ub0) g_telemetry.obs_uw_warmup_imp[2] = true;
            }
            if (nuwls.has_near_feas && !should_stop() && !coord.optimal_by_bounds()) {
                __uint128_t ub_pre = coord.ub;
                coord.trace("hint");
                CaDiCaL::GlassBox::set_saved_model_phases(dual_solver, nuwls.near_feas_model, wcnf.orig_vars);
                int rr = repair_query(600, 0.60);
                coord.trace("repair", rr);
                if (rr == 10) {
                    auto rm = extract_model_from(dual_solver);
                    bool r_imp = false;
                    {
                        ScopedVerifyCaller vc_rep(TelemetryStats::VC_REPAIR);
                        r_imp = coord.try_model(std::move(rm));
                    }
                    if (r_imp && coord.ub < ub_pre && !should_stop()) {
                        if (g_telemetry.enabled) ++g_telemetry.repair_imp;
                        export_units_to_nuwls();
                        local_search(8000000ULL, std::min(4.0, s2_sls_wall), false, 1.2, 2.0);
                    }
                }
            }
        } else if (ns_total > 0) {
            ++g_telemetry.enc_refusals;
        }
        // Graph-connected Windowed LNS burst before Level-0 Totalizer/Adder commitment!
        if (init_obj.size() >= 600 && window_eligible && !should_stop() && !coord.optimal_by_bounds()) {
            for (int wl = 0; wl < 4 && !should_stop() && !coord.optimal_by_bounds(); ++wl) {
                uint64_t ld = 0;
                const auto w_ub0 = coord.ub;
                if (all_init_unit) {
                    ScopedVerifyCaller vc_win(TelemetryStats::VC_WINDOW);
                    ld = glassmax_v3::run_windowed_lns_totalizer(
                        dual_solver, dual_next_var, wcnf, coord, init_obj, var_adj_obj,
                        sat_calls, 4500, 1.8, static_cast<uint64_t>(++win_lns_builds) * 131ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {}, &hot_core_lits,
                        g_telemetry.enabled ? &g_telemetry.cardinality_windows : nullptr);
                    if (g_telemetry.enabled) {
                        g_telemetry.obs_uw_warmup_ran[3] = true;
                        if (coord.ub < w_ub0) g_telemetry.obs_uw_warmup_imp[3] = true;
                    }
                } else {
                    ScopedVerifyCaller vc_win(TelemetryStats::VC_WINDOW);
                    ld = w_engine.run_heavy_window_lns(
                        dual_solver, dual_next_var, wcnf, coord, init_obj,
                        sat_calls, 4500, 1.8, static_cast<uint64_t>(++win_lns_builds) * 131ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {}, &var_adj_obj, &hot_core_lits,
                        g_telemetry.enabled ? &g_telemetry.weighted_windows : nullptr);
                }
                if (ld == 0) break;
            }
        }
        if (!should_stop() && !coord.optimal_by_bounds()) {
            const auto p_ub0 = coord.ub;
            {
                ScopedVerifyCaller vc_pol(TelemetryStats::VC_POLOSAT);
                glassmax_v3::run_warm_polosat(
                    dual_solver, wcnf, coord, init_obj, init_w_map, all_init_unit, false,
                    polosat_cursor, sat_calls, 4500, 1.20, 17ULL,
                    extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {},
                    nullptr, true, mutation_stats);
            }
            if (g_telemetry.enabled && all_init_unit) {
                g_telemetry.obs_uw_warmup_ran[1] = true;
                if (coord.ub < p_ub0) g_telemetry.obs_uw_warmup_imp[1] = true;
            }
        }
    }

    if (should_stop()) coord.emit_anytime_and_exit();

    // Scale-free upfront Totalizer clause cap proportional to formula clauses
    const uint64_t upfront_tot_cap = all_init_unit
        ? std::clamp<uint64_t>(nh * 2ULL + 20000ULL, 30000ULL, 220000ULL)
        : std::clamp<uint64_t>(static_cast<uint64_t>(static_cast<double>(std::max<size_t>(nh, 10000)) * 0.35), 30000ULL, 180000ULL);
    g_telemetry.enter(TelemetryStats::Phase::Loop);
    coord.trace("phase");
    if (!exact_track && all_init_unit && coord.has_model && !coord.optimal_by_bounds()) {
        try_activate_warm_tot(upfront_tot_cap);
    }

    // ========================================================================
    // Phase 3A-UW: Complete Single-Warm Synergy Loop (ZERO cold primal_solver!)
    //   - Decoupled UW_OBV vs UW_WIN_LNS arms
    //   - Time-normalized log-gap reward & non-bloating Totalizer scale bounds
    // ========================================================================
    if (!exact_track && all_init_unit && !should_stop() && !coord.optimal_by_bounds()) {
        enum UWArm { UW_LSU = 0, UW_POLOSAT = 1, UW_SLS = 2, UW_WIN_LNS = 3, UW_OBV = 4, UW_NUM = 5 };
        double uw_yield[UW_NUM] = {0.52, 0.36, 0.34, 0.32, 0.24};
        int uw_pulls[UW_NUM] = {0, 0, 0, 0, 0};
        int uw_empty[UW_NUM] = {0, 0, 0, 0, 0};
        double uw_scale[UW_NUM] = {1.0, 1.0, 1.0, 1.0, 1.0};
        int uw_epoch = 0;
        int uw_no_imp_epochs = 0;
        bool step_goes_next = false;

        // Without a cheap counter there is no strong search for better solutions yet. The
        // goal pass needs none, so it goes first for as long as it keeps finding some. If its
        // first turn finds none, it ends right away.
        if (!warm_tot_active && !goals.empty() && !force_lsu && !force_native_prop) {
            const double left = g_has_global_deadline ? seconds_to_deadline() : 100.0;
            const double patience = std::max(3.0, 0.12 * left), most = 0.5 * left;
            const auto start = std::chrono::steady_clock::now();
            double last = 0.0;
            for (double now = 0.0; now < most && now - last < (last > 0.0 ? patience : 0.05 * left) && !goal_pass.too_slow() &&
                                   !should_stop() && !coord.optimal_by_bounds(); now = elapsed_sec(start)) {
                const auto before = coord.ub;
                goal_turn(3.0, [&]() {});
                if (nuwls.eligible() && !should_stop() && !coord.optimal_by_bounds())
                    local_search(2500000ULL, 2.0, false, 0.7, 2.0);
                if (coord.ub < before) last = elapsed_sec(start);
            }
        }

        while (!coord.optimal_by_bounds()) {
            near_turns([&]() { sync_warm_tot_bound(); });
            soft_search_turns();
            reduced_turns(uw_empty[UW_LSU] >= 2, [&]() { sync_warm_tot_bound(); });
            if (should_stop()) coord.emit_anytime_and_exit();
            ++uw_epoch;
            if (g_telemetry.enabled) g_telemetry.lsu.epoch = uw_epoch;

            // Stall-triggered Totalizer promotion: formula-proportional cap once SLS+LNS yield diminishes
            if (!warm_tot_active) {
                bool uw_sls_done = (reduced.ready() ? reduced_barren >= 1 : !nuwls.eligible()) || nuwls.last_call_infeas_stall || uw_empty[UW_SLS] >= 1;
                bool lns_cooled = uw_sls_done && (uw_no_imp_epochs >= 2 || uw_empty[UW_WIN_LNS] >= 1);
                // Without this counter the strongest search is not available. A counter much
                // larger than the formula takes over the solver's time, so then the limit
                // is kept without clauses, or by a large counter if that does not suit.
                const uint64_t full_uw_cap = 2500000ULL;
                const uint64_t light_uw_cap = std::clamp<uint64_t>(nh, 1000000ULL, full_uw_cap);
                if (!try_activate_warm_tot(lns_cooled ? light_uw_cap : upfront_tot_cap) && lns_cooled &&
                    !activate_count_bound())
                    try_activate_warm_tot(full_uw_cap);
            }

            double uw_enc_ratio = count_bound.active() ? 1.0 : warm_tot_active
                ? static_cast<double>(warm_tot.clauses_added) / std::max<double>(10000.0, static_cast<double>(nh))
                : 1e9;
            bool compact_tot = (warm_tot_active && uw_enc_ratio <= 0.40);
            bool mid_tot = (warm_tot_active && uw_enc_ratio <= 1.50);
            bool bloated_tot = (warm_tot_active && uw_enc_ratio > 2.50);
            // Without a counter for the main solver, the step search would hold up the searches
            // that do not need one. Then it has to be successful, or these must have stalled.
            const bool step_ready = step_rested() && (step_barren == 0 || warm_tot_active || uw_no_imp_epochs > 2 * step_barren) &&
                                    step_available();
            bool avail[UW_NUM] = {
                warm_tot_active || step_ready,
                coord.has_model && !init_obj.empty() && !(compact_tot && uw_empty[UW_POLOSAT] >= 2),
                nuwls.eligible() && coord.has_model && (both_engines || !reduced.ready()),
                !warm_tot_level0_committed && !compact_tot && coord.has_model && !init_obj.empty() && window_eligible,
                coord.has_model && !init_obj.empty() && !compact_tot &&
                    (!warm_tot_active || uw_empty[UW_OBV] < 1 || (count_bound.active() && !goal_pass.too_slow()))
            };

            int chosen = UW_POLOSAT;
            double best_sc = -1.0;
            for (int a = 0; a < UW_NUM; ++a) {
                if (!avail[a]) continue;
                // Only force initial 1-pull on core arms (skip forced pull on OBV when warm_tot is already active)
                if (uw_pulls[a] == 0 && (a != UW_OBV || !warm_tot_active)) { chosen = a; break; }
                double exp_b = (uw_pulls[a] > 0)
                    ? (0.12 * std::sqrt(std::log(static_cast<double>(uw_epoch + 2)) /
                                        static_cast<double>(uw_pulls[a])))
                    : 0.20;
                double lsu_bonus = (a == UW_LSU && (compact_tot || mid_tot) && uw_empty[UW_LSU] < 2)
                                       ? ((compact_tot ? 0.35 : 0.32) / (1.0 + static_cast<double>(uw_empty[UW_LSU])))
                                       : 0.0;
                double sc = uw_yield[a] + exp_b + lsu_bonus;
                if (sc > best_sc) { best_sc = sc; chosen = a; }
            }
            if (g_telemetry.enabled && uw_epoch == 1 && !g_telemetry.obs_uw_recorded) {
                g_telemetry.obs_uw_recorded = true;
                g_telemetry.obs_uw_first_orig = chosen;
                int sh_chosen = chosen;
                double sh_best = -1.0;
                for (int a = 0; a < UW_NUM; ++a) {
                    if (!avail[a]) continue;
                    // Shadow check: if warm-up already ran this arm without changing bound state, mark pull=1
                    int sh_pulls = (a != UW_LSU && g_telemetry.obs_uw_warmup_ran[a]) ? 1 : 0;
                    if (sh_pulls == 0 && (a != UW_OBV || !warm_tot_active)) { sh_chosen = a; break; }
                    double sh_exp = (sh_pulls > 0) ? (0.12 * std::sqrt(std::log(3.0) / 1.0)) : 0.20;
                    double sh_y = (a != UW_LSU && g_telemetry.obs_uw_warmup_ran[a] && !g_telemetry.obs_uw_warmup_imp[a])
                                      ? 0.65 * uw_yield[a] : uw_yield[a];
                    double sh_lsu = (a == UW_LSU && (compact_tot || mid_tot)) ? (compact_tot ? 0.35 : 0.32) : 0.0;
                    double sh_sc = sh_y + sh_exp + sh_lsu;
                    if (sh_sc > sh_best) { sh_best = sh_sc; sh_chosen = a; }
                }
                g_telemetry.obs_uw_first_shadow = sh_chosen;
            }

            uint64_t gap_before = std::max<uint64_t>(1ULL, coord.gap_real());
            __uint128_t ub_before = coord.ub;
            if (trace) std::fprintf(stderr, "[t=%.3f] Phase 3A-UW ep=%d arm=%d ub=%s\n", elapsed_sec(t_start), uw_epoch, chosen, glassmax::u128_to_str(ub_before).c_str());
            auto arm_t0 = std::chrono::steady_clock::now();
            g_telemetry.arm_calls[chosen]++;
            if (g_telemetry.enabled) g_telemetry.arm_entered[chosen]++;
            uw_pulls[chosen]++;
            double mult = std::min(32.0, uw_scale[chosen]);
            double work_spent = 1.0;
            bool arm_executed = true;
            static const char* kUWArmKinds[UW_NUM] = {"uw_lsu", "uw_polosat", "uw_sls", "uw_win_lns", "uw_obv"};
            int act_idx = -1;
            const uint64_t act_acc0 = g_telemetry.verify_imp;
            const uint64_t act_c0 = CaDiCaL::GlassBox::conflicts(dual_solver);
            const uint64_t act_p0 = CaDiCaL::GlassBox::propagations(dual_solver);
            if (g_telemetry.enabled && g_telemetry.action_count < TelemetryStats::kMaxActions) {
                act_idx = static_cast<int>(g_telemetry.action_count++);
                auto& ar = g_telemetry.actions[act_idx];
                ar.kind = kUWArmKinds[chosen];
                ar.parent = -1;
                ar.t_enter = elapsed_sec(g_telemetry.origin);
                ar.ub_start_valid = coord.has_model;
                ar.ub_start_hi = coord.ub > std::numeric_limits<uint64_t>::max();
                ar.ub_start_lo = static_cast<uint64_t>(coord.ub);
                ar.lb_scope = coord.oll_lb_valid ? "oll+dual" : "dual";
                ar.perm_bound = warm_tot_level0_committed;
                ar.closed = false;
                g_telemetry.open_action_idx = act_idx;
            }

            if (chosen == UW_LSU) {
                double w0 = solver_work_units(dual_solver);
                // Without clauses the limit prunes less, so no single try gets very long.
                double max_lsu_mult = count_bound.active() ? 1.0 : !bloated_tot ? mult : std::min(4.0, mult);
                int base_c = compact_tot ? 64000 : (bloated_tot ? 16000 : 32000);
                int conf_b = static_cast<int>(static_cast<double>(base_c) * max_lsu_mult);
                double safety_w = !bloated_tot
                                      ? std::min(45.0, (compact_tot ? 18.0 : 12.0) * std::sqrt(max_lsu_mult))
                                      : std::min(12.0, 6.0 * std::sqrt(max_lsu_mult));
                if (g_telemetry.enabled && max_lsu_mult > 1.0)
                    ++g_telemetry.lsu.raised_calls;
                if (trace)
                    std::fprintf(stderr, "c uw_lsu epoch=%d empty=%d scale=%.1f budget=%d wall=%.3f cb=%d\n",
                                 uw_epoch, uw_empty[UW_LSU], max_lsu_mult, conf_b, safety_w, warm_tot_core_boosted);
                // Two engines share this search. The one that found something goes on.
                if (step_ready && (step_goes_next || !warm_tot_active)) {
                    const double s0 = step.work();
                    step_goes_next = step_in_loop(safety_w);
                    if (coord.ub < ub_before) {
                        sync_warm_tot_bound();
                        local_search(80000ULL, 0.40, true);
                        sync_warm_tot_bound();
                    }
                    work_spent = std::max(1.0, step.work() - s0);
                } else {
                    if (run_warm_tot_lsu(conf_b, safety_w)) {
                        coord.claim_optimum(warm_tot_core_boosted ? "v3_cb_tot_opt" : "v3_warm_tot_opt",
                                            true, format_stats("v3_cb_tot").c_str());
                    }
                    main_gain = gain_since(ub_before, arm_t0);
                    step_goes_next = main_gain <= step_gain;
                    work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
                }
            } else if (chosen == UW_POLOSAT) {
                double w0 = solver_work_units(dual_solver);
                double eff_m = (uw_empty[chosen] >= 2) ? 0.5 : std::min(4.0, mult);
                int conf_b = static_cast<int>(4500.0 * eff_m);
                double safety_w = (uw_empty[chosen] >= 2) ? 1.2 : std::min(5.0, 1.8 * std::sqrt(eff_m));
                bool ps_opt = false;
                {
                    ScopedVerifyCaller vc_pol(TelemetryStats::VC_POLOSAT);
                    glassmax_v3::run_warm_polosat(
                        dual_solver, wcnf, coord, init_obj, init_w_map, true, warm_tot_level0_committed,
                        polosat_cursor, sat_calls, conf_b, safety_w, static_cast<uint64_t>(uw_epoch) * 4099ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {
                            sync_warm_tot_bound();
                            if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                                local_search(60000ULL, 0.40, true);
                                sync_warm_tot_bound();
                            }
                        }, &ps_opt, !compact_tot);
                }
                if (ps_opt || coord.optimal_by_bounds()) {
                    coord.claim_optimum("v3_cb_polosat_opt", true, format_stats("v3_cb_polosat").c_str());
                }
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            } else if (chosen == UW_SLS) {
                bool lsu_stalled = (!warm_tot_active || uw_empty[UW_LSU] >= 2);
                double eff_m = (!lsu_stalled && uw_empty[chosen] >= 2) ? 0.5 : std::min(4.0, mult);
                uint64_t flips_b = static_cast<uint64_t>(2500000.0 * eff_m);
                double safety_w = (!lsu_stalled && uw_empty[chosen] >= 2)
                                      ? 1.5
                                      : std::min(12.0, std::clamp(log_obj * 0.45, 2.0, 4.0) * std::sqrt(eff_m));
                double sls_fut = lsu_stalled ? 2.2 : 1.2;
                export_units_to_nuwls();
                uint64_t actual_flips = local_search(flips_b, safety_w, false, sls_fut, 2.0);
                if (actual_flips == 0 && !nuwls.has_near_feas) arm_executed = false;
                work_spent = std::max(1.0, static_cast<double>(actual_flips) / 25.0);
                sync_warm_tot_bound();
                // SLS Near-Feasible -> Warm CDCL Micro-Repair Handoff (turns near-feas SLS valleys into verified models!)
                if (nuwls.has_near_feas && !should_stop() && !coord.optimal_by_bounds()) {
                    coord.trace("hint");
                    CaDiCaL::GlassBox::set_saved_model_phases(dual_solver, nuwls.near_feas_model, wcnf.orig_vars);
                    int rr = repair_query(250, 0.35);
                    coord.trace("repair", rr);
                    if (rr == 10) {
                        auto rm = extract_model_from(dual_solver);
                        bool r_imp = false;
                        {
                            ScopedVerifyCaller vc_rep(TelemetryStats::VC_REPAIR);
                            r_imp = coord.try_model(std::move(rm));
                        }
                        if (r_imp) {
                            if (g_telemetry.enabled) ++g_telemetry.repair_imp;
                            sync_warm_tot_bound();
                            if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                                local_search(60000ULL, 0.12, true);
                                sync_warm_tot_bound();
                            }
                        }
                    } else if (rr == 20 && warm_tot_level0_committed) {
                        coord.claim_optimum("v3_repair_tot_opt", true, format_stats("v3_repair").c_str());
                    }
                }
            } else if (chosen == UW_WIN_LNS) {
                double w0 = solver_work_units(dual_solver);
                double eff_lns_m = (uw_empty[chosen] >= 2) ? 1.0 : std::min(6.0, mult);
                int conf_b = static_cast<int>(8000.0 * eff_lns_m);
                double safety_w = (uw_empty[chosen] >= 2) ? 1.5 : std::min(7.0, 2.0 * std::sqrt(eff_lns_m));
                uint64_t calls0 = sat_calls;
                uint64_t win_d = 0;
                {
                    ScopedVerifyCaller vc_win(TelemetryStats::VC_WINDOW);
                    win_d = glassmax_v3::run_windowed_lns_totalizer(
                        dual_solver, dual_next_var, wcnf, coord, init_obj, var_adj_obj,
                        sat_calls, std::min(conf_b, 8000), safety_w, static_cast<uint64_t>(++win_lns_builds) * 997ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() { sync_warm_tot_bound(); }, &hot_core_lits,
                        g_telemetry.enabled ? &g_telemetry.cardinality_windows : nullptr);
                }
                if (sat_calls == calls0) arm_executed = false;
                if (win_d > 0 && nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                    local_search(150000ULL, 0.25, true);
                    sync_warm_tot_bound();
                }
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            } else {  // UW_OBV (decoupled clause-free prefix OBV-BS!)
                double w0 = solver_work_units(dual_solver);
                double eff_obv_m = (uw_empty[chosen] >= 2) ? 1.0 : std::min(4.0, mult);
                int conf_b = static_cast<int>(6000.0 * eff_obv_m);
                double safety_w = (uw_empty[chosen] >= 2) ? 1.5 : std::min(4.5, 2.0 * std::sqrt(eff_obv_m));
                uint64_t obv_d = 0;
                if (!goals.empty() && !goal_pass.too_slow()) {
                    // Next to a limit without clauses the main search takes long turns, so this one does too.
                    if (count_bound.active()) safety_w = 6.0;
                    ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
                    obv_d = goal_pass.run(dual_solver, coord, wcnf.orig_vars, goals, sat_calls, safety_w, extract_cb,
                                          lit_sat_cb, stop_cb, make_wall_term, [&]() { sync_warm_tot_bound(); });
                    if (trace) std::fprintf(stderr, "[t=%.3f] goal arm %llu: calls=%llu met=%llu missed=%llu unknown=%llu ub=%s\n", elapsed_sec(t_start), (unsigned long long)goal_pass.passes, (unsigned long long)goal_pass.calls, (unsigned long long)goal_pass.met, (unsigned long long)goal_pass.missed, (unsigned long long)goal_pass.unknown, glassmax::u128_to_str(coord.ub).c_str());
                } else {
                    ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
                    obv_d = glassmax_v3::run_ums_obv_bs(
                        dual_solver, wcnf, coord, init_obj, true,
                        sat_calls, std::min(conf_b, 12000), safety_w, static_cast<uint64_t>(obv_wave_id++) * 7919ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() { sync_warm_tot_bound(); });
                }
                if (obv_d > 0 && nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                    local_search(150000ULL, 0.25, true);
                    sync_warm_tot_bound();
                }
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            }

            __uint128_t d_ub = (coord.has_model && coord.ub < ub_before) ? (ub_before - coord.ub) : 0;
            uint64_t gap_after = std::max<uint64_t>(1ULL, coord.gap_real());
            if (g_telemetry.enabled) {
                g_telemetry.arm_returned[chosen]++;
                g_telemetry.arm_sec[chosen] += elapsed_sec(arm_t0);
                if (d_ub > 0) g_telemetry.arm_imp[chosen]++;
                if (act_idx >= 0) {
                    auto& ar = g_telemetry.actions[act_idx];
                    ar.t_exit = elapsed_sec(g_telemetry.origin);
                    ar.ub_end_valid = coord.has_model;
                    ar.ub_end_hi = coord.ub > std::numeric_limits<uint64_t>::max();
                    ar.ub_end_lo = static_cast<uint64_t>(coord.ub);
                    ar.accepted = g_telemetry.verify_imp - act_acc0;
                    ar.confs = CaDiCaL::GlassBox::conflicts(dual_solver) - act_c0;
                    ar.props = CaDiCaL::GlassBox::propagations(dual_solver) - act_p0;
                    ar.reason = (d_ub > 0) ? "gain" : "empty";
                    ar.closed = true;
                    g_telemetry.open_action_idx = -1;
                }
            }
            double log_gain = (d_ub > 0 && gap_before > gap_after)
                ? (std::log(static_cast<double>(gap_before) + 1.0) - std::log(static_cast<double>(gap_after) + 1.0))
                : 0.0;
            double inst_y = std::min(2.5, (log_gain * 10000.0) / std::max(500.0, work_spent));
            uw_yield[chosen] = 0.65 * uw_yield[chosen] + 0.35 * inst_y;
            if (d_ub > 0) {
                uw_no_imp_epochs = 0;
                uw_empty[chosen] = 0;
                uw_scale[chosen] = 1.0;
            } else {
                ++uw_no_imp_epochs;
                uw_empty[chosen] += (chosen == UW_SLS && nuwls.last_call_infeas_stall) ? 2 : 1;
                if (arm_executed) {
                    if (chosen == UW_LSU && !bloated_tot) {
                        uw_scale[chosen] = std::min(32.0, uw_scale[chosen] * 2.0);
                    } else if (chosen == UW_WIN_LNS) {
                        uw_scale[chosen] = std::min(16.0, uw_scale[chosen] * 1.5);
                    } else {
                        uw_scale[chosen] = std::min(4.0, uw_scale[chosen] * 1.5);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Phase 3B-W: Single-Warm Weighted Anytime Engine (ZERO cold primal_solver!)
    //   GlobalHardener -> Exact __uint128_t BMO Tier Peeling -> Exact Single-Warm
    //   CompactWeightedAdder (OR Progressive Clustered-LSU + Heavy-Window LNS)
    //   <-> Backbone WarmPolosat <-> NuWLS — all sharing warm dual_solver!
    // ========================================================================
    if (!exact_track && !all_init_unit && !should_stop() && !coord.optimal_by_bounds()) {
        const uint64_t w_cl_budget = std::min<uint64_t>(
            650000ULL, std::max<uint64_t>(250000ULL, static_cast<uint64_t>(live_clauses_est)));

        auto on_w_improve = [&]() {
            w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
            w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
            if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                local_search(60000ULL, 0.40, true);
                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
            }
        };

        // Initial Global Hardening + Exact BMO Peeling burst!
        w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
        if (!should_stop() && !coord.optimal_by_bounds()) {
            if (w_engine.run_bmo_slice(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                       w_cl_budget, dual_halted_safely, sat_calls, 12000, 3.5,
                                       extract_cb, lit_sat_cb, stop_cb, make_wall_term, on_w_improve)) {
                coord.claim_optimum("v3_bmo_opt", true, format_stats("v3_bmo").c_str());
            }
        }

        // If BMO exhausted and exact remainder encoding is compact relative to formula, activate immediately
        if (!should_stop() && !coord.optimal_by_bounds() && !w_engine.cur_bmo.active) {
            bool p_opt = false;
            auto pf_t0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (g_telemetry.enabled) ++g_telemetry.w_preflight_calls;
            bool w_act_ok = w_engine.try_activate_exact_rem(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                            init_lb_scaled, w_gcd, std::min<uint64_t>(w_cl_budget, upfront_tot_cap),
                                            true, dual_halted_safely, stop_cb, p_opt, false, false);
            if (g_telemetry.enabled) {
                g_telemetry.w_preflight_sec += elapsed_sec(pf_t0);
                if (!w_act_ok && !p_opt) ++g_telemetry.w_preflight_refusals;
            }
            if (p_opt) coord.claim_optimum("v3_w_fixed_opt", true, format_stats("v3_w_fixed").c_str());
        }

        enum WArm { W_SAT_LSU = 0, W_POLOSAT = 1, W_SLS = 2, W_WIN_LNS = 3, W_NUM = 4 };
        double obj_density = std::clamp(std::log10(std::max<double>(10.0, static_cast<double>(init_obj.size()))) / 5.0, 0.0, 1.0);
        bool w_huge_boss = (sls_cost_ratio > 1.5 && obj_density >= 0.80);
        double w_yield[W_NUM] = {0.48 - 0.18 * obj_density, 0.35, 0.32 + 0.20 * obj_density, 0.34};
        int w_pulls[W_NUM] = {0, 0, 0, 0};
        int w_empty[W_NUM] = {0, 0, 0, 0};
        double w_scale[W_NUM] = {1.0, 1.0, 1.0, 1.0};
        int w_epoch = 0;
        int w_no_imp_epochs = 0;
        bool step_goes_next = false;

        while (!coord.optimal_by_bounds()) {
            // Once only better solutions are allowed, the pass cannot get anywhere here.
            if (!w_engine.exact_rem_level0_committed)
                goal_turns([&]() {
                    w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                    w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
                });
            near_turns([&]() {
                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
            });
            soft_search_turns();
            reduced_turns(w_empty[W_SAT_LSU] >= 2, [&]() {
                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
            });
            if (reduced.ready() && !both_engines && reduced_barren >= 2 && elapsed_sec(t_start) > 60.0) {
                both_engines = true;
                if (trace) std::fprintf(stderr, "[t=%.3f] other local search joins ub=%s\n", elapsed_sec(t_start), glassmax::u128_to_str(coord.ub).c_str());
            }
            if (should_stop()) coord.emit_anytime_and_exit();
            ++w_epoch;

            w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);

            // Stall-triggered Exact Single-Warm Promotion: unlock GTE/Frontier2 as soon as SLS settles, keep Adder until LNS cools!
            if (!w_engine.exact_rem_active && !w_engine.cur_bmo.active && w_epoch >= 2) {
                bool p_opt = false;
                bool sls_done = (reduced.ready() ? reduced_barren >= 1 : !nuwls.eligible()) || nuwls.last_call_infeas_stall || w_empty[W_SLS] >= 1;
                bool lns_done = sls_done && (w_no_imp_epochs >= 2 || w_empty[W_WIN_LNS] >= 1);
                uint64_t dyn_w_cap = lns_done ? w_cl_budget : std::min<uint64_t>(w_cl_budget, upfront_tot_cap);
                auto pf_t0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (g_telemetry.enabled) ++g_telemetry.w_preflight_calls;
                bool w_act_ok = w_engine.try_activate_exact_rem(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                                init_lb_scaled, w_gcd, dyn_w_cap,
                                                true, dual_halted_safely, stop_cb, p_opt, lns_done, sls_done);
                if (g_telemetry.enabled) {
                    g_telemetry.w_preflight_sec += elapsed_sec(pf_t0);
                    if (!w_act_ok && !p_opt) ++g_telemetry.w_preflight_refusals;
                }
                if (p_opt) coord.claim_optimum("v3_w_fixed_opt", true, format_stats("v3_w_fixed").c_str());
            }

            bool exact_bound_live = w_engine.exact_rem_level0_committed;
            bool has_exact_w_enc = w_engine.cur_bmo.active || w_engine.exact_rem_active;
            bool w_exact_unary = (w_engine.exact_mode != glassmax_v3::SingleWarmWeightedEngine::EXACT_ADDER);
            double w_enc_ratio = exact_bound_live
                ? static_cast<double>(w_engine.exact_rem_clauses()) / std::max<double>(10000.0, static_cast<double>(nh))
                : 1e9;
            bool w_tiny_exact = exact_bound_live && w_exact_unary && w_enc_ratio <= 0.40;
            bool w_exact_compact = exact_bound_live && w_enc_ratio <= 2.0;
            bool avail[W_NUM] = {
                coord.has_model && !init_obj.empty(),
                coord.has_model && !init_obj.empty() && !(w_tiny_exact && w_empty[W_POLOSAT] >= 1),
                nuwls.eligible() && coord.has_model && (both_engines || !reduced.ready()),
                !exact_bound_live && !w_engine.cur_bmo.active && coord.has_model && !init_obj.empty() && window_eligible
            };

            int chosen = W_SAT_LSU;
            double best_sc = -1.0;
            for (int a = 0; a < W_NUM; ++a) {
                if (!avail[a]) continue;
                if (w_pulls[a] == 0) { chosen = a; break; }
                double exp_b = 0.12 * std::sqrt(std::log(static_cast<double>(w_epoch + 2)) /
                                                static_cast<double>(w_pulls[a]));
                double lsu_bonus = (a == W_SAT_LSU && (w_engine.cur_bmo.active || w_tiny_exact || (w_exact_compact && w_empty[W_SAT_LSU] < 2)))
                                       ? ((w_engine.cur_bmo.active || w_tiny_exact) ? 0.35 : (0.32 / (1.0 + static_cast<double>(w_empty[W_SAT_LSU]))))
                                       : 0.0;
                double sc = w_yield[a] + exp_b + lsu_bonus;
                if (sc > best_sc) { best_sc = sc; chosen = a; }
            }

            uint64_t gap_before = std::max<uint64_t>(1ULL, coord.gap_real());
            __uint128_t ub_before = coord.ub;
            if (trace) std::fprintf(stderr, "[t=%.3f] Phase 3B-W ep=%d arm=%d ub=%s\n", elapsed_sec(t_start), w_epoch, chosen, glassmax::u128_to_str(ub_before).c_str());
            auto arm_t0 = std::chrono::steady_clock::now();
            g_telemetry.arm_calls[chosen]++;
            if (g_telemetry.enabled) g_telemetry.arm_entered[chosen]++;
            w_pulls[chosen]++;
            double mult = std::min(32.0, w_scale[chosen]);
            double work_spent = 1.0;

            if (chosen == W_SAT_LSU) {
                double w0 = solver_work_units(dual_solver);
                double cap_mult = has_exact_w_enc ? mult : ((w_empty[chosen] >= 2) ? 1.0 : std::min(3.0, mult));
                int base_c = w_huge_boss ? 4000 : (w_exact_compact ? 28000 : (has_exact_w_enc ? 16000 : 4000));
                int conf_b = static_cast<int>(static_cast<double>(base_c) * cap_mult);
                double safety_w = (!has_exact_w_enc && w_empty[chosen] >= 2)
                                      ? 1.5
                                      : std::min(w_huge_boss ? 6.0 : (has_exact_w_enc ? 26.0 : 5.0),
                                                 (has_exact_w_enc ? 5.0 : 2.2) * std::sqrt(cap_mult));
                const bool step_turn_now = step_goes_next && step_rested() && step_available();
                const auto main_start = std::chrono::steady_clock::now();
                const double s0 = step.work();
                if (step_turn_now) {
                    // As on unweighted formulas, two engines share this search.
                    step_goes_next = step_in_loop(safety_w);
                    if (coord.ub < ub_before) {
                        on_w_improve();
                        local_search(80000ULL, 0.40, true);
                    }
                } else if (w_engine.cur_bmo.active || !w_engine.bmo_exhausted) {
                    const auto wbt0 = std::chrono::steady_clock::now();
                    bool wb_opt = false;
                    {
                        ScopedVerifyCaller vc_bmo(TelemetryStats::VC_BMO);
                        wb_opt = w_engine.run_bmo_slice(dual_solver, dual_next_var, wcnf, coord, init_obj,
                                                   w_cl_budget, dual_halted_safely, sat_calls, conf_b, safety_w,
                                                   extract_cb, lit_sat_cb, stop_cb, make_wall_term, on_w_improve);
                    }
                    if (g_telemetry.enabled) {
                        auto& wb = g_telemetry.wback[TelemetryStats::WB_BMO];
                        ++wb.calls; wb.sec += elapsed_sec(wbt0); if (coord.ub < ub_before) ++wb.imp;
                    }
                    if (wb_opt) {
                        coord.claim_optimum("v3_bmo_opt", true, format_stats("v3_bmo").c_str());
                    }
                } else if (w_engine.exact_rem_active) {
                    const auto wbt0 = std::chrono::steady_clock::now();
                    bool wb_opt = false;
                    {
                        ScopedVerifyCaller vc_lsu(TelemetryStats::VC_LSU);
                        wb_opt = w_engine.run_exact_rem_lsu(dual_solver, dual_next_var, wcnf, coord, w_gcd,
                                                       sat_calls, conf_b, safety_w,
                                                       extract_cb, lit_sat_cb, stop_cb, make_wall_term, on_w_improve);
                    }
                    if (g_telemetry.enabled) {
                        auto& wb = g_telemetry.wback[TelemetryStats::WB_EXACT];
                        ++wb.calls; wb.sec += elapsed_sec(wbt0); if (coord.ub < ub_before) ++wb.imp;
                    }
                    if (wb_opt) {
                        coord.claim_optimum("v3_w_exact_opt", true, format_stats("v3_w_exact").c_str());
                    }
                } else {
                    const auto wbt0 = std::chrono::steady_clock::now();
                    uint64_t obv_d = 0;
                    {
                        ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
                        obv_d = glassmax_v3::run_ums_obv_bs(
                            dual_solver, wcnf, coord, init_obj, false,
                            sat_calls, conf_b, safety_w, static_cast<uint64_t>(obv_wave_id++) * 3571ULL,
                            extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {
                                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                            }, tiers);
                    }
                    if (g_telemetry.enabled) {
                        auto& wb = g_telemetry.wback[TelemetryStats::WB_OBV_FB];
                        ++wb.calls; wb.sec += elapsed_sec(wbt0); if (coord.ub < ub_before) ++wb.imp;
                    }
                    if (obv_d > 0) on_w_improve();
                }
                if (!step_turn_now) {
                    main_gain = gain_since(ub_before, main_start);
                    step_goes_next = main_gain <= step_gain;
                }
                work_spent = std::max(1.0, step_turn_now ? step.work() - s0 : solver_work_units(dual_solver) - w0);
            } else if (chosen == W_POLOSAT) {
                double w0 = solver_work_units(dual_solver);
                double eff_m = (w_empty[chosen] >= 2) ? 0.5 : std::min(4.0, mult);
                int conf_b = static_cast<int>(4500.0 * eff_m);
                double safety_w = (w_empty[chosen] >= 2) ? 1.2 : std::min(5.0, 1.8 * std::sqrt(eff_m));
                bool ps_opt = false;
                {
                    ScopedVerifyCaller vc_pol(TelemetryStats::VC_POLOSAT);
                    glassmax_v3::run_warm_polosat(
                        dual_solver, wcnf, coord, init_obj, init_w_map, false, exact_bound_live,
                        polosat_cursor, sat_calls, conf_b, safety_w, static_cast<uint64_t>(w_epoch) * 4099ULL,
                        extract_cb, lit_sat_cb, stop_cb, make_wall_term, on_w_improve, &ps_opt,
                        true, mutation_stats);
                }
                if (ps_opt || coord.optimal_by_bounds()) {
                    coord.claim_optimum("v3_w_polosat_opt", true, format_stats("v3_w_polosat").c_str());
                }
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            } else if (chosen == W_SLS) {
                bool lsu_stalled = (!has_exact_w_enc || w_empty[W_SAT_LSU] >= 2);
                double eff_m = (!lsu_stalled && w_empty[chosen] >= 2) ? 0.5 : std::min(4.0, mult);
                uint64_t flips_b = static_cast<uint64_t>(2500000.0 * eff_m);
                double safety_w = (!lsu_stalled && w_empty[chosen] >= 2)
                                      ? 1.5
                                      : std::min((!has_exact_w_enc && lsu_stalled) ? 18.0 : (w_huge_boss ? 12.0 : 10.0),
                                                 (w_huge_boss ? 3.8 : 2.8) * std::sqrt(eff_m));
                double sls_fut = (lsu_stalled && obj_density >= 0.60) ? 2.6 : 1.3;
                double sls_pat = (!has_exact_w_enc && lsu_stalled && obj_density >= 0.60) ? 3.0 : 2.0;
                export_units_to_nuwls();
                uint64_t actual_flips = local_search(flips_b, safety_w, false, sls_fut, sls_pat);
                work_spent = std::max(1.0, static_cast<double>(actual_flips) / 25.0);
                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                w_engine.sync_exact_rem_bound(dual_solver, wcnf, coord, w_gcd);
                // SLS Near-Feasible -> Warm CDCL Micro-Repair Handoff on Weighted!
                if (nuwls.has_near_feas && !should_stop() && !coord.optimal_by_bounds()) {
                    coord.trace("hint");
                    const auto rt0 = g_telemetry.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (g_telemetry.enabled) {
                        ++g_telemetry.repair_calls;
                        if (coord.has_model && nuwls.near_feas_cost >= coord.ub) ++g_telemetry.repair_stale_cost;
                    }
                    CaDiCaL::GlassBox::set_saved_model_phases(dual_solver, nuwls.near_feas_model, wcnf.orig_vars);
                    nuwls.has_near_feas = false;
                    nuwls.near_feas_cost = ~static_cast<__uint128_t>(0);
                    WallClockTerminator rt(0.35);
                    ScopedTerminator rg(dual_solver, &rt);
                    dual_solver.limit("conflicts", 250);
                    int rr = dual_solver.solve();
                    coord.trace("repair", rr);
                    dual_solver.limit("conflicts", -1);
                    ++sat_calls;
                    if (g_telemetry.enabled) {
                        g_telemetry.repair_sec += elapsed_sec(rt0);
                        if (rr == 10) ++g_telemetry.repair_sat;
                        else if (rr == 20) ++g_telemetry.repair_unsat;
                        else ++g_telemetry.repair_unknown;
                    }
                    if (rr == 10) {
                        auto rm = extract_model_from(dual_solver);
                        bool r_imp = false;
                        {
                            ScopedVerifyCaller vc_rep(TelemetryStats::VC_REPAIR);
                            r_imp = coord.try_model(std::move(rm));
                        }
                        if (r_imp) {
                            if (g_telemetry.enabled) ++g_telemetry.repair_imp;
                            on_w_improve();
                        }
                    } else if (rr == 20 && exact_bound_live) {
                        coord.claim_optimum("v3_w_repair_opt", true, format_stats("v3_w_repair").c_str());
                    }
                }
            } else {
                double w0 = solver_work_units(dual_solver);
                double eff_lns_m = (w_empty[chosen] >= 2) ? 1.0 : std::min(6.0, mult);
                int conf_b = static_cast<int>(8000.0 * eff_lns_m);
                double safety_w = (w_empty[chosen] >= 2) ? 1.5 : std::min(7.0, 2.0 * std::sqrt(eff_lns_m));
                uint64_t win_d = 0;
                if ((++win_lns_builds & 3ULL) != 0ULL && (init_obj.size() - w_engine.peeled_end) <= 100000) {
                    const auto wbt0 = std::chrono::steady_clock::now();
                    {
                        ScopedVerifyCaller vc_win(TelemetryStats::VC_WINDOW);
                        win_d = w_engine.run_heavy_window_lns(
                            dual_solver, dual_next_var, wcnf, coord, init_obj,
                            sat_calls, std::min(conf_b, 8000), safety_w, static_cast<uint64_t>(win_lns_builds) * 997ULL,
                            extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {
                                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                            }, &var_adj_obj, &hot_core_lits, g_telemetry.enabled ? &g_telemetry.weighted_windows : nullptr);
                    }
                    if (g_telemetry.enabled) {
                        auto& wb = g_telemetry.wback[TelemetryStats::WB_WIN_HEAVY];
                        ++wb.calls; wb.sec += elapsed_sec(wbt0); if (coord.ub < ub_before) ++wb.imp;
                    }
                } else {
                    const auto wbt0 = std::chrono::steady_clock::now();
                    {
                        ScopedVerifyCaller vc_obv(TelemetryStats::VC_OBV);
                        win_d = glassmax_v3::run_ums_obv_bs(
                            dual_solver, wcnf, coord, init_obj, false,
                            sat_calls, std::min(conf_b, 8000), std::min(safety_w, 2.5), static_cast<uint64_t>(obv_wave_id++) * 7919ULL,
                            extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {
                                w_engine.harden_disjoint(dual_solver, wcnf, coord, init_obj, init_lb_scaled, w_gcd, dual_halted_safely);
                            }, tiers);
                    }
                    if (g_telemetry.enabled) {
                        auto& wb = g_telemetry.wback[TelemetryStats::WB_WIN_OBV];
                        ++wb.calls; wb.sec += elapsed_sec(wbt0); if (coord.ub < ub_before) ++wb.imp;
                    }
                }
                if (win_d > 0) on_w_improve();
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            }

            __uint128_t d_ub = (coord.has_model && coord.ub < ub_before) ? (ub_before - coord.ub) : 0;
            if (g_telemetry.enabled) {
                g_telemetry.arm_returned[chosen]++;
                g_telemetry.arm_sec[chosen] += elapsed_sec(arm_t0);
                if (d_ub > 0) g_telemetry.arm_imp[chosen]++;
            }
            double frac = static_cast<double>(d_ub) / static_cast<double>(gap_before);
            double inst_y = std::min(2.5, (frac * 10000.0) / std::max(500.0, work_spent));
            w_yield[chosen] = 0.65 * w_yield[chosen] + 0.35 * inst_y;
            if (d_ub > 0) {
                w_no_imp_epochs = 0;
                w_empty[chosen] = 0;
                w_scale[chosen] = 1.0;
            } else {
                ++w_no_imp_epochs;
                w_empty[chosen] += (chosen == W_SLS && nuwls.last_call_infeas_stall) ? 2 : 1;
                if ((chosen == W_SAT_LSU && has_exact_w_enc) || chosen == W_WIN_LNS) {
                    w_scale[chosen] = std::min(32.0, w_scale[chosen] * 2.0);
                } else {
                    w_scale[chosen] = std::min(4.0, w_scale[chosen] * 1.5);
                }
            }
        }
    }

    // Phase 3B (Weighted Anytime & Exact Track): 6-Arm Portfolio + WarmPolosat
    enum Arm { ARM_SLS = 0, ARM_POLOSAT = 1, ARM_BEAVER_LNS = 2, ARM_LSU = 3, ARM_DUAL = 4, ARM_PROVER = 5, NUM_ARMS = 6 };
    double sls_seed = (relax_overhead > 2.0) ? 0.45 : 0.34;
    double dual_seed = exact_track ? 0.40 : 0.08;
    double arm_yield[NUM_ARMS] = {sls_seed, 0.38, 0.28, 0.30, dual_seed, 0.0};
    int arm_empty_streak[NUM_ARMS] = {};
    int arm_pulls[NUM_ARMS] = {};
    double arm_work_scale[NUM_ARMS] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    double arm_seconds[NUM_ARMS] = {};
    double dual_gain = 0.0;
    double dual_eta = std::numeric_limits<double>::infinity();  // Time to close the gap at the latest rate.

    double proof_seconds[2] = {};  // Time spent on each of the two proofs.
    const double proof_trial = g_has_global_deadline ? std::max(10.0, 0.15 * seconds_to_deadline()) : 60.0;

    bool warm_tot_refused = false;
    int epoch = 0;
    while (!coord.optimal_by_bounds()) {
        if (should_stop()) coord.emit_anytime_and_exit();
        ++epoch;

        bool primal_stalled = (arm_empty_streak[ARM_SLS] >= 3 &&
                               arm_empty_streak[ARM_POLOSAT] >= 3 &&
                               arm_empty_streak[ARM_BEAVER_LNS] >= 2 &&
                               arm_empty_streak[ARM_LSU] >= 2);
        bool allow_dual_now = !dual_halted_safely && oll_residual_complete && coord.oll_lb_valid &&
                              (exact_track || primal_stalled || !coord.has_model);

        bool avail[NUM_ARMS] = {
            nuwls.eligible() && coord.has_model,
            coord.has_model && !init_obj.empty(),
            use_beaver && coord.has_model && primal_allowed && !init_obj.empty(),
            coord.has_model && (primal_allowed || (exact_track && all_init_unit && !warm_tot_refused)) && !init_obj.empty(),
            allow_dual_now,
            ub_prover != nullptr
        };

        int chosen = -1;
        double best_score = -1.0;
        // The exact track is about the proof. Core-guided search and the
        // upper-bound searches get fixed shares of the time, and the steps that only
        // look for better solutions get the rest. Pick the arm furthest behind.
        // The unweighted ARM_LSU continues from the cores found so far, which is strong
        // for small gaps. ARM_PROVER starts afresh and does better when cores are poor.
        if (exact_track) {
            static constexpr double kShares[2][NUM_ARMS] = {{0.04, 0.04, 0.02, 0.05, 0.60, 0.25},
                                                            {0.04, 0.04, 0.02, 0.20, 0.50, 0.20}};
            // A core-guided proof that is on course to finish in time gets most of it.
            const double left = g_has_global_deadline ? seconds_to_deadline() : 600.0;
            double kShare[NUM_ARMS];
            std::copy_n(kShares[all_init_unit ? 1 : 0], static_cast<int>(NUM_ARMS), kShare);
            if (dual_eta < left) kShare[ARM_DUAL] = 4.0;
            double total = 0.0, avail_share = 0.0;
            for (int a = 0; a < NUM_ARMS; ++a) {
                if (!avail[a]) continue;
                total += arm_seconds[a];
                avail_share += kShare[a];
            }
            for (int a = 0; a < NUM_ARMS; ++a) {
                if (!avail[a]) continue;
                const double behind = kShare[a] / avail_share * (total + 1.0) - arm_seconds[a];
                if (chosen < 0 || behind > best_score) { best_score = behind; chosen = a; }
            }
        } else for (int a = 0; a < NUM_ARMS; ++a) {
            if (!avail[a]) continue;
            if (arm_pulls[a] == 0) { chosen = a; break; }
            double explore = 0.14 * std::sqrt(std::log(static_cast<double>(epoch + 2)) /
                                              static_cast<double>(arm_pulls[a]));
            double dual_bonus = (a == ARM_DUAL && primal_stalled) ? 0.30 : 0.0;
            double sc = arm_yield[a] + explore + dual_bonus;
            if (sc > best_score) { best_score = sc; chosen = a; }
        }
        if (chosen < 0) coord.emit_anytime_and_exit();

        uint64_t gap_before = std::max<uint64_t>(1ULL, coord.gap_real());
        __uint128_t ub_before = coord.ub;
        __uint128_t lb_before = coord.real_lb_128();
        arm_pulls[chosen]++;
        const auto arm_start = std::chrono::steady_clock::now();
        if (trace) std::fprintf(stderr, "[t=%.3f] exact loop epoch=%d arm=%d lb=%s ub=%s\n", elapsed_sec(t_start), epoch, chosen,
                                glassmax::u128_to_str(lb_before).c_str(), glassmax::u128_to_str(ub_before).c_str());

        double mult = std::min(32.0, arm_work_scale[chosen]);
        double work_spent = 1.0;

        if (chosen == ARM_SLS) {
            uint64_t flips_b = static_cast<uint64_t>(1200000.0 * mult);
            double safety_w = std::min(16.0, 3.0 * std::sqrt(mult));
            export_units_to_nuwls();
                uint64_t actual_flips = local_search(flips_b, safety_w, false, 0.9, 1.5);
            work_spent = std::max(1.0, static_cast<double>(actual_flips) / 25.0);
            sync_primal_bound();
            harden_above_gap();
        } else if (chosen == ARM_POLOSAT) {
            double w0 = solver_work_units(dual_solver);
            int conf_b = static_cast<int>(6000.0 * mult);
            double safety_w = std::min(14.0, 2.5 * std::sqrt(mult));
            glassmax_v3::run_warm_polosat(
                dual_solver, wcnf, coord, init_obj, init_w_map, all_init_unit, false,
                polosat_cursor, sat_calls, conf_b, safety_w, static_cast<uint64_t>(epoch) * 4099ULL,
                extract_cb, lit_sat_cb, stop_cb, make_wall_term, [&]() {
                    sync_primal_bound();
                    if (nuwls.eligible() && !coord.optimal_by_bounds() && !should_stop()) {
                        local_search(50000ULL, 0.12, true);
                        sync_primal_bound();
                    }
                });
            work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
            harden_above_gap();
        } else if (chosen == ARM_BEAVER_LNS) {
            if (ensure_primal_built()) {
                double w0 = solver_work_units(*primal_solver);
                int conf_b = static_cast<int>(5000.0 * mult);
                double safety_w = std::min(14.0, 2.5 * std::sqrt(mult));
                if (arm_pulls[chosen] % 2 == 1) {
                    run_beaver_wave(*primal_solver, true, conf_b, safety_w, static_cast<uint64_t>(epoch) * 1337ULL);
                } else {
                    run_primal_lns(conf_b, safety_w, static_cast<uint64_t>(epoch) * 7919ULL);
                }
                work_spent = std::max(1.0, solver_work_units(*primal_solver) - w0);
                harden_above_gap();
            } else if (exact_track && all_init_unit) {
                warm_tot_refused = true;
            }
        } else if (chosen == ARM_PROVER) {
            if (run_ub_prover(std::min(30.0, 3.0 * std::sqrt(mult)))) {
                coord.claim_optimum("bound_prover", true, format_stats("bound_prover").c_str());
            }
        } else if (chosen == ARM_LSU) {
            if (exact_track && all_init_unit && try_activate_warm_tot()) {
                double w0 = solver_work_units(dual_solver);
                int conf_b = static_cast<int>(12000.0 * mult);
                double safety_w = std::min(18.0, 3.2 * std::sqrt(mult));
                if (run_warm_tot_lsu(conf_b, safety_w)) {
                    coord.claim_optimum("v3_exact_warm_tot", true, format_stats("v3_exact_warm_tot").c_str());
                }
                work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
                harden_above_gap();
            } else if (ensure_primal_built()) {
                double w0 = solver_work_units(*primal_solver);
                int conf_b = static_cast<int>(12000.0 * mult);
                double safety_w = std::min(18.0, 3.2 * std::sqrt(mult));
                if (!all_init_unit && !primal_uses_adder && (arm_pulls[chosen] % 3 != 0)) {
                    run_quantized_lsu(conf_b, safety_w);
                } else {
                    if (run_primal_lsu(conf_b, safety_w)) {
                        const char* mname = primal_uses_native ? "lsu_native_opt" : (primal_uses_tot ? "lsu_tot_opt" : "lsu_adder_opt");
                        coord.claim_optimum(mname, true, format_stats(mname).c_str());
                    }
                }
                work_spent = std::max(1.0, solver_work_units(*primal_solver) - w0);
                harden_above_gap();
            } else if (exact_track && all_init_unit) {
                warm_tot_refused = true;
            }
        } else {
            double w0 = solver_work_units(dual_solver);
            int conf_b = static_cast<int>(10000.0 * mult);
            double safety_w = std::min(22.0, 3.5 * std::sqrt(mult));
            const __uint128_t own_before = coord.oll_lb_scaled;
            run_dual_oll_slice(conf_b, safety_w);
            dual_gain = static_cast<double>(coord.oll_lb_scaled - own_before);
            work_spent = std::max(1.0, solver_work_units(dual_solver) - w0);
        }

        __uint128_t d_ub = (coord.has_model && coord.ub < ub_before) ? (ub_before - coord.ub) : 0;
        __uint128_t d_lb = (coord.real_lb_128() > lb_before) ? (coord.real_lb_128() - lb_before) : 0;
        bool productive = (d_ub > 0 || d_lb > 0);
        const double arm_time = elapsed_sec(arm_start);
        arm_seconds[chosen] += arm_time;
        if (chosen == ARM_DUAL) {
            dual_eta = dual_gain > 0 ? static_cast<double>(coord.oll_gap_scaled_128()) * arm_time / dual_gain
                                     : std::numeric_limits<double>::infinity();
            // A proof that is off course hands over to the other one. Both get equal turns that
            // double each round, so neither is given up.
            double& spent = proof_seconds[mix_weights];
            const double other = proof_seconds[!mix_weights];
            spent += arm_time;
            if (parked && levels_matter && !coord.optimal_by_bounds() &&
                dual_eta > (g_has_global_deadline ? seconds_to_deadline() : 600.0) &&
                spent >= (mix_weights ? other : std::max(proof_trial, 2.0 * other))) {
                switch_proof();
            }
        }

        double lb_weight = exact_track ? 1.0 : 0.02;
        double frac_closed = (static_cast<double>(d_ub) + lb_weight * static_cast<double>(d_lb)) / static_cast<double>(gap_before);
        double instant_yield = std::min(2.5, (frac_closed * 10000.0) / std::max(500.0, work_spent));
        arm_yield[chosen] = 0.65 * arm_yield[chosen] + 0.35 * instant_yield;

        if (productive) {
            arm_empty_streak[chosen] = 0;
            arm_work_scale[chosen] = 1.0;
        } else {
            arm_empty_streak[chosen]++;
            arm_work_scale[chosen] = std::min(32.0, arm_work_scale[chosen] * 2.0);
        }
    }

    if (coord.optimal_by_bounds()) {
        coord.claim_optimum("oll", false, format_stats("oll").c_str());
    }
    coord.emit_anytime_and_exit();
}
