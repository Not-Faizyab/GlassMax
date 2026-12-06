# AGENTS.md — GlassMax & WSL2 Engineering Handoff Manual

## 1. Mission & Engineering Standard
- **Primary Target:** Make GlassMax decisively beat Aperture (MSE'26 Anytime Weighted 0.914 / UW 300s 0.907) across both 60s and 300s anytime benchmarks, with strict model verification (`v_ok`) and zero regression against Aperture.
- **No Hand-Waving:** Every structural change must be tested on real WCNF instances and ASan/UBSan fuzz harnesses. Keep changes that improve objective bounds/scores; revert or fix changes that regress performance.
- **Environment Rule:** Always work inside WSL2 (Ubuntu). Never move active builds or WCNF benchmark sets onto `/mnt/c/...` Windows mounts where compile and I/O performance degrades.

## 2. Repository Map & Key Subsystems
- `src/main.cpp`: Top-level MaxSAT orchestration, CLI flags, anytime coordinator, phase transitions, and solver loops.
- `include/v3_engine.hpp`: `LazyTotalizer` and warm anytime search helpers (`run_warm_polosat`, `run_ums_obv_bs`, `run_windowed_lns_totalizer`).
- `include/v3_weighted.hpp`: Weighted MaxSAT engine (`SingleWarmWeightedEngine`), BMO tier peeling, `CompactGTE` (Class-Totalizer + Order-Pruned GTE), `EXACT_FRONTIER2`, `CompactWeightedAdder`, and `TorcController`.
- `include/v3_nuwls.hpp`: Custom `NuWLSEngine` local search (decimation init, BMS, subscore, UCB clause bandit, uniform soft weighting).
- `include/v3_prep.hpp` & `include/totalizer.hpp`: WCNF preprocessing and cardinality/totalizer encoding helpers.
- `third_party/cadical/`: Vendored CaDiCaL C++ source and build directory (`third_party/cadical/build`), including white-box hooks in `glassbox.hpp` and `glassbox.cpp`.
- `fuzz/fuzz.py`: Differential and stress fuzzer for WCNF inputs.
- `bench/`: Benchmark CSV/TXT logs and reference baselines.

## 3. Build, Compile & Verification Commands
```bash
make -C third_party/cadical/build -j$(nproc) libcadical.a && make all debug
python3 fuzz/fuzz.py ./glassmax_dbg 500
```
- Verify model output (`o <cost>` and `v ...`) against every hard clause and soft weight on test WCNFs — never count an invalid or cost-mismatched model as a win.
- Always enforce a hard wall-clock cap + `SIGTERM` grace period + `SIGKILL` fallback and compare GlassMax directly against Aperture at matched time budgets (`@60s` and `@300s`) using `workers=2` max on 4-core CPUs.

---

## 4. CRITICAL GLOBAL RULE — MSE'27 GENERALIZATION POLICY
We are building GlassMax for **MSE'27** (completely unseen instances & unseen benchmark families) — **NOT** to game our local 20-probe or 24-sample.

1. **Zero Hardcoded Wins / Zero Instance-Fitting:**
   Never tune thresholds, clause caps, pull counts, or stage routing to fit a specific instance's `vars/hard/soft/dw` signature (e.g., no `nh <= 250k -> 1.6M` or `>= 6 pulls` magic cliffs).
2. **First-Principles, Scale-Free Mechanics Only:**
   Every change must be justified by a general algorithmic principle that holds on arbitrary unseen WCNFs:
   - **Online feedback over static timers/pull counts:** Trigger stage transitions (`SLS <-> LNS <-> GTE/Totalizer <-> LSU`) using live runtime signals (rolling feasibility rate, conflicts-per-improvement, dry-run clause ratio relative to formula size, and diminishing marginal yield) — not fixed step counts or hardcoded clause ceilings.
   - **General algorithmic primitives:** Any improvement to `NuWLSEngine`, `CompactGTE`, `EXACT_FRONTIER2`, `MSS-grow`, Core Exchange, or `TORC/TSB` must be structurally clean and mathematically sound across all weight scales ($1$ to $10^{18}$) and densities.
   - **Audit & purge existing magic constants:** Before adding new logic, audit `src/main.cpp`, `include/v3_weighted.hpp`, and `include/v3_nuwls.hpp` and replace brittle probe-fitted cutoffs with clean, continuous, scale-free criteria.
3. **Strict Anti-Overfit Evaluation Protocol (Dev vs. True Blind Holdout):**
   - Treat the 20-probe and 24-sample strictly as diagnostic dev sets to expose general algorithmic failure modes (like `feas% = 0.01%` or late GTE promotion) — **NEVER** as tuning targets.
   - Do **NOT** peek at, profile, or inspect individual failures on the blind holdout during development.
   - Before any merge to `main`, validate on a large, strictly unseen blind holdout (60–100 instances `@60s`, stratified 50/50 UW/W across distinct benchmark families where possible, plus 30+ unseen instances `@300s`), checking:
     - Overall MSE score beats Aperture (`sum_diff > 0` on both UW and W separately — no hiding UW losses behind W wins),
     - Win/Loss balance is genuinely strong across families (not carried by 1–2 outlier crashes),
     - Zero catastrophic regressions / `NO_STATUS` / OOMs, and `100% v_ok` + full ASan/UBSan fuzz pass.
