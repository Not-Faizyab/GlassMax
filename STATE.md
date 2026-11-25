# GlassMax — Live Engineering State

- **Active Branch:** `main` (ready to branch `exp/phase3-native-opt`)
- **Target:** MaxSAT Evaluation (MSE) 2027 (Exact Weighted + Unweighted)
- **Dataset:** 386 unique MSE'26 instances (175 unweighted, 211 weighted) at `/home/faizyab/research/mse26-data` (STRICTLY READ-ONLY)
- **Hardware Envelope:** Intel i3-10105F, 16 GB DDR4 RAM (WSL2 Ubuntu)

## Completed Milestones
- **v0.1 (`af7fb24`):** Streaming WCNF parser + stratified OLL + dynamic Totalizer. Passed 300/300 brute-force differential fuzz tests.
- **v0.2 (`exp/glassbox-core` -> `main`):** Added `CaDiCaL::GlassBox` friend bridge (`third_party/cadical/src/glassbox.hpp/.cpp`), conflict-budgeted core minimization, disjoint core extraction, and `AtMost1` mutex detection. Passed 500/500 differential fuzz tests (`OPT=416, UNSAT=84`).

## Benchmark Ledger & Root-Cause Diagnostics
- **`v0.2-glassbox-60s` (60s CPU, 4 workers):** `0/386` solved (`376 TIMEOUT`, `10 CRASH(rc=-9)`).
  1. **OOM (`rc=-9`) on 299 MB–2.54 GB WCNFs:** 4 concurrent workers + double-buffering clauses in `WCNF::hard_clauses` exceeded 16 GB RAM. -> *Fix: stream-parse directly into `solver.add()` + memory-aware worker throttling in `run_bench.py`.*
  2. **Totalizer Cascade & Blindness (`UB = ∞`) on Dense Instances (`71db7ec1`, `vars=45, soft=330`):** Pure OLL without an anytime upper bound or BVE (`elim=false`) cascades Totalizers endlessly without ever finding a model or pruning dead branches. -> *Fix: Phase 3 Native Trail-Cost Pruning + Anytime UB + Dynamic UB Tightening + EVSIDS weight biasing.*

## Active White-Box Hooks in CaDiCaL
- `third_party/cadical/src/cadical.hpp`: `friend class GlassBox;`
- `third_party/cadical/src/glassbox.hpp/.cpp`: `configure_maxsat`, `set_phase`, `trail_size`, `scale_objective_scores`

## Next 3 Deliverables (Phase 3: `exp/phase3-native-opt`)
1. Hook native trail-cost pruning (`trail_cost >= UB` -> immediate conflict) into `CaDiCaL::Internal::propagate()`.
2. Add Anytime UB seeding + Dynamic Upper-Bound Tightening (Solution-Improving Search) + EVSIDS objective weight biasing.
3. Refactor `wcnf.hpp` to stream-load clauses with 50% lower RSS, pass 500/500 fuzzer, and re-run MSE'26 fast-loop sweep.
