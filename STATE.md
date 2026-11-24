# GlassMax — Live Engineering State

- **Active Branch:** `main`
- **Target:** MaxSAT Evaluation (MSE) 2027 (Exact Weighted + Unweighted)
- **Base SAT Kernel:** CaDiCaL (vendored in `third_party/cadical`, `--competition` build)
- **Current Best Baseline:** TBD (pending initial OLL + runsolver sweep)

## Active White-Box Hooks in CaDiCaL
- None yet (clean vanilla CaDiCaL baseline)

## Next 3 Deliverables
1. Wire Glass-Box Bridge (`glassbox.hpp/.cpp`) + fast streaming WCNF parser (`src/wcnf.hpp`).
2. Build minimal, provably sound OLL core-guided loop + Totalizer encoding (`src/oll.cpp`).
3. Connect `runsolver` benchmark harness (`bench/run_bench.py`) + differential WCNF fuzzer (`fuzz/fuzz.py`).
