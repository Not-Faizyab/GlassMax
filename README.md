# GlassMax

White-box C++20 MaxSAT solver built directly on top of **CaDiCaL** internals (`GlassBox` bridge).

## Architecture
- **Streaming CSR WCNF Parser (`include/wcnf.hpp`):** Zero-overhead compressed sparse row loader supporting `.wcnf`, `.gz`, `.xz`, and `.bz2`.
- **White-Box CaDiCaL Bridge (`third_party/cadical/src/glassbox.*`):** Inprocessing controls for initial SAT and core extraction and objective-weight EVSIDS activity/phase biasing.
- **Hybrid Solving Engine (`src/main.cpp`):**
  - Core-guided OLL with stratified weight splitting, RC2 core exhaustion, core trimming, and intrinsic `AtMost1` mutex detection.
  - Clause-aware Trim-SAT upper-bound descent and gap-based literal hardening.
  - Incremental Totalizer cardinality encoding (`include/totalizer.hpp`) with exact Loandra residual upper-bound switching.
  - 64-bit bitboard Branch-and-Bound with MaxSatz unit + disjoint binary core lookahead for compact pure MaxSAT (`hard = 0`, `vars <= 64`).

## Build & Verify
```bash
(cd third_party/cadical && ./configure -q)  # Once per fresh checkout
make all debug
./glassmax --version
python3 fuzz/fuzz.py ./glassmax_dbg 500
./glassmax <instance.wcnf[.gz|.xz]>
```

## Versions

The current stable version is **v4.7**, an annotated tag on `main`. It contains
the v4.5 and v4.6 development cycles. The `v4.6` and `v4.6.1` tags mark the same
commit as **v4.4** (`58a0bc8`). Each new research cycle on `dev` advances the
minor version. Record the commit, binary hash, build flags, and launch command
alongside the version when comparing experiments. Stable milestones on `main`
use annotated tags without the `-dev` suffix.

## Evaluation Submission

`bin/` holds the run script for each MSE main track (`run_ANYTIME-UW`,
`run_ANYTIME-W`, `run_EXACT-UW`, `run_EXACT-W`). Copy the static `glassmax`
binary next to them. `make test-submission` checks the whole convention.

- **Arguments:** `glassmax <instance> [timeout]`. The solver stops half a
  second before the given timeout, or halfway if it is under one second. An explicit
  `--time-limit` is used exactly as given and takes priority.
  With a solution in hand, a timer ends timed anytime runs 0.1 seconds after that, even in the
  middle of a step that does not look at the clock. `--no-snapshot-deadline` turns it off.
- **Huge pages:** the scripts set `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`. Set it
  as well when running the binary directly for a benchmark.
- **Simplification:** both anytime tracks use `--simplify`, one round of variable
  elimination, probing and vivification after the first model, capped at 15% of
  the remaining time. Local search then works on the smaller formula too.
  `--no-reduced` keeps local search on the original formula, for comparisons.
- **Step search:** both anytime tracks also run a second search under a falling cost
  limit, with a small SAT engine and a compact counter of its own. It walks down in
  many small steps where the main search is stuck, and gets less time while it finds
  nothing. `--no-step` turns it off, for comparisons. On weighted formulas the counter
  has one output per possible sum, if that is not too large, and its variables keep the
  values of the last solution. `--no-step-sums` and `--no-step-hold` turn these off.
  After two turns without success it starts again with the other counter;
  `--step-renew 0` turns that off.
- **Flip search:** weighted anytime runs take one paid penalty at a time and look for a
  nearby solution that avoids it, on a copy of the formula. Gets less time while it
  finds nothing. `--no-flips` turns it off, for comparisons.
- **Swap search** (`include/v3_swap_pass.hpp`), weighted formulas on timed tracks: avoids one penalty the
  solution pays while keeping the others it avoids, except for a few that together cost no more. The SAT
  solver names those that are in the way. `--no-swaps` turns it off, for comparisons.
- **Exit codes:** 30 optimum found, 20 unsatisfiable, 10 satisfiable, 0 unknown.
  Input errors return 1 and failed internal checks return 2.

## Competition Launch Lines (60s Anytime)

The 60-second external budget reserves half a second internally for verified output
and shutdown (`--time-limit 59.5`, with a 2-second external grace period):

```bash
# Unweighted anytime
./glassmax --time-limit 59.5 --nuwls-incumbent-first --simplify <instance.wcnf[.gz|.xz]>

# Weighted anytime
./glassmax --time-limit 59.5 --simplify <instance.wcnf[.gz|.xz]>
```
