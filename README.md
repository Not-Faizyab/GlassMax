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

The `dev` branch starts the **v4.5-dev** cycle from the annotated **v4.4**
tag (`58a0bc8`). Each new research cycle advances the minor version. Record the
commit, binary hash, build flags, and launch command alongside the version when
comparing experiments. Stable milestones on `main` use annotated tags without
the `-dev` suffix.

## Competition Launch Lines (60s Anytime)

The 60-second external budget reserves 1 second internally for verified output
and shutdown (`--time-limit 59`, with a 2-second external grace period):

```bash
# Unweighted anytime
./glassmax --time-limit 59 --nuwls-incumbent-first <instance.wcnf[.gz|.xz]>

# Weighted anytime
./glassmax --time-limit 59 <instance.wcnf[.gz|.xz]>
```
