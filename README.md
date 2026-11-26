# GlassMax

White-box C++20 MaxSAT solver built directly on top of **CaDiCaL** internals (`GlassBox` bridge).

## Architecture
- **Streaming CSR WCNF Parser (`include/wcnf.hpp`):** Zero-overhead compressed sparse row loader supporting `.wcnf`, `.gz`, `.xz`, and `.bz2`.
- **White-Box CaDiCaL Bridge (`third_party/cadical/src/glassbox.*`):** Phase-gated inprocessing (`SAT_SEARCH` vs `CORE_EXTRACT`) and objective-weight EVSIDS activity/phase biasing.
- **Hybrid Solving Engine (`src/main.cpp`):**
  - Core-guided OLL with stratified weight splitting, RC2 core exhaustion, core trimming, and intrinsic `AtMost1` mutex detection.
  - Clause-aware Trim-SAT upper-bound descent and gap-based literal hardening.
  - Incremental Totalizer cardinality encoding (`include/totalizer.hpp`) with exact Loandra residual upper-bound switching.
  - 64-bit bitboard Branch-and-Bound with MaxSatz unit + disjoint binary core lookahead for compact pure MaxSAT (`hard = 0`, `vars <= 64`).

## Build & Verify
```bash
make all debug
python3 fuzz/fuzz.py ./glassmax_dbg 500
./glassmax <instance.wcnf[.gz|.xz]>
