#!/usr/bin/env python3
"""Permitted non-decompression, non-signal regression tests for GlassMax."""
import argparse
import os
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

from exit_codes import exit_ok


def parse_wcnf_plain(path: str) -> Tuple[int, List[List[int]], List[Tuple[int, List[int]]]]:
    hard: List[List[int]] = []
    soft: List[Tuple[int, List[int]]] = []
    max_v = 0
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("c", "p")):
                continue
            toks = s.split()
            assert toks[-1] == "0"
            lits = [int(x) for x in toks[1:-1]]
            for l in lits:
                max_v = max(max_v, abs(l))
            if toks[0] == "h":
                hard.append(lits)
            else:
                soft.append((int(toks[0]), lits))
    return max_v, hard, soft


def verify_model(wcnf_path: str, stdout: str) -> Tuple[bool, Optional[int], str]:
    nvars, hard, soft = parse_wcnf_plain(wcnf_path)
    o_vals: List[int] = []
    status = ""
    vline = ""
    for line in stdout.splitlines():
        if line.startswith("o "):
            o_vals.append(int(line.split()[1]))
        elif line.startswith("s "):
            status = line.strip()
        elif line.startswith("v "):
            vline = line[2:].strip()
    if status == "s UNSATISFIABLE":
        return True, None, status
    if not o_vals or not vline or len(vline) < nvars:
        return False, None, f"missing o/v status={status}"
    vals = [0] + [1 if c == "1" else 0 for c in vline[:nvars]]
    for cl in hard:
        if not any((l > 0 and vals[l] == 1) or (l < 0 and vals[-l] == 0) for l in cl):
            return False, None, f"hard clause falsified: {cl}"
    cost = 0
    for w, cl in soft:
        if not any((l > 0 and vals[l] == 1) or (l < 0 and vals[-l] == 0) for l in cl):
            cost += w
    if cost != o_vals[-1]:
        return False, cost, f"cost mismatch: o={o_vals[-1]} != eval={cost}"
    return True, cost, status


def test_wide_19e18(bin_path: str) -> None:
    """Section 3 wide regression: h -1 -2 0, 19x(10^18, 1 0), 1x(999999999999999999, 2 0) -> v 10 @ 999999999999999999."""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "wide_19e18.wcnf")
        with open(p, "w") as f:
            f.write("h -1 -2 0\n")
            for _ in range(19):
                f.write("1000000000000000000 1 0\n")
            f.write("999999999999999999 2 0\n")
        for extra in ([], ["--strict"], ["--track", "exact"], ["--test-lsu"], ["--test-native-prop"], ["--test-v3-bmo-w"]):
            r = subprocess.run([bin_path] + extra + [p], capture_output=True, text=True, timeout=20)
            assert exit_ok(r.returncode, r.stdout), f"{bin_path} {extra} failed rc={r.returncode}\n{r.stderr}"
            ok, cost, st = verify_model(p, r.stdout)
            assert ok, f"verify failed {extra}: {st}\n{r.stdout}"
            assert st == "s OPTIMUM FOUND" and cost == 999999999999999999, f"bad opt {extra}: st={st} cost={cost}"
    print(f"PASS wide_19e18 on {bin_path}")


def test_parser_and_overflow_limits(bin_path: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        # Missing file & duplicate arg
        r_miss = subprocess.run([bin_path, os.path.join(td, "absent.wcnf")], capture_output=True, text=True, timeout=10)
        assert r_miss.returncode == 1

        # Duplicate total weight exceeding MAX_TOTAL_COST (1<<126) rejected cleanly
        over_p = os.path.join(td, "overflow_126.wcnf")
        w_big = (1 << 125) + 123
        with open(over_p, "w") as f:
            f.write(f"{w_big} 1 0\n{w_big} 2 0\n")
        r_over = subprocess.run([bin_path, over_p], capture_output=True, text=True, timeout=10)
        assert r_over.returncode == 1

        # Invalid zero / non-terminated clause rejected cleanly
        bad_p = os.path.join(td, "bad_lit.wcnf")
        with open(bad_p, "w") as f:
            f.write("h -0 0\n")
        r_bad = subprocess.run([bin_path, bad_p], capture_output=True, text=True, timeout=10)
        assert r_bad.returncode == 1

        # 64-bit MAX boundary weight split & recombination
        u64max_p = os.path.join(td, "u64max_split.wcnf")
        u64max = (1 << 64) - 1
        with open(u64max_p, "w") as f:
            f.write("h -1 -2 0\n")
            f.write(f"{u64max} 1 0\n{u64max} 1 0\n")
            f.write(f"{u64max - 5} 2 0\n")
        r_u64 = subprocess.run([bin_path, "--strict", u64max_p], capture_output=True, text=True, timeout=15)
        assert exit_ok(r_u64.returncode, r_u64.stdout)
        ok, cost, st = verify_model(u64max_p, r_u64.stdout)
        assert ok and st == "s OPTIMUM FOUND" and cost == u64max - 5
    print(f"PASS parser_and_overflow_limits on {bin_path}")


def test_budget_refusal_and_overshoot(bin_path: str, expect_ndebug_fallback: bool = False) -> None:
    with tempfile.TemporaryDirectory() as td:
        # 1. --test-dual-split under GLASSMAX_TEST_MEM_LIMIT_MB=1 must refuse ensure_primal_built safely without crashing!
        ds_p = os.path.join(td, "ds_mem.wcnf")
        with open(ds_p, "w") as f:
            f.write("h 1 2 0\nh 3 4 0\n")
            for v in range(1, 5):
                f.write(f"5 -{v} 0\n")
        env = dict(os.environ)
        env["GLASSMAX_TEST_MEM_LIMIT_MB"] = "1"
        r_ds = subprocess.run([bin_path, "--test-dual-split", ds_p], capture_output=True, text=True, env=env, timeout=15)
        assert exit_ok(r_ds.returncode, r_ds.stdout), f"--test-dual-split mem refusal failed rc={r_ds.returncode}\n{r_ds.stderr}"
        ok, _, st = verify_model(ds_p, r_ds.stdout)
        assert ok and st in ("s OPTIMUM FOUND", "s SATISFIABLE")

        # 2. --test-v3-cblsu with core-based residual vs raw budget refusal
        cb_p = os.path.join(td, "cb_mem.wcnf")
        with open(cb_p, "w") as f:
            f.write("h 1 2 0\n")
            for v in range(1, 30):
                f.write(f"1 -{v} 0\n")
        r_cb = subprocess.run([bin_path, "--test-v3-cblsu", cb_p], capture_output=True, text=True, env=env, timeout=15)
        assert exit_ok(r_cb.returncode, r_cb.stdout)
        ok2, _, _ = verify_model(cb_p, r_cb.stdout)
        assert ok2

        # 3. --test-inject-overshoot (no signals): strict/debug exits rc=2; -DNDEBUG release emits a valid anytime model and exits 10!
        ov_p = os.path.join(td, "overshoot.wcnf")
        with open(ov_p, "w") as f:
            f.write("h 1 2 0\n1 -1 0\n1 -2 0\n")
        r_ov = subprocess.run([bin_path, "--test-inject-overshoot", ov_p], capture_output=True, text=True, timeout=15)
        if expect_ndebug_fallback:
            assert exit_ok(r_ov.returncode, r_ov.stdout), f"ndebug overshoot failed rc={r_ov.returncode}\n{r_ov.stderr}"
            ok3, _, st3 = verify_model(ov_p, r_ov.stdout)
            assert ok3 and st3 == "s SATISFIABLE"
        else:
            assert r_ov.returncode == 2, f"expected debug invariant failure rc=2, got {r_ov.returncode}"
        r_ov_st = subprocess.run([bin_path, "--strict", "--test-inject-overshoot", ov_p], capture_output=True, text=True, timeout=15)
        assert r_ov_st.returncode == 2
    print(f"PASS budget_refusal_and_overshoot on {bin_path} (ndebug={expect_ndebug_fallback})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver_bin")
    ap.add_argument("--ndebug-overshoot", action="store_true")
    args = ap.parse_args()
    test_wide_19e18(args.solver_bin)
    test_parser_and_overflow_limits(args.solver_bin)
    test_budget_refusal_and_overshoot(args.solver_bin, expect_ndebug_fallback=args.ndebug_overshoot)
    print(f"ALL PERMITTED REGRESSIONS PASSED ON {args.solver_bin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
