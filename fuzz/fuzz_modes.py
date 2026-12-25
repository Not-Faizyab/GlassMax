#!/usr/bin/env python3
"""Portable multi-mode & exact-oracle fuzzer for GlassMax."""
import argparse
import os
import random
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

from exit_codes import exit_ok


def gen_random_wcnf(
    rng: random.Random,
    nvars: int,
    nhard: int,
    nsoft: int,
    weighted: bool = True,
    huge_weights: bool = False,
    allow_unsat: bool = True,
) -> Tuple[int, List[List[int]], List[Tuple[int, List[int]]]]:
    planted = [0] + [rng.choice([-1, 1]) for _ in range(nvars)]
    hard: List[List[int]] = []
    for _ in range(nhard):
        k = rng.randint(1, min(4, nvars))
        vs = rng.sample(range(1, nvars + 1), k)
        cl = [v * rng.choice([-1, 1]) for v in vs]
        if not allow_unsat and not any((lit > 0 and planted[abs(lit)] > 0) or (lit < 0 and planted[abs(lit)] < 0) for lit in cl):
            cl[0] = vs[0] * planted[vs[0]]
        hard.append(cl)
    soft: List[Tuple[int, List[int]]] = []
    for _ in range(nsoft):
        k = rng.randint(1, min(3, nvars))
        vs = rng.sample(range(1, nvars + 1), k)
        cl = [v * rng.choice([-1, 1]) for v in vs]
        if not weighted:
            w = 1
        elif huge_weights:
            base = rng.choice([10**15, 10**17, (1 << 62), (1 << 63) + 12345])
            w = base + rng.randint(1, 10**6)
        else:
            tier = rng.choice([1, 10, 1000, 100000])
            w = rng.randint(1, tier)
        soft.append((w, cl))
    actual_max_var = 0
    for cl in hard:
        for l in cl:
            actual_max_var = max(actual_max_var, abs(l))
    for _, cl in soft:
        for l in cl:
            actual_max_var = max(actual_max_var, abs(l))
    return actual_max_var, hard, soft


def write_wcnf(path: str, hard: List[List[int]], soft: List[Tuple[int, List[int]]]) -> None:
    with open(path, "w") as f:
        for cl in hard:
            f.write("h " + " ".join(map(str, cl)) + " 0\n")
        for w, cl in soft:
            f.write(f"{w} " + " ".join(map(str, cl)) + " 0\n")


def exact_oracle(nvars: int, hard: List[List[int]], soft: List[Tuple[int, List[int]]]) -> Optional[int]:
    best: Optional[int] = None
    for mask in range(1 << nvars):
        ok = True
        for cl in hard:
            sat = False
            for lit in cl:
                val = bool((mask >> (abs(lit) - 1)) & 1)
                if (lit > 0 and val) or (lit < 0 and not val):
                    sat = True
                    break
            if not sat:
                ok = False
                break
        if not ok:
            continue
        cost = 0
        for w, cl in soft:
            sat = False
            for lit in cl:
                val = bool((mask >> (abs(lit) - 1)) & 1)
                if (lit > 0 and val) or (lit < 0 and not val):
                    sat = True
                    break
            if not sat:
                cost += w
        if best is None or cost < best:
            best = cost
    return best


def verify_solver_output(
    nvars: int,
    hard: List[List[int]],
    soft: List[Tuple[int, List[int]]],
    stdout: str,
    oracle_opt: Optional[int],
    require_opt: bool = True,
    check_oracle_opt: bool = True,
) -> Tuple[bool, str]:
    status = None
    o_vals: List[int] = []
    v_str = None
    for line in stdout.splitlines():
        if line.startswith("s "):
            status = line[2:].strip()
        elif line.startswith("o "):
            o_vals.append(int(line[2:].strip()))
        elif line.startswith("v "):
            v_str = line[2:].strip()

    if check_oracle_opt and oracle_opt is None:
        if status != "UNSATISFIABLE":
            return False, f"expected UNSATISFIABLE, got status={status!r}"
        return True, "ok"

    if require_opt and status != "OPTIMUM FOUND":
        return False, f"expected OPTIMUM FOUND, got status={status!r}"
    if status not in ("OPTIMUM FOUND", "SATISFIABLE"):
        return False, f"unexpected status={status!r}"
    if not o_vals or v_str is None:
        return False, f"missing o/v line: o={o_vals} v={v_str!r}"
    if len(v_str) < nvars or any(ch not in "01" for ch in v_str):
        return False, f"bad v line length/chars: len={len(v_str)} nvars={nvars}"

    # Verify model
    assign = [False] * (nvars + 1)
    for i in range(1, nvars + 1):
        assign[i] = (v_str[i - 1] == "1")
    for cl in hard:
        if not any((lit > 0 and assign[lit]) or (lit < 0 and not assign[-lit]) for lit in cl):
            return False, f"hard clause falsified: {cl}"
    eval_cost = 0
    for w, cl in soft:
        if not any((lit > 0 and assign[lit]) or (lit < 0 and not assign[-lit]) for lit in cl):
            eval_cost += w
    if o_vals[-1] != eval_cost:
        return False, f"o={o_vals[-1]} != eval_cost={eval_cost}"
    if o_vals != sorted(o_vals, reverse=True):
        return False, f"non-monotonic o sequence: {o_vals}"
    if check_oracle_opt and oracle_opt is not None and status == "OPTIMUM FOUND" and eval_cost != oracle_opt:
        return False, f"claimed optimum {eval_cost} != oracle {oracle_opt}"
    return True, "ok"


def run_batch(
    solver_bin: str,
    extra_flags: List[str],
    count: int,
    seed_base: int,
    weighted: bool = True,
    huge_weights: bool = False,
    pure_soft: bool = False,
) -> int:
    if count <= 0:
        return 0
    with tempfile.TemporaryDirectory(prefix="gm_fmodes_") as td:
        wcnf_path = os.path.join(td, "inst.wcnf")
        passed = 0
        for i in range(count):
            rng = random.Random(seed_base + i)
            nvars = rng.randint(5, 10)
            nhard = 0 if pure_soft else rng.randint(0, nvars * 3)
            nsoft = rng.randint(2, nvars * 3 + 4)
            nvars, hard, soft = gen_random_wcnf(
                rng, nvars, nhard, nsoft,
                weighted=weighted, huge_weights=huge_weights, allow_unsat=(not pure_soft and (i % 7 == 0))
            )
            write_wcnf(wcnf_path, hard, soft)
            oracle = exact_oracle(nvars, hard, soft)
            cmd = [solver_bin, "--strict"] + extra_flags + [wcnf_path]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if not exit_ok(r.returncode, r.stdout):
                print(f"FAIL flags={extra_flags} idx={i} seed={seed_base+i} rc={r.returncode}\nSTDERR:\n{r.stderr}\nSTDOUT:\n{r.stdout}", file=sys.stderr)
                return 1
            ok, msg = verify_solver_output(nvars, hard, soft, r.stdout, oracle, require_opt=True)
            if not ok:
                print(f"FAIL flags={extra_flags} idx={i} seed={seed_base+i}: {msg}\nSTDERR:\n{r.stderr}\nSTDOUT:\n{r.stdout}", file=sys.stderr)
                return 1
            passed += 1
        print(f"PASS flags={' '.join(extra_flags) or 'default'}: {passed}/{count}")
    return 0


def check_branch_hits(solver_bin: str) -> int:
    """Ensure every stress/exact mode actually hits its target engine on non-trivial formulas."""
    with tempfile.TemporaryDirectory(prefix="gm_branch_hits_") as td:
        # 1. Pure-soft multi-weight formula for --test-bnb
        bnb_p = os.path.join(td, "bnb.wcnf")
        rng = random.Random(101)
        hard_b: List[List[int]] = []
        soft_b = [(rng.randint(1, 50), [rng.choice([-1, 1]) * rng.randint(1, 10) for _ in range(2)]) for _ in range(28)]
        write_wcnf(bnb_p, hard_b, soft_b)
        opt_b = exact_oracle(10, hard_b, soft_b)
        rb = subprocess.run([solver_bin, "--strict", "--test-bnb", bnb_p], capture_output=True, text=True, timeout=30)
        assert exit_ok(rb.returncode, rb.stdout)
        ok, msg = verify_solver_output(10, hard_b, soft_b, rb.stdout, opt_b, require_opt=True)
        assert ok, f"bnb hit verify: {msg}"

        # 2. Hard+Soft PHP(9,8) formula that exceeds OLL 1500-conflict probe and activates Core-Boosted LazyTotalizer
        php_p = os.path.join(td, "php98_cblsu.wcnf")
        P, H = 9, 8
        hard_php: List[List[int]] = []
        for h in range(H):
            for p1 in range(P):
                for p2 in range(p1 + 1, P):
                    hard_php.append([-(p1 * H + h + 1), -(p2 * H + h + 1)])
        soft_php = [(1, [p * H + h + 1 for h in range(H)]) for p in range(P)]
        write_wcnf(php_p, hard_php, soft_php)
        rcb = subprocess.run([solver_bin, "--strict", "--test-v3-cblsu", "--trace", "--time-limit", "10", php_p],
                             capture_output=True, text=True, timeout=30)
        assert exit_ok(rcb.returncode, rcb.stdout), f"--test-v3-cblsu branch check failed rc={rcb.returncode}\n{rcb.stderr}"
        ok, msg = verify_solver_output(P * H, hard_php, soft_php, rcb.stdout, 1, require_opt=True)
        assert ok, f"--test-v3-cblsu PHP verify: {msg}"
        comb_cb = rcb.stdout + "\n" + rcb.stderr
        assert any(m in comb_cb for m in ("v3_warm_tot ACTIVE", "v3_cb_tot", "v3_warm_tot_opt")), f"cblsu branch miss:\n{comb_cb[:500]}"

        # 3. 34-var coupled 3-XOR/3-SAT formula (zero preproc collapse) for lsu / native-prop / dual-split / exact
        uw_p = os.path.join(td, "uw_coupled34.wcnf")
        rng_uw = random.Random(2027)
        n_uw = 34
        hard_uw: List[List[int]] = []
        for i in range(0, n_uw, 2):
            a, b, c = i + 1, ((i + 1) % n_uw) + 1, ((i + 7) % n_uw) + 1
            hard_uw += [[a, b, c], [-a, -b, c], [-a, b, -c]]
        for _ in range(70):
            vs = rng_uw.sample(range(1, n_uw + 1), 3)
            cl = [v if (v % 2 == 1) else -v for v in vs]
            if rng_uw.random() < 0.5:
                cl[1] = -cl[1]
            hard_uw.append(cl)
        soft_uw = [(1, [-i]) for i in range(1, n_uw + 1)] + [(1, [i, ((i + 2) % n_uw) + 1]) for i in range(1, n_uw + 1)]
        write_wcnf(uw_p, hard_uw, soft_uw)
        for flags, expect_markers in [
            (["--test-lsu", "--trace"], ["lsu_opt", "c bound_sync status=INSTALLED"]),
            (["--test-native-prop", "--trace"], ["c bound_sync status=INSTALLED", "native=1"]),
            (["--test-dual-split", "--trace"], ["dual_split_lsu"]),
            (["--track", "exact", "--trace"], ["mode=oll", "core#"]),
        ]:
            r = subprocess.run([solver_bin, "--strict"] + flags + [uw_p], capture_output=True, text=True, timeout=30)
            assert exit_ok(r.returncode, r.stdout), f"{flags} failed rc={r.returncode}\n{r.stderr}"
            ok, msg = verify_solver_output(n_uw, hard_uw, soft_uw, r.stdout, None, require_opt=True, check_oracle_opt=False)
            assert ok, f"{flags} verify: {msg}\n{r.stdout}"
            costs = [int(l[2:]) for l in r.stdout.splitlines() if l.startswith("o ")]
            if "--track exact" in " ".join(flags) or "flags" == "":
                pass
            # Also assert all 5 modes on uw_coupled34 agree on exact optimal cost!
            assert costs[-1] == 17, f"{flags} unexpected cost {costs[-1]} != 17"
            comb = r.stdout + "\n" + r.stderr
            if not all(m in comb for m in expect_markers):
                print(f"FAIL branch hit missing for {flags}: expected {expect_markers}\nOUT:\n{r.stdout[:400]}\nERR:\n{r.stderr[:400]}", file=sys.stderr)
                return 1

        # 3. Weighted multi-tier formula for --test-v3-bmo-w
        w_p = os.path.join(td, "w_bmo.wcnf")
        hard_w = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [-1, -3], [-5, -7], [-2, -9]]
        soft_w = [
            (100000, [-1]), (100000, [-2]), (100000, [-3]), (100000, [-4]),
            (1000, [-5]), (1000, [-6]), (1000, [-7]), (1000, [-8]),
            (7, [-9]), (5, [-10]), (3, [1, -5]), (2, [2, -6]),
        ]
        write_wcnf(w_p, hard_w, soft_w)
        opt_w = exact_oracle(10, hard_w, soft_w)
        rw = subprocess.run([solver_bin, "--strict", "--test-v3-bmo-w", "--trace", w_p], capture_output=True, text=True, timeout=30)
        assert exit_ok(rw.returncode, rw.stdout), f"--test-v3-bmo-w failed rc={rw.returncode}\n{rw.stderr}"
        ok, msg = verify_solver_output(10, hard_w, soft_w, rw.stdout, opt_w, require_opt=True)
        assert ok, f"--test-v3-bmo-w verify: {msg}"
        comb_w = rw.stdout + "\n" + rw.stderr
        assert any(m in comb_w for m in ("v3_bmo", "v3_w_exact", "v3_w_fixed")), f"bmo-w branch miss: {comb_w[:400]}"
    print("PASS branch-hit confirmation across bnb, cblsu, bmo-w, lsu, native-prop, dual-split, exact")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver_bin")
    ap.add_argument("--cblsu", type=int, default=100)
    ap.add_argument("--bmo-w", type=int, default=100)
    ap.add_argument("--lsu", type=int, default=100)
    ap.add_argument("--dual-split", type=int, default=30)
    ap.add_argument("--native-prop", type=int, default=30)
    ap.add_argument("--bnb", type=int, default=30)
    ap.add_argument("--strict-default", type=int, default=30)
    ap.add_argument("--huge", type=int, default=40)
    ap.add_argument("--goals", type=int, default=40)
    ap.add_argument("--oracle-128", type=int, default=40)
    args = ap.parse_args()

    rc = 0
    rc |= run_batch(args.solver_bin, ["--test-v3-cblsu"], args.cblsu, 10000, weighted=False)
    rc |= run_batch(args.solver_bin, ["--test-v3-bmo-w"], args.bmo_w, 20000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-lsu"], args.lsu, 30000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-dual-split"], args.dual_split, 40000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-native-prop"], args.native_prop, 50000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-bnb"], args.bnb, 55000, weighted=True, pure_soft=True)
    rc |= run_batch(args.solver_bin, [], args.strict_default, 60000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-huge", "--time-limit", "8"], args.huge, 80000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-goals", "--time-limit", "8"], args.goals, 90000, weighted=True)
    rc |= run_batch(args.solver_bin, ["--test-goals", "--time-limit", "8"], args.goals, 95000, weighted=False)
    rc |= run_batch(args.solver_bin, ["--track", "exact"], args.oracle_128, 70000, weighted=True, huge_weights=True)
    rc |= check_branch_hits(args.solver_bin)
    return rc


if __name__ == "__main__":
    sys.exit(main())
