#!/usr/bin/env python3
"""Portable parser, 128-bit overflow, strict-mode, and signal regression suite."""
import argparse
import bz2
import gzip
import lzma
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import List, Optional, Tuple

from exit_codes import exit_ok


def parse_wcnf_simple(path: str) -> Tuple[int, int, List[List[int]], List[Tuple[int, List[int]]]]:
    hard: List[List[int]] = []
    soft: List[Tuple[int, List[int]]] = []
    max_var = 0
    declared_vars = 0
    top_w: Optional[int] = None
    legacy = False
    base_cost = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s[0] == "c":
                continue
            parts = s.split()
            if s[0] == "p":
                legacy = True
                declared_vars = int(parts[2])
                if len(parts) >= 5:
                    top_w = int(parts[4])
                max_var = max(max_var, declared_vars)
                continue
            if parts[0] == "h":
                lits = [int(x) for x in parts[1:-1]]
                for l in lits:
                    max_var = max(max_var, abs(l))
                hard.append(lits)
            else:
                w = int(parts[0])
                lits = [int(x) for x in parts[1:-1]]
                for l in lits:
                    max_var = max(max_var, abs(l))
                if legacy and top_w is not None and w >= top_w:
                    hard.append(lits)
                elif not lits:
                    base_cost += w
                else:
                    soft.append((w, lits))
    return max(max_var, declared_vars), base_cost, hard, soft


def verify_output(wcnf_path: str, stdout: str) -> Tuple[bool, Optional[str], Optional[int], str]:
    nvars, base_cost, hard, soft = parse_wcnf_simple(wcnf_path)
    s_lines, o_vals, v_lines = [], [], []
    for l in stdout.splitlines():
        if l.startswith("s "):
            s_lines.append(l[2:].strip())
        elif l.startswith("o "):
            o_vals.append(int(l[2:].strip()))
        elif l.startswith("v "):
            v_lines.append(l[2:].strip())
    if len(s_lines) != 1:
        return False, None, None, f"expected 1 s-line, got {s_lines}"
    st = s_lines[0]
    if st == "UNKNOWN":
        if o_vals or v_lines:
            return False, st, None, "UNKNOWN emitted o/v lines"
        return True, st, None, "ok"
    if st == "UNSATISFIABLE":
        if o_vals or v_lines:
            return False, st, None, "UNSATISFIABLE emitted o/v lines"
        return True, st, None, "ok"
    if st not in ("SATISFIABLE", "OPTIMUM FOUND"):
        return False, st, None, f"unexpected status {st}"
    if not o_vals or len(v_lines) != 1:
        return False, st, None, f"missing o/v for {st}"
    for i in range(1, len(o_vals)):
        if o_vals[i] > o_vals[i - 1]:
            return False, st, None, f"non-monotone o lines: {o_vals}"
    v_str = v_lines[0]
    if len(v_str) < nvars or any(c not in "01" for c in v_str):
        return False, st, None, f"bad v line length/chars: {len(v_str)} vs {nvars}"
    assign = [False] * (nvars + 1)
    for i in range(1, nvars + 1):
        assign[i] = (v_str[i - 1] == "1")
    for cl in hard:
        if not any((l > 0 and assign[l]) or (l < 0 and not assign[-l]) for l in cl):
            return False, st, None, f"hard clause violated: {cl}"
    cost = base_cost
    for w, cl in soft:
        if not any((l > 0 and assign[l]) or (l < 0 and not assign[-l]) for l in cl):
            cost += w
    if cost != o_vals[-1]:
        return False, st, cost, f"cost mismatch eval={cost} != last_o={o_vals[-1]}"
    return True, st, cost, "ok"


def run_raw(binary: str, args: List[str], stdin_data: Optional[str] = None, timeout: float = 15.0):
    return subprocess.run([binary] + args, input=stdin_data, capture_output=True, text=True, timeout=timeout)


def has_sol_claim(stdout: str) -> bool:
    return any(l.startswith(("o ", "s OPTIMUM", "s SATISFIABLE", "s UNSATISFIABLE", "v ")) for l in stdout.splitlines())


def test_parser_overflow_and_cli(bin_path: str) -> None:
    with tempfile.TemporaryDirectory(prefix="gm_reg_") as td:
        p = run_raw(bin_path, ["--strict", "/dev/null/absent.wcnf.gz"])
        assert p.returncode == 1 and not has_sol_claim(p.stdout), f"missing_gz failed: {p.returncode}"

        bad_gz = os.path.join(td, "trunc.wcnf.gz")
        raw_gz = gzip.compress(b"h 1 0\n1 -1 0\n")
        with open(bad_gz, "wb") as f:
            f.write(raw_gz[:-4] + b"\x00\x00\x00\x00")
        p = run_raw(bin_path, ["--strict", bad_gz])
        assert p.returncode == 1 and not has_sol_claim(p.stdout), "corrupt_gz accepted"

        marker = os.path.join(td, "INJECTED")
        tricky = os.path.join(td, 'a"$(touch INJECTED)".wcnf.gz')
        with gzip.open(tricky, "wb") as f:
            f.write(b"h 1 0\n1 -1 0\n")
        p = subprocess.run([os.path.abspath(bin_path), "--strict", tricky], cwd=td, capture_output=True, text=True, timeout=15)
        assert not os.path.exists(marker) and exit_ok(p.returncode, p.stdout) and "OPTIMUM FOUND" in p.stdout, "shell filename injection bug"

        for ext, comp in [(".gz", gzip.compress), (".xz", lzma.compress), (".bz2", bz2.compress)]:
            goodp = os.path.join(td, f"good{ext}")
            badp = os.path.join(td, f"bad{ext}")
            raw = b"c comment\r\nh 1 2 0\r\n5 -1 0\r\n3 -2 0\r\n"
            with open(goodp, "wb") as f:
                f.write(comp(raw))
            p = run_raw(bin_path, ["--strict", goodp])
            assert exit_ok(p.returncode, p.stdout) and "o 3\n" in p.stdout and "OPTIMUM FOUND" in p.stdout, f"good_{ext} failed"
            with open(badp, "wb") as f:
                f.write(comp(raw)[:max(4, len(comp(raw)) // 2)])
            p = run_raw(bin_path, ["--strict", badp])
            assert p.returncode == 1 and not has_sol_claim(p.stdout), f"trunc_{ext} accepted"

        dashf = "-badopt.wcnf.gz"
        with open(os.path.join(td, dashf), "wb") as f:
            f.write(gzip.compress(b"h 1 0\n1 -1 0\n"))
        p = subprocess.run([os.path.abspath(bin_path), "--strict", "./" + dashf], cwd=td, capture_output=True, text=True, timeout=15)
        assert exit_ok(p.returncode, p.stdout) and "OPTIMUM FOUND" in p.stdout, "dash filename failed"

        emptyp = os.path.join(td, "empty.wcnf")
        with open(emptyp, "w") as f:
            f.write("")
        p = run_raw(bin_path, ["--strict", emptyp])
        assert exit_ok(p.returncode, p.stdout) and "o 0\n" in p.stdout and "OPTIMUM FOUND" in p.stdout, "empty file failed"

        p = run_raw(bin_path, ["--strict", "/dev/stdin"], "7 0\n3 0\n")
        assert exit_ok(p.returncode, p.stdout) and "o 10\n" in p.stdout and "OPTIMUM FOUND" in p.stdout, "empty soft 0var failed"

        p = run_raw(bin_path, ["--strict", "/dev/stdin"], "h 0\n1 1 0\n")
        assert exit_ok(p.returncode, p.stdout) and "s UNSATISFIABLE\n" in p.stdout and "o " not in p.stdout, "empty hard UNSAT failed"

        p = run_raw(bin_path, ["--strict", "/dev/stdin"], "p wcnf 4 2 10\n10 1 0\n3 -1 0\n")
        assert exit_ok(p.returncode, p.stdout) and "o 3\n" in p.stdout and "v " in p.stdout, "legacy header failed"

        for bad_txt in [
            "1 1 0\nh -1 foo\n", "1 1 0 extra\n", "1 1\n", "1 -2147483648 0\n",
            "-3 1 0\n", "1 -0 0\n", "1 +1 0\n", "p wcnf 1 1 5\np wcnf 1 1 5\n1 1 0\n",
            "p wcnf 1 1 5\n1 2 0\n", "p wcnf 2 1 5\nh 1 0\n", "p wcnf 2 3 5\n1 1 0\n",
        ]:
            p = run_raw(bin_path, ["--strict", "/dev/stdin"], bad_txt)
            assert p.returncode == 1 and not has_sol_claim(p.stdout), f"bad input accepted: {bad_txt!r}"

        # >2^64 soft weight & cancellation/split checks
        cases_128 = [
            ("1000000000000000000 0\n" * 19 + "1 1 0\n", 19000000000000000000),
            ("18446744073709551615 -1 0\n1 1 0\n1000 -2 0\n", 1),
            ("18446744073709551615 1 0\n1 -1 0\n1000 -2 0\n", 1),
            ("h 1 2 0\nh -1 -2 0\n1000000001 1 0\n1000000001 2 0\n1000000002 -1 0\n", 1000000001),
        ]
        for idx, (txt, exp_opt) in enumerate(cases_128):
            wp = os.path.join(td, f"big_{idx}.wcnf")
            with open(wp, "w") as f:
                f.write(txt)
            p = run_raw(bin_path, ["--strict", wp])
            assert exit_ok(p.returncode, p.stdout), f"case_128 {idx} rc={p.returncode}\n{p.stderr}"
            ok, st, cost, msg = verify_output(wp, p.stdout)
            assert ok and st == "OPTIMUM FOUND" and cost == exp_opt, f"case_128 {idx}: {msg} cost={cost} exp={exp_opt}"

        # Strict prep equivalence on random small WCNFs
        rng = random.Random(12345)
        for ti in range(10):
            nv = 6
            lines = ["h 1 0", "h -1 2 0"]
            for _ in range(8):
                lits = [rng.choice([-1, 1]) * rng.randint(1, nv) for _ in range(rng.randint(1, 3))]
                lines.append("h " + " ".join(map(str, lits)) + " 0")
            for _ in range(12):
                lits = [rng.choice([-1, 1]) * rng.randint(1, nv) for _ in range(rng.randint(0, 3))]
                lines.append(f"{rng.choice([1, 2, 5, 1000000000000000])} " + " ".join(map(str, lits)) + " 0")
            wp = os.path.join(td, f"prep_{ti}.wcnf")
            with open(wp, "w") as f:
                f.write("\n".join(lines) + "\n")
            p = run_raw(bin_path, ["--strict", wp])
            assert exit_ok(p.returncode, p.stdout)
            ok, st, _, msg = verify_output(wp, p.stdout)
            assert ok and st in ("OPTIMUM FOUND", "UNSATISFIABLE"), f"prep_{ti}: {msg}"

        for bad_cli in [
            ["--unknown-flag", "/dev/null"], ["--time-limit", "nan", "/dev/null"],
            ["--time-limit", "inf", "/dev/null"], ["--time-limit", "-5", "/dev/null"],
            ["--time-limit", "0", "/dev/null"], ["--time-limit", "5abc", "/dev/null"],
            ["--track", "bogus", "/dev/null"], ["--track"], ["--time-limit"],
        ]:
            p = run_raw(bin_path, bad_cli)
            assert p.returncode == 1 and not has_sol_claim(p.stdout), f"bad_cli accepted: {bad_cli}"
    print("PASS test_parser_overflow_and_cli")


def test_signals_and_overshoot(bin_path: str, ndebug_overshoot: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="gm_sigreg_") as td:
        wp = os.path.join(td, "sig.wcnf")
        rng = random.Random(12345)
        with open(wp, "w") as f:
            for _ in range(160):
                vs = rng.sample(range(1, 41), 3)
                lits = [v if rng.random() < 0.6 else -v for v in vs]
                if not any(l > 0 for l in lits):
                    lits[0] = abs(lits[0])
                f.write("h " + " ".join(map(str, lits)) + " 0\n")
            for v in range(1, 41):
                f.write(f"{rng.randint(1, 50)} {-v} 0\n")

        for stg in ("parse", "after-first-o", "mid-publish", "in-solve"):
            p = run_raw(bin_path, ["--test-abort-stage", stg, wp], timeout=15)
            assert exit_ok(p.returncode, p.stdout), f"abort {stg} rc={p.returncode}\n{p.stderr}"
            ok, st, _, msg = verify_output(wp, p.stdout)
            assert ok, f"abort {stg}: {msg}"
            assert st == ("UNKNOWN" if stg == "parse" else "SATISFIABLE")

        # A solver that hangs still prints its best solution soon after the first stop signal
        proc = subprocess.Popen([bin_path, "--test-abort-stage", "hang-in-solve", wp], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        saw_o = threading.Event()
        chunks = []

        def reader():
            while True:
                b = os.read(proc.stdout.fileno(), 65536)
                if not b:
                    break
                chunks.append(b)
                if b"o " in b"".join(chunks):
                    saw_o.set()

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        t0 = time.monotonic()
        assert saw_o.wait(timeout=8.0)
        t_signal = time.monotonic()
        for k in range(5):
            if proc.poll() is not None:
                break
            proc.send_signal(signal.SIGTERM if k % 2 == 0 else signal.SIGINT)
            time.sleep(0.32)
        rc = proc.wait(timeout=8.0)
        dt = time.monotonic() - t0
        dt_signal = time.monotonic() - t_signal
        th.join(timeout=5.0)
        out = b"".join(chunks).decode("utf-8", errors="replace")
        assert exit_ok(rc, out) and dt < 4.5 and dt_signal < 1.0, f"watchdog rc={rc} dt={dt:.2f}s after signal {dt_signal:.2f}s"
        ok, st, _, msg = verify_output(wp, out)
        assert ok and st == "SATISFIABLE", f"watchdog verify: {msg}"

        # Proof-state overshoot injection
        p_strict = run_raw(bin_path, ["--strict", "--test-inject-overshoot", wp], timeout=15)
        assert p_strict.returncode == 2, f"strict inject overshoot rc={p_strict.returncode}"
        if ndebug_overshoot:
            p_nd = run_raw(bin_path, ["--test-inject-overshoot", wp], timeout=15)
            assert exit_ok(p_nd.returncode, p_nd.stdout)
            ok, st, _, msg = verify_output(wp, p_nd.stdout)
            assert ok and st == "SATISFIABLE", f"ndebug overshoot: {msg}"
    print("PASS test_signals_and_overshoot")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver_bin", nargs="?", default="./glassmax")
    ap.add_argument("--ndebug-overshoot", action="store_true")
    args = ap.parse_args()
    test_parser_overflow_and_cli(args.solver_bin)
    test_signals_and_overshoot(args.solver_bin, ndebug_overshoot=args.ndebug_overshoot)
    print("ALL PORTABLE REGRESSIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
