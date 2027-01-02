#!/usr/bin/env python3
"""Checks the MaxSAT Evaluation calling convention, exit codes and run scripts."""
import argparse
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from exit_codes import exit_ok

ROOT = Path(__file__).resolve().parent.parent
TRACKS = ("ANYTIME-UW", "ANYTIME-W", "EXACT-UW", "EXACT-W")


def status(out):
    return [line[2:] for line in out.splitlines() if line.startswith("s ")]


def check_model(path, out):
    lines = out.splitlines()
    cost = int([l for l in lines if l.startswith("o ")][-1][2:])
    (model,) = [l[2:] for l in lines if l.startswith("v ")]
    total = 0
    for line in Path(path).read_text().splitlines():
        head, *lits = line.split()
        if not any((int(l) > 0) == (model[abs(int(l)) - 1] == "1") for l in lits[:-1]):
            assert head != "h", "hard clause violated"
            total += int(head)
    assert total == cost, (total, cost)


def write_open_instance(path, weighted):
    """Random Max-3-SAT, too large to be proved optimal within seconds."""
    rng = random.Random(7)
    clause = lambda: " ".join(str(v if rng.random() < 0.5 else -v) for v in rng.sample(range(1, 201), 3))
    with open(path, "w") as f:
        for _ in range(300):
            f.write(f"h {clause()} 0\n")
        for _ in range(1800):
            f.write(f"{rng.randint(1, 50) if weighted else 1} {clause()} 0\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solver_bin")
    ap.add_argument("--static", action="store_true", help="also require a static executable")
    args = ap.parse_args()
    solver = os.path.abspath(args.solver_bin)

    if args.static:
        headers = subprocess.run(["readelf", "-lW", solver], capture_output=True, text=True, check=True).stdout
        assert "INTERP" not in headers, "release binary is dynamically linked"
        print("PASS static binary")

    with tempfile.TemporaryDirectory(prefix="gm_submission_") as folder:
        td = Path(folder)
        opt, unsat = td / "opt.wcnf", td / "unsat.wcnf"
        opt.write_text("h 1 2 0\n1 -1 0\n1 -2 0\n")
        unsat.write_text("h 1 0\nh -1 0\n1 2 0\n")

        def run(*cmd):
            p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=20)
            return p.returncode, p.stdout, p.stderr

        for limit in ([], ["60"], ["300"], ["1800"]):
            for path, want in ((opt, (30, "OPTIMUM FOUND")), (unsat, (20, "UNSATISFIABLE"))):
                rc, out, err = run(solver, path, *limit)
                assert (rc, status(out)) == (want[0], [want[1]]), (limit, rc, out, err)
        rc, out, err = run(solver, opt, "0.5")  # May stop before the proof.
        assert exit_ok(rc, out) and rc in (10, 30), (rc, out, err)
        rc, out, _ = run(solver, "--test-abort-stage", "parse", opt, "60")
        assert (rc, status(out)) == (0, ["UNKNOWN"])
        for extra in (["0"], ["-5"], ["nan"], ["60s"], ["60", "60"], [str(unsat)]):
            rc, out, _ = run(solver, opt, *extra)
            assert rc == 1 and not status(out), (extra, rc, out)
        print("PASS exit codes and timeout argument")

        # The scripts must work from another directory and with spaces in the path.
        bindir = td / "sub mission" / "bin"
        bindir.mkdir(parents=True)
        shutil.copy(solver, bindir / "glassmax")
        for track in TRACKS:
            shutil.copy(ROOT / "bin" / f"run_{track}", bindir)
            # The official regression suite calls every script without a timeout.
            for limit in ([], ["60"]) if track.startswith("ANYTIME") else ([],):
                rc, out, err = run(bindir / f"run_{track}", opt, *limit)
                assert (rc, status(out)) == (30, ["OPTIMUM FOUND"]), (track, limit, rc, out, err)
        print("PASS run scripts")

        for track in TRACKS[:2]:
            path = td / f"{track}.wcnf"
            write_open_instance(path, weighted=track.endswith("-W"))
            script = str(bindir / f"run_{track}")

            start = time.monotonic()
            rc, out, err = run(script, path, "4")
            elapsed = time.monotonic() - start
            assert rc == 10 and exit_ok(rc, out), (track, rc, status(out), err)
            assert 2.5 < elapsed < 4.0, (track, elapsed)
            check_model(path, out)

            with subprocess.Popen([script, str(path), "300"], stdout=subprocess.PIPE, text=True) as p:
                time.sleep(2.0)
                start = time.monotonic()
                p.send_signal(signal.SIGTERM)
                out, _ = p.communicate(timeout=5)
                after_signal = time.monotonic() - start
            assert p.returncode == 10 and exit_ok(p.returncode, out), (track, p.returncode, status(out))
            assert after_signal < 1.0, (track, after_signal)
            check_model(path, out)
            print(f"PASS {track} stops before its limit ({elapsed:.2f}s of 4s) "
                  f"and on SIGTERM ({after_signal:.3f}s)")


if __name__ == "__main__":
    main()
