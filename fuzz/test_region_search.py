#!/usr/bin/env python3
"""Differential test for region search on the warm SAT solver.

--test-region-search runs it before every bounded SAT chunk instead of only
after a stall, so small formulas reach it. Proved optima must match a run
without it, with and without simplification. Every cost is recomputed.
"""
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from exit_codes import exit_ok


def write_formula(path, seed):
    """Dense vertex covers and planted 3-SAT, large enough to outlast core search. Half are weighted."""
    rng = random.Random(seed)
    if seed % 2:
        n = rng.randint(80, 95)
        rows = [("h", rng.sample(range(1, n + 1), 2)) for _ in range(int(n * rng.uniform(5, 6)))]
        rows += [(1, [-v]) for v in range(1, n + 1)]
    else:
        n = rng.randint(130, 150)
        planted = [rng.choice((-1, 1)) for _ in range(n + 1)]
        rows = []
        while len(rows) < 3.45 * n:
            c = [rng.choice((-1, 1)) * v for v in rng.sample(range(1, n + 1), 3)]
            if any((l > 0) == (planted[abs(l)] > 0) for l in c):
                rows.append(("h", c))
        rows += [(1, [rng.choice((-1, 1)) * v]) for v in rng.sample(range(1, n + 1), 2 * n // 3)]
    for _ in range(rng.randint(0, 6)):
        rows.append((1, [rng.choice((-1, 1)) * v for v in rng.sample(range(1, n + 1), 2)]))
    if seed % 4 >= 2:
        scale = rng.choice(((1, 2, 3), (1, 2, 5, 9, 14), (1, 1, 60, 61, 4000)))
        rows = [(w if w == "h" else rng.choice(scale), c) for w, c in rows]
    Path(path).write_text("".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in rows))
    return rows


def solve(binary, path, rows, flags):
    p = subprocess.run([binary, "--time-limit", "15", "--trace", *flags, str(path)],
                       capture_output=True, text=True, timeout=60)
    assert exit_ok(p.returncode, p.stdout), (path, p.returncode, p.stderr[-2000:])
    out = p.stdout.splitlines()
    if "s UNSATISFIABLE" in out:
        return None, True, 0, 0
    cost = int([l for l in out if l.startswith("o ")][-1][2:])
    (model,) = [l[2:] for l in out if l.startswith("v ")]
    total = 0
    for w, c in rows:
        if not any((l > 0) == (model[abs(l) - 1] == "1") for l in c):
            assert w != "h", "hard clause violated"
            total += w
    assert total == cost, (total, cost)
    tries = re.findall(r"region ub=\d+ improved=(\d) sat=(\d+) refuted=(\d+)", p.stderr)
    return cost, p.returncode in (30, 20), sum(int(s) + int(r) for _, s, r in tries), sum(int(i) for i, _, _ in tries)


def check(binary, folder, seed):
    path = Path(folder) / f"{seed}.wcnf"
    rows = write_formula(path, seed)
    base = solve(binary, path, rows, [])
    queries = wins = 0
    for extra in ([], ["--simplify"]):
        got = solve(binary, path, rows, ["--test-region-search", *extra])
        if base[1] and got[1]:
            assert base[0] == got[0], (seed, extra, base[0], got[0])
        queries += got[2]
        wins += got[3]
    return queries, wins, base[1], queries if seed % 4 >= 2 else 0


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "./glassmax_dbg"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
        done = list(pool.map(lambda s: check(binary, folder, s), range(count)))
    queries, wins, proved, weighted = (sum(d[k] for d in done) for k in range(4))
    assert queries > weighted > 0, "region search never ran on weighted or on unweighted formulas"
    print(f"region search: {count} formulas, {proved} proved, {queries} region queries ({weighted} weighted), {wins} improvements, costs match")


if __name__ == "__main__":
    main()
