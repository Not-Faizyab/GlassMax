#!/usr/bin/env python3
"""Whole-solver test of the cost limit that needs no clauses.

Forces it on random unweighted timed formulas, recomputes every cost from the file, and compares
claimed optima with exact mode, which never uses that limit.
"""
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from exit_codes import exit_ok


def write_formula(path, seed):
    rng = random.Random(seed)
    n = rng.randint(90, 170)
    planted = [rng.random() < 0.5 for _ in range(n + 1)]
    rows = []
    while len(rows) < int(n * rng.uniform(2.6, 3.8)):
        c = [rng.choice((-1, 1)) * v for v in rng.sample(range(1, n + 1), 3)]
        if any((l > 0) == planted[abs(l)] for l in c):
            rows.append(("h", c))
    for v in range(1, n + 1):
        clause = [v if rng.random() < 0.8 else -v]
        if rng.random() < 0.3:
            clause.append(rng.choice((-1, 1)) * rng.randint(1, n))
        rows.append((1, clause))
    Path(path).write_text("".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in rows))
    return rows


def solve(binary, path, rows, limit, flags):
    p = subprocess.run([binary, "--trace", *flags, str(path), str(limit)],
                       capture_output=True, text=True, timeout=90)
    assert exit_ok(p.returncode, p.stdout), (path, p.returncode, p.stderr[-2000:])
    out = p.stdout.splitlines()
    cost = int([l for l in out if l.startswith("o ")][-1][2:])
    (model,) = [l[2:] for l in out if l.startswith("v ")]
    total = 0
    for w, c in rows:
        if not any((l > 0) == (model[abs(l) - 1] == "1") for l in c):
            assert w != "h", "hard clause violated"
            total += w
    assert total == cost, (total, cost)
    return cost, p.returncode == 30, "count bound ACTIVE" in p.stderr


def check(binary, folder, seed):
    path = Path(folder) / f"{seed}.wcnf"
    rows = write_formula(path, seed)
    flags = ["--test-count-bound"] + (["--simplify"] if seed % 4 > 1 else [])
    timed = solve(binary, path, rows, 6, flags)
    exact = solve(binary, path, rows, 12, ["--track", "exact"])
    assert not timed[1] or timed[0] <= exact[0], (seed, "false optimum", timed, exact)
    assert not exact[1] or exact[0] <= timed[0], (seed, "false exact optimum", timed, exact)
    return timed[2], timed[1] and timed[2], exact[1]


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with tempfile.TemporaryDirectory(prefix="gm_count_bound_") as folder, ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda s: check(binary, folder, s), range(first, first + count)))
    used, proved, exact = (sum(r[i] for r in results) for i in range(3))
    assert used >= count // 2, f"the limit was only used on {used} of {count} formulas"
    print(f"count bound: {count} formulas, used on {used}, optimum proved with it on {proved}, exact mode proved {exact}")


if __name__ == "__main__":
    main()
