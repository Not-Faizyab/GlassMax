#!/usr/bin/env python3
"""Differential test for formula simplification inside the warm SAT solver.

Builds small circuits whose internal gates can all be eliminated, so every
reported model depends on reconstructing eliminated variables. Compares proved
optima with simplification on and off, and recomputes every cost from the file.
"""
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from exit_codes import exit_ok


def write_circuit(path, seed):
    rng = random.Random(seed)
    n = rng.randint(12, 26)
    nodes, rows = list(range(1, n + 1)), []
    for g in range(n + 1, n + rng.randint(60, 220)):
        a, b = (rng.choice((-1, 1)) * v for v in rng.sample(nodes[-40:], 2))
        if rng.random() < 0.6:
            rows += [("h", [-g, a]), ("h", [-g, b]), ("h", [g, -a, -b])]
        else:
            rows += [("h", [-g, a, b]), ("h", [-g, -a, -b]), ("h", [g, -a, b]), ("h", [g, a, -b])]
        nodes.append(g)
    weighted = seed % 2
    for v in rng.sample(nodes, min(len(nodes), rng.randint(20, 45))):
        clause = [rng.choice((-1, 1)) * v]
        if rng.random() < 0.2:
            clause.append(rng.choice((-1, 1)) * rng.choice(nodes))
        rows.append((rng.choice((1, 2, 7, 40)) if weighted else 1, clause))
    Path(path).write_text("".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in rows))
    return rows


def solve(binary, path, rows, flags):
    p = subprocess.run([binary, "--time-limit", "20", "--telemetry", *flags, str(path)],
                       capture_output=True, text=True, timeout=60)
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
    size = re.search(r"^c simplify .*clauses=(\d+)->(\d+)", p.stderr, re.M)
    return cost, p.returncode == 30, bool(size and int(size[2]) < int(size[1]))


def check(binary, folder, seed):
    path = Path(folder) / f"{seed}.wcnf"
    rows = write_circuit(path, seed)
    base = ["--nuwls-incumbent-first"] if seed % 2 == 0 else []
    if seed % 5 == 4:
        base = ["--track", "exact"]
    off = solve(binary, path, rows, base + OFF)
    on = solve(binary, path, rows, base + ON)
    assert not on[1] or on[0] <= off[0], (seed, "false optimum with simplification", on, off)
    assert not off[1] or off[0] <= on[0], (seed, "false optimum without simplification", on, off)
    return on[1], on[2]


ON, OFF = ["--simplify"], []


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 80
    with tempfile.TemporaryDirectory(prefix="gm_simplify_") as folder, ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda s: check(binary, folder, s), range(count)))
    proved, shrunk = (sum(r[i] for r in results) for i in (0, 1))
    assert shrunk >= count // 2, f"simplification removed clauses on only {shrunk} of {count} formulas"
    print(f"PASS simplify: {count} circuits, {shrunk} shrank, {proved} proved optimal")


if __name__ == "__main__":
    main()
