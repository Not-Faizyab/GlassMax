"""Core-guided proofs on conflict-graph formulas. Small ones are checked against
brute force, larger ones against the upper-bound search, which uses no cores.

Uneven weights split cores, so counter outputs get used up, become active again
or turn out false. The solver must still prove the exact optimum.
"""
import random, subprocess, sys, tempfile, pathlib


def formula(rng):
    n = rng.randint(12, 19)
    hard, soft = [], []
    for a in range(1, n + 1):
        for b in range(a + 1, n + 1):
            if rng.random() < 0.35:
                hard.append([-a, -b])
    for _ in range(rng.randint(0, n)):
        hard.append([rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)])
    top = rng.choice([1, 3, 20, 2000])
    for v in range(1, n + 1):
        soft.append((rng.randint(1, top), [v]))
    for _ in range(rng.randint(0, n)):
        soft.append((rng.randint(1, top), [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), rng.choice([1, 2, 3]))]))
    return n, hard, soft


def conflict_graph(rng):
    n, p, top = rng.randint(40, 56), rng.uniform(0.06, 0.2), rng.choice([1, 5, 1000])
    hard = [[-a, -b] for a in range(1, n + 1) for b in range(a + 1, n + 1) if rng.random() < p]
    return n, hard, [(rng.randint(1, top) + top, [v]) for v in range(1, n + 1)]


def upper_bound_search(binary, path):
    p = subprocess.run([binary, "--strict", "--test-lsu", "--time-limit", "20", str(path)], capture_output=True, text=True, timeout=60)
    out = p.stdout.splitlines()
    return int([l for l in out if l.startswith("o ")][-1][2:]), "s OPTIMUM FOUND" in out


def brute(n, hard, soft):
    """Branch and bound. A clause is decided at its highest variable."""
    due = [[] for _ in range(n + 1)]
    for w, c in [(None, c) for c in hard] + soft:
        due[max(map(abs, c))].append((w, c))
    value, best = [False] * (n + 1), [None]

    def go(v, cost):
        if best[0] is not None and cost >= best[0]:
            return
        if v > n:
            best[0] = cost
            return
        for value[v] in (True, False):
            add = 0
            for w, c in due[v]:
                if not any(value[abs(l)] == (l > 0) for l in c):
                    if w is None:
                        break
                    add += w
            else:
                go(v + 1, cost + add)

    go(1, 0)
    return best[0]


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    cores = compared = provers = switches = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(first, first + count):
            rng, large = random.Random(seed), seed % 3 != 0
            n, hard, soft = conflict_graph(rng) if large else formula(rng)
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            best, exact = upper_bound_search(binary, path) if large else (brute(n, hard, soft), True)
            compared += exact
            for flags in ([], ["--no-exhaust"], ["--test-tight-bound", "--telemetry"], ["--test-bound-prover", "--telemetry"],
                          ["--test-switch-proof"]):
                p = subprocess.run([binary, "--strict", "--trace", "--track", "exact", "--time-limit", "50", *flags, str(path)],
                                   capture_output=True, text=True, timeout=70)
                out = p.stdout.splitlines()
                status = next((l[2:] for l in out if l.startswith("s ")), "none")
                value = [int(l[2:]) for l in out if l.startswith("o ")][-1:]
                if not exact and status == "OPTIMUM FOUND" and value[0] <= best:
                    best = value[0]
                want = ("UNSATISFIABLE", []) if best is None else ("OPTIMUM FOUND", [best])
                assert (status, value if best is not None else []) == want, (seed, flags, status, value, best, p.stderr[-400:])
                assert "OLL residual disabled" not in p.stderr, (seed, flags, p.stderr[-400:])
                cores += p.stderr.count("  core#")
                provers += p.stderr.count("c bound prover")
                switches += p.stderr.count("switch proof")
    assert cores > count, f"only {cores} cores: the proof search was not exercised"
    assert provers > count / 4, f"the separate bound prover ran only {provers} times"
    assert switches > count, f"the two core-guided proofs were switched only {switches} times"
    assert compared > count / 2, f"only {compared} independent optima"
    print(f"PASS core proofs: {count} formulas, {cores} cores, {provers} separate bound proofs, {switches} proof switches, {compared} optima confirmed independently")


if __name__ == "__main__":
    main()
