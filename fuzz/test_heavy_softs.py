"""Soft clauses that outweigh everything lighter must keep the optimum exact, whether
or not they can all be satisfied. Dual-rail formulas check the search with the lower
bound fixed: their clique bound is exact if the clauses are satisfiable and one too
low, or more, if they are not. Every answer is compared with brute force.
"""
import pathlib, random, subprocess, sys, tempfile


def tiers(rng):
    n = rng.randint(6, 12)
    lit = lambda v: rng.choice([-1, 1]) * v
    clause = lambda k: [lit(v) for v in rng.sample(range(1, n + 1), k)]
    hard = [clause(3) for _ in range(rng.choice([0, 0, n]))]
    soft, total = [], 0
    for _ in range(rng.randint(2, 4)):
        base = total + 1 if rng.random() < 0.8 else max(1, total)  # sometimes just too light
        group = [(base + rng.choice([0, 0, 1, 5]), clause(rng.choice([1, 2, 2, 3]))) for _ in range(rng.randint(1, 2 * n))]
        soft += group
        total += sum(w for w, _ in group)
    rng.shuffle(soft)
    return n, hard, soft


def dual_rail(rng, planted=0):
    n = planted or rng.randint(5, 8)
    pos, neg = list(range(1, n + 1)), list(range(n + 1, 2 * n + 1))
    rail = lambda l: neg[l - 1] if l > 0 else pos[-l - 1]
    body = []
    if planted:  # parity constraints that a random assignment satisfies, hard to find by flipping
        secret = [0] + [rng.choice([-1, 1]) for _ in range(n)]
        for _ in range(n):
            a, b, c = (v * secret[v] for v in rng.sample(range(1, n + 1), 3))
            body += [[-rail(l) for l in x] for x in ([a, b, c], [a, -b, -c], [-a, b, -c], [-a, -b, c])]
    else:
        for _ in range(rng.choice([3, 4, 5, 7]) * n):
            body.append([-rail(rng.choice([-1, 1]) * v) for v in rng.sample(range(1, n + 1), 3)])
    hard = [[-p, -q] for p, q in zip(pos, neg)] + body
    soft = [(1, [v]) for v in pos + neg]
    if rng.random() < 0.5:
        return 2 * n, [], soft + [(2 * n + 1, c) for c in hard]
    return 2 * n, hard, soft


def brute(n, hard, soft):
    best = None
    masks = lambda c: (sum(1 << (l - 1) for l in c if l > 0), sum(1 << (-l - 1) for l in c if l < 0))
    H, S = [masks(c) for c in hard], sorted(((w, *masks(c)) for w, c in soft), reverse=True)
    for m in range(1 << n):
        if any(not (m & p or ~m & q) for p, q in H):
            continue
        cost = 0
        for w, p, q in S:
            if not (m & p or ~m & q):
                cost += w
                if best is not None and cost >= best:
                    break
        else:
            best = cost
    return best


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    moved = tight = exact = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            rng = random.Random(seed)
            planted = 60 if seed % 6 == 0 else 0
            n, hard, soft = dual_rail(rng, planted) if seed % 3 == 0 else tiers(rng)
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            best = planted or brute(n, hard, soft)
            for flags in (["--track", "exact"], ["--track", "exact", "--test-tight-bound"], ["--track", "exact", "--test-bound-prover"], ["--nuwls-incumbent-first"], ["--simplify"]):
                p = subprocess.run([binary, "--strict", "--telemetry", "--time-limit", "20", *flags, str(path)],
                                   capture_output=True, text=True, timeout=60)
                out = p.stdout.splitlines()
                costs = [int(l[2:]) for l in out if l.startswith("o ")]
                if best is None:
                    ok = "s UNSATISFIABLE" in out and p.returncode == 20
                else:
                    ok = "s OPTIMUM FOUND" in out and p.returncode == 30 and costs[-1] == best
                if not ok or "WARN" in p.stderr or "FATAL" in p.stderr:
                    keep = pathlib.Path(tempfile.gettempdir()) / f"heavy_{seed}.wcnf"
                    keep.write_text(path.read_text())
                    sys.exit(f"FAIL seed {seed} {flags}: expected {best}, got {costs[-1:]} rc={p.returncode} saved {keep}\n{p.stderr[-600:]}")
                moved += "heavy softs made hard" in p.stderr
                tight += p.stderr.count("c tight bound")
                exact += p.stderr.count("result=10")
    print(f"PASS: {count} formulas, 5 modes each, heavy clauses made hard in {moved} runs, bound fixed {tight} times, {exact} of them satisfiable")


main()
