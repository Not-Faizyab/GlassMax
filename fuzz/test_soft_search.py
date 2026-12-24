"""Formulas without hard clauses on the timed tracks, which have a search of their own.

Every printed model is scored again here. The exact track, which does not use that
search, gives the optimum to compare with. Formulas with hard clauses must not use it.
"""
import pathlib, random, subprocess, sys, tempfile


def formula(rng, seed):
    n, kind = rng.randint(66, 80), seed % 3
    top = rng.choice([1, 9, 1000, 2**40])
    soft = []
    if kind == 0:  # max-cut
        for _ in range(rng.randint(80, 120)):
            a, b = rng.sample(range(1, n + 1), 2)
            w = rng.randint(1, top)
            soft += [(w, [a, b]), (w, [-a, -b])]
    else:
        for _ in range(rng.randint(150, 260)):
            soft.append((rng.randint(1, top), [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), rng.randint(1, 3))]))
    if kind == 2:  # repeated literals and clauses that are always true
        for _ in range(10):
            v = rng.randint(1, n)
            soft += [(rng.randint(1, top), [v, v]), (rng.randint(1, top), [v, -v])]
    return n, soft


def run(binary, path, *flags):
    p = subprocess.run([binary, "--strict", "--trace", *flags, str(path)], capture_output=True, text=True, timeout=120)
    out = p.stdout.splitlines()
    status = next((l[2:] for l in out if l.startswith("s ")), "none")
    cost = [int(l[2:]) for l in out if l.startswith("o ")][-1:]
    model = next((l[2:].strip() for l in out if l.startswith("v ")), "")
    return status, cost, model, p.stderr


def score(soft, model):
    return sum(w for w, c in soft if not any((abs(l) <= len(model) and model[abs(l) - 1] == "1") == (l > 0) for l in c))


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    used = proved = equal = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            rng = random.Random(seed)
            n, soft = formula(rng, seed)
            path = pathlib.Path(d) / "x.wcnf"
            text = "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft)
            path.write_text(text)
            status, best, model, _ = run(binary, path, "--track", "exact", "--time-limit", "10")
            assert score(soft, model) == best[0], (seed, "exact")
            for flags in ([], ["--simplify"], ["--nuwls-incumbent-first"]):
                state, cost, model, err = run(binary, path, "--time-limit", "3", *flags)
                assert state in ("SATISFIABLE", "OPTIMUM FOUND"), (seed, flags, state, err[-300:])
                assert score(soft, model) == cost[0], (seed, flags, cost, score(soft, model))
                assert "soft search" in err, (seed, flags, "the search did not run")
                used += 1
                if status == "OPTIMUM FOUND":
                    proved += 1
                    assert cost[0] >= best[0], (seed, flags, cost, best)
                    equal += cost[0] == best[0]
            path.write_text("h 1 2 0\n" + text)
            _, _, _, err = run(binary, path, "--time-limit", "1")
            assert "soft search" not in err, (seed, "used with hard clauses")
    assert proved >= count, f"only {proved} runs had a known optimum"
    assert equal >= 0.95 * proved, f"only {equal} of {proved} runs reached the optimum"
    print(f"PASS soft search: {count} formulas, {used} runs, {equal} of {proved} with a known optimum reached it")


if __name__ == "__main__":
    main()
