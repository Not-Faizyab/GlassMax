"""Local search on the simplified formula, used by the timed tracks.

The formulas define many variables as gates over others, so that simplification removes
them. Every printed model is scored again on the original formula, and no solution of the
reduced formula may turn out invalid. The exact track gives the optimum to compare with.
"""
import pathlib, random, re, subprocess, sys, tempfile


def formula(rng, seed):
    n = rng.randint(12, 30)
    hard, soft, top = [], [], rng.choice([1, 9, 1000, 2**50])
    for _ in range(rng.randint(10, 60)):  # gates: g = AND or XOR of two literals
        a, b = (rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 2))
        n += 1
        g = rng.choice([-1, 1]) * n
        if rng.random() < 0.6:
            hard += [[-g, a], [-g, b], [g, -a, -b]]
        else:
            hard += [[-g, a, b], [-g, -a, -b], [g, -a, b], [g, a, -b]]
    for _ in range(rng.randint(0, 40)):
        hard.append([rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 3)])
    for _ in range(rng.randint(10, 90)):
        size = 1 if seed % 3 == 0 else rng.randint(1, 3)
        clause = [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), size)]
        soft.append((rng.randint(1, top), clause))
        if rng.random() < 0.05:
            soft.append((rng.randint(1, top), [-clause[0]]))
    return hard, soft


def run(binary, path, *flags):
    p = subprocess.run([binary, "--strict", "--trace", *flags, str(path)], capture_output=True, text=True, timeout=120)
    out = p.stdout.splitlines()
    status = next((l[2:] for l in out if l.startswith("s ")), "none")
    cost = [int(l[2:]) for l in out if l.startswith("o ")][-1:]
    model = next((l[2:].strip() for l in out if l.startswith("v ")), "")
    return status, cost, model, p.stderr


def met(clause, model):
    return any((abs(l) <= len(model) and model[abs(l) - 1] == "1") == (l > 0) for l in clause)


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    used = turns = equal = runs = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            rng = random.Random(seed)
            hard, soft = formula(rng, seed)
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            status, best, _, _ = run(binary, path, "--track", "exact", "--time-limit", "20")
            for flags in (["--simplify"], ["--nuwls-incumbent-first"], ["--nuwls-incumbent-first", "--simplify"]):
                state, cost, model, err = run(binary, path, "--time-limit", "5", *flags)
                if status == "UNSATISFIABLE":
                    assert state == status, (seed, flags, state)
                    continue
                assert state in ("SATISFIABLE", "OPTIMUM FOUND"), (seed, flags, state, err[-300:])
                assert "failed, printing" not in err, (seed, flags, err[-300:])
                assert all(met(c, model) for c in hard), (seed, flags, "hard clause violated")
                assert sum(w for w, c in soft if not met(c, model)) == cost[0], (seed, flags, cost)
                rejected = [int(x) for x in re.findall(r"rejected=(\d+)", err)]
                assert not any(rejected), (seed, flags, "a reduced solution was invalid")
                used += "reduced search ready=1" in err
                turns += len(rejected)
                runs += 1
                if status == "OPTIMUM FOUND":
                    assert cost[0] >= best[0], (seed, flags, cost, best)
                    equal += cost[0] == best[0]
    assert used >= count, f"the search ran only {used} times"
    assert equal >= 0.98 * runs, f"only {equal} of {runs} runs reached the optimum"
    print(f"PASS reduced search: {count} formulas, {runs} runs, {used} with the search, {turns} turns, {equal} optimal")


if __name__ == "__main__":
    main()
