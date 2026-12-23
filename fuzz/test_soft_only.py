"""Formulas without hard clauses: optimum must match between search paths, with and without trail reuse."""
import random, subprocess, sys, tempfile, pathlib


def cost(rows, bits):
    return sum(w for w, c in rows if not any((l > 0) == (bits[abs(l) - 1] == "1") for l in c))


def solve(binary, path, rows, flags):
    p = subprocess.run([binary, "--time-limit", "20", *flags, str(path)], capture_output=True, text=True, timeout=40)
    out = p.stdout.splitlines()
    status = next(l[2:] for l in out if l.startswith("s "))
    bits = next(l[2:].strip() for l in out if l.startswith("v "))
    value = int([l for l in out if l.startswith("o ")][-1][2:])
    assert cost(rows, bits) == value, (flags, value, cost(rows, bits))
    assert p.returncode == (30 if status == "OPTIMUM FOUND" else 10), (status, p.returncode, p.stderr[-300:])
    return status, value


def circuit(rng):
    """Gates over earlier variables, every clause soft, one wrong output: following
    the numbering satisfies almost everything."""
    n = rng.randint(80, 160)
    inputs, clauses, value = rng.randint(8, 20), [], {}
    for v in range(1, inputs + 1):
        value[v] = False
    for v in range(inputs + 1, n + 1):
        a, b = (x if rng.random() < 0.5 else -x for x in rng.sample(range(1, v), 2))
        clauses += [[-v, a], [-v, b], [v, -a, -b]]
        value[v] = all(value[abs(x)] == (x > 0) for x in (a, b))
    clauses.append([-n if value[n] else n])
    return n, [(1, c) for c in clauses]


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    proven = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            rng = random.Random(seed)
            n = rng.randint(66, 160)
            plant = [rng.random() < 0.5 for _ in range(n)]
            weighted = seed % 3 == 2
            rows = []
            for _ in range(int(n * rng.uniform(2.0, 4.0))):
                vs = rng.sample(range(1, n + 1), rng.choice([1, 2, 3, 3, 3]))
                c = [v if rng.random() < 0.5 else -v for v in vs]
                if rng.random() > 0.02 and not any((l > 0) == plant[abs(l) - 1] for l in c):
                    c[0] = -c[0]
                rows.append((rng.randint(1, 9) if weighted else 1, c))
            rows += rng.sample(rows, 3)
            is_circuit = seed % 4 == 1
            if is_circuit:
                n, rows = circuit(rng)
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in rows))
            runs = [solve(binary, path, rows, f) for f in (["--track", "exact"], [], ["--reuse-trail"], ["--nuwls-incumbent-first", "--reuse-trail"])]
            if is_circuit:
                t = subprocess.run([binary, "--trace", "--time-limit", "20", str(path)], capture_output=True, text=True, timeout=40)
                first = int(next(l for l in t.stdout.splitlines() if l.startswith("o "))[2:])
                assert "order init" in t.stderr and first <= 5, (seed, first, t.stderr[:300])
            best = {v for s, v in runs if s == "OPTIMUM FOUND"}
            assert len(best) <= 1, (seed, runs)
            if best:
                proven += 1
                assert all(v >= min(best) for _, v in runs), (seed, runs)
    assert proven >= count * 0.8, f"only {proven} of {count} proven"
    print(f"PASS soft-only: {proven} of {count} optima proven and consistent")


if __name__ == "__main__":
    main()
