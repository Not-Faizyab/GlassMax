"""The flip search on weighted formulas, and dropping dead variables after simplification.

Large circuits: simplification removes most variables, so the solver renumbers the others
and every model depends on values restored afterwards. Models are scored on the original
formula, a solution the flip search considers better must be accepted, and the result is
compared with the optimum from the exact track.
"""
import pathlib, random, re, sys, tempfile

from test_reduced_search import met, run


def circuit(rng):
    n = rng.randint(20, 40)
    nodes, hard = list(range(1, n + 1)), []
    for g in range(n + 1, n + rng.randint(300, 700)):
        a, b = (rng.choice((-1, 1)) * v for v in rng.sample(nodes[-60:], 2))
        if rng.random() < 0.7:
            hard += [[-g, a], [-g, b], [g, -a, -b]]
        else:
            hard += [[-g, a, b], [-g, -a, -b], [g, -a, b], [g, a, -b]]
        nodes.append(g)
    top = rng.choice([3, 50, 10**6])
    return hard, [(rng.randint(1, top), [rng.choice((-1, 1)) * v]) for v in rng.sample(nodes, rng.randint(40, 90))]


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
    dropped = used = solved = proved = equal = runs = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            hard, soft = circuit(random.Random(seed))
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            status, best, _, _ = run(binary, path, "--track", "exact", "--time-limit", "20")
            # Without the local search the flips start from a poor solution.
            for flags in (["--simplify"], ["--simplify", "--no-reduced", "--no-step"]):
                state, cost, model, err = run(binary, path, "--time-limit", "4", *flags)
                assert state in ("SATISFIABLE", "OPTIMUM FOUND"), (seed, flags, state, err[-300:])
                assert all(met(c, model) for c in hard), (seed, flags, "hard clause violated")
                assert sum(w for w, c in soft if not met(c, model)) == cost[0], (seed, flags, cost)
                turns = re.findall(r"flip round .*?solved=(\d+).*?refused=(\d+)", err)
                assert not any(int(r) for _, r in turns), (seed, flags, "a better solution was refused")
                dropped += "compact done=1" in err
                used += bool(turns)
                solved += int(turns[-1][0]) if turns else 0
                runs += 1
                if status == "OPTIMUM FOUND":
                    proved += 1
                    assert cost[0] >= best[0], (seed, flags, cost, best)
                    assert state != "OPTIMUM FOUND" or cost[0] == best[0], (seed, flags, "wrong optimum", cost, best)
                    equal += cost[0] == best[0]
    assert dropped >= runs // 2 and used >= runs // 2 and solved >= runs, (runs, dropped, used, solved)
    assert equal >= 0.95 * proved, f"only {equal} of {proved} runs reached the optimum"
    print(f"PASS flip pass: {count} circuits, {runs} runs, {dropped} with dropped variables, {used} with flips, "
          f"{solved} flips solved, {equal} of {proved} optimal")


if __name__ == "__main__":
    main()
