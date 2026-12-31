"""The flip and swap searches, and dropping dead variables after simplification.

Large circuits: simplification removes most variables, so the solver renumbers the others
and every model depends on values restored afterwards. Models are scored on the original
formula, a solution these searches consider better must be accepted, and the result is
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
    top = rng.choice([1, 3, 50, 10**6])
    return hard, [(rng.randint(1, top), [rng.choice((-1, 1)) * v]) for v in rng.sample(nodes, rng.randint(40, 90))]


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
    dropped = used = solved = proved = equal = runs = flippable = swapped = tried = swaps = 0
    # The sanitizer build is several times slower and sometimes stays in a local optimum on
    # these circuits, with or without these searches. There, only the answers are checked.
    judge_quality = "dbg" not in binary
    missed = []
    with tempfile.TemporaryDirectory() as d:
        for seed in range(count):
            hard, soft = circuit(random.Random(seed))
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            status, best, _, _ = run(binary, path, "--track", "exact", "--time-limit", "20")
            weighted = len({w for w, _ in soft}) > 1
            # Without the local search these searches start from a poor solution.
            poor = ["--simplify", "--no-reduced", "--no-step"]
            for flags in (["--simplify"], poor, poor + ["--no-flips", "--unit-swaps"]):
                state, cost, model, err = run(binary, path, "--time-limit", "4", *flags)
                assert state in ("SATISFIABLE", "OPTIMUM FOUND"), (seed, flags, state, err[-300:])
                assert all(met(c, model) for c in hard), (seed, flags, "hard clause violated")
                assert sum(w for w, c in soft if not met(c, model)) == cost[0], (seed, flags, cost)
                turns = re.findall(r"flip round .*?solved=(\d+).*?refused=(\d+)", err)
                assert not any(int(r) for _, r in turns), (seed, flags, "a better solution was refused")
                swap_turns = re.findall(r"swaps: .*?moves=(\d+).*?better=(\d+) equal=(\d+).*?refused=(\d+)", err)
                assert not any(int(t[3]) for t in swap_turns), (seed, flags, "a better solution was refused")
                swapped += bool(swap_turns)
                tried += int(swap_turns[-1][0]) if swap_turns else 0
                swaps += sum(map(int, swap_turns[-1][1:3])) if swap_turns else 0
                flippable += weighted and "--no-flips" not in flags
                sizes = re.search(r"flip solver copy=.*? vars=(\d+) active=(\d+)", err)
                dropped += bool(sizes) and int(sizes[2]) <= 0.95 * int(sizes[1])
                used += bool(turns)
                solved += int(turns[-1][0]) if turns else 0
                runs += 1
                if status == "OPTIMUM FOUND":
                    # The last combination is weak on purpose, so its quality does not count.
                    proved += "--no-flips" not in flags
                    assert cost[0] >= best[0], (seed, flags, cost, best)
                    assert state != "OPTIMUM FOUND" or cost[0] == best[0], (seed, flags, "wrong optimum", cost, best)
                    if "--no-flips" not in flags:
                        equal += cost[0] == best[0]
                        if cost[0] != best[0]:
                            missed.append((seed, len(flags), cost[0], best[0]))
    assert dropped >= runs // 2 and used >= flippable // 2 and solved >= flippable, (runs, dropped, flippable, used, solved)
    # With weights that are all different there is often no swap at the optimum.
    assert swapped >= runs // 3 and tried >= runs // 3 and swaps >= (runs // 3 if count >= 40 else 0), (runs, swapped, tried, swaps)
    assert not judge_quality or equal >= 0.95 * proved, f"only {equal} of {proved} runs reached the optimum, missed {missed}"
    print(f"PASS flip pass: {count} circuits, {runs} runs, {dropped} with dropped variables, {used} with flips, "
          f"{solved} flips solved, {swapped} with swaps, {swaps} swaps made, {equal} of {proved} optimal")


if __name__ == "__main__":
    main()
