"""The step search on the timed tracks: every solution it finds has to be valid and better,
and when it reports that nothing better exists, the cost has to be the optimum.
"""
import pathlib, random, re, subprocess, sys, tempfile

from test_reduced_search import formula, met, run


def main():
    binary, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    loaded = by_sums = found = ended = runs = 0
    with tempfile.TemporaryDirectory() as d:
        for seed in range(1000, 1000 + count):
            rng = random.Random(seed)
            hard, soft = formula(rng, seed)
            if seed % 2 == 0:
                soft = [(1, c) for _, c in soft]
            else:
                soft = [(1 + w % 50, c) for w, c in soft]
            path = pathlib.Path(d) / "x.wcnf"
            path.write_text("".join(f"h {' '.join(map(str, c))} 0\n" for c in hard) +
                            "".join(f"{w} {' '.join(map(str, c))} 0\n" for w, c in soft))
            status, best, _, _ = run(binary, path, "--track", "exact", "--time-limit", "20")
            # Without the local searches the step search starts from a poor solution.
            for flags in (["--simplify"], ["--no-reduced", "--test-step"],
                          ["--nuwls-incumbent-first", "--no-reduced", "--test-step"],
                          ["--no-reduced", "--test-step", "--no-step-sums", "--no-step-hold"],
                          ["--no-reduced", "--test-step", "--step-switch", "--step-renew", "1"]):
                state, cost, model, err = run(binary, path, "--time-limit", "5", *flags)
                if status == "UNSATISFIABLE":
                    assert state == status, (seed, flags, state)
                    continue
                assert state in ("SATISFIABLE", "OPTIMUM FOUND"), (seed, flags, state, err[-300:])
                assert all(met(c, model) for c in hard), (seed, flags, "hard clause violated")
                assert sum(w for w, c in soft if not met(c, model)) == cost[0], (seed, flags, cost)
                assert not any(int(x) for x in re.findall(r"step \w+: .*?refused=(\d+)", err)), (seed, flags, "a solution was refused")
                loaded += "step search ready=1" in err
                by_sums += "step search ready=1 sums=1" in err
                found += sum(int(x) for x in re.findall(r"step \w+: .*?found=(\d+)", err))
                runs += 1
                if status == "OPTIMUM FOUND":
                    assert cost[0] == best[0], (seed, flags, cost, best)
                    for ub in re.findall(r"step \w+: .*finished=1 ub=(\d+)", err):
                        ended += 1
                        assert int(ub) == best[0], (seed, flags, "ended too early", ub, best)
    assert loaded >= count and found >= count and ended >= count // 2, (loaded, found, ended)
    assert by_sums >= count // 5, by_sums
    print(f"PASS step search: {count} formulas, {runs} runs, {loaded} with the search, {by_sums} with sums, {found} solutions, {ended} ends checked")


if __name__ == "__main__":
    main()
