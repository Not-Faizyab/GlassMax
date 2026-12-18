"""Synthetic correctness checks for the anytime unit-objective policy."""
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import fuzz


def check_policy(binary):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'test.wcnf'
        path.write_text('h 1 2 0\n1 -1 0\n1 -2 0\n')
        option = ['--nuwls-incumbent-first', '--v44-uw', 'fixed']

        def run(flags, expected=0):
            p = subprocess.run([binary, path, *flags], text=True, capture_output=True, timeout=10)
            assert p.returncode == expected, (flags, p.stderr)
            assert 'runtime error:' not in p.stderr and 'Sanitizer' not in p.stderr
            return p

        for flags in [['--v44-uw'], ['--v44-uw', 'other'], option[1:], option * 2,
                      option + ['--track', 'exact'], option + ['--replay-sprint', '1'],
                      *[option + ['--test-' + name] for name in
                        ('lsu', 'native-prop', 'dual-split', 'bnb', 'v3-cblsu', 'v3-bmo-w')]]:
            run(flags, 1)

        for formula, eligible in [('1 1 0\n', False), ('h 1 0\n', False),
                                  ('h 1 2 0\n2 -1 0\n1 -2 0\n', False),
                                  ('h 1 2 0\n1 -1 0\n1 -1 0\n1 -2 0\n', True)]:
            path.write_text(formula)
            p = run(option + ['--telemetry'])
            assert f'original_unit={int(eligible)}' in p.stderr
            assert 'c v44 fixed=1' not in p.stderr
            assert 'v44' not in p.stdout

        rng = random.Random(44)
        for _ in range(48):
            n, hard, soft, legacy = fuzz.gen_instance(rng)
            soft = [(1, clause) for _, clause in soft]
            fuzz.write_wcnf(path, n, hard, soft, legacy)
            optimum = fuzz.brute_force(n, hard, soft)
            result = run(option + ['--strict', '--time-limit', '0.5'])
            lines = result.stdout.splitlines()
            if optimum is None:
                assert 's UNSATISFIABLE' in lines
                continue
            model, = [line[2:] for line in lines if line.startswith('v ')]
            ok, cost = fuzz.verify_model(model, hard, soft)
            assert ok and cost >= optimum
            assert cost == int([line[2:] for line in lines if line.startswith('o ')][-1])
            if 's OPTIMUM FOUND' in lines:
                assert cost == optimum
    print('UW policy checks passed', binary)


if __name__ == '__main__':
    check_policy(sys.argv[1])
