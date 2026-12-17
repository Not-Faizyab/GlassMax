"""Synthetic anytime protocol checks. Short deadlines here only exercise shutdown."""
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

binary = sys.argv[1]
seed = ['--nuwls-incumbent-first']
rounds = seed + ['--v43-rounds']
limit = ['--time-limit', '0.15']
partial = [(10, [1, 2]), (1, [-1]), (1, [-2])]


def check(lines, clauses):
    assert all(line.startswith(('c ', 's ', 'o ', 'v ')) for line in lines)
    status, = [line[2:] for line in lines if line.startswith('s ')]
    assert status in ('SATISFIABLE', 'OPTIMUM FOUND')
    model, = [line[2:] for line in lines if line.startswith('v ')]
    assert len(model) == 2 and set(model) <= set('01')

    def price(bits):
        cost = 0
        for w, lits in clauses:
            if not any(bits[abs(l)-1] == (l > 0) for l in lits):
                if w == 10:
                    return None
                cost += w
        return cost

    cost = price(tuple(map(int, model)))
    assert cost == [int(line[2:]) for line in lines if line.startswith('o ')][-1]
    if status == 'OPTIMUM FOUND':
        assert cost == min(x for x in map(price, itertools.product(range(2), repeat=2)) if x is not None)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'small.wcnf'
    sat = seed + ['--v43-rounds-sat']
    raw = seed + ['--v43-walk', 'raw']
    groups = seed + ['--v43-walk', 'groups']
    for bad in (raw, groups, limit + raw + groups, limit + rounds + raw, limit + groups + sat,
                limit + seed + ['--v43-walk'], limit + seed + ['--v43-walk', 'typo'],
                limit + raw + ['--track', 'exact'], limit + groups + ['--no-amo'], rounds, limit + rounds + sat, sat, limit + rounds + ['--track', 'exact'], limit + rounds + ['--test-lsu'],
                limit + rounds + ['--no-min'], limit + rounds + ['--nuwls-reset'],
                limit + rounds + ['--time-limit', '1'], limit + ['--v43-rounds'],
                limit + rounds + ['--v43-unknown'], rounds + ['--time-limit'],
                *[rounds + ['--time-limit', v] for v in ('nan', 'inf', '-1', '0', '1e30')]):
        proc = subprocess.run([binary, str(path), *bad], capture_output=True, text=True, timeout=10)
        assert proc.returncode == 1 and proc.stderr and str(path) not in proc.stderr, bad

    def run(clauses, flags, memory=False):
        path.write_text(f'p wcnf 2 {len(clauses)} 10\n' + ''.join(
            ' '.join(map(str, [w, *lits, 0])) + '\n' for w, lits in clauses))
        env = os.environ.copy()
        if memory:
            env['GLASSMAX_TEST_MEM_LIMIT_MB'] = '1'
        proc = subprocess.run([binary, *limit, *flags, str(path)], check=True,
                              capture_output=True, text=True, timeout=10, env=env)
        assert 'invariant_failure' not in proc.stderr and 'runtime error:' not in proc.stderr
        check(proc.stdout.splitlines(), clauses)
        return proc.stderr

    for clauses in (partial, partial[:1], partial[1:]):
        assert 'v43_' not in run(clauses, rounds)
    log = run(partial, rounds + ['--strict', '--telemetry'])
    assert 'actual=B' in log and 'calls=0 ' not in log.split('actual=B')[1].splitlines()[0]
    assert 'nuwls_initial' not in log and 'second_slice' not in log
    assert 'actual=A' in run(partial, rounds + ['--telemetry'], True)
    assert 'fallback=nonuniform' in run(partial[:-1] + [(2, [-2])], rounds + ['--telemetry'])

    log = run(partial, sat + ['--telemetry'])
    assert 'actual=C' in log and 'v43_sat admitted=1 calls=1 gains=0' in log and 'reason=exhausted' in log
    assert 'nuwls_initial' not in log and 'second_slice' not in log
    assert 'v43_' not in run(partial, sat)
    assert 'actual=A' in run(partial, sat + ['--telemetry'], True)

    grouped = [(10, [1, 2]), (10, [1, -2]), (1, [-1])]
    hashes = []
    for policy, label in ((raw, 'D'), (groups, 'E')):
        log = run(grouped, policy + ['--telemetry', '--strict'])
        assert f'actual={label}' in log and 'groups=1 ' in log and 'nuwls_initial' not in log, log
        hashes.append(log.split(' seed=')[1].split()[0])
        assert 'v43_' not in run(grouped, policy)
        assert 'actual=A' in run(partial, policy + ['--telemetry'])
        assert 'actual=A' in run(grouped, policy + ['--telemetry'], True)
    assert hashes[0] == hashes[1]
    run(partial, rounds)

    # Interrupt only after publication, using a watchdog even for the blocking read.
    import selectors
    with subprocess.Popen([binary, *rounds, '--time-limit', '5', str(path)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                data = b''
                while b'\no ' not in data:
                    assert sel.select(timeout=10)
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    assert chunk
                    data += chunk
            proc.terminate()
            rest, err = proc.communicate(timeout=10)
            assert proc.returncode == 0, err
            check((data + rest).decode().splitlines(), partial)
        finally:
            if proc.poll() is None:
                proc.kill()
print('v4.3 modes passed', binary)
