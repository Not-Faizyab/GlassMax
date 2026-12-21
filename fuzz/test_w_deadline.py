"""Fault-injection tests for timed weighted snapshot deadline (--w-snapshot-deadline)."""
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def parse_and_check_output(raw_bytes, expected_vars, hard_clauses, soft_clauses):
    lines = raw_bytes.decode().splitlines()
    s_lines = [l for l in lines if l.startswith('s ')]
    v_lines = [l for l in lines if l.startswith('v ')]
    o_lines = [l for l in lines if l.startswith('o ')]
    assert len(s_lines) == 1 and len(v_lines) == 1 and len(o_lines) >= 1, (len(s_lines), len(v_lines), len(o_lines), lines[-5:])
    assert s_lines[0] == 's SATISFIABLE', s_lines
    bits = v_lines[0][2:]
    assert len(bits) == expected_vars and set(bits).issubset({'0', '1'}), len(bits)
    # Check hard clauses
    for cl in hard_clauses:
        assert any((bits[abs(lit) - 1] == '1') == (lit > 0) for lit in cl), f'Hard violation: {cl}'
    # Compute exact soft cost
    real_cost = 0
    for w, cl in soft_clauses:
        if not any((bits[abs(lit) - 1] == '1') == (lit > 0) for lit in cl):
            real_cost += w
    last_o = int(o_lines[-1].split()[1])
    assert last_o == real_cost, f'Cost mismatch: o={last_o} real={real_cost}'
    return real_cost


def test_timer_vs_default(binary, wpath, hard, soft, nvars):
    for flags, limit, lo, hi, desc in [
        (['--w-snapshot-deadline'], '0.5', 0.45, 1.5, 'w_flag_0.5'),
        ([], '0.5', 1.8, 3.5, 'w_default_0.5'),
        (['--w-snapshot-deadline'], '10', 1.8, 3.5, 'w_flag_10'),
        (['--w-snapshot-deadline', '--track', 'exact'], '0.5', 1.8, 3.5, 'w_exact_ignored'),
        (['--w-snapshot-deadline', '--replay-sprint', '10'], '0.5', 1.8, 3.5, 'w_replay_ignored'),
    ]:
        t0 = time.monotonic()
        args = [binary, '--time-limit', limit, '--test-abort-stage', 'hang-in-solve', *flags, str(wpath)]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    buf = bytearray()
                    while not any(ln.startswith(b'o ') for ln in buf.split(b'\n')[:-1]):
                        assert sel.select(max(0, t0 + 5 - time.monotonic()))
                        blk = proc.stdout.read1(4096)
                        assert blk, f'{desc}: exited before first o'
                        buf.extend(blk)
                proc.send_signal(signal.SIGTERM)
                # Duplicate SIGTERM should remain harmless
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
                rest, err = proc.communicate(timeout=4)
            finally:
                if proc.poll() is None:
                    proc.kill()
        dt = time.monotonic() - t0
        assert proc.returncode == 0 and not err, (desc, proc.returncode, err)
        cost = parse_and_check_output(buf + rest, nvars, hard, soft)
        assert lo <= dt < hi, (desc, dt, lo, hi)
        print(f'PASS {desc} dt={dt:.3f}s cost={cost}')


def test_large_draining_reader(binary, tmpdir):
    nvars = 200000
    wpath = tmpdir / 'large_w.wcnf'
    lines = ['h 1 2 0\n', '5 -1 0\n', '2 -2 0\n']
    # Chain constraints across all 200k vars so model is 200 KiB
    for v in range(3, nvars + 1):
        lines.append(f'h {v} -{v - 1} 0\n')
    lines.append(f'h -{nvars} 3 0\n')
    wpath.write_text(''.join(lines))
    t0 = time.monotonic()
    args = [binary, '--time-limit', '4.0', '--w-snapshot-deadline', '--test-abort-stage', 'hang-in-solve', str(wpath)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        chunks = []
        sent_term = False
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    ready = sel.select(timeout=0.05)
                    if ready:
                        blk = proc.stdout.read1(16384)
                        if not blk:
                            break
                        chunks.append(blk)
                        if not sent_term and b'\no ' in b''.join(chunks):
                            proc.send_signal(signal.SIGTERM)
                            sent_term = True
                    elif time.monotonic() - t0 > 9.0:
                        proc.kill()
                        raise AssertionError('large draining reader timed out')
            proc.wait(timeout=2)
            err = proc.stderr.read()
        finally:
            if proc.poll() is None:
                proc.kill()
    dt = time.monotonic() - t0
    raw = b''.join(chunks)
    assert proc.returncode == 0 and not err, (proc.returncode, err)
    out_lines = raw.decode().splitlines()
    assert sent_term, out_lines[-5:]
    assert sum(l.startswith('s ') for l in out_lines) == 1
    assert sum(l.startswith('v ') for l in out_lines) == 1
    v_line = next(l for l in out_lines if l.startswith('v '))
    assert len(v_line) == 2 + nvars, len(v_line)
    bits = v_line[2:]
    assert bits[0] == '1' or bits[1] == '1'
    real_cost = (5 if bits[0] == '1' else 0) + (2 if bits[1] == '1' else 0)
    last_o = int([l for l in out_lines if l.startswith('o ')][-1].split()[1])
    assert last_o == real_cost, (last_o, real_cost)
    assert 0.1 <= dt < 4.7, dt
    print(f'PASS large_draining_reader nvars={nvars} dt={dt:.3f}s cost={real_cost}')


def test_mid_publish_and_no_incumbent_and_closed_pipe(binary, wpath, hard, soft, nvars):
    # Mid-publish SIGALRM
    r = subprocess.run([binary, '--time-limit', '5', '--w-snapshot-deadline', '--test-abort-stage', 'mid-publish', str(wpath)],
                       capture_output=True, timeout=5)
    assert r.returncode == 0
    parse_and_check_output(r.stdout, nvars, hard, soft)
    print('PASS mid_publish_weighted')

    # No incumbent at parse abort
    r2 = subprocess.run([binary, '--time-limit', '5', '--w-snapshot-deadline', '--test-abort-stage', 'parse', str(wpath)],
                        capture_output=True, timeout=5)
    assert r2.returncode == 0
    assert r2.stdout.decode().strip().endswith('s UNKNOWN'), r2.stdout
    print('PASS no_incumbent_parse_abort')

    # Closed stdout pipe exits cleanly (does not loop)
    with subprocess.Popen([binary, '--time-limit', '0.5', '--w-snapshot-deadline', '--test-abort-stage', 'hang-in-solve', str(wpath)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        proc.stdout.close()
        proc.wait(timeout=4)
    print('PASS closed_stdout_pipe')


if __name__ == '__main__':
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wpath = tmp / 'weighted.wcnf'
        wpath.write_text('h 1 2 0\n5 -1 0\n2 -2 0\n')
        hard = [[1, 2]]
        soft = [(5, [-1]), (2, [-2])]
        test_timer_vs_default(binary, wpath, hard, soft, 2)
        test_large_draining_reader(binary, tmp)
        test_mid_publish_and_no_incumbent_and_closed_pipe(binary, wpath, hard, soft, 2)
    print('ALL W DEADLINE FAULT TESTS PASSED')
