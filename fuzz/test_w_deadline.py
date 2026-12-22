"""Fault-injection tests for timed weighted snapshot deadline (--w-snapshot-deadline)."""
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from exit_codes import exit_ok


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
        assert exit_ok(proc.returncode, buf + rest) and not err, (desc, proc.returncode, err)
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

    def verify_large_output(raw, expected_nvars):
        out_lines = raw.decode().splitlines()
        assert sum(l.startswith('s ') for l in out_lines) == 1, out_lines[-5:]
        assert sum(l.startswith('v ') for l in out_lines) == 1, out_lines[-5:]
        s_line = next(l for l in out_lines if l.startswith('s '))
        assert s_line == 's SATISFIABLE', s_line
        v_line = next(l for l in out_lines if l.startswith('v '))
        assert len(v_line) == 2 + expected_nvars, len(v_line)
        bits = v_line[2:]
        assert set(bits).issubset({'0', '1'})
        # Verify ALL hard clauses including the entire chain
        assert bits[0] == '1' or bits[1] == '1', 'Failed h 1 2 0'
        for idx in range(2, expected_nvars):
            if bits[idx - 1] == '1':
                assert bits[idx] == '1', f'Failed chain h {idx + 1} -{idx} 0'
        if bits[expected_nvars - 1] == '1':
            assert bits[2] == '1', f'Failed closing chain h -{expected_nvars} 3 0'
        real_cost = (5 if bits[0] == '1' else 0) + (2 if bits[1] == '1' else 0)
        o_lines = [l for l in out_lines if l.startswith('o ')]
        assert o_lines, 'Missing o line'
        last_o = int(o_lines[-1].split()[1])
        assert last_o == real_cost, (last_o, real_cost)
        return real_cost

    # 1) Isolate the CLOCK_MONOTONIC snapshot timer with NO external SIGTERM and NO ::alarm(2).
    #    hang-after-arm stalls immediately after arm_snapshot_deadline() is called on the first
    #    published model. Only the CLOCK_MONOTONIC POSIX timer can unblock it and flush the 200 KiB model.
    t0 = time.monotonic()
    args = [binary, '--time-limit', '4.0', '--w-snapshot-deadline', '--telemetry',
            '--test-abort-stage', 'hang-after-arm', str(wpath)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        chunks = []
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
                    elif time.monotonic() - t0 > 9.0:
                        proc.kill()
                        raise AssertionError('large_monotonic_timer_no_sigterm: timed out')
            proc.wait(timeout=2)
            err = proc.stderr.read().decode(errors='replace')
        finally:
            if proc.poll() is None:
                proc.kill()
    dt = time.monotonic() - t0
    assert exit_ok(proc.returncode, b''.join(chunks)), ('large_monotonic_timer_no_sigterm', proc.returncode, err)
    assert 'c snapshot_deadline_armed=1' in err, err
    cost = verify_large_output(b''.join(chunks), nvars)
    assert 3.9 <= dt < 4.9, ('large_monotonic_timer_no_sigterm', dt)
    print(f'PASS large_monotonic_timer_no_sigterm nvars={nvars} dt={dt:.3f}s reserve_before_6s={6.0 - dt:.3f}s cost={cost}')

    # Verify default-off control (no --w-snapshot-deadline, no SIGTERM) does NOT arm the snapshot timer
    # and therefore remains stalled past the timer firing point (4.1s), confirming isolation.
    args_off = [binary, '--time-limit', '4.0', '--telemetry', '--test-abort-stage', 'hang-after-arm', str(wpath)]
    with subprocess.Popen(args_off, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        timed_out_as_expected = False
        try:
            proc.communicate(timeout=4.8)
        except subprocess.TimeoutExpired:
            timed_out_as_expected = True
            proc.kill()
            _, err_off = proc.communicate(timeout=2)
        assert timed_out_as_expected, 'Default-off control exited without snapshot timer or SIGTERM'
        assert b'snapshot_deadline_armed=1' not in err_off, err_off
    print('PASS large_default_off_stays_stalled_past_timer')

    # 2) Also retain concurrent draining-reader test with external SIGTERM.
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
    assert exit_ok(proc.returncode, b''.join(chunks)) and not err, (proc.returncode, err)
    assert sent_term
    cost = verify_large_output(b''.join(chunks), nvars)
    assert 0.1 <= dt < 4.7, dt
    print(f'PASS large_draining_reader_sigterm nvars={nvars} dt={dt:.3f}s cost={cost}')


def test_original_weighted_activation(binary, tmpdir):
    # Verify exact original_weighted scope via --telemetry seam (never inferred from final cost alone).
    cases = [
        ('mixed.wcnf', 'h 1 2 0\n5 -1 0\n1 -2 0\n', ['--w-snapshot-deadline'], 1, 1),
        ('uniform_gt1.wcnf', 'h 1 2 0\n5 -1 0\n5 -2 0\n', ['--w-snapshot-deadline'], 1, 1),
        ('dup_units.wcnf', 'h 1 2 0\n1 -1 0\n1 -1 0\n', ['--w-snapshot-deadline'], 0, 0),
        ('unit_plus_base.wcnf', 'h 1 2 0\n7 0\n1 -1 0\n1 -2 0\n', ['--w-snapshot-deadline'], 0, 0),
        ('all_unit_w_launch.wcnf', 'h 1 2 0\n1 -1 0\n1 -2 0\n', ['--w-snapshot-deadline'], 0, 0),
        ('all_unit_uw_launch.wcnf', 'h 1 2 0\n1 -1 0\n1 -2 0\n', ['--nuwls-incumbent-first', '--w-snapshot-deadline'], 0, 1),
        ('no_hard.wcnf', '5 -1 0\n2 -2 0\n', ['--w-snapshot-deadline'], 0, 0),
        ('no_soft.wcnf', 'h 1 2 0\n', ['--w-snapshot-deadline'], 0, 0),
        ('exact_mode.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--track', 'exact', '--w-snapshot-deadline'], 0, 0),
        ('replay_mode.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--replay-sprint', '10', '--w-snapshot-deadline'], 0, 0),
        ('force_lsu.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--test-lsu', '--w-snapshot-deadline'], 0, 0),
        ('force_native_prop.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--test-native-prop', '--w-snapshot-deadline'], 0, 0),
        ('force_dual_split.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--test-dual-split', '--w-snapshot-deadline'], 0, 0),
        ('flags_off_mixed.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', [], 1, 0),
        ('p0b_only_mixed.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--w-init-r0-wall'], 1, 0),
        ('both_flags_mixed.wcnf', 'h 1 2 0\n5 -1 0\n2 -2 0\n', ['--w-snapshot-deadline', '--w-init-r0-wall'], 1, 1),
    ]
    for name, content, flags, exp_ow, exp_arm in cases:
        p = tmpdir / name
        p.write_text(content)
        r = subprocess.run([binary, '--time-limit', '5', '--telemetry', *flags, str(p)],
                           capture_output=True, text=True, timeout=15)
        assert exit_ok(r.returncode, r.stdout), (name, r.returncode, r.stderr)
        line = next((ln for ln in r.stderr.splitlines() if ln.startswith('c w_scope ')), None)
        assert line is not None, (name, r.stderr)
        expected_ow = f'original_weighted={exp_ow}'
        expected_arm = f'arm_on_first_model={exp_arm}'
        assert expected_ow in line and expected_arm in line, (name, line, expected_ow, expected_arm)
        if exp_arm == 1 and '--w-snapshot-deadline' in flags and '--nuwls-incumbent-first' not in flags:
            assert 'c snapshot_deadline_armed=1' in r.stderr, (name, r.stderr)
    # Untimed run must NOT activate original_weighted or arm_on_first_model
    p_ut = tmpdir / 'untimed.wcnf'
    p_ut.write_text('h 1 2 0\n5 -1 0\n2 -2 0\n')
    r_ut = subprocess.run([binary, '--telemetry', '--w-snapshot-deadline', str(p_ut)],
                          capture_output=True, text=True, timeout=15)
    assert exit_ok(r_ut.returncode, r_ut.stdout)
    line_ut = next((ln for ln in r_ut.stderr.splitlines() if ln.startswith('c w_scope ')), None)
    assert line_ut is not None and 'original_weighted=0' in line_ut and 'arm_on_first_model=0' in line_ut, line_ut
    print(f'PASS original_weighted_activation ({len(cases) + 1} cases)')


def test_mid_publish_and_no_incumbent_and_closed_pipe(binary, wpath, hard, soft, nvars):
    # Mid-publish SIGALRM
    r = subprocess.run([binary, '--time-limit', '5', '--w-snapshot-deadline', '--test-abort-stage', 'mid-publish', str(wpath)],
                       capture_output=True, timeout=5)
    assert exit_ok(r.returncode, r.stdout)
    parse_and_check_output(r.stdout, nvars, hard, soft)
    print('PASS mid_publish_weighted')

    # No incumbent at parse abort
    r2 = subprocess.run([binary, '--time-limit', '5', '--w-snapshot-deadline', '--test-abort-stage', 'parse', str(wpath)],
                        capture_output=True, timeout=5)
    assert exit_ok(r2.returncode, r2.stdout)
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
        test_original_weighted_activation(binary, tmp)
        test_mid_publish_and_no_incumbent_and_closed_pipe(binary, wpath, hard, soft, 2)
    print('ALL W DEADLINE FAULT TESTS PASSED')
