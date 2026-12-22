"""Exercise snapshot output while a synthetic solver ignores cooperative stop."""
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from exit_codes import exit_ok


def check(binary, path, limit, flags, expect_timer):
    start = time.monotonic()
    args = [binary, '--time-limit', limit, '--test-abort-stage', 'hang-in-solve', *flags, path]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            # Wait for the published objective without consuming more of stdout.
            with selectors.DefaultSelector() as events:
                events.register(proc.stdout, selectors.EVENT_READ)
                prefix = bytearray()
                while not any(line.startswith(b'o ') for line in prefix.split(b'\n')[:-1]):
                    assert events.select(max(0, start + 5 - time.monotonic()))
                    block = proc.stdout.read1(4096)
                    assert block, 'solver exited before first objective'
                    prefix.extend(block)
            proc.send_signal(signal.SIGTERM)
            rest, err = proc.communicate(timeout=4)
        finally:
            if proc.poll() is None:
                proc.kill()
    elapsed = time.monotonic() - start
    lines = (prefix + rest).decode().splitlines()
    assert exit_ok(proc.returncode, prefix + rest) and not err, (proc.returncode, err)
    assert sum(l.startswith('s ') for l in lines) == sum(l.startswith('v ') for l in lines) == 1
    assert lines[-2] == 's SATISFIABLE' and lines[-1] in ('v 10', 'v 01', 'v 11'), lines
    assert lines[-3] == f'o {lines[-1].count("1")}', lines
    if expect_timer:
        assert 0.45 <= elapsed < 1.5, elapsed
    else:
        assert 1.8 <= elapsed < 3.5, elapsed
    print('PASS', flags, limit, round(elapsed, 3))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'unit.wcnf'
        path.write_text('h 1 2 0\n1 -1 0\n1 -2 0\n')
        launch = ['--nuwls-incumbent-first']
        check(sys.argv[1], path, '0.5', launch, True)
        check(sys.argv[1], path, '10', launch, False)
        check(sys.argv[1], path, '0.5', [], False)
