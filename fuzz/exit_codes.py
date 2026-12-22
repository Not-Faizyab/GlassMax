"""Exit codes required by the MaxSAT Evaluation for each status line."""

CODES = {"OPTIMUM FOUND": 30, "UNSATISFIABLE": 20, "SATISFIABLE": 10, "UNKNOWN": 0}


def exit_ok(returncode, stdout) -> bool:
    """True if there is exactly one status line and the exit code matches it."""
    if isinstance(stdout, (bytes, bytearray)):
        stdout = stdout.decode("utf-8", errors="replace")
    statuses = [line[2:].strip() for line in stdout.splitlines() if line.startswith("s ")]
    return len(statuses) == 1 and CODES.get(statuses[0]) == returncode
