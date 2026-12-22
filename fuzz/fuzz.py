#!/usr/bin/env python3
import random
import subprocess
import sys
import tempfile
import os

from exit_codes import exit_ok

BIN = sys.argv[1] if len(sys.argv) > 1 else "./glassmax_dbg"
N_TESTS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
SEED = 20270515

def gen_instance(rng):
    nvars = rng.randint(4, 11)
    nhard = rng.randint(0, nvars * 3)
    nsoft = rng.randint(1, nvars * 4)
    weighted = rng.choice([True, False])
    legacy = rng.choice([True, False])

    hard = []
    for _ in range(nhard):
        k = rng.choices([1, 2, 3, 4], weights=[1, 4, 5, 2])[0]
        cl = [rng.choice([-1, 1]) * rng.randint(1, nvars) for _ in range(k)]
        hard.append(cl)

    soft = []
    for _ in range(nsoft):
        k = rng.choices([0, 1, 2, 3], weights=[1, 5, 4, 3])[0]
        cl = [rng.choice([-1, 1]) * rng.randint(1, nvars) for _ in range(k)]
        w = rng.choice([1, 2, 3, 5, 10, 50, 100, 1000]) if weighted else 1
        soft.append((w, cl))

    return nvars, hard, soft, legacy

def brute_force(nvars, hard, soft):
    best = None
    for mask in range(1 << nvars):
        ok = True
        for cl in hard:
            if not any(((mask >> (abs(l) - 1)) & 1) == (1 if l > 0 else 0) for l in cl):
                ok = False
                break
        if not ok:
            continue
        cost = 0
        for w, cl in soft:
            if not any(((mask >> (abs(l) - 1)) & 1) == (1 if l > 0 else 0) for l in cl):
                cost += w
        if best is None or cost < best:
            best = cost
    return best

def write_wcnf(path, nvars, hard, soft, legacy):
    top = sum(w for w, _ in soft) + 1
    with open(path, "w") as f:
        if legacy:
            f.write(f"p wcnf {nvars} {len(hard) + len(soft)} {top}\n")
            for cl in hard:
                f.write(f"{top} " + " ".join(map(str, cl)) + " 0\n")
            for w, cl in soft:
                f.write(f"{w} " + " ".join(map(str, cl)) + " 0\n")
        else:
            for cl in hard:
                f.write("h " + " ".join(map(str, cl)) + " 0\n")
            for w, cl in soft:
                f.write(f"{w} " + " ".join(map(str, cl)) + " 0\n")

def verify_model(model_str, hard, soft):
    def ltrue(l):
        idx = abs(l) - 1
        val = 1 if (idx < len(model_str) and model_str[idx] == '1') else 0
        return val == (1 if l > 0 else 0)
    for cl in hard:
        if not any(ltrue(l) for l in cl):
            return False, -1
    cost = sum(w for w, cl in soft if not any(ltrue(l) for l in cl))
    return True, cost

def main():
    rng = random.Random(SEED)
    sat_cnt = 0
    unsat_cnt = 0

    with tempfile.TemporaryDirectory() as td:
        for t in range(1, N_TESTS + 1):
            nvars, hard, soft, legacy = gen_instance(rng)
            expected = brute_force(nvars, hard, soft)
            wpath = os.path.join(td, f"t_{t}.wcnf")
            write_wcnf(wpath, nvars, hard, soft, legacy)

            proc = subprocess.run([BIN, wpath], capture_output=True, text=True, timeout=15)
            if not exit_ok(proc.returncode, proc.stdout):
                print(f"[FAIL #{t}] Wrong exit code {proc.returncode}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
                sys.exit(1)

            status = None
            last_o = None
            model = None
            for line in proc.stdout.splitlines():
                if line.startswith("s "):
                    status = line[2:].strip()
                elif line.startswith("o "):
                    last_o = int(line[2:].strip())
                elif line.startswith("v "):
                    model = line[2:].strip()

            if expected is None:
                if status != "UNSATISFIABLE":
                    print(f"[FAIL #{t}] Expected UNSATISFIABLE, got {status}")
                    sys.exit(1)
                unsat_cnt += 1
            else:
                if status != "OPTIMUM FOUND" or last_o != expected or model is None:
                    print(f"[FAIL #{t}] Expected OPT={expected}, got status={status} o={last_o}")
                    sys.exit(1)
                ok, mcost = verify_model(model, hard, soft)
                if not ok or mcost != expected:
                    print(f"[FAIL #{t}] Model invalid! ok={ok} mcost={mcost} expected={expected}")
                    sys.exit(1)
                sat_cnt += 1

            if t % 50 == 0:
                print(f"  [{t}/{N_TESTS}] passed (OPT={sat_cnt}, UNSAT={unsat_cnt})")

    print(f"ALL {N_TESTS} FUZZ TESTS PASSED (OPT={sat_cnt}, UNSAT={unsat_cnt}) with ZERO errors!")

if __name__ == "__main__":
    main()
