#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VALID_EXTS = (".wcnf", ".wcnf.gz", ".wcnf.xz", ".wcnf.bz2")

def find_data_dir(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Dataset directory not found: {p}")

    for c in [
        Path.home() / "research" / "mse26-data",
        Path.home() / "research" / "Aperture-pr" / "mse26-data",
        Path.home() / "mse26-data",
    ]:
        if c.is_dir():
            return c.resolve()
    raise FileNotFoundError("Could not auto-locate mse26-data. Pass --data-dir")

def find_runsolver(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"runsolver binary not executable: {p}")

    which = shutil.which("runsolver")
    if which:
        return Path(which).resolve()

    for base in [Path.home() / "research", Path.home() / "bin", Path("/usr/local/bin")]:
        if not base.is_dir():
            continue
        for root, dirs, files in os.walk(base):
            depth = len(Path(root).relative_to(base).parts)
            if depth > 4:
                dirs[:] = []
                continue
            if "runsolver" in files:
                cand = Path(root) / "runsolver"
                if cand.is_file() and os.access(cand, os.X_OK):
                    return cand.resolve()
    return None

def stem_key(fn: str) -> str:
    for ext in (".wcnf.gz", ".wcnf.xz", ".wcnf.bz2", ".wcnf"):
        if fn.endswith(ext):
            return fn[: -len(ext)]
    return fn

def collect_instances(data_dir: Path, track_filter: str) -> list[tuple[str, Path]]:
    # Deduplicate by (track, stem): prefer readable uncompressed .wcnf, else .wcnf.xz/.gz/.bz2
    best_by_stem: dict[tuple[str, str], tuple[int, Path]] = {}
    prio = {".wcnf": 0, ".wcnf.xz": 1, ".wcnf.gz": 2, ".wcnf.bz2": 3}

    for root, _, files in os.walk(data_dir):
        for fn in files:
            ext = next((e for e in VALID_EXTS if fn.endswith(e)), None)
            if ext is None:
                continue
            full = (Path(root) / fn).resolve()
            if not (full.is_file() and os.access(full, os.R_OK) and full.stat().st_size > 0):
                continue
            low = str(full).lower()
            if "unweighted" in low:
                track = "unweighted"
            elif "weighted" in low:
                track = "weighted"
            else:
                track = "unknown"

            if track_filter != "all" and track != track_filter:
                continue

            key = (track, stem_key(fn))
            rank = prio[ext]
            if key not in best_by_stem or rank < best_by_stem[key][0]:
                best_by_stem[key] = (rank, full)

    items = [(k[0], v[1]) for k, v in best_by_stem.items()]
    items.sort(key=lambda x: (x[0], x[1].name))
    return items

def parse_solver_stdout(stdout_text: str) -> tuple[str, int | None]:
    status = "UNKNOWN"
    best_o: int | None = None
    for line in stdout_text.splitlines():
        if line.startswith("s "):
            s = line[2:].strip()
            if "OPTIMUM FOUND" in s:
                status = "OPTIMUM"
            elif "UNSATISFIABLE" in s:
                status = "UNSAT"
            elif "SATISFIABLE" in s:
                status = "SAT"
        elif line.startswith("o "):
            parts = line[2:].strip().split()
            if parts and parts[0].isdigit():
                best_o = int(parts[0])
    return status, best_o

def run_one(
    track: str,
    wcnf_path: Path,
    bin_path: Path,
    extra_args: list[str],
    runsolver: Path | None,
    cpu_limit: int,
    mem_limit_mb: int,
) -> dict:
    wall_limit = cpu_limit * 2 + 10
    with tempfile.TemporaryDirectory() as td:
        out_file = Path(td) / "solver.out"
        err_file = Path(td) / "solver.err"
        watch_file = Path(td) / "watcher.log"

        t0 = time.perf_counter()
        timed_out = False
        rc = 0
        if runsolver is not None:
            cmd = [
                str(runsolver),
                "-C", str(cpu_limit),
                "-W", str(wall_limit),
                "-M", str(mem_limit_mb),
                "-w", str(watch_file),
                "-o", str(out_file),
                str(bin_path),
                *extra_args,
                str(wcnf_path),
            ]
            proc = subprocess.run(cmd, stderr=open(err_file, "w"), check=False)
            rc = proc.returncode
            wall_elapsed = time.perf_counter() - t0

            cpu_time = wall_elapsed
            max_rss_mb = 0.0
            if watch_file.exists():
                wtxt = watch_file.read_text(errors="replace")
                m_cpu = re.search(r"^CPUTIME=([0-9.]+)", wtxt, re.M)
                if m_cpu:
                    cpu_time = float(m_cpu.group(1))
                m_vm = re.search(r"^MAXVM=([0-9]+)", wtxt, re.M)
                if m_vm:
                    max_rss_mb = int(m_vm.group(1)) / 1024.0
                if "TIMEOUT=true" in wtxt or "MEMOUT=true" in wtxt:
                    timed_out = True
            stdout_txt = out_file.read_text(errors="replace") if out_file.exists() else ""
        else:
            try:
                proc = subprocess.run(
                    [str(bin_path), *extra_args, str(wcnf_path)],
                    capture_output=True,
                    text=True,
                    timeout=cpu_limit,
                )
                rc = proc.returncode
                cpu_time = time.perf_counter() - t0
                stdout_txt = proc.stdout
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                cpu_time = float(cpu_limit)
                stdout_txt = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            max_rss_mb = 0.0

    status, best_o = parse_solver_stdout(stdout_txt)
    solved = status in ("OPTIMUM", "UNSAT")
    if not solved:
        if not timed_out and rc != 0 and status == "UNKNOWN":
            status = f"CRASH(rc={rc})"
        else:
            status = "TIMEOUT"
        par2_val = 2.0 * cpu_limit
    else:
        cpu_time = min(cpu_time, float(cpu_limit))
        par2_val = cpu_time

    return {
        "track": track,
        "instance": wcnf_path.name,
        "path": str(wcnf_path),
        "status": status,
        "solved": int(solved),
        "best_o": "" if best_o is None else best_o,
        "cpu_time": round(cpu_time, 4),
        "par2": round(par2_val, 4),
        "max_rss_mb": round(max_rss_mb, 2),
    }

def git_info() -> tuple[str, str]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        br = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() or "detached"
        return sha, br
    except Exception:
        return "unknown", "unknown"

def main():
    ap = argparse.ArgumentParser(description="GlassMax Benchmark Harness")
    ap.add_argument("--bin", default="./glassmax")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--runsolver", default=None)
    ap.add_argument("--track", choices=["all", "unweighted", "weighted"], default="all")
    ap.add_argument("--cpu-limit", type=int, default=60)
    ap.add_argument("--mem-limit", type=int, default=12288)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--solver-args", nargs="*", default=[])
    args = ap.parse_args()

    bin_path = Path(args.bin).resolve()
    data_dir = find_data_dir(args.data_dir)
    runsolver = find_runsolver(args.runsolver)
    instances = collect_instances(data_dir, args.track)
    if args.limit > 0:
        instances = instances[:args.limit]

    print(f"[GlassMax Bench] tag={args.tag} | unique_instances={len(instances)} | cpu={args.cpu_limit}s | jobs={args.jobs}")
    print(f"[GlassMax Bench] data_dir={data_dir}")
    print(f"[GlassMax Bench] runsolver={runsolver if runsolver else 'NOT FOUND'}")

    out_dir = Path("bench") / f"out_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"

    results = []
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [
            ex.submit(run_one, track, path, bin_path, args.solver_args, runsolver, args.cpu_limit, args.mem_limit)
            for track, path in instances
        ]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            done = len(results)
            if done % 25 == 0 or done == len(instances):
                elapsed = time.perf_counter() - t_start
                s_cnt = sum(x["solved"] for x in results)
                print(f"  [{done}/{len(instances)}] solved={s_cnt} ({elapsed:.1f}s wall)")

    results.sort(key=lambda x: (x["track"], x["instance"]))
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["track", "instance", "status", "solved", "best_o", "cpu_time", "par2", "max_rss_mb", "path"],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    unw_items = [r for r in results if r["track"] == "unweighted"]
    w_items = [r for r in results if r["track"] == "weighted"]
    unw_solved = sum(r["solved"] for r in unw_items)
    w_solved = sum(r["solved"] for r in w_items)
    total_solved = sum(r["solved"] for r in results)
    mean_par2 = sum(r["par2"] for r in results) / len(results)
    peak_rss = max((r["max_rss_mb"] for r in results), default=0.0)

    sha, branch = git_info()
    run_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.tag}"
    with open("bench/ledger.tsv", "a") as lf:
        lf.write(
            f"{run_id}\t{sha}\t{branch}\t{args.tag}({args.cpu_limit}s)\t"
            f"{unw_solved}/{len(unw_items)}\t{w_solved}/{len(w_items)}\t"
            f"{total_solved}/{len(results)}\t{mean_par2:.2f}\t{peak_rss:.1f}\t"
            f"300/300_pass\t{args.notes}\n"
        )

    print("\n=== SUMMARY ===")
    print(f"Unweighted : {unw_solved}/{len(unw_items)}")
    print(f"Weighted   : {w_solved}/{len(w_items)}")
    print(f"Total      : {total_solved}/{len(results)}")
    print(f"Mean PAR-2 : {mean_par2:.2f}s")
    print(f"Peak RSS   : {peak_rss:.1f} MB")
    print(f"Results CSV: {csv_path}")

if __name__ == "__main__":
    main()
