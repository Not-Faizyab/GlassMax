import csv, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA = os.path.expanduser("~/research/mse26-data/")
APERTURE = os.path.expanduser("~/research/aperture_static_exp3")
GLASSMAX = "./glassmax"
OUT_CSV = "bench/marathon_v1.9_300s.csv"
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

def parse_opt_int(s):
    s = (s or "").strip()
    return int(s) if s.isdigit() else None

def score_pair(go, ao):
    c = [x for x in (go, ao) if x is not None]
    if not c:
        return 0.0, 0.0
    b = min(c)
    return (
        (b + 1.0) / (go + 1.0) if go is not None else 0.0,
        (b + 1.0) / (ao + 1.0) if ao is not None else 0.0,
    )

def run_timed(bin_path, wcnf_path, cap=300.0):
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["nice", "-n", "10", bin_path, wcnf_path],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    timed_out = False
    def killer():
        nonlocal timed_out
        timed_out = True
        try: proc.kill()
        except Exception: pass
    tm = threading.Timer(cap, killer)
    tm.start()
    o60 = o300 = None
    status = "UNKNOWN"
    try:
        for line in proc.stdout:
            dt = time.monotonic() - t0
            if line.startswith("s "):
                s = line[2:].strip()
                if "OPTIMUM" in s or "UNSAT" in s:
                    status = s
            elif line.startswith("o "):
                parts = line[2:].strip().split()
                if parts and parts[0].isdigit():
                    val = int(parts[0])
                    if o300 is None or val < o300:
                        o300 = val
                    if dt <= 60.0 and (o60 is None or val < o60):
                        o60 = val
    finally:
        tm.cancel()
        try: proc.kill()
        except Exception: pass
        proc.wait()
    dt = min(cap, time.monotonic() - t0)
    if timed_out and status == "UNKNOWN":
        status = "TIMEOUT"
    return status, o60, o300, dt

# Rebuild exact deterministic 80-instance marathon list
dev = [DATA + l.strip() for l in open("bench/dev30.txt") if l.strip()]
dev_names = {os.path.basename(p) for p in dev}
rows = list(csv.DictReader(open("bench/out_v0.2-glassbox-60s/results.csv")))
marathon = []
for tr in ["unweighted", "weighted"]:
    sub = sorted(
        (os.path.getsize(r["path"]), r["path"])
        for r in rows
        if r["track"] == tr and os.path.exists(r["path"]) and os.path.basename(r["path"]) not in dev_names
    )
    sub = [x for x in sub if x[0] < 80_000_000]
    n = len(sub)
    k = min(40, n)
    if k > 1:
        marathon.extend((tr, sub[int(i * (n - 1) / (k - 1))][1]) for i in range(k))

# Load & sanitize any previously completed rows
header = ["idx", "track", "instance", "gm_o60", "ap_o60", "gm_o300", "ap_o300", "gm_st", "ap_st", "gm_t", "ap_t"]
completed = {}
if os.path.exists(OUT_CSV):
    with open(OUT_CSV, "r", newline="") as f:
        for r in csv.reader(f):
            if len(r) == 11 and r[0].isdigit() and r[7] and r[8]:
                completed[int(r[0])] = r

# Rewrite clean CSV (removes any partial trailing line from power loss)
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for k in sorted(completed):
        w.writerow(completed[k])

gm60_tot = ap60_tot = gm300_tot = ap300_tot = 0.0
gm60_uw = ap60_uw = gm300_uw = ap300_uw = 0.0
gm60_w = ap60_w = gm300_w = ap300_w = 0.0
w300_gm = w300_ap = t300 = opt_gm = opt_ap = 0

for k in sorted(completed):
    _, tr, _, g60s, a60s, g300s, a300s, gs, as_, _, _ = completed[k]
    g60, a60, g300, a300 = map(parse_opt_int, (g60s, a60s, g300s, a300s))
    sg60, sa60 = score_pair(g60, a60)
    sg300, sa300 = score_pair(g300, a300)
    gm60_tot += sg60; ap60_tot += sa60
    gm300_tot += sg300; ap300_tot += sa300
    if tr == "unweighted":
        gm60_uw += sg60; ap60_uw += sa60; gm300_uw += sg300; ap300_uw += sa300
    else:
        gm60_w += sg60; ap60_w += sa60; gm300_w += sg300; ap300_w += sa300
    if "OPTIMUM" in gs or "UNSAT" in gs: opt_gm += 1
    if "OPTIMUM" in as_ or "UNSAT" in as_: opt_ap += 1
    if g300 is not None and (a300 is None or g300 < a300): w300_gm += 1
    elif a300 is not None and (g300 is None or a300 < g300): w300_ap += 1
    else: t300 += 1

done_cnt = len(completed)
pending = [(idx, tr, p) for idx, (tr, p) in enumerate(marathon, 1) if idx not in completed]

print(f"=== RESUMING MSE'26 MARATHON: {done_cnt}/{len(marathon)} recovered | {len(pending)} remaining | workers={WORKERS} ===", flush=True)
if done_cnt:
    print(f"  Recovered totals -> 60s: GM={gm60_tot:.2f} vs AP={ap60_tot:.2f} | 300s: GM={gm300_tot:.2f} vs AP={ap300_tot:.2f}", flush=True)
print(f"{'#':>3s} | {'Track':4s} | {'Instance':12s} | {'GM@60':>10s} | {'AP@60':>10s} | {'GM@300':>10s} | {'AP@300':>10s} | {'St(G/A)':7s} | {'Run60(G/A)':13s} | {'Run300(G/A)':13s}", flush=True)
print("-" * 116, flush=True)

t_wall0 = time.monotonic()
results = {}
fcsv = open(OUT_CSV, "a", newline="")
wcsv = csv.writer(fcsv)

with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    fut_map = {}
    for idx, tr, p in pending:
        fut_map[ex.submit(run_timed, GLASSMAX, p, 300.0)] = (idx, tr, p, "gm")
        fut_map[ex.submit(run_timed, APERTURE, p, 300.0)] = (idx, tr, p, "ap")

    for fut in as_completed(fut_map):
        idx, tr, p, who = fut_map[fut]
        results.setdefault(idx, {})[who] = fut.result()
        if "gm" in results[idx] and "ap" in results[idx]:
            gs, g60, g300, gt = results[idx]["gm"]
            as_, a60, a300, at = results[idx]["ap"]
            done_cnt += 1
            sg60, sa60 = score_pair(g60, a60)
            sg300, sa300 = score_pair(g300, a300)
            gm60_tot += sg60; ap60_tot += sa60
            gm300_tot += sg300; ap300_tot += sa300
            if tr == "unweighted":
                gm60_uw += sg60; ap60_uw += sa60; gm300_uw += sg300; ap300_uw += sa300
            else:
                gm60_w += sg60; ap60_w += sa60; gm300_w += sg300; ap300_w += sa300
            if "OPTIMUM" in gs or "UNSAT" in gs: opt_gm += 1
            if "OPTIMUM" in as_ or "UNSAT" in as_: opt_ap += 1
            if g300 is not None and (a300 is None or g300 < a300): w300_gm += 1
            elif a300 is not None and (g300 is None or a300 < g300): w300_ap += 1
            else: t300 += 1

            inst = os.path.basename(p)[:12]
            wcsv.writerow([idx, tr, inst, g60, a60, g300, a300, gs, as_, f"{gt:.1f}", f"{at:.1f}"])
            fcsv.flush()
            st_pair = f"{gs[0]}/{as_[0]}"
            print(f"{done_cnt:3d} | {tr[:4]:4s} | {inst:12s} | {str(g60 if g60 is not None else '-'):>10s} | {str(a60 if a60 is not None else '-'):>10s} | {str(g300 if g300 is not None else '-'):>10s} | {str(a300 if a300 is not None else '-'):>10s} | {st_pair:7s} | {gm60_tot:5.2f}/{ap60_tot:5.2f}   | {gm300_tot:5.2f}/{ap300_tot:5.2f}", flush=True)

fcsv.close()
wall_h = (time.monotonic() - t_wall0) / 3600.0
print("=" * 116)
print(f"MARATHON COMPLETE ({done_cnt} unseen MSE'26 instances, Resume Wall={wall_h:.2f}h, CSV={OUT_CSV})")
print(f"  [60s  OFFICIAL] Total: GlassMax v1.9 = {gm60_tot:.2f} | Aperture = {ap60_tot:.2f}  (UW: {gm60_uw:.2f} vs {ap60_uw:.2f} | W: {gm60_w:.2f} vs {ap60_w:.2f})")
print(f"  [300s OFFICIAL] Total: GlassMax v1.9 = {gm300_tot:.2f} | Aperture = {ap300_tot:.2f}  (UW: {gm300_uw:.2f} vs {ap300_uw:.2f} | W: {gm300_w:.2f} vs {ap300_w:.2f})")
print(f"  [300s HEAD-TO-HEAD] GlassMax wins={w300_gm}, Aperture wins={w300_ap}, Ties={t300} | Exact Proofs: GM={opt_gm}, AP={opt_ap}")
print("=" * 116, flush=True)
