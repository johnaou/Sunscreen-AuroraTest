"""Where is everything? One command for the whole project state.

    python status.py            # counts, sanity checks, obs coverage, fine-tune progress
    python status.py --quick    # skip the sanity checks (no obs join)

  * Slurm queue (if squeue is on the PATH)
  * forecasts per model: done / expected inits for val and test
  * SANITY per model on a sample of its val forecasts: NaN rows, mean speed
    against observed, direction MAE against the obs. A broken pipeline shows
    up here at once (the all-NaN Aurora hindcast of December 2026 would have
    shown "NaN 100%" on day one instead of as a strange number in a report).
  * observation files present / missing
  * fine-tune progress, from the newest logs/aurora-lora-*.out
"""
from __future__ import annotations

import argparse, glob, math, os, re, shutil, subprocess

import numpy as np

import bench
from build_obs import years_needed
from hindcast import init_schedule, out_path
from norcal import read_stations

SINGLE_FILE = ("climatology", "climatology_nearest", "persistence24")


def model_dirs(out_dir):
    return sorted(d for d in os.listdir(out_dir)
                  if os.path.isdir(os.path.join(out_dir, d)) and glob.glob(os.path.join(out_dir, d, "*", "*.csv.gz")))


def sanity(points, stations, obs_dir):
    """NaN share, mean forecast speed, and errors against the obs on these points."""
    n = len(points)
    nan = sum(1 for p in points if not (math.isfinite(p["speed_ms"]) and math.isfinite(p["dir_deg_from"])))
    fin = [p for p in points if math.isfinite(p["speed_ms"])]
    out = {"n": n, "nan": nan / n if n else float("nan"),
           "mean_fc": float(np.mean([p["speed_ms"] for p in fin])) if fin else float("nan")}
    pairs = bench.evaluate(fin, "val", stations, obs_dir)
    if pairs:
        m = bench.score.score(pairs)
        out.update(mean_obs=float(np.mean([p["obs_speed_ms"] for p in pairs])),
                   dir_mae=m["dir_mae"], vector_rmse=m["vector_rmse"], matched=len(pairs))
    return out


def fmt(x, f="{:.1f}"):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f.format(x)


def main():
    ap = argparse.ArgumentParser(description="Project status.")
    ap.add_argument("--out-dir", default="data/forecasts")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--quick", action="store_true", help="skip the sanity checks")
    ap.add_argument("--sample", type=int, default=12, help="val files per model for the sanity check")
    args = ap.parse_args()
    stations = read_stations(args.stations)

    if shutil.which("squeue"):
        print("== queue")
        print(subprocess.run(["squeue", "--me"], capture_output=True, text=True).stdout.rstrip())

    print("\n== forecasts (inits done / expected)")
    sched = {s: init_schedule(s) for s in ("val", "test")}
    models = model_dirs(args.out_dir) if os.path.isdir(args.out_dir) else []
    for m in models:
        done = {s: sum(os.path.exists(out_path(args.out_dir, t, m)) for t in ts) for s, ts in sched.items()}
        print(f"  {m:16s} val {done['val']:4d}/{len(sched['val'])}   test {done['test']:4d}/{len(sched['test'])}")
    for m in SINGLE_FILE:
        p = os.path.join(args.out_dir, f"{m}.csv.gz")
        print(f"  {m:16s} {'present' if os.path.exists(p) else 'MISSING'}")
    for p in sorted(glob.glob(os.path.join(args.out_dir, "*_mos.csv.gz"))):
        print(f"  {os.path.basename(p)[:-7]:16s} present")

    obs_ok = os.path.isdir(args.obs_dir) and glob.glob(os.path.join(args.obs_dir, "*.csv"))
    if not args.quick and obs_ok:
        print(f"\n== sanity (sample of {args.sample} val inits per model, leads 12-36 h)")
        print(f"  {'model':16s} {'rows':>7s} {'NaN':>6s} {'mean fc':>8s} {'mean obs':>9s} {'dir MAE':>8s} {'vec RMSE':>9s}")
        for m in models:
            files = [out_path(args.out_dir, t, m) for t in sched["val"]]
            files = [f for f in files if os.path.exists(f)]
            if not files:
                continue
            pick = [files[i] for i in np.linspace(0, len(files) - 1, min(args.sample, len(files))).astype(int)]
            r = sanity([p for f in pick for p in bench.read_points(f)], stations, args.obs_dir)
            flag = "   <-- BROKEN?" if r["nan"] > 0.01 or (r.get("dir_mae") or 0) > 80 else ""
            print(f"  {m:16s} {r['n']:7d} {r['nan']:6.1%} {fmt(r['mean_fc']):>8s} {fmt(r.get('mean_obs')):>9s} "
                  f"{fmt(r.get('dir_mae')):>8s} {fmt(r.get('vector_rmse'), '{:.2f}'):>9s}{flag}")

    print("\n== observations")
    want = [(s["station"], y) for s in stations for y in years_needed()]
    missing = [(sid, y) for sid, y in want if not os.path.exists(os.path.join(args.obs_dir, f"{sid}_{y}.csv"))]
    print(f"  {len(want) - len(missing)}/{len(want)} station-years present")
    if missing:
        print("  missing: " + ", ".join(f"{sid} {y}" for sid, y in missing))

    logs = sorted(glob.glob("logs/aurora-lora-*.out"), key=os.path.getmtime)
    if logs:
        text = open(logs[-1]).read()
        print(f"\n== fine-tune ({logs[-1]})")
        # Val-loss history with the best SO FAR (including that line). A
        # continuation job's log starts with "resumed at ..., best val B".
        best, hist = float("inf"), []
        for m in re.finditer(r"^resumed at step (\d+).*best val ([\d.]+)|"
                             r"^step (\d+)(?: \(released model\))?:? val loss ([\d.]+)", text, re.M):
            if m.group(1):
                best = min(best, float(m.group(2)))
                hist.append(f"resumed at step {m.group(1)}: best val loss so far {best:.3f}")
                continue
            step, v = int(m.group(3)), float(m.group(4))
            tag = "  <- new best" if v < best and step > 0 else ""
            best = min(best, v)
            hist.append(f"step {step}: val loss {v:.3f}  (best so far {best:.3f}){tag}"
                        + ("  [released model]" if step == 0 else ""))
        for line in hist[-5:]:
            print("  " + line)
        steps = re.findall(r"^step +(\d+) +train +([\d.na]+) +([\d.]+) s(.*)$", text, re.M)
        if steps:
            s, tr, sec, rest = steps[-1]
            print(f"  last step {s}: train loss {tr}, {sec} s/step{rest}")
        err = re.findall(r"^\w*Error.*$", text, re.M)
        if err:
            print("  ERROR: " + err[-1])


if __name__ == "__main__":
    main()
