"""Report checker -- run:  .venv/bin/python checks/check_09_report.py

  * paired_diff: identical models differ by exactly 0; a model that is better
    on every day has its whole interval below 0; the sign convention holds
  * paired_diff is tighter than comparing two independent intervals when the
    models share day-to-day weather noise (the reason it exists)
  * skill: 0 for the reference itself, 1 for perfect, negative when worse
  * colours follow the model, not its rank or which others are present
  * build() writes the README, CSV and three figures
"""
import sys, os, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import bench, report

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc
rng = np.random.default_rng(3)


def pair(day, hour, fs, fd, os_, od, station="AAA", role="train", lead=24.0):
    t = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day, hours=hour)
    return {"valid_time_utc": t.isoformat(), "obs_time_utc": t.isoformat(), "dt_minutes": 0.0,
            "lead_hours": lead, "fcst_speed_ms": fs, "fcst_dir_deg_from": fd,
            "obs_speed_ms": os_, "obs_dir_deg_from": od, "obs_height_m": 10.0,
            "station": station, "role": role, "season": "DJF", "day": t.date().isoformat()}


# Observations with large day-to-day swings; model B = obs + big error on
# windy days; model A = B with every speed error shrunk by 3 % (a small, real gain).
obs = []
for d in range(60):
    storm = rng.uniform(0, 6)
    for h in range(0, 24, 3):
        obs.append((d, h, 3.0 + storm, rng.uniform(0, 360)))
B = [pair(d, h, s + 1.5 * (1 + s / 3), (dd + 25) % 360, s, dd) for d, h, s, dd in obs]
A = [pair(d, h, s + 1.455 * (1 + s / 3), (dd + 20) % 360, s, dd) for d, h, s, dd in obs]

print("\npaired_diff -- the significance test")
same = report.paired_diff(B, B)
check("identical models: diff and CI exactly 0", same and same[0] == 0 and same[1] == 0 and same[2] == 0, f"{same}")
d = report.paired_diff(A, B)
check("better on every day: whole CI below 0", d and d[2] < 0, f"{d}")
d2 = report.paired_diff(B, A)
check("sign flips when swapped", d2 and np.isclose(d2[0], -d[0]) and d2[1] > 0, f"{d2}")
dd = report.paired_diff(A, B, "dir_mae")
check("direction MAE diff = -5 deg (25 -> 20)", dd and np.isclose(dd[0], -5.0, atol=1e-6), f"{dd}")
sa, sb = bench.summarize(A), bench.summarize(B)
overlap = sa["vector_rmse_ci"][1] > sb["vector_rmse_ci"][0]
check("separate CIs overlap, yet the paired test is decisive",
      overlap and d[2] < 0, f"A {sa['vector_rmse_ci']} B {sb['vector_rmse_ci']} paired {d}")
check("empty side -> None", report.paired_diff([], B) is None)

print("\nskill")
check("reference vs itself = 0", report.skill(2.0, 2.0) == 0.0)
check("perfect = 1", report.skill(0.0, 2.0) == 1.0)
check("worse is negative", report.skill(3.0, 2.0) < 0)
check("missing -> None", report.skill(None, 2.0) is None and report.skill(1.0, None) is None)

print("\ncolours follow the model")
s1 = report.model_styles(["climatology", "hrrr", "gfs", "aurora15"])
s2 = report.model_styles(["aurora15", "climatology"])
check("aurora15 same colour with or without HRRR/GFS", s1["aurora15"] == s2["aurora15"])
check("baselines grey, forecast models coloured",
      s1["climatology"][0] == "#4d4d4d" and s1["hrrr"][0] in report.PALETTE)
s3 = report.model_styles(["hrrr", "newmodel_x", "climatology"])
check("unknown model gets a free palette slot, distinct from known ones",
      s3["newmodel_x"][0] in report.PALETTE and s3["newmodel_x"][0] != s3["hrrr"][0])
check("baselines ordered first", report.ordered(["gfs", "climatology", "hrrr"])[0] == "climatology")
s4 = report.model_styles(["aurora15", "aurora15_mos", "hrrr", "hrrr_mos", "climatology"])
check("MOS variant shares its model's colour, dashed",
      s4["aurora15_mos"] == (s4["aurora15"][0], "--") and s4["hrrr_mos"][0] == s4["hrrr"][0])
check("variant listed right after its model",
      report.ordered(["aurora15_mos", "hrrr", "aurora15", "climatology"]) == ["climatology", "hrrr", "aurora15", "aurora15_mos"])
full = report.MODEL_ORDER + [m + "_mos" for m in report.MODEL_ORDER]
s5 = report.model_styles(full)
check("all 8 known models + their MOS variants: 8 distinct colours",
      len({s5[m][0] for m in report.MODEL_ORDER}) == 8)

print("\nbuild -- files written")
stations = [{"station": "AAA", "lat": 38.5, "lon": -122.8, "role": "train"},
            {"station": "STS", "lat": 38.51, "lon": -122.81, "role": "train"},
            {"station": "HHH", "lat": 39.0, "lon": -121.0, "role": "heldout"}]
def recast(pairs, model_lead=True):
    out = []
    for st, role in (("AAA", "train"), ("STS", "train"), ("HHH", "heldout")):
        for p in pairs[:200]:
            out.append({**p, "station": st, "role": role, "lead_hours": p["lead_hours"] if model_lead else None})
    return out
pbm = {"climatology": recast(B, False), "hrrr": recast(A)}
with tempfile.TemporaryDirectory() as tmp:
    path = report.build(pbm, stations, "val", "climatology", tmp, 200)
    files = sorted(os.listdir(tmp))
    check("README, CSV and 3 figures", files == ["README.md", "fig_lead.png", "fig_season.png",
                                                  "fig_stations.png", "leaderboard.csv"], f"{files}")
    text = open(path).read()
    check("README marks hrrr better (✔)", "✔" in text, text[:600])

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
