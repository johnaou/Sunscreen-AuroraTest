"""Conformal intervals checker -- run:  .venv/bin/python checks/check_12_conformal.py

  * conformal_quantile: the order statistic of each rule, inf when n is too small
  * the guarantees, by simulation on exchangeable data: split covers >= 1 - alpha
    on average (and not much more); DKW fails (coverage < 1 - alpha) in at most
    delta of calibration sets
  * cells: a training station uses its own errors, a held-out one the pool;
    seasonal cells; small cells fall back to the pool
  * a season shift breaks the all-year interval and per-season cells repair it
  * interval score by hand; lower bound clipped at 0 m/s
  * build() writes the table, CSV and figure and links them from README.md once
"""
import sys, os, tempfile, math
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import conformal as C
import score

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc
rng = np.random.default_rng(12)
H = score.FORECAST_HEIGHT_M  # observation at the forecast height: no log-law adjustment
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def make_pairs(n, year, station="AAA", role="train", err_sd=None, fcst=None, start_day=0):
    """n hourly pairs; obs = forecast + noise (noise sd may depend on the month)."""
    out = []
    for i in range(n):
        t = datetime(year, 1, 1, tzinfo=UTC) + timedelta(hours=7 * i + 24 * start_day)
        f = 5.0 if fcst is None else fcst
        sd = err_sd(t.month) if callable(err_sd) else (err_sd or 1.0)
        o = max(0.0, f + rng.normal(0, sd))
        out.append({"valid_time_utc": t.isoformat(), "lead_hours": 24.0, "fcst_speed_ms": f,
                    "fcst_dir_deg_from": 270.0, "obs_speed_ms": o, "obs_dir_deg_from": 270.0,
                    "obs_height_m": H, "station": station, "role": role,
                    "season": SEASON[t.month], "day": t.date().isoformat()})
    return out


# ----------------------------------------------------------- the quantile ---
print("\nconformal_quantile -- order statistics")
s = np.arange(1, 10)  # 1..9
check("split, n=9, alpha=0.1: k = ceil(10 x 0.9) = 9 -> the maximum", C.conformal_quantile(s, 0.1) == 9)
check("split, n=8: k = 9 > n -> inf (too few to promise 90 %)", math.isinf(C.conformal_quantile(s[:8], 0.1)))
big = rng.permutation(np.arange(1, 1001))
check("split, n=1000: the 901st smallest", C.conformal_quantile(big, 0.1) == 901)
eps = math.sqrt(math.log(2 / 0.05) / 2000)
check("dkw, n=1000: k = ceil(1000 (0.9 + eps))", C.conformal_quantile(big, 0.1, "dkw", 0.05) == math.ceil(1000 * (0.9 + eps)))
check("dkw is never below split", all(C.conformal_quantile(x, 0.1, "dkw") >= C.conformal_quantile(x, 0.1)
                                      for x in [rng.exponential(size=n) for n in (50, 200, 2000)]))
check("empty -> inf", math.isinf(C.conformal_quantile([], 0.1)))
try:
    C.conformal_quantile(s, 0.1, "nope"); check("unknown rule raises", False)
except ValueError:
    check("unknown rule raises", True)


# ---------------------------------------------------------- the guarantees ---
print("\nguarantees -- simulation on exchangeable data")
n_cal, trials = 300, 2000
cov_split, cov_dkw = [], []
for _ in range(trials):
    cal = np.abs(rng.standard_t(4, n_cal))
    q1, q2 = C.conformal_quantile(cal, 0.1), C.conformal_quantile(cal, 0.1, "dkw", 0.05)
    # exact conditional coverage of |t4| <= q, from a large test sample
    test = np.abs(rng.standard_t(4, 20000))
    cov_split.append((test <= q1).mean()); cov_dkw.append((test <= q2).mean())
m = float(np.mean(cov_split))
check(f"split: mean coverage >= 90 % and < 90 % + 1/(n+1) + noise ({100 * m:.2f} %)",
      0.9 - 0.002 <= m <= 0.9 + 1 / (n_cal + 1) + 0.003, f"{m}")
fail = float(np.mean(np.array(cov_dkw) < 0.9))
check(f"dkw: coverage < 90 % in at most delta = 5 % of calibration sets ({100 * fail:.2f} %)", fail <= 0.05, f"{fail}")
check("split alone misses 90 % in many calibration sets (why DKW exists)", float(np.mean(np.array(cov_split) < 0.9)) > 0.2)


# ------------------------------------------------------------------ cells ---
print("\nfit / apply -- cells")
cal = (make_pairs(800, 2025, "AAA", err_sd=0.5) + make_pairs(800, 2025, "BBB", err_sd=3.0)
       + make_pairs(800, 2025, "HHH", role="heldout", err_sd=50.0))  # held-out: must never calibrate
qs = C.fit(cal, 0.1, "split", by_season=False)
check("each training station its own threshold (calm AAA < gusty BBB)", qs[("AAA",)] < qs[("BBB",)])
check("held-out station has no cell of its own", ("HHH",) not in qs)
check("pooled threshold between the two, from training stations only",
      qs[("AAA",)] < qs[("__pooled__",)] < qs[("BBB",)] and qs[("__pooled__",)] < 10)
test = make_pairs(5, 2026, "HHH", role="heldout")
lo, hi, _ = C.apply(test, qs, by_season=False)
check("held-out station gets the pooled threshold", np.allclose(hi - 5.0, qs[("__pooled__",)]))
qs_s = C.fit(cal, 0.1, "split", by_season=True)
check("seasonal cells per station", ("AAA", "DJF") in qs_s and ("AAA", "JJA") in qs_s and ("__pooled__", "MAM") in qs_s)
small = make_pairs(800, 2025, "AAA") + make_pairs(30, 2025, "SSS", err_sd=9.0)
qs_small = C.fit(small, 0.1, "split", by_season=False)
check(f"a station with < {C.MIN_CAL} calibration cases has no cell", ("SSS",) not in qs_small)
lo, hi, _ = C.apply(make_pairs(3, 2026, "SSS"), qs_small, by_season=False)
check("... and falls back to the pooled threshold", np.allclose(hi - 5.0, qs_small[("__pooled__",)]))
lo, _, _ = C.apply(make_pairs(3, 2026, "AAA", fcst=0.2, err_sd=3.0), C.fit(cal, 0.1, by_season=False), by_season=False)
check("lower bound clipped at 0 m/s", np.all(lo == 0))


# ----------------------------------------------------------- season shift ---
print("\nseason shift -- the exchangeability check")
winter_gusty = lambda month: 3.0 if SEASON[month] == "DJF" else 0.7
cal = make_pairs(1250, 2025, "AAA", err_sd=winter_gusty)   # ~1 year of 7-hourly pairs
tst = make_pairs(1250, 2026, "AAA", err_sd=winter_gusty)
rows = C.evaluate(cal, tst, 0.1)
get = lambda meth, s: next(r for r in rows if r["method"] == meth and r["stations"] == "train" and r["season"] == s)
yr, ss = "station", "station × season"
check(f"all-year threshold under-covers the gusty season (DJF {100 * get(yr, 'DJF')['coverage']:.0f} %)",
      get(yr, "DJF")["coverage"] < 0.8)
check(f"... and over-covers the calm ones (JJA {100 * get(yr, 'JJA')['coverage']:.0f} %)", get(yr, "JJA")["coverage"] > 0.97)
check("per-season thresholds restore ~90 % in every season",
      all(0.84 <= get(ss, s)["coverage"] <= 0.96 for s in ("DJF", "MAM", "JJA", "SON")),
      f"{[round(get(ss, s)['coverage'], 3) for s in ('DJF', 'MAM', 'JJA', 'SON')]}")
check("... with narrower intervals in the calm season", get(ss, "JJA")["mean_width"] < get(yr, "JJA")["mean_width"])
r = get(ss, "all")
check("coverage CI brackets the estimate", r["coverage_ci"][0] <= r["coverage"] <= r["coverage_ci"][1])
check("STS row present only if STS is in the data", not any(r["stations"] == C.REFERENCE_STATION for r in rows))


# --------------------------------------------------------- interval score ---
print("\ninterval_score -- by hand")
isc = C.interval_score(np.array([2.0, 2.0, 2.0]), np.array([6.0, 6.0, 6.0]), np.array([4.0, 7.0, 1.5]), 0.1)
check("inside: width 4; above by 1: 4 + 20; below by 0.5: 4 + 10", np.allclose(isc, [4, 24, 14]), f"{isc}")


# ------------------------------------------------------------------ build ---
print("\nbuild -- files")
out = tempfile.mkdtemp()
with open(os.path.join(out, "README.md"), "w") as f:
    f.write("# report\n")
cal_by = {"aurora15": make_pairs(900, 2025, "AAA", err_sd=1.0) + make_pairs(900, 2025, "HHH", "heldout"),
          "climatology": make_pairs(900, 2025, "AAA", err_sd=2.0) + make_pairs(900, 2025, "HHH", "heldout", err_sd=2.0)}
test_by = {"aurora15": make_pairs(900, 2026, "AAA", err_sd=1.0) + make_pairs(900, 2026, "HHH", "heldout"),
           "climatology": make_pairs(900, 2026, "AAA", err_sd=2.0) + make_pairs(900, 2026, "HHH", "heldout", err_sd=2.0)}
p = C.build(cal_by, test_by, "val", "test", out, n_shared=1800)
C.build(cal_by, test_by, "val", "test", out)
files = sorted(os.listdir(out))
check("conformal.md, conformal.csv, fig_conformal.png written", {"conformal.md", "conformal.csv", "fig_conformal.png"} <= set(files), f"{files}")
md = open(p).read()
check("table has both models and all three methods", "aurora15" in md and "climatology" in md and "DKW" in md)
check("README links the page exactly once, after two builds", open(os.path.join(out, "README.md")).read().count("conformal.md") == 1)
import csv
rows = list(csv.DictReader(open(os.path.join(out, "conformal.csv"))))
au = next(r for r in rows if r["model"] == "aurora15" and r["method"] == "station × season" and r["stations"] == "train" and r["season"] == "all")
cl = next(r for r in rows if r["model"] == "climatology" and r["method"] == "station × season" and r["stations"] == "train" and r["season"] == "all")
check("the sharper model gets the narrower interval and better score",
      float(au["mean_width"]) < float(cl["mean_width"]) and float(au["interval_score"]) < float(cl["interval_score"]))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
