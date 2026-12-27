# Project Plan — NorCal Wind Forecasting with Fine-Tuned AI Weather Models

*Version 2 · 2026-12-17. Replaces the Aurora-only plan, kept as
`PROJECT_PLAN_v1_aurora_finetune.md`. `PROJECT_PLAN.pdf` is the v1 plan and is stale.*

---

## 1. Goal

Find the best **day-ahead (12–36 h) 10 m wind speed and direction forecast** for
Northern California deployment sites (Alexander Valley / Healdsburg first).

The project has two parts:

| Part | Question | Status |
|---|---|---|
| **A** | Which of **at least 5 open AI weather models**, once fine-tuned on NorCal winds, forecasts best? How much does fine-tuning add? | **Current** |
| **B** | Can Ai2's **Vernier** terrain downscaler run on a fine-tuned **Aurora** forecast instead of HRRR? | After A |

## 2. What we already know (v1 results)

- **The coarse grid's error at STS is representativeness, not forecast skill.** In
  summer, the Petaluma Gap sea breeze is too small for a 0.25° grid. Raw
  direction MAE is 81° against 26° for hour-of-day climatology. In winter the
  grid is clearly skillful (38° vs 77°). Judging any model on July alone would be
  the worst case.
- Untuned Aurora 0.25° on the 7/13 benchmark: direction MAE 50° vs climatology
  26°. The ERA5 analysis shows the same error, which confirms it's
  representativeness.
- **Practical:** Aurora can't run on Apple MPS (needs float64), so use CPU or a
  GPU. The v1.5 weights are on `ikwessel/aurora-1.5`.

This is why the plan stresses **many stations, both seasons, and
downscaling-capable models**, not one site in July.

---

## 3. The shared benchmark

Every model trains and scores against the same definition. It lives in
[`norcal.py`](norcal.py); change it and every earlier result needs re-running.

| Item | Definition |
|---|---|
| **Domain** | 36.5–42.0 °N, 124.5–119.5 °W |
| **Stations** | 66 IEM `CA_ASOS` stations with records since 2021 → `norcal_stations.csv` |
| **Spatial holdout** | 10 stations, fixed by hash, never trained on: BAN CEC E16 FCH FOT O22 O86 PVF SMF WVI |
| **Reference site** | STS (training station, reported on its own line) |
| **Time splits** | train 2022–2024 · val 2025 · test 2026 (Jan–Nov) |
| **Lead window** | 12–36 h |
| **Truth** | ASOS 10 m wind, `obs.py` drop rules (no calm/variable/missing) |
| **Metrics** | `score.py` Healdsburg protocol: circular direction MAE / median / bias (obs ≥ 1 m/s), speed MAE / bias, vector RMSE |
| **Breakdown** | station role (train / held-out) × season × lead, with bootstrap CIs |

Spatial holdout matters because deployment sites usually have no station. The
held-out score is the closest proxy for "how good is it where we deploy".

---

## 4. Part A — Multi-model fine-tuning

### 4.1 Models

**Global models**, compared directly with each other:

| # | Model | Framework | Initial conditions | Fine-tune method | Licence *(verify)* |
|---|---|---|---|---|---|
| 1 | **Aurora 1.5** (Microsoft) | PyTorch | ERA5 (pipeline exists) | LoRA (built in) | MIT code; check weights |
| 2 | **AIFS Single** (ECMWF) | anemoi-training | ERA5 via anemoi-datasets | From checkpoint; LoRA or extra decoder head | CC-BY-4.0 |
| 3 | **WeatherNext 2-mini** (Google DeepMind) | JAX | ERA5 / HRES | Partial fine-tune of processor | Reported Apache-2.0 / CC-BY-4.0 |

**Regional / downscaling models**, a separate group because their inputs differ:

| # | Model | Framework | Inputs | Fine-tune method | Licence *(verify)* |
|---|---|---|---|---|---|
| 4 | **StormCast** (NVIDIA Earth-2) | PhysicsNeMo | HRRR + ERA5 | Fine-tune on a NorCal HRRR subdomain | NVIDIA Open Model License |
| 5 | **Prithvi WxC** (IBM / NASA) | PyTorch | MERRA-2 | IBM wind-downscaling recipe | Check HF card |
| 6 | *Vernier (Ai2), optional* | PyTorch | HRRR | `vernier.train … init_weights` | OlmoEarth, research use only |

**Runners-up** if a model fails its gate: FourCastNet 3 / Earth-2 Atlas, GraphCast.

### 4.2 Protocol (identical for every model)

1. **Untuned baseline:** run the released checkpoint over val and test.
   Interpolate 10u/10v bilinearly to stations, then score.
2. **Calibration floor:** fit a per-station ridge correction (u, v, hour-of-day)
   to the untuned output. A fine-tune that can't beat this isn't worth the GPU time.
3. **Fine-tune:** vector (u, v) MSE loss at **training stations only**, leads
   12–36 h, train years; early-stop on val. Start with LoRA or a frozen backbone:
   56 stations is a sparse signal and full fine-tunes overfit.
4. **Test on 2026**, at training stations (generalization in time) and held-out
   stations (generalization in space).
5. **Log** every run: model, checkpoint, config, seed, data window, GPU-hours.

### 4.3 Sequence

| Step | Work | Gate / deliverable |
|---|---|---|
| A0 | Benchmark, station list, obs archive | ✅ `norcal.py`, `build_obs.py` |
| A1 | Multi-station scoring + baselines: climatology, persistence, HRRR, GFS | ✅ `bench.py`, `baselines.py`; `nwp_baseline.py` built and tested, full download pending (~30 GB per split; run on FarmShare CPU) |
| A2 | **Aurora 1.5** end-to-end (untuned → calibration → LoRA) | Hindcast, MOS and LoRA fine-tune code built and tested locally (`hindcast.py`, `calibrate.py`, `finetune_aurora.py`); next: FarmShare smoke test |
| A3 | **AIFS**, then **WeatherNext 2-mini** | Global-model comparison |
| A4 | **StormCast**, then **Prithvi WxC** | Regional-model comparison |
| A5 | *(optional)* Vernier fine-tune | Downscaler reference |
| A6 | Results report | Ranking with CIs; fine-tune gain vs calibration floor |

**Per-model gate:** if the untuned model can't be run and scored within a set
effort budget (licence, data access, memory), swap in a runner-up rather than stall.

### 4.4 Compute and data

- **GPU required** for every fine-tune. Default: **Stanford FarmShare** `gpu`
  partition (`oat` nodes, 4× NVIDIA L40S 48 GB each; the same GPU as EC2 G6e, which
  is the fallback). Aurora LoRA, Prithvi and StormCast should fit on one card. AIFS
  and WeatherNext may need 2–4 cards on one node. Size each one before launching.
- **FarmShare storage layout** (no extra storage needed for now):
  - **Home** (50 GB, backed up): code, venv, obs, point forecasts, results, and
    final fine-tuned weights.
  - **Scratch** `/scratch/users/$USER` (5 TB, max 1M files, purged after 90 days
    unmodified): ERA5 / HRRR / MERRA-2 inputs, model weights, training checkpoints.
    Never touch files to dodge the purge; inputs are re-downloadable by design.
  - **Node `/tmp`** (fast flash, wiped per job): stage training inputs at job start.
  - Copy anything worth keeping from scratch to home when a run ends. Keep files
    large (one per day) to stay far under the 1M-file limit.
- **FarmShare rules:** coursework and unsponsored research only (this is a personal
  project, so it's allowed). Training scripts must checkpoint and resume, because
  job time limits apply. Check the `gpu` QOS limits on the cluster
  (`sacctmgr show qos gpu`).
- **Hindcast inputs** are the main data cost: ERA5 (CDS, account exists), HRRR
  (AWS open data, free), MERRA-2 (NASA Earthdata login), for 2022–2026 over the
  domain.

---

## 5. Part B — Aurora → Vernier

Vernier (Ai2, released 2026-12-07) downscales 3 km HRRR to 100 m 10 m-wind maps.
It learns a correction to a physics-based terrain prior from station data, and
reports 59 % lower wind MAE than HRRR. It only accepts HRRR input. Aurora 1.5
outputs every field it needs (`10u/10v`, `2t`, `tcc`, `skt`, `swvl1`, pressure;
check whether `2d` and `sp` are direct outputs).

**Hypotheses**
- **H1:** zero-shot Aurora→Vernier beats raw Aurora, most clearly in summer.
- **H2:** it trails HRRR→Vernier at ≤ 48 h, because the input is out of distribution.
- **H3:** fine-tuning Vernier on Aurora inputs closes at least half of that gap.
- **H4:** beyond 48 h, where HRRR stops, Aurora→Vernier beats all alternatives.

**Comparison arms:** climatology · climatology + ridge · raw Aurora · raw HRRR ·
HRRR→Vernier · ERA5→Vernier (input-resolution ceiling) · Aurora→Vernier
zero-shot · Aurora→Vernier fine-tuned. Part A's fine-tuned Aurora can also be the input.

**Go/no-go: GO** (see `docs/part_b_vernier.md`). Vernier's inference takes
`--hrrr STORE`, a forecast store with a documented layout, so the HRRR ingest is
separable. Aurora 1.5 predicts all eight inputs (`2t 2d 10u 10v tcc skt sp
swvl1`). Soil moisture needs a mapping (HRRR's is moisture *availability*, not
volumetric), and `sp`/`2t` need a terrain-height correction to HRRR's 3 km terrain.

**Fairness:** the released checkpoints were trained on all stations, 2017-2025,
METAR airports included. So our 2025 val year and our held-out stations are not
unseen by Vernier. **The 2026 test year is the headline.**

**Cost:** 394 GB static download (terrain + embeddings) to FarmShare scratch;
inference about 6 H100-hours per arm per year with subsampled inits and leads.

**Steps:** reproduce HRRR→Vernier at our stations on 2026 → `adapter.py` (regrid
to the HRRR Lambert grid, rotate winds, units, soil-moisture map, terrain
correction; verify by passing HRRR itself through the adapter, then ERA5) →
Aurora→Vernier zero-shot → evaluation matrix via `report.py` → diagnose the gap
(swap one input field at a time) → fine-tune (input adapter → encoder → full).

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| Sub-grid terrain flow caps global-model skill | Regional/downscaling group; Part B |
| Overfitting ~56 stations | LoRA / frozen backbone, val early-stop, spatial holdout |
| Licences (Vernier: OlmoEarth Artifact License, no military/extractive use, cite Ai2; WeatherNext and Prithvi unverified) | Personal, non-commercial research, so research licences are fine. Record each model's licence; recheck if the project ever goes commercial |
| Station leakage into pretrained models (Vernier trained on all stations 2017-2025) | Report held-out stations and the 2026 test year as the headline |
| GPU cost of 5+ fine-tunes | Size each model first; calibration floor decides if a fine-tune is worth it |
| Small samples, seasonal skew | Full-year test, seasonal breakdown, bootstrap CIs |

## 7. Open questions

- GPU budget: one G6e, or larger or multiple instances?
- When do deployments happen? This sets how much summer vs winter scores weigh.
- Healdsburg mast data: available as a time series for scoring?

## 8. Code map

| File | Role |
|---|---|
| `norcal.py` | Benchmark definition: domain, splits, station roles |
| `build_obs.py` | Download all station-years → `data/obs/` |
| `obs.py` | ASOS fetch / parse / canonical CSV |
| `wind.py` | u/v ↔ speed/direction |
| `score.py` | Healdsburg metrics (the scoring core) |
| `bench.py` | Benchmark scorer: point-forecast format, split/lead filters, common sample, groups, day-block bootstrap CIs |
| `baselines.py` | Climatology (month × hour, train years) and 24 h persistence |
| `era5.py`, `forecast.py` | ERA5 inputs and the Aurora rollout |
| `era5_v1p5.py` | ERA5 → Aurora 1.5 batch; ARCO-ERA5 (final ERA5 to 2026-09-30, ERA5T to 2026-12-12) or CDS |
| `points.py` | Grid → station bilinear interpolation |
| `hindcast.py` | Aurora 1.5 hindcasts → point forecasts; one file per init, resumable, shardable |
| `calibrate.py` | Calibration floor: per-station ridge MOS (pooled + borrowed climatology at held-out stations) |
| `e2s_hindcast.py` | Models 3–5 for the reduced (5-model, 5 Jan 2027) scope: SFNO (weights Apache-2.0), Pangu6 and FuXi via Earth2Studio 1.0.0 on ERA5 0.25°. Our own ARCO reader feeds an in-memory Earth2Studio data source; FuXi's `r` (IFS mixed-phase saturation) and `tp06` are derived. Pangu/FuXi weights come from an Earth2Studio maintainer's Hugging Face mirror; their original releases are, as far as known, research/non-commercial only (not verified). GraphCast left out (JAX stack) |
| `aifs_hindcast.py` | AIFS Single 1.1 hindcasts: ERA5 → N320 (earthkit-regrid), 6-hourly to 36 h, Delaunay interpolation to stations; separate `.venv-aifs` (anemoi-inference 0.6.3, flash-attn). 2.0 not used: 6 of its wave inputs are not in ERA5 |
| `nwp_baseline.py` | HRRR / GFS operational baselines (dynamical.org Zarr; HRRR grid-relative winds rotated ~15° to earth-relative) |
| `status.py` | Project state + per-model sanity check (catches broken pipelines early) |
| `report.py` | Leaderboard + figures: MSE skill vs climatology, paired day-block bootstrap Δ (✔/✘), season / lead / per-station map |
| `finetune_aurora.py` | Aurora 1.5 LoRA fine-tune: station-MSE loss on (u, v), push-forward through 6 h steps, val-year early stop (`best.pt`), resumable |
| `slurm/` | `smoke.sbatch`, `hindcast.sbatch` (8-shard array, ≤ 4 GPUs at once), `finetune.sbatch` (1 GPU, re-submit to resume), `nwp.sbatch` (CPU partition) |
| `checks/` | Tests for each module |
