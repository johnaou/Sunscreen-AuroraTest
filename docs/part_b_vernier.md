# Part B groundwork: feeding Aurora into Vernier

*Written 2026-12-19 from the Vernier paper (arXiv 2611.39922v1), the Hugging Face
model card (`allenai/vernier`) and the code (`github.com/allenai/Vernier`, commit
`c1999f5`, 2026-12-06). Nothing here has been run yet.*

## Verdict: GO

The plan's go/no-go was whether Vernier's HRRR ingest can be separated from the
model. It can, and the authors support it: Searchlight, the inference command,
takes `--hrrr STORE`, an existing forecast store, instead of downloading HRRR.
The store layout is fully specified (below). An Aurora adapter only has to write
Aurora's forecast in that layout; the model code stays untouched.

## What Vernier is

- Downscales and bias-corrects a 3 km HRRR forecast to **100 m** 10 m wind, 2 m
  temperature and 2 m dew point, **one forecast hour at a time**, leads 1-48 h.
- Output = **physics prior + learned residual**. The prior interpolates HRRR
  wind bicubically to 100 m and makes it mass-consistent over terrain (a PyTorch
  WindNinja-style solve), with stability terms that read HRRR skin temperature
  and cloud cover. Constants were fitted once on training stations, then frozen.
- Network: 129 M parameters (Det); Prob is fine-tuned from Det (142 M) and gives
  an ensemble. Input context: valid time, **lead time** (via AdaLN) and location.
- Released checkpoints (6.6 GB): `vernier-det-ops`, `vernier-prob-hrrr-ops`,
  `vernier-prob-global-ops`, and `-tau35` variants of each. "global" is a noise
  type, **not** a global domain: there is no global model.
- Reported wind-speed MAE, Jan-Sep 2026, operational models: HRRR 1.91 m/s,
  WeatherNext 3 1.32, **Vernier-Det 0.73**, Vernier-Prob 0.67. Direction barely
  improves (HRRR 37.0°, Det 33.5° on the spatio-temporal test). Strong winds
  (> 8 m/s) are underestimated by 2.5-3.3 m/s.

## The input contract (`--hrrr STORE`)

From `docs/searchlight.md` and `vernier/inference/hrrr_fetch.py`:

- Dimensions `init_time`, `lead_hour`, `y`, `x`, on the **HRRR Lambert grid**
  (3 km, projected metres), plus 2-D `latitude` and `longitude`.
- Attribute `grib_grid_attrs` describing the Lambert grid; with
  `GRIB_uvRelativeToGrid: 1` the loader rotates the winds itself.
- Eight variables, in these units:

| Vernier | HRRR GRIB | Units | Aurora 1.5 output | Conversion |
|---|---|---|---|---|
| `t2m` | TMP 2 m | K | `2t` | none |
| `td` | DPT 2 m | K | `2d` | none |
| `u10`, `v10` | UGRD/VGRD 10 m | m/s, grid-relative | `10u`, `10v` (earth-relative) | rotate to the grid (the inverse of `nwp_baseline.grid_to_earth`), or store earth-relative with `uvRelativeToGrid: 0` |
| `cloud_cover` | TCDC entire atmosphere | % | `tcc` (0-1) | × 100 |
| `skin_t` | TMP surface | K | `skt` | none |
| `sp` | PRES surface | Pa | `sp` | none, but see terrain below |
| `soil_moisture` | **MSTAV** 0 m (moisture availability) | % | `swvl1` (m³/m³) | **not the same quantity**: see below |

**Aurora 1.5 predicts all eight directly.** Three need care:

1. **Soil moisture.** HRRR's MSTAV is *moisture availability* (0-100 %,
   relative to the soil's limits), not volumetric water. Map `swvl1` with
   (swvl1 − wilting point) / (field capacity − wilting point) × 100, using ERA5
   soil type (`slt`, already in Aurora's static fields). Better: fit a per-pixel
   linear map from ERA5 `swvl1` to HRRR MSTAV over 2022-24 and check the
   residual. Vernier normalises it with mean 41 %, scale 36 %, so a units
   mistake would be a 1-2 σ shift.
2. **Surface pressure and 2 m temperature over terrain.** ERA5's 0.25° terrain
   is far smoother than HRRR's 3 km terrain, so in the mountains Aurora's `sp`
   and `2t` refer to the wrong height. Correct them to HRRR's terrain height
   (hypsometric equation for `sp`, a standard lapse rate for `2t` and `2d`)
   before writing. The HRRR terrain comes from the HRRR archive's static field.
3. **Resolution.** Each Vernier tile sees a 5 × 5 window of 2.88 km cells
   (14.4 km). One Aurora cell (~28 km) spans about two tiles, so after regridding
   the tile sees an almost flat field. That is exactly the out-of-distribution
   question H2 and H3 test. Use bilinear (or bicubic) regridding, never nearest
   neighbour, so the field has no 28 km steps.

Lead time is an input. Pass Aurora's true lead (12-36 h for our benchmark), so
the conditioning means "forecast this old", not "HRRR at this lead".

## Station leakage: what is a fair test

The **operational checkpoints were trained on all stations, 2017-2025**,
including about 2,700 METAR airports. Nearly all of our 66 ASOS stations are
METAR sites. So:

- Our **2025 validation year is inside Vernier's training period**: Vernier
  scores on it would be optimistic. Use 2025 only to debug the adapter.
- Our **held-out stations are not held out from Vernier**. They still show how
  the Aurora fine-tune generalises, but Vernier saw them.
- **The fair headline is the 2026 test year** (unseen by every model). It
  overlaps Vernier's own Jan-Sep 2026 test, so our HRRR→Vernier numbers can be
  sanity-checked against Table 3 of the paper.

## Data and compute on FarmShare

- **Terrain + embedding store: 394 GB** minimum download (`static/` of
  `vernier-training_v1.1.zarr`). Large folders are packed in tar files of up to
  8 GB, so a NorCal-only subset cannot be fetched. About 246,000 files after
  unpacking: under scratch's 1 M file limit, and 5 TB of space holds it. It only
  covers chunks the training samples touched. Searchlight checks coverage before
  running and names any missing chunks; the prior also needs up to 24 km of
  margin. The training split itself (+65 GB) is only needed for fine-tuning (H3).
- **Embedding year rule:** a forecast valid January-August uses the previous
  year's OlmoEarth embedding, and the store ends at 2025. Every 2026 forecast
  uses the 2025 embedding.
- **Inference cost.** Paper: about 0.18 s per sample for Det (H100, data loading
  included). Searchlight on a 40 km domain: 50 s per forecast hour for Det on an
  H100 (3.4 GB), 2 min on 180 CPU cores. We only need station points, so run one
  training-size tile per station (the validation path), not one big region. The
  full benchmark (66 stations × ~1,400 inits × 25 leads ≈ 2.3 M samples) would
  take about 115 H100-hours per arm, so **subsample**: one init a day and leads
  12/18/24/30/36 gives ~120 k samples, about 6 H100-hours per arm per year
  (roughly double on an L40S). Measure this before committing.
- Code: Python 3.12, PyTorch 2.11, `uv sync`, tested on Linux with NVIDIA GPUs.
  The HRRR download needs `eccodes` (`pip install 'vernier[hrrr]'`). Use it:
  dynamical.org's HRRR Zarr (used by `nwp_baseline.py`) has 6 of the 8 fields
  but **no skin temperature and no soil moisture** (checked 2026-12-19).

## Licence

OlmoEarth Artifact License: use, modify, fine-tune and publish derived models
(commercial use is not excluded). Forbidden: military/defence and extractive
(oil, gas, mining) uses. Required: cite Ai2, and pass the use restrictions on
with any derived model. Fine for this project.

## Revised Part B steps

1. **Reproduce HRRR→Vernier** at our stations on 2026 (Searchlight's own HRRR
   download). Compare with `nwp_baseline` HRRR and the paper's Table 3.
2. **`adapter.py`:** Aurora/ERA5 fields → Vernier store (regrid to the HRRR
   Lambert grid, rotate winds, units, soil-moisture map, terrain height
   correction). Test it by **writing HRRR itself through the adapter path** and
   checking Vernier's output is unchanged, then **ERA5→Vernier** (the
   input-resolution ceiling arm).
3. **Aurora→Vernier zero-shot** (H1, H2), then the evaluation matrix through
   `report.py`.
4. Diagnose the gap (per-input ablation: swap one HRRR field for Aurora's at a
   time), then fine-tune (H3): input adapter → encoder → full.

## Open checks

- Does the 394 GB static store cover all 66 stations plus a 24 km margin? Read
  its manifest, which may be fetchable without the data, before downloading.
- The soil-moisture map (ERA5 `swvl1` → HRRR MSTAV) needs HRRR MSTAV from the
  AWS GRIB archive: dynamical.org does not carry it.
- Does the validation-path loader (tile per station sample) accept a custom
  store as easily as Searchlight does?

Sources: [model card](https://huggingface.co/allenai/vernier) ·
[paper](https://arxiv.org/abs/2611.39922) · [code](https://github.com/allenai/Vernier)
(`docs/searchlight.md`, `docs/data.md`, `vernier/inference/hrrr_fetch.py`, `LICENSE`)
