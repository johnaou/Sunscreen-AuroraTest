# Project Plan — Aurora Wind Forecasting for Central Valley Deployment

## 1. Objective

Determine whether a **fine-tuned Microsoft Aurora** can be the best available
**day-ahead (12–24 h) wind speed & direction** forecast for deployment sites in
the California Central Valley, and if so, build it into a usable product.

Primary use case: **the best 24 h wind forecast, issued one day prior to
deployment**, prioritizing wind speed and (especially) direction.

### Success criteria (measurable)
- **Primary:** at the day-ahead horizon (≥12 h lead), a fine-tuned Aurora beats
  the best operational product (currently HRRR/NBM) on **direction MAE** at the
  site, on a held-out evaluation period, with speed within tolerance.
- **Secondary:** quantify how much the 0.1° (terrain) and v1.5 (hourly + richer
  variables) models add over the 0.25° pretrained baseline.
- **Stretch:** demonstrate the result generalizes across ≥3 sites and ≥2 seasons
  before making any "Central Valley" claim.

### Non-goals (explicitly out of scope, at least initially)
- Beating rapid-update nowcast models (HRRR/RRFS) at 2–4 h lead — they assimilate
  recent radar/obs and are structurally advantaged there.
- A live operational feed (needs IFS-HRES T0, not ERA5) — deferred to Phase 6.
- Claiming valley-wide superiority from a single-site, single-window pilot.

## 2. Reality check (what's achievable)
- **Day-ahead is Aurora's sweet spot**; the 2–4 h nowcast band is not. Frame
  Aurora as a *day-ahead* product, or as the day-ahead arm of a blend.
- **Fine-tuning fixes bias/phase, not resolution.** It can correct systematic
  direction offset, speed bias (incl. the 10 m-vs-mast-height issue), and diurnal
  timing. It cannot invent sub-grid terrain flow the model doesn't resolve — the
  Central Valley's channeled/breeze-driven winds are a real resolution ceiling
  even at 0.1° (~11 km).

## 3. Current status
- ✅ Three test scripts built and aligned to the Microsoft docs (0.1° HRES,
  0.25° pretrained, v1.5 hourly); shared batch/rollout/extraction helpers.
- ✅ ERA5 (CDS) path validated end-to-end; Test 2 baseline runs on CPU and
  produces physically sensible output covering the 7/14–7/15 window.
- ✅ Repo published: github.com/johnaou/Sunscreen-AuroraTest.
- ⏳ Not yet scored against observations (no machine-readable obs series yet).
- ⏳ Test 1 (0.1°) and Test 3 (v1.5) need a GPU (MPS is unusable; CPU too slow
  for routine use). NCAR RDA download for Test 1 not yet exercised.

## 4. Phased plan

### Phase 1 — Evaluation harness & untuned baseline scores  *(next, unblocks everything)*
- Obtain the **observed mast series** as machine-readable data (timestamp, speed,
  direction, height); confirm mast height and location.
- Build `score.py`: join any Aurora CSV to obs on `valid_time`; compute the
  Healdsburg-protocol metrics — direction MAE / median / bias (circular, scored
  only on hours with vector-mean speed ≥1 m/s), speed bias / MAE, vector RMSE.
  Apply the **log-law height adjustment** (10 m → mast height) for speed.
- Validate methodology by reproducing the HRRR/NBM/RRFS/Wunderground numbers from
  the existing table.
- Score the untuned Aurora models; produce Aurora rows for the table at matched
  leads (day-ahead column, not the 2–4 h rows).
- **Decision:** confirm lead-time framing and whether to use **per-day re-inits**
  (7/13→7/14, 7/14→7/15) to hold a constant ~24 h lead across the window.
- **Deliverable:** baseline gap between untuned Aurora and operational products.

### Phase 2 — Compute & data infrastructure
- Stand up the **EC2 G6e (48 GB GPU)** for Test 1/Test 3 and future fine-tuning.
- Reproducible run harness: config-driven site/date/model, cached downloads,
  logged metrics. Automate ERA5 (CDS) and HRES (RDA d113001) pulls.
- Establish an experiment log (dates, models, configs, scores).

### Phase 3 — Full untuned model comparison
- Run all three models on GPU across the window and **several additional dates**
  (different regimes: calm, windy, frontal).
- Answer: does **0.1° resolution** improve the site forecast vs 0.25°? Does
  **v1.5 hourly + richer variables** verify better? At which leads?
- **Deliverable:** comparison report; select the best base configuration to fine-
  tune from (likely the 0.25° pretrained, the intended fine-tuning checkpoint).

### Phase 4 — Fine-tuning  *(the core hypothesis)*
Escalating complexity — stop at the simplest that hits the target:
1. **Post-hoc calibration** (cheap, strong baseline): learn a per-site direction
   offset + speed bias/scale correction, possibly conditioned on hour-of-day and
   forecast regime. Often captures most of the achievable gain.
2. **LoRA fine-tune** of the pretrained 0.25° model on local forecast↔obs pairs.
3. **Fuller fine-tune** only if 1–2 leave money on the table.
- Assemble training data: as long a history of the site's obs as available,
  paired with Aurora hindcasts; strict train/val/**held-out test** split by time.
- Handle 10 m→mast-height representativeness consistently in training and scoring.
- Re-score after each step vs untuned Aurora and vs operational products.
- **Deliverable:** does fine-tuned Aurora beat the best operational day-ahead
  forecast at the site? By how much, and with what confidence?

### Phase 5 — Uncertainty / ensemble  *(optional, decision-relevant)*
- Use **AuroraV1p5Ensemble** for forecast spread; calibrate it; translate spread
  into deployment go/no-go confidence bands for wind thresholds.

### Phase 6 — Operational framing & generalization
- Design the **blend**: fine-tuned Aurora for the 12–48 h planning window, handed
  off to a nowcast (HRRR/RRFS) for the final hours.
- For a live product, swap ERA5 initial conditions for **IFS-HRES T0** (removes
  the ~5-day reanalysis latency).
- Expand to **more sites and seasons** before any Central-Valley-wide claim.
- **Deliverable:** the deployment-decision workflow and its documented accuracy.

## 5. Cross-cutting workstreams
- **Evaluation methodology:** lock the Healdsburg protocol (obs reduction, matching,
  circular metrics, speed threshold, height adjustment) and reuse it everywhere.
- **Data management:** provenance, caching, and versioning of ERA5/HRES/obs.
- **Reproducibility:** config + fixed seeds; every score traceable to a run.

## 6. Key risks & open questions
- **Resolution ceiling** on terrain-driven local wind — may cap accuracy
  regardless of fine-tuning. *Mitigation:* test 0.1°; quantify the residual.
- **Small evaluation sample** (one 2-day window, one mast) — cannot support a
  regional claim. *Mitigation:* Phase 6 expansion.
- **Fine-tuning data availability** — needs a meaningful history of site obs.
- **Compute cost** of GPU runs and fine-tuning.
- **Live-use latency** — ERA5 is reanalysis; operational use requires HRES T0.
- Open: exact deployment wind thresholds that define "good enough"; how many
  sites/seasons make the claim credible; single best model vs blend.

## 7. Milestones (rough sequence)
1. Obs data in hand + `score.py` → untuned Aurora on the benchmark table.
2. EC2 up → all three models scored across several dates.
3. Best base model chosen → fine-tune (calibration → LoRA).
4. Fine-tuned vs operational, held-out test → **go/no-go on the core hypothesis**.
5. (If go) ensemble + blend + multi-site generalization → product.
