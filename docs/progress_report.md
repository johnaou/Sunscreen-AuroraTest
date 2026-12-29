# AI weather models for Northern California surface winds — progress report

John Ou · personal research project · status as of January 2027
Code: [github.com/johnaou/Sunscreen-AuroraTest](https://github.com/johnaou/Sunscreen-AuroraTest), branch `norcal-benchmark`

> **Draft.** Numbers marked ⟨TBD⟩ will be filled in from the final 2026 test report.

## Question

Global AI weather models such as Microsoft's Aurora and ECMWF's AIFS now match
or beat traditional physics-based forecasts on standard global scores. Do they
also forecast **10 m wind at real weather stations** well, 12–36 h ahead, in
terrain as complex as Northern California? And does a small, cheap fine-tune on
local station data close the gap with the operational regional model (HRRR)?

## Benchmark

- **Truth:** hourly observations from 66 ASOS airport stations across NorCal
  (Iowa Environmental Mesonet). 10 stations are **held out** entirely, to test
  sites a model or correction has never seen. Santa Rosa (STS) is the reference site.
- **Years:** 2022–24 for training, 2025 for validation and calibration, and
  Jan–Nov 2026 as the untouched **test** year.
- **Forecasts:** started at 00 and 12 UTC, scored at lead times of 12–36 h:
  732 forecasts for 2025 and 670 for 2026 per model.
- **Scoring:**
  - Metrics are vector-wind RMSE, direction error and speed error.
  - Model winds are adjusted to each station's sensor height.
  - All models are scored on exactly the same station-hours.
  - Every comparison has a paired day-block bootstrap (95 %), so "better" means
    the confidence interval excludes zero, not just a smaller number.
- **Baselines:**
  - station climatology (by month and hour);
  - climatology borrowed from the nearest station, for held-out sites;
  - 24 h persistence;
  - a per-station statistical correction (ridge-regression MOS) on top of every
    model. A fine-tune has to beat this cheap correction to be worth its GPU time.

## Models

| Model | Type | Status |
|---|---|---|
| HRRR (NOAA, 3 km) | Operational regional physics model | Done, 2025 + 2026 |
| GFS (NOAA, 0.25°) | Operational global physics model | Done, 2025 + 2026 |
| Aurora 1.5 (Microsoft) | AI foundation model, from ERA5 | 2025 in progress, 2026 queued |
| Aurora 1.5 + LoRA fine-tune | Aurora adapted to NorCal station winds | In progress |
| AIFS Single 1.1 (ECMWF) | AI graph model, from ERA5 | 2025 in progress, 2026 queued |
| FourCastNet SFNO (NVIDIA) | AI neural operator | Set up, queued |
| Pangu-Weather, FuXi | AI transformer models | Set up, queued |

All AI models start from the same ERA5 reanalysis, so differences come from the
models, not their starting data. Everything runs on single 48 GB GPUs on
Stanford's FarmShare cluster.

## Results so far

**Physics baselines, 2025, training stations.** These are preliminary; final
2026 numbers are ⟨TBD⟩.

| | Vector RMSE (m/s) | Direction MAE (°) |
|---|---|---|
| HRRR | 2.86 | 34.5 |
| GFS | 2.99 | 37.3 |
| Climatology | 3.89 | 45.3 |

**AI models.** ⟨TBD⟩. Early health checks show no broken forecasts. Like every
gridded model, the AI models under-forecast speed at the stations (mean 1.7–2.2
m/s against about 3.8 m/s observed). Part of that is the grid averaging over
terrain, and it is what the MOS correction is for.

**Fine-tuning Aurora.**
- Method: a LoRA adapter trained on 2022–24 station winds, with a multi-step
  ("push-forward") loss.
- Result so far: validation error fell from 8.19 to 6.04 (m/s)² within 300
  steps, **−26 %**, and was still falling. Training continues; the selected adapter will be scored on
  2026 against Aurora + MOS. ⟨TBD⟩

**Calibrated uncertainty.**
- Method: conformal prediction gives each forecast a 90 % wind-speed interval,
  calibrated on 2025 and checked on 2026. It uses both the standard split rule
  and a DKW-bound rule with a guarantee for this particular calibration set
  (the construction used by Liu-Schiaffini et al., *PNAS* 2026).
- First finding, on the baselines: one threshold per station, all year, covers
  only **86 %** of winter observations (80 % at held-out stations) and 94–96 %
  of summer ones. Errors are not exchangeable across seasons. Calibrating per
  season restores about 90 %.
- Open question: whether the AI models give *narrower* honest intervals than
  climatology. ⟨TBD⟩

## Lessons from the engineering

- **ERA5 sea-ice field:** it is undefined over land (34 % of the globe), and
  Aurora 1.5 has no handling for missing values, so every forecast came out NaN
  until those values were filled. The pipeline now refuses non-finite inputs and
  outputs instead of scoring them.
- **HRRR winds:** they are relative to its map grid and must be rotated to true
  north (about 16° at Santa Rosa). Unrotated, the direction errors are silently wrong.
- **Hidden scoring bugs:** an early scorer kept only one file per model, and an
  early common sample let models with more lead times score on extra cases.
  Both were caught by the 13 test scripts (330 checks) that run on a laptop
  with no GPU.

## Next steps

1. Finish the AI hindcasts for 2025 and 2026, and score the fine-tuned Aurora on 2026.
2. Produce the final report: leaderboard, seasonal and lead-time breakdowns,
   per-station maps and conformal coverage.
3. Planned after January:
   - fine-tune further models;
   - add NVIDIA StormCast and NASA/IBM Prithvi WxC;
   - **Part B:** use Aurora output to drive Ai2's Vernier station-level wind model.
4. A direction I would like to explore: detecting **regime shifts**, such as the
   onset of offshore Diablo wind events, from when a model's forecasts start to
   violate physical constraints, in the spirit of Liu-Schiaffini et al.
