"""Aurora 1.5 hindcasts at every NorCal station, written as benchmark point forecasts.

For each forecast start time ("init") in the schedule:

    ERA5 at init-6h and init  ->  Aurora 1.5 rollout to +36 h  ->
    10 m u/v interpolated to all stations  ->  one small CSV per init

One file per init is what makes this safe to run on a shared cluster. Slurm can
kill a job at its time limit at any moment; a finished init is a file on disk
(written to a temp name and renamed, so never half-written), and a re-run skips
it. Job arrays can split the schedule across GPUs without coordinating.

    python hindcast.py --split val --dry-run              # what would run
    python hindcast.py --split val --limit 1 --device cuda  # smoke test: one init, timed
    python hindcast.py --split val --device cuda --time-budget-min 230

Output: data/forecasts/aurora15/<year>/<init>.csv.gz in bench.py's format, so
    python bench.py data/forecasts/aurora15/*/*.csv.gz data/forecasts/climatology.csv.gz
scores it like everything else.
"""
from __future__ import annotations

import argparse, os, sys, time, traceback
from datetime import datetime, timedelta, timezone

import numpy as np

from bench import write_points
from norcal import SPLITS, LEAD_HOURS, read_stations
from points import bilinear_weights
from wind import wind_from_uv

MODEL_LABEL = "aurora15"
INIT_HOURS = (0, 12)
MAX_LEAD_H = 36


# ---------------------------------------------------------------- schedule --

def init_schedule(split: str, hours=INIT_HOURS, lead_window=LEAD_HOURS) -> list[datetime]:
    """Every init whose lead window (12-36 h) reaches into the split's valid period.

    The first inits sit BEFORE the split starts: a forecast issued on 30 Dec
    2024 is valid on 1 Jan 2025 at 24-36 h lead, and that hour belongs to the
    2025 validation year. Scoring filters by valid time, so nothing leaks.
    """
    lo, hi = SPLITS[split]
    lead_lo, lead_hi = lead_window
    t = (lo - timedelta(hours=lead_hi)).replace(minute=0, second=0, microsecond=0)
    out = []
    while t < hi - timedelta(hours=lead_lo):
        if t.hour in hours and t + timedelta(hours=lead_hi) >= lo:
            out.append(t)
        t += timedelta(hours=1)
    return out


def thin_days(sched: list[datetime], every: int = 1) -> list[datetime]:
    """Keep every `every`-th DAY of a schedule, with all of that day's inits.

    A fallback for when GPU time runs short. Thinning by day, not by init,
    keeps both 00 and 12 UTC runs (every 2nd init would drop all 12 UTC ones),
    and spreads what is kept evenly over every season for MOS and conformal.
    Already-written forecasts on other days are kept and still scored.
    """
    if every <= 1 or not sched:
        return list(sched)
    d0 = sched[0].date()
    return [t for t in sched if (t.date() - d0).days % every == 0]


def out_path(out_dir: str, init: datetime, label=MODEL_LABEL) -> str:
    return os.path.join(out_dir, label, f"{init:%Y}", f"{init:%Y-%m-%dT%H}.csv.gz")


# -------------------------------------------------------------- rows (pure) --

def step_rows(u_pts, v_pts, stations, init: datetime, valid: datetime, label=MODEL_LABEL) -> list[dict]:
    """Interpolated u/v at the stations, for one forecast step -> point-forecast rows."""
    speed, direction = wind_from_uv(np.asarray(u_pts), np.asarray(v_pts))
    lead = (valid - init).total_seconds() / 3600.0
    rows = []
    for s, sp, d in zip(stations, speed, direction):
        rows.append({"model": label, "station": s["station"],
                     "init_time_utc": init.isoformat(), "lead_hours": round(lead, 2),
                     "valid_time_utc": valid.isoformat(),
                     "speed_ms": round(float(sp), 3),
                     # A dead calm (u = v = 0) has no direction; write 0 and let the
                     # scorer's speed floor ignore it, rather than writing NaN.
                     "dir_deg_from": 0.0 if np.isnan(d) else round(float(d), 1)})
    return rows


def as_utc(t) -> datetime:
    if isinstance(t, np.datetime64):
        t = t.astype("datetime64[s]").astype(datetime)
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


# -------------------------------------------------------- model (GPU) part --

def fine_schedule(lead_step: int = 1, min_lead: int = 1, max_lead: int = MAX_LEAD_H) -> list[list[int]]:
    """Hourly sub-leads to compute in each 6 h step of the rollout.

    Aurora 1.5's sub-step predictions all start from the same 6 h state and do
    not feed each other; only the +6 h one is carried forward. So leads before
    `min_lead` can be skipped without changing any prediction that is kept --
    except the +6 h of each step, which the next step needs. For the benchmark
    (scored at 12-36 h) that is 26 model calls per forecast instead of 36.
    """
    out = []
    for k in range(max_lead // 6):
        sub = [h for h in range(lead_step, 7, lead_step) if 6 * k + h >= min_lead]
        if 6 not in sub:
            sub.append(6)
        out.append(sub)
    return out


def sparse_rollout(model, batch, schedule):
    """aurora.rollout, with its own list of sub-leads for each 6 h step.

    Same preparation, forward calls, input clipping and state advance as
    aurora.rollout(fine_lead_times=...); checks/check_05 compares the two.
    """
    from aurora.rollout import _advance_batch, _make_lead_time_tensor
    batch = model.batch_transform_hook(batch)
    p = next(model.parameters())
    batch = batch.type(p.dtype).crop(model.patch_size).to(p.device)
    for sub in schedule:
        pred = None
        for lt in sub:
            pred = model.forward(batch, lead_times=_make_lead_time_tensor(batch, float(lt)))
            yield pred
        batch = _advance_batch(batch, model.apply_rollout_input_clipping(pred))


def fetch_batch(source, static, init: datetime):
    """ERA5 at init-6h and init -> Aurora batch. Returns (batch, seconds)."""
    from era5_v1p5 import build_batch, HISTORY
    t0 = time.time()
    prev = source.fields(init - HISTORY)
    now = source.fields(init)
    return build_batch(prev, now, init - HISTORY, init, source.lat, source.lon, static), time.time() - t0


def forecast_rows(model, batch, init: datetime, stations, lead_step: int, device: str,
                  label=MODEL_LABEL, min_lead: int = 1):
    """Roll out one forecast and interpolate to the stations. Returns (rows, seconds)."""
    import torch
    pts_lat = [s["lat"] for s in stations]
    pts_lon = [s["lon"] for s in stations]
    weights = None
    rows = []
    t1 = time.time()
    with torch.inference_mode():
        for pred in sparse_rollout(model, batch, fine_schedule(lead_step, min_lead)):
            valid = as_utc(pred.metadata.time[0])
            lead = valid - init
            if lead > timedelta(hours=MAX_LEAD_H):
                break
            if lead < timedelta(hours=min_lead):  # a +6 h step kept only to advance the state
                continue
            if weights is None:
                # rollout crops the grid to the patch size (721 -> 720 rows), so
                # the weights must come from the PREDICTION's grid, not the input's.
                weights = bilinear_weights(pred.metadata.lat.cpu().numpy(),
                                           pred.metadata.lon.cpu().numpy(), pts_lat, pts_lon)
            u = pred.surf_vars["10u"][0, 0].float().cpu().numpy()
            v = pred.surf_vars["10v"][0, 0].float().cpu().numpy()
            u_pts, v_pts = weights.apply(u), weights.apply(v)
            if not (np.isfinite(u_pts).all() and np.isfinite(v_pts).all()):
                raise ValueError(f"non-finite 10 m wind at the stations at lead {lead}: "
                                 "not writing this forecast")
            rows.extend(step_rows(u_pts, v_pts, stations, init, valid, label))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return rows, time.time() - t1


def run_init(model, source, static, init: datetime, stations, lead_step: int, device: str,
             label=MODEL_LABEL, min_lead: int = 1):
    """One forecast, fetch and model. Returns (rows, seconds fetching, seconds in the model)."""
    batch, t_fetch = fetch_batch(source, static, init)
    rows, t_model = forecast_rows(model, batch, init, stations, lead_step, device, label, min_lead)
    return rows, t_fetch, t_model


def load_model(device: str, full_precision: bool = False, lora: str | None = None):
    import torch
    from aurora import AuroraV1p5
    if lora:
        # A fine-tuned adapter from finetune_aurora.py on top of the released weights.
        from finetune_aurora import build_lora_model, load_lora
        model = build_lora_model(device)
        load_lora(model, lora)
        return model.eval()
    # Aurora 1.5's own default runs the backbone under float16 autocast (with
    # fp16-safe attention). Keep it: that is the configuration Microsoft ships
    # and evaluates. --no-autocast forces float32 for comparison, at roughly
    # double the activation memory.
    model = AuroraV1p5(autocast=False) if full_precision else AuroraV1p5()
    model.load_checkpoint()  # package default: ikwessel/aurora-1.5 (the docs' repo is wrong)
    model.eval().to(device)
    if device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB", flush=True)
    return model


def prefetch():
    """Fill the Hugging Face cache and prove ERA5 is reachable, without a GPU."""
    from huggingface_hub import hf_hub_download
    from aurora import AuroraV1p5
    import era5_v1p5 as E
    m = AuroraV1p5
    for repo, name in ((m.default_checkpoint_repo, m.default_checkpoint_name), (E.STATIC_REPO, E.STATIC_FILE)):
        t = time.time()
        p = hf_hub_download(repo_id=repo, filename=name)
        print(f"cached {name} ({os.path.getsize(p) / 2**30:.2f} GiB) in {time.time() - t:.0f} s -> {p}", flush=True)
    t = time.time()
    src = E.ArcoSource()
    print(f"ARCO-ERA5 opened in {time.time() - t:.0f} s; (start, final ERA5 to, ERA5T to) = {src.time_range()}")


# ---------------------------------------------------------------------- CLI --

def main():
    ap = argparse.ArgumentParser(description="Aurora 1.5 hindcasts -> NorCal point forecasts.")
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--source", default="arco", choices=["arco", "cds"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lead-step", type=int, default=1, choices=[1, 2, 3, 6],
                    help="hours between output leads (1 = hourly, 6x the model calls of 6)")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--out-dir", default="data/forecasts")
    ap.add_argument("--limit", type=int, help="stop after this many new inits (smoke test)")
    ap.add_argument("--shard", default="0/1",
                    help="K/N: take every N-th init of the schedule starting at K, skipping done ones (Slurm job arrays)")
    ap.add_argument("--time-budget-min", type=float,
                    help="stop starting new inits after this many minutes (set below the Slurm limit)")
    ap.add_argument("--lora", help="LoRA adapter (best.pt from finetune_aurora.py) to apply")
    ap.add_argument("--min-lead", type=int, default=LEAD_HOURS[0],
                    help="first lead hour written (default: the benchmark's 12 h; 1 = every hour). "
                         "Earlier hourly sub-steps are skipped, which saves model calls")
    ap.add_argument("--label", default=MODEL_LABEL,
                    help="model name in the output and its folder (e.g. aurora15_lora)")
    ap.add_argument("--no-autocast", action="store_true",
                    help="force float32 (Aurora 1.5's default is float16 autocast; this needs more memory)")
    ap.add_argument("--every", type=int, default=1,
                    help="run only every N-th day of the schedule (both inits of that day); 1 = all")
    ap.add_argument("--dry-run", action="store_true", help="list the schedule and exit")
    ap.add_argument("--prefetch", action="store_true",
                    help="download the checkpoint and static fields and test ERA5 access, then exit "
                         "(run on a login node: compute nodes may not have internet)")
    args = ap.parse_args()

    if args.prefetch:
        prefetch()
        return

    stations = read_stations(args.stations)
    sched = thin_days(init_schedule(args.split), args.every)
    pending = [t for t in sched if not os.path.exists(out_path(args.out_dir, t, args.label))]
    # Shard the FIXED schedule, then drop what is done. Sharding the pending
    # list instead would let array tasks that start at different times (and so
    # see different pending lists) overlap or skip inits.
    k, n = (int(x) for x in args.shard.split("/"))
    mine = [t for t in sched[k::n] if not os.path.exists(out_path(args.out_dir, t, args.label))]
    print(f"{args.split}: {len(sched)} inits, {len(sched) - len(pending)} done, "
          f"{len(pending)} pending, this shard ({k}/{n}) takes {len(mine)}", flush=True)
    if args.dry_run:
        for t in mine[:10]:
            print("  ", t.isoformat(), "->", out_path(args.out_dir, t, args.label))
        if len(mine) > 10:
            print(f"   ... and {len(mine) - 10} more")
        return
    if args.limit:
        mine = mine[:args.limit]

    from era5_v1p5 import make_source, load_static
    start = time.time()
    model = load_model(args.device, args.no_autocast, args.lora)
    static = load_static(model.static_vars)
    source = make_source(args.source)
    print(f"model + static + source ready in {time.time() - start:.0f} s (source: {args.source})", flush=True)

    # Fetch the NEXT init's ERA5 in a background thread while the GPU runs this
    # one: fetching is network-bound (~40 s) and would otherwise idle the GPU.
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1)
    nxt = pool.submit(fetch_batch, source, static, mine[0]) if mine else None

    done = failed = 0
    per_init = []
    for i, t in enumerate(mine):
        if args.time_budget_min and (time.time() - start) / 60 + (np.mean(per_init) / 60 if per_init else 0) > args.time_budget_min:
            print("time budget reached; stopping cleanly (re-run to continue)", flush=True)
            break
        t_init = time.time()
        fut = nxt
        nxt = pool.submit(fetch_batch, source, static, mine[i + 1]) if i + 1 < len(mine) else None
        try:
            batch, t_fetch = fut.result()
            t_wait = time.time() - t_init
            rows, t_model = forecast_rows(model, batch, t, stations, args.lead_step, args.device,
                                          args.label, args.min_lead)
            del batch
            write_points(rows, out_path(args.out_dir, t, args.label))
            per_init.append(time.time() - t_init)
            done += 1
            print(f"{t:%Y-%m-%d %HZ}  {len(rows)} rows  fetch {t_fetch:5.1f} s (waited {t_wait:5.1f})  "
                  f"model {t_model:5.1f} s", flush=True)
        except Exception as e:  # one bad init (e.g. missing ERA5 hour) must not end the job
            failed += 1
            print(f"{t:%Y-%m-%d %HZ}  FAILED: {e!r}", flush=True)
            traceback.print_exc()
    pool.shutdown(wait=False, cancel_futures=True)

    if per_init:
        m = np.mean(per_init)
        print(f"\n{done} inits in {sum(per_init) / 60:.1f} min, {m:.0f} s each on average. "
              f"Remaining in this split: {len(pending) - done} -> ~{(len(pending) - done) * m / 3600:.1f} GPU-hours.")
    if args.device.startswith("cuda"):
        import torch
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved "
              f"(of {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB)", flush=True)
    if failed:
        print(f"{failed} inits failed (see above); re-run to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
