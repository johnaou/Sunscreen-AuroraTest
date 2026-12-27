"""LoRA fine-tuning of Aurora 1.5 on NorCal station winds.

What is trained
  Only LoRA adapters inside the backbone's attention layers (AuroraV1p5 with
  use_lora=True). Their B matrices start at zero, so step 0 IS the released
  model, and every other weight stays frozen. ~56 stations are a sparse signal
  for a 1.3B-parameter model; a full fine-tune would memorise them.

What one training sample is
  An init time t in the TRAIN years and a target lead L in 12-36 h.
    1. ERA5 at t-6h and t -> input batch.
    2. Roll forward k = (L-1)//6 main steps WITHOUT gradients (push-forward:
       the model learns to correct its own rolled-out states, as in the Aurora
       paper, and memory stays at one step's worth).
    3. One final step to lead L WITH gradients (fine lead f = L - 6k, 1..6 h).
    4. Loss = mean over training stations with an observation of
       (u_pred - u_obs)^2 + (v_pred - v_obs)^2, with u, v bilinearly
       interpolated from the 0.25 deg grid. Components, not angles: no wrap-
       around inside the loss, and direction errors in calm air count little.

Held-out stations never enter the loss. Validation uses VAL-year inits at the
training stations, and the best adapter (lowest val loss) is kept: early
stopping without ever touching 2026.

Built for a shared cluster: checkpoints every --save-every steps to scratch,
resumes from the latest checkpoint, stops cleanly before --time-budget-min.

    python finetune_aurora.py --device cuda --ckpt-dir $SCRATCH/aurora_lora \
        --steps 2000 --time-budget-min 230
    # then: python hindcast.py --split test --lora $SCRATCH/aurora_lora/best.pt --label aurora15_lora
"""
from __future__ import annotations

import argparse, os, random, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np

from baselines import _nearest_hour
from bench import load_obs
from hindcast import init_schedule
from norcal import SPLITS, LEAD_HOURS, read_stations
from points import bilinear_weights
from wind import uv_from_wind

LORA_KEY = "lora"


# ------------------------------------------------------------ targets (pure) --

def obs_targets(stations, split, obs_dir="data/obs") -> dict:
    """(station, valid hour) -> observed (u, v), training stations only.

    ASOS reports at :53, so each ob is keyed to its nearest hour, the same
    tolerance score.join_obs applies when scoring.
    """
    lo, hi = SPLITS[split]
    out = {}
    for s in stations:
        if s["role"] != "train":
            continue
        for o in load_obs(s["station"], range(lo.year, hi.year + 1), obs_dir):
            h = _nearest_hour(datetime.fromisoformat(o["valid_time_utc"]))
            if lo <= h < hi:
                u, v = uv_from_wind(o["speed_ms"], o["dir_deg_from"])
                out[(s["station"], h)] = (float(u), float(v))
    return out


def target_arrays(stations, targets, valid: datetime):
    """Targets for one valid time as arrays aligned with `stations`, plus a mask."""
    u = np.zeros(len(stations), np.float32)
    v = np.zeros(len(stations), np.float32)
    m = np.zeros(len(stations), bool)
    for i, s in enumerate(stations):
        t = targets.get((s["station"], valid))
        if t is not None:
            u[i], v[i], m[i] = t[0], t[1], True
    return u, v, m


def sample_plan(inits, n, seed, lead_window=LEAD_HOURS) -> list[tuple[datetime, int]]:
    """n (init, lead) pairs: inits shuffled, cycled epoch by epoch; lead uniform in the window."""
    rng = random.Random(seed)
    out, pool = [], []
    while len(out) < n:
        if not pool:
            pool = list(inits)
            rng.shuffle(pool)
        out.append((pool.pop(), rng.randint(lead_window[0], lead_window[1])))
    return out


# ----------------------------------------------------------- torch helpers --

class TorchPoints:
    """points.PointWeights as torch index/weight tensors: differentiable gather."""

    def __init__(self, w, device):
        import torch
        t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.iy0, self.iy1 = t(w.iy0, torch.long), t(w.iy1, torch.long)
        self.ix0, self.ix1 = t(w.ix0, torch.long), t(w.ix1, torch.long)
        self.wy, self.wx = t(w.wy, torch.float32), t(w.wx, torch.float32)

    def __call__(self, f):
        top = f[self.iy0, self.ix0] * (1 - self.wx) + f[self.iy0, self.ix1] * self.wx
        bot = f[self.iy1, self.ix0] * (1 - self.wx) + f[self.iy1, self.ix1] * self.wx
        return top * (1 - self.wy) + bot * self.wy


def station_loss(u_pred, v_pred, u_obs, v_obs, mask):
    """Mean squared vector error over stations that have an observation."""
    if not bool(mask.any()):
        return None
    du = (u_pred - u_obs)[mask]
    dv = (v_pred - v_obs)[mask]
    return (du ** 2 + dv ** 2).mean()


def lora_parameters(model):
    """Freeze everything except LoRA adapters; return the trainable ones."""
    params = []
    for name, p in model.named_parameters():
        p.requires_grad = LORA_KEY in name
        if p.requires_grad:
            params.append(p)
    if not params:
        raise RuntimeError("model has no LoRA parameters (construct it with use_lora=True)")
    return params


def prepare(model, batch):
    """What aurora.rollout does to a batch before the first step."""
    batch = model.batch_transform_hook(batch)
    p = next(model.parameters())
    return batch.type(p.dtype).crop(model.patch_size).to(p.device)


def predict_at(model, batch, lead: int):
    """Prepared batch at t -> prediction at t+lead; gradients only on the last step."""
    import torch
    from aurora.rollout import _advance_batch, _make_lead_time_tensor
    k = (lead - 1) // 6
    f = lead - 6 * k
    with torch.no_grad():
        for _ in range(k):
            pred = model.forward(batch, lead_times=_make_lead_time_tensor(batch, 6.0))
            pred = model.apply_rollout_input_clipping(pred)
            batch = _advance_batch(batch, pred)
    return model.forward(batch, lead_times=_make_lead_time_tensor(batch, float(f)))


def sample_loss(model, batch, init, lead, stations, targets, points_cache, device):
    """Loss for one (init, lead) sample; None if no training station has an ob."""
    import torch
    valid = init + timedelta(hours=lead)
    u_o, v_o, m = target_arrays(stations, targets, valid)
    if not m.any():
        return None
    pred = predict_at(model, prepare(model, batch), lead)
    if "w" not in points_cache:
        w = bilinear_weights(pred.metadata.lat.cpu().numpy(), pred.metadata.lon.cpu().numpy(),
                             [s["lat"] for s in stations], [s["lon"] for s in stations])
        points_cache["w"] = TorchPoints(w, device)
    tp = points_cache["w"]
    u = tp(pred.surf_vars["10u"][0, 0].float())
    v = tp(pred.surf_vars["10v"][0, 0].float())
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=u.device)
    return station_loss(u, v, T(u_o), T(v_o), T(m, torch.bool))


# ------------------------------------------------------------ checkpoints --

def save_ckpt(path, model, opt, step, plan_pos, best_val, history):
    import torch
    lora = {k: v.detach().cpu() for k, v in model.state_dict().items() if LORA_KEY in k}
    tmp = path + ".tmp"
    torch.save({"lora": lora, "opt": opt.state_dict(), "step": step, "plan_pos": plan_pos,
                "best_val": best_val, "history": history}, tmp)
    os.replace(tmp, path)


def load_lora(model, path):
    """Load adapter weights saved by this script into a use_lora=True model."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["lora"], strict=False)
    if unexpected:
        raise KeyError(f"unexpected keys in LoRA checkpoint: {unexpected[:5]}")
    return ck


def build_lora_model(device, rank=None):
    """AuroraV1p5 + LoRA adapters, base weights from the released checkpoint."""
    from aurora import AuroraV1p5
    kw = {"use_lora": True}
    if rank:
        kw["lora_r"] = rank
    model = AuroraV1p5(**kw)
    # The released checkpoint has no LoRA weights, so load non-strictly. The
    # adapters keep their initialisation (B = 0), i.e. no change to the model.
    model.load_checkpoint(strict=False)
    return model.to(device)


# --------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser(description="LoRA fine-tune Aurora 1.5 on NorCal station winds.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--source", default="arco", choices=["arco", "cds"])
    ap.add_argument("--ckpt-dir", required=True, help="put this in scratch")
    ap.add_argument("--steps", type=int, default=2000, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=4, help="samples per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, help="LoRA rank (default: Aurora's)")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-samples", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--fetch-workers", type=int, default=6,
                    help="ERA5 downloads in flight (each sample ~0.7 GB of RAM while queued)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-budget-min", type=float)
    ap.add_argument("--no-checkpointing", action="store_true",
                    help="disable activation checkpointing (faster, much more memory)")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    args = ap.parse_args()

    import torch
    from era5_v1p5 import make_source, load_static, build_batch, HISTORY

    t_start = time.time()
    torch.manual_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    stations = read_stations(args.stations)
    train_st = [s for s in stations if s["role"] == "train"]

    targets = {**obs_targets(stations, "train", args.obs_dir), **obs_targets(stations, "val", args.obs_dir)}
    plan = sample_plan(init_schedule("train"), args.steps * args.accum, args.seed)
    val_plan = sample_plan(init_schedule("val"), args.val_samples, args.seed + 1)
    print(f"{len(train_st)} training stations, {len(targets)} station-hour targets, "
          f"{len(plan)} training samples planned, {len(val_plan)} validation samples", flush=True)

    model = build_lora_model(args.device, args.rank)
    params = lora_parameters(model)
    if not args.no_checkpointing:
        model.configure_activation_checkpointing()
    print(f"trainable LoRA parameters: {sum(p.numel() for p in params) / 1e6:.2f} M "
          f"of {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    step, pos, best_val, history = 0, 0, float("inf"), []
    last = os.path.join(args.ckpt_dir, "last.pt")
    if os.path.exists(last):
        ck = load_lora(model, last)
        opt.load_state_dict(ck["opt"])
        step, pos, best_val, history = ck["step"], ck["plan_pos"], ck["best_val"], ck["history"]
        print(f"resumed at step {step} (sample {pos}), best val {best_val:.3f}", flush=True)

    static = load_static(model.static_vars)
    source = make_source(args.source)
    cache = {}

    def fetch(sample):
        init, lead = sample
        prev, now = source.fields(init - HISTORY), source.fields(init)
        return init, lead, build_batch(prev, now, init - HISTORY, init, source.lat, source.lon, static)

    val_cache = os.path.join(args.ckpt_dir, "val_inputs")
    os.makedirs(val_cache, exist_ok=True)

    def fetch_val(sample):
        """Validation inputs are reused every --val-every steps: keep them on scratch."""
        path = os.path.join(val_cache, f"{sample[0]:%Y-%m-%dT%H}.pt")
        if os.path.exists(path):
            return sample[0], sample[1], torch.load(path, weights_only=False)
        init, lead, b = fetch(sample)
        torch.save(b, path + ".tmp"); os.replace(path + ".tmp", path)
        return init, lead, b

    def validate():
        model.eval()
        losses = []
        with torch.no_grad():
            for s in val_plan:
                init, lead, b = fetch_val(s)
                l = sample_loss(model, b, init, lead, train_st, targets, cache, args.device)
                if l is not None:
                    losses.append(float(l))
        model.train()
        return float(np.mean(losses)) if losses else float("nan")

    if step == 0 and not history:
        v0 = validate()
        history.append((0, None, v0))
        best_val = v0
        # The released model is the baseline adapter (all-zero update): save it as
        # best.pt so there is always something to evaluate, even if no step helps.
        save_ckpt(os.path.join(args.ckpt_dir, "best.pt"), model, opt, 0, pos, best_val, history)
        print(f"step 0 (released model): val loss {v0:.3f} (m/s)^2", flush=True)

    model.train()
    # Fetch ERA5 for upcoming samples while the GPU works. One sample is two
    # global states (~40 s from ARCO, network-bound), and a step needs `accum`
    # of them, so a couple of threads leave the GPU waiting (the first FarmShare
    # test: 89 s/step with 2). Keep enough downloads in flight to cover a step.
    nw = args.fetch_workers
    pool = ThreadPoolExecutor(max_workers=nw)
    depth = nw + args.accum
    queue = deque(pool.submit(fetch, plan[i]) for i in range(pos, min(pos + depth, len(plan))))
    next_i = min(pos + depth, len(plan))
    per_step = []
    while step < args.steps and queue:
        if args.time_budget_min and per_step and \
                (time.time() - t_start) / 60 + 2 * np.mean(per_step) / 60 > args.time_budget_min:
            print("time budget reached; checkpointing and stopping (re-run to resume)", flush=True)
            break
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accum):
            if not queue:
                break
            init, lead, b = queue.popleft().result()
            pos += 1
            if next_i < len(plan):
                queue.append(pool.submit(fetch, plan[next_i])); next_i += 1
            loss = sample_loss(model, b, init, lead, train_st, targets, cache, args.device)
            if loss is None:
                continue
            (loss / args.accum).backward()
            losses.append(float(loss))
        if losses:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        step += 1
        per_step.append(time.time() - t0)
        train_loss = float(np.mean(losses)) if losses else float("nan")
        mem = (f"  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
               if args.device.startswith("cuda") else "")
        print(f"step {step:5d}  train {train_loss:7.3f}  {per_step[-1]:5.1f} s{mem}", flush=True)

        if step % args.val_every == 0:
            v = validate()
            history.append((step, train_loss, v))
            print(f"step {step}: val loss {v:.3f}  (previous best {best_val:.3f})", flush=True)
            if v < best_val:
                best_val = v
                save_ckpt(os.path.join(args.ckpt_dir, "best.pt"), model, opt, step, pos, best_val, history)
                print("  new best adapter saved", flush=True)
        if step % args.save_every == 0:
            save_ckpt(last, model, opt, step, pos, best_val, history)

    save_ckpt(last, model, opt, step, pos, best_val, history)
    pool.shutdown(wait=False, cancel_futures=True)
    print(f"stopped at step {step}; best val loss {best_val:.3f}; "
          f"{np.mean(per_step) if per_step else float('nan'):.0f} s per step", flush=True)


if __name__ == "__main__":
    main()
