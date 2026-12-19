"""Fine-tuning checker -- run:  .venv/bin/python checks/check_07_finetune.py

Everything in finetune_aurora.py except the real model and ERA5, using a tiny
fake model that has the same interface as Aurora:
  * targets come only from TRAINING stations, keyed to the nearest hour
  * the sample plan cycles through every init before repeating, leads in 12-36 h
  * torch interpolation matches points.py and passes gradients
  * the loss ignores stations without an observation
  * push-forward: k steps without gradients, then one step with; lead -> (k, f)
  * only LoRA parameters train; checkpoints round-trip
"""
import sys, os, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch

import finetune_aurora as F
import points
from obs import write_obs

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc


# ----------------------------------------------------------------- targets --
print("\nobs_targets -- training stations only, nearest hour")
with tempfile.TemporaryDirectory() as d:
    st = [{"station": "AAA", "role": "train", "lat": 38.0, "lon": -122.0},
          {"station": "HHH", "role": "heldout", "lat": 38.1, "lon": -122.0}]
    for sid in ("AAA", "HHH"):
        write_obs([{"station": sid, "valid_time_utc": "2023-07-01T11:53:00+00:00", "lat": 38.0, "lon": -122.0,
                    "height_m": 10.0, "speed_ms": 4.0, "dir_deg_from": 270.0}], os.path.join(d, f"{sid}_2023.csv"))
    tg = F.obs_targets(st, "train", d)
    key = ("AAA", datetime(2023, 7, 1, 12, tzinfo=UTC))
    check("11:53 ob keyed to 12:00", key in tg, f"{list(tg)}")
    check("westerly 4 m/s -> u=+4, v=0", key in tg and np.allclose(tg[key], (4.0, 0.0), atol=1e-6), f"{tg.get(key)}")
    check("held-out station contributes no targets", not any(k[0] == "HHH" for k in tg))
    u, v, m = F.target_arrays(st, tg, datetime(2023, 7, 1, 12, tzinfo=UTC))
    check("target_arrays aligns with stations and masks the missing one", m.tolist() == [True, False] and u[0] == 4.0)


# -------------------------------------------------------------- sample plan --
print("\nsample_plan -- epochs over inits, leads in 12-36 h")
inits = [datetime(2023, 1, 1, tzinfo=UTC) + timedelta(hours=12 * i) for i in range(10)]
plan = F.sample_plan(inits, 25, seed=3)
check("25 samples", len(plan) == 25)
check("first 10 cover every init exactly once", sorted(p[0] for p in plan[:10]) == inits)
check("leads within 12..36", all(12 <= p[1] <= 36 for p in plan))
check("deterministic for a seed", plan == F.sample_plan(inits, 25, seed=3))
check("different seed, different plan", plan != F.sample_plan(inits, 25, seed=4))


# ------------------------------------------------------- torch interpolation --
print("\nTorchPoints -- matches points.py, differentiable")
LAT = np.arange(90, -90.01, -0.25)[:-1]; LON = np.arange(0, 360, 0.25)
rng = np.random.default_rng(0)
plat, plon = rng.uniform(36.5, 42, 20), rng.uniform(-124.5, -119.5, 20)
w = points.bilinear_weights(LAT, LON, plat, plon)
field = rng.normal(size=(len(LAT), len(LON))).astype(np.float32)
tp = F.TorchPoints(w, "cpu")
ft = torch.tensor(field, requires_grad=True)
out = tp(ft)
check("same values as the numpy version", np.allclose(out.detach().numpy(), w.apply(field), atol=1e-5))
out.sum().backward()
check("gradient reaches the field (4 cells per point, weights sum to 1)",
      ft.grad is not None and np.isclose(float(ft.grad.sum()), 20.0, atol=1e-4), f"{float(ft.grad.sum())}")


# -------------------------------------------------------------------- loss --
print("\nstation_loss -- masked mean squared vector error")
z = torch.zeros(3)
l = F.station_loss(torch.tensor([1.0, 5.0, 0.0]), z, z, torch.tensor([0.0, 0.0, 2.0]), torch.tensor([True, False, True]))
check("averages only observed stations: (1 + 4) / 2 = 2.5", l is not None and np.isclose(float(l), 2.5), f"{l}")
check("no observations -> None", F.station_loss(z, z, z, z, torch.zeros(3, dtype=torch.bool)) is None)


# --------------------------------------------------------------- fake model --
print("\npredict_at -- push-forward: no-grad steps, then one step with gradients")
from aurora import Batch, Metadata

class FakeAurora(torch.nn.Module):
    """Aurora's interface on a 4x8 grid. 10u(next) = 10u(last) + base + lora*lead."""
    patch_size = 1
    variable_lead_time = True

    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor(1.0))
        self.lora_B = torch.nn.Parameter(torch.tensor(0.0))
        self.calls = []

    def batch_transform_hook(self, b): return b
    def apply_rollout_input_clipping(self, b): return b

    def forward(self, batch, lead_times):
        self.calls.append((float(lead_times[0]), torch.is_grad_enabled()))
        last = {k: v[:, -1] for k, v in batch.surf_vars.items()}
        new = {k: (v + self.base + self.lora_B * lead_times[0])[:, None] for k, v in last.items()}
        t = batch.metadata.time[0] + timedelta(hours=float(lead_times[0]))
        return Batch(surf_vars=new, static_vars=batch.static_vars, atmos_vars={},
                     metadata=Metadata(lat=batch.metadata.lat, lon=batch.metadata.lon, time=(t,),
                                       atmos_levels=batch.metadata.atmos_levels))

def fake_batch():
    g = torch.zeros(1, 2, 4, 8)
    return Batch(surf_vars={"10u": g.clone(), "10v": g.clone()}, static_vars={}, atmos_vars={},
                 metadata=Metadata(lat=torch.linspace(45, 30, 4).double(), lon=torch.linspace(230, 247.5, 8).double(),
                                   time=(datetime(2023, 7, 1, 12),), atmos_levels=(1000,)))

m = FakeAurora()
for lead, want_k, want_f in ((12, 1, 6.0), (13, 2, 1.0), (36, 5, 6.0), (30, 4, 6.0)):
    m.calls = []
    pred = F.predict_at(m, fake_batch(), lead)
    nog = [c for c in m.calls if not c[1]]
    g = [c for c in m.calls if c[1]]
    check(f"lead {lead}: {want_k} no-grad 6 h steps, then one {want_f:g} h step with grad",
          len(nog) == want_k and all(c[0] == 6.0 for c in nog) and len(g) == 1 and g[0][0] == want_f,
          f"calls {m.calls}")
    check(f"lead {lead}: prediction valid at init + {lead} h",
          pred.metadata.time[0] == datetime(2023, 7, 1, 12) + timedelta(hours=lead))

params = F.lora_parameters(m)
check("only LoRA parameters train", [p is m.lora_B for p in params] == [True] and not m.base.requires_grad)
pred = F.predict_at(m, fake_batch(), 13)
pred.surf_vars["10u"].sum().backward()
check("gradient reaches the LoRA parameter through the last step", m.lora_B.grad is not None and float(m.lora_B.grad) != 0)


# ------------------------------------------------------------- checkpoints --
print("\ncheckpoints -- LoRA weights round-trip")
with tempfile.TemporaryDirectory() as d:
    with torch.no_grad():
        m.lora_B.fill_(0.37)
    opt = torch.optim.AdamW(F.lora_parameters(m), lr=1e-3)
    p = os.path.join(d, "last.pt")
    F.save_ckpt(p, m, opt, step=7, plan_pos=28, best_val=1.5, history=[(0, None, 2.0)])
    m2 = FakeAurora()
    ck = F.load_lora(m2, p)
    check("adapter value restored", np.isclose(float(m2.lora_B.detach()), 0.37))
    check("non-LoRA weights not in the file", all("lora" in k for k in ck["lora"]))
    check("step, position and best val restored", (ck["step"], ck["plan_pos"], ck["best_val"]) == (7, 28, 1.5))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
