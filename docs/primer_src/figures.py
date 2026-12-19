"""Figures for the NorCal wind primer. Data figures read the project's real outputs."""
import csv, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

PROJ = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # reference palette slots 1-3 (validated all-pairs)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": TEXT,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})
DPI = 220


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Wind convention ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")
circle = plt.Circle((0, 0), 1.0, fill=False, color=GRID, lw=1.2)
ax.add_patch(circle)
for lab, ang in (("N  0°", 90), ("E  90°", 0), ("S  180°", 270), ("W  270°", 180)):
    x, y = 1.18 * math.cos(math.radians(ang)), 1.18 * math.sin(math.radians(ang))
    ax.text(x, y, lab, ha="center", va="center", color=TEXT2, fontsize=9)
ax.plot([-1, 1], [0, 0], color=GRID, lw=0.8); ax.plot([0, 0], [-1, 1], color=GRID, lw=0.8)
# Wind FROM 225 (SW) blows TOWARD NE: u>0, v>0
src = (-0.75 * math.cos(math.radians(45)), -0.75 * math.sin(math.radians(45)))
ax.add_patch(FancyArrowPatch(src, (0.55, 0.55), arrowstyle="-|>", mutation_scale=16, color=S1, lw=2.2))
ax.add_patch(FancyArrowPatch((0, 0), (0.55, 0), arrowstyle="-|>", mutation_scale=11, color=S2, lw=1.6))
ax.add_patch(FancyArrowPatch((0.55, 0), (0.55, 0.55), arrowstyle="-|>", mutation_scale=11, color=S3, lw=1.6))
ax.text(0.27, -0.1, "u > 0 (eastward)", ha="center", va="top", fontsize=8, color=TEXT)
ax.text(0.62, 0.27, "v > 0\n(northward)", ha="left", va="center", fontsize=8, color=TEXT)
ax.text(-0.6, -0.72, "air comes FROM\nthe southwest", ha="center", va="top", fontsize=8, color=TEXT)
ax.text(0, -1.5, "A 'southwesterly' wind: direction = 225°, u and v both positive",
        ha="center", fontsize=8, color=TEXT2)
save(fig, "f1_convention.png")

# 2. Log wind profile ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.3))
z = [x / 10 for x in range(5, 1001)]
for z0, col, lab in ((0.03, S1, "open grass, z0 = 0.03 m"), (0.5, S2, "suburb / orchards, z0 = 0.5 m")):
    u10 = 5.0
    u = [u10 * math.log(zz / z0) / math.log(10 / z0) if zz > z0 else 0 for zz in z]
    ax.plot(u, z, color=col, lw=2)
    ax.text(u[-1] + 0.1, z[-1], lab, color=TEXT, fontsize=8, va="center", ha="left")
ax.axhline(10, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
ax.text(0.15, 11.5, "10 m: ASOS anemometer and model '10u/10v'", fontsize=8, color=TEXT2, va="bottom")
ax.set_xlabel("wind speed (m/s), both profiles pinned to 5 m/s at 10 m")
ax.set_ylabel("height above ground (m)")
ax.set_xlim(0, 11.5); ax.set_ylim(0, 100)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "f2_logprofile.png")

# 3. Autoregressive rollout ---------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 1.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2)
xs = [0.2, 2.9, 5.6, 8.3]
labels = ["state at t\n(+ state at t−Δt)", "forecast t+Δt", "forecast t+2Δt", "forecast t+3Δt …"]
for x, lab in zip(xs, labels):
    ax.add_patch(FancyBboxPatch((x, 0.75), 1.6, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#eef5fd", ec=S1, lw=1.2))
    ax.text(x + 0.8, 1.15, lab, ha="center", va="center", fontsize=8)
for a, b in zip(xs[:-1], xs[1:]):
    ax.add_patch(FancyArrowPatch((a + 1.62, 1.15), (b - 0.02, 1.15), arrowstyle="-|>", mutation_scale=12, color=TEXT2, lw=1.3))
    ax.text((a + 1.6 + b) / 2, 1.35, "model", ha="center", fontsize=8, color=TEXT2)
ax.text(5, 0.3, "The same network is applied again and again; each output becomes the next input. "
        "Errors compound, so a 24 h forecast\nwith a 6 h step is 4 applications, and a 1 h model needs 24.",
        ha="center", va="center", fontsize=7.5, color=TEXT2)
save(fig, "f3_rollout.png")

# 4. LoRA ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
ax.add_patch(Rectangle((0.6, 0.5), 2.6, 2.6, fc="#f2f2f2", ec=TEXT2, lw=1.2))
ax.text(1.9, 1.8, "W\nfrozen\nd × k", ha="center", va="center", fontsize=9)
ax.text(3.75, 1.8, "+", ha="center", va="center", fontsize=18, color=TEXT2)
ax.add_patch(Rectangle((4.3, 0.5), 0.45, 2.6, fc="#fde3d6", ec=S2, lw=1.4))
ax.text(4.52, 0.25, "B: d × r", ha="center", fontsize=8)
ax.text(5.05, 1.8, "×", ha="center", va="center", fontsize=14, color=TEXT2)
ax.add_patch(Rectangle((5.35, 2.65), 2.6, 0.45, fc="#fde3d6", ec=S2, lw=1.4))
ax.text(6.65, 2.35, "A: r × k", ha="center", va="top", fontsize=8)
ax.text(8.15, 1.8, "trained:\nr·(d+k) numbers\ninstead of d·k", ha="left", va="center", fontsize=8.5, color=TEXT)
ax.text(5, 3.65, "W' = W + (α / r) · B·A     rank r much smaller than d, k  (e.g. d = k = 1024, r = 8  →  1.6 % of the weights)",
        ha="center", fontsize=8.5)
save(fig, "f4_lora.png")

# 5. Split timeline ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 1.5))
for (a, b, col, lab) in ((2022, 2025, S1, "train (2022–2024)"), (2025, 2026, S2, "val (2025)"),
                         (2026, 2026 + 11 / 12, S3, "test (Jan–Nov 2026)")):
    ax.barh(0, b - a, left=a, height=0.5, color=col, edgecolor="white", linewidth=2)
    ax.text((a + b) / 2, 0, lab, ha="center", va="center", fontsize=8.5, color="white" if col == S1 else TEXT)
ax.set_yticks([]); ax.set_xlim(2022, 2027); ax.set_xticks(range(2022, 2028))
ax.spines["left"].set_visible(False)
ax.set_title("Time splits: whole years, so every season appears in every split", fontsize=9, loc="left", color=TEXT)
save(fig, "f5_splits.png")

# 6. Station map ---------------------------------------------------------------
st = list(csv.DictReader(open(os.path.join(PROJ, "norcal_stations.csv"))))
fig, ax = plt.subplots(figsize=(5.2, 5.6))
tr = [s for s in st if s["role"] == "train" and s["station"] != "STS"]
ho = [s for s in st if s["role"] == "heldout"]
ax.scatter([float(s["lon"]) for s in tr], [float(s["lat"]) for s in tr], s=22, color=S1, edgecolor="white", lw=0.8, label="training station (55)", zorder=3)
ax.scatter([float(s["lon"]) for s in ho], [float(s["lat"]) for s in ho], s=42, marker="D", color=S2, edgecolor="white", lw=0.8, label="held-out station (10)", zorder=3)
sts = next(s for s in st if s["station"] == "STS")
ax.scatter([float(sts["lon"])], [float(sts["lat"])], s=90, marker="*", color=S3, edgecolor=TEXT, lw=0.6, label="STS, Santa Rosa (reference)", zorder=4)
for s in ho + [sts]:
    ax.annotate(s["station"], (float(s["lon"]), float(s["lat"])), xytext=(4, 3), textcoords="offset points", fontsize=7, color=TEXT)
ax.set_xlim(-124.5, -119.5); ax.set_ylim(36.5, 42.0); ax.set_aspect(1 / math.cos(math.radians(39)))
ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=7.5, frameon=False)
ax.text(-124.45, 36.55, "No coastline drawn: the box is the benchmark domain (36.5–42°N, 124.5–119.5°W).",
        fontsize=6.5, color=TEXT2, va="bottom")
save(fig, "f6_stations.png")

# 7. Baseline results ----------------------------------------------------------
rows = list(csv.DictReader(open(os.path.join(PROJ, "data/bench_val_baselines.csv"))))
get = lambda m, g, s: float(next(r for r in rows if r["model"] == m and r["stations"] == g and r["season"] == s)["dir_mae"])
groups = [("STS", "JJA", "STS\nsummer"), ("STS", "DJF", "STS\nwinter"), ("heldout", "JJA", "held-out\nsummer"), ("heldout", "DJF", "held-out\nwinter")]
models = [("climatology", S1, "climatology (own history)"), ("climatology_nearest", S2, "climatology (nearest station)"), ("persistence24", S3, "persistence (24 h)")]
fig, ax = plt.subplots(figsize=(6.6, 3.3))
w = 0.26
for i, (m, col, lab) in enumerate(models):
    xs = [k + (i - 1) * (w + 0.02) for k in range(len(groups))]
    vals = [get(m, g, s) for g, s, _ in groups]
    ax.bar(xs, vals, width=w, color=col, label=lab, edgecolor="white", linewidth=1)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.5, f"{v:.0f}°", ha="center", va="bottom", fontsize=7.5, color=TEXT)
ax.axhline(90, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
ax.text(3.55, 91.5, "random guess ≈ 90°", fontsize=7.5, color=TEXT2, ha="right", va="bottom")
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[2] for g in groups])
ax.set_ylabel("direction MAE (°), lower is better"); ax.set_ylim(0, 125)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12))
save(fig, "f7_baselines.png")
print("figures written to", OUT)
