"""Benchmark report: leaderboard, significance against a reference, figures.

bench.py prints the numbers; this turns them into something to read and share:

    reports/<split>/README.md        leaderboard + seasonal tables, figures inline
    reports/<split>/leaderboard.csv  every metric, every group, with 95 % CIs
    reports/<split>/fig_season.png   vector RMSE by season, per station group
    reports/<split>/fig_lead.png     vector RMSE by lead hour (12-36 h)
    reports/<split>/fig_stations.png per-station skill vs the reference, as a map

    python report.py data/forecasts/{hrrr,gfs}/*/*.csv.gz data/forecasts/*.csv.gz --split val

"Better than the reference" is decided by a PAIRED day-block bootstrap: both
models are scored on the same resampled days, so the interval is on the
difference itself. Two models' separate CIs can overlap while the paired
difference is still clearly non-zero (and vice versa), so overlapping bars on
a figure are not a test; the table's Δ column is.

Always on the common sample (every model scored on the same station-hours).
"""
from __future__ import annotations

import argparse, csv, glob, os
from collections import defaultdict

import numpy as np

import bench
from norcal import SPLITS, LEAD_HOURS, REFERENCE_STATION, read_stations

GROUPS = ("train", "heldout", REFERENCE_STATION)
SEASONS = ("all", "DJF", "MAM", "JJA", "SON")
GROUP_TITLE = {"train": "Training stations", "heldout": "Held-out stations",
               REFERENCE_STATION: f"{REFERENCE_STATION} (reference site)"}

# Colour follows the model, never its rank: a fixed slot per known model, so
# the same model is the same colour in every report. Reference baselines are
# neutral greys (they frame the comparison); forecast models get the
# categorical palette in a fixed order. Unknown models take the next free slot.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BASELINE_STYLE = {"climatology": ("#4d4d4d", "--"), "climatology_nearest": ("#8a8a8a", "-."),
                  "persistence24": ("#8a8a8a", ":")}
# Baselines also differ by marker shape, so two greys are never told apart by shade alone.
MARKER = {"climatology": "o", "climatology_nearest": "s", "persistence24": "D"}
# One palette slot per forecast MODEL (at most 8, the palette's size). A
# calibrated variant ("<model>_mos") shares its model's colour and is drawn
# dashed with square markers, so "Aurora" and "Aurora + MOS" read as a pair.
MODEL_ORDER = ["hrrr", "gfs", "aurora15", "aurora15_lora", "aifs11", "stormcast", "prithvi_wxc", "weathernext2"]
VARIANT_SUFFIXES = ("_mos",)
DIVERGING = ("#1b64be", "#e4e4e4", "#d75a1a")  # better (blue) / no change / worse (orange)
assert len(MODEL_ORDER) <= len(PALETTE), "every known model needs its own colour"


def base_of(m):
    for suf in VARIANT_SUFFIXES:
        if m.endswith(suf):
            return m[: -len(suf)]
    return m


def is_variant(m):
    return base_of(m) != m


def marker_of(m):
    return MARKER.get(m, "s" if is_variant(m) else "o")


def model_styles(models):
    """{model: (colour, line style)}. Colour follows the model, never its rank."""
    styles = {}
    forecast = [m for m in models if m not in BASELINE_STYLE]
    bases = {base_of(m) for m in forecast}
    colour = {b: PALETTE[MODEL_ORDER.index(b)] for b in bases if b in MODEL_ORDER}
    free = [c for c in PALETTE if c not in {PALETTE[i] for i, b in enumerate(MODEL_ORDER) if b in bases}]
    others = sorted(b for b in bases if b not in colour)
    if len(others) > len(free):
        raise ValueError(f"more than {len(PALETTE)} forecast models: fold some into a separate report")
    colour.update(zip(others, free))
    for m in forecast:
        styles[m] = (colour[base_of(m)], "--" if is_variant(m) else "-")
    for m in models:
        if m in BASELINE_STYLE:
            styles[m] = BASELINE_STYLE[m]
    return styles


def ordered(models):
    rank = {m: i for i, m in enumerate(list(BASELINE_STYLE) + MODEL_ORDER)}
    return sorted(models, key=lambda m: (rank.get(base_of(m), 100), base_of(m), is_variant(m), m))


# ------------------------------------------------------------ statistics ---

def group_pairs(pairs, group, season="all"):
    if group == REFERENCE_STATION:
        gp = [p for p in pairs if p["station"] == REFERENCE_STATION]
    else:
        gp = [p for p in pairs if p["role"] == group]
    return gp if season == "all" else [p for p in gp if p["season"] == season]


def _day_sums(pairs, days):
    dir_err, _, vec_sq = bench._errors(pairs)
    has_dir = ~np.isnan(dir_err)
    idx = {d: k for k, d in enumerate(days)}
    day_of = np.array([idx[p["day"]] for p in pairs], dtype=int)
    D = len(days)
    return {"s_dir": np.bincount(day_of, np.where(has_dir, np.abs(dir_err), 0.0), D),
            "n_dir": np.bincount(day_of, has_dir.astype(float), D),
            "s_vec": np.bincount(day_of, vec_sq, D),
            "n": np.bincount(day_of, minlength=D).astype(float)}


def _metric(s, w, metric):
    with np.errstate(invalid="ignore", divide="ignore"):
        if metric == "vector_rmse":
            return np.sqrt((w @ s["s_vec"]) / (w @ s["n"]))
        return (w @ s["s_dir"]) / (w @ s["n_dir"])


def paired_diff(pairs_a, pairs_b, metric="vector_rmse", n_boot=bench.N_BOOT, seed=bench.BOOT_SEED):
    """metric(a) - metric(b) with a 95 % CI, resampling the SAME days for both.

    Negative = a is better. None if either side is empty.
    """
    if not pairs_a or not pairs_b:
        return None
    days = sorted({p["day"] for p in pairs_a} | {p["day"] for p in pairs_b})
    sa, sb = _day_sums(pairs_a, days), _day_sums(pairs_b, days)
    one = np.ones(len(days))
    point = float(_metric(sa, one, metric) - _metric(sb, one, metric))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(days), np.full(len(days), 1.0 / len(days)), size=n_boot)  # (n_boot, days)
    diff = _metric(sa, w, metric) - _metric(sb, w, metric)
    diff = diff[np.isfinite(diff)]
    if not len(diff):
        return None
    return point, float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def skill(rmse, rmse_ref):
    """MSE skill score: 1 - (RMSE / RMSE_ref)^2. 0 = no better than the reference, 1 = perfect."""
    if rmse is None or not rmse_ref:
        return None
    return 1.0 - (rmse / rmse_ref) ** 2


def station_table(pairs_by_model, ref):
    """{model: {station: (vector RMSE, skill vs ref)}}."""
    out = {}
    by_st_ref = defaultdict(list)
    for p in pairs_by_model[ref]:
        by_st_ref[p["station"]].append(p)
    for m, pairs in pairs_by_model.items():
        by_st = defaultdict(list)
        for p in pairs:
            by_st[p["station"]].append(p)
        out[m] = {}
        for sid, sp in by_st.items():
            r = bench.score.score(sp)["vector_rmse"]
            r_ref = bench.score.score(by_st_ref[sid])["vector_rmse"] if by_st_ref.get(sid) else None
            out[m][sid] = (r, skill(r, r_ref))
    return out


def by_lead(pairs, metric="vector_rmse"):
    """{lead hour: metric} for forecasts that have a lead."""
    groups = defaultdict(list)
    for p in pairs:
        if p["lead_hours"] is not None:
            groups[int(round(p["lead_hours"]))].append(p)
    return {h: bench.score.score(ps)[metric] for h, ps in sorted(groups.items())}


# --------------------------------------------------------------- figures ---

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#3d3d3d", "xtick.color": "#5c5c5c",
        "ytick.color": "#5c5c5c", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    })
    return plt


def fig_season(rows, models, styles, path):
    plt = _plt()
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(11, 3.6), sharey=True)
    n = len(models)
    for ax, g in zip(axes, GROUPS):
        for k, m in enumerate(models):
            color, ls = styles[m]
            xs, ys, lo, hi = [], [], [], []
            for i, s in enumerate(SEASONS):
                r = rows.get((m, g, s))
                if not r or r.get("vector_rmse") is None:
                    continue
                x = i + (k - (n - 1) / 2) * 0.11
                xs.append(x); ys.append(r["vector_rmse"])
                ci = r.get("vector_rmse_ci") or (r["vector_rmse"],) * 2
                lo.append(r["vector_rmse"] - ci[0]); hi.append(ci[1] - r["vector_rmse"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker_of(m), ms=4.5, color=color, ecolor=color,
                        elinewidth=1.2, capsize=0, label=m,
                        mfc="white" if m in BASELINE_STYLE else color, mew=1.4)
        ax.set_xticks(range(len(SEASONS)), ["All year", "DJF", "MAM", "JJA", "SON"])
        ax.set_title(GROUP_TITLE[g], fontsize=9.5, loc="left", color="#1f1f1f")
    axes[0].set_ylabel("Vector RMSE (m/s), lower is better")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(models), 8), bbox_to_anchor=(0.5, 1.04))
    fig.text(0.01, -0.03, "Dots: point estimate. Bars: 95 % day-block bootstrap interval. "
             "Hollow markers: reference baselines. Squares: MOS-calibrated.", fontsize=8, color="#5c5c5c")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_lead(pairs_by_model, models, styles, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, g in zip(axes, ("train", "heldout")):
        for m in models:
            color, ls = styles[m]
            gp = group_pairs(pairs_by_model[m], g)
            curve = by_lead(gp)
            if len(curve) > 1:
                ax.plot(list(curve), list(curve.values()), ls, color=color, lw=2, label=m)
            elif gp:  # no lead (climatology) or one lead (persistence): a flat reference line
                ax.axhline(bench.score.score(gp)["vector_rmse"], color=color, ls=ls, lw=1.5, label=m)
        ax.set_title(GROUP_TITLE[g], fontsize=9.5, loc="left", color="#1f1f1f")
        ax.set_xlabel("Lead time (h)")
        ax.set_xlim(*LEAD_HOURS)
    axes[0].set_ylabel("Vector RMSE (m/s)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(models), 8), bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_stations(st_table, stations, models, ref, path):
    """Small multiples: one map per model, station colour = skill vs ref."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    plt = _plt()
    shown = [m for m in models if m != ref]
    if not shown:
        return None
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING[::-1])  # orange (worse) .. blue (better)
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=0.6)
    cols = min(len(shown), 4)
    rws = -(-len(shown) // cols)
    fig, axes = plt.subplots(rws, cols, figsize=(3.0 * cols, 3.4 * rws), squeeze=False)
    loc = {s["station"]: s for s in stations}
    for ax, m in zip(axes.ravel(), shown):
        for role, marker in (("train", "o"), ("heldout", "^")):
            pts = [(loc[sid], v[1]) for sid, v in st_table[m].items()
                   if sid in loc and loc[sid]["role"] == role and v[1] is not None]
            if pts:
                ax.scatter([s["lon"] for s, _ in pts], [s["lat"] for s, _ in pts],
                           c=[np.clip(v, -0.6, 0.6) for _, v in pts], cmap=cmap, norm=norm,
                           marker=marker, s=34, edgecolors="#ffffff", linewidths=0.8, zorder=3)
        if REFERENCE_STATION in loc:
            s = loc[REFERENCE_STATION]
            ax.annotate(REFERENCE_STATION, (s["lon"], s["lat"]), xytext=(5, -9),
                        textcoords="offset points", fontsize=7.5, color="#3d3d3d")
        ax.set_title(m, fontsize=9.5, loc="left", color="#1f1f1f")
        ax.set_aspect(1 / np.cos(np.radians(39.0)))
        ax.set_xlim(-124.6, -119.4); ax.set_ylim(36.4, 42.1)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(shown):]:
        ax.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
    cb.set_label(f"Vector-wind skill vs {ref}\n(1 − MSE/MSE_ref; blue = better)", fontsize=8)
    fig.text(0.01, 0.0, "Circles: training stations. Triangles: held-out stations. "
             "Colour clipped at ±0.6.", fontsize=8, color="#5c5c5c")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- report ---

def _f(v, fmt="{:.2f}"):
    return "–" if v is None else fmt.format(v)


def _ci(r, key, fmt="{:.2f}"):
    v, ci = r.get(key), r.get(key + "_ci")
    if v is None:
        return "–"
    return f"{fmt.format(v)} [{fmt.format(ci[0])}–{fmt.format(ci[1])}]" if ci else fmt.format(v)


def _delta(d, fmt="{:+.2f}"):
    if d is None:
        return "–"
    point, lo, hi = d
    mark = " ✔" if hi < 0 else (" ✘" if lo > 0 else "")
    return f"{fmt.format(point)} [{fmt.format(lo)}, {fmt.format(hi)}]{mark}"


def build(pairs_by_model, stations, split, ref, out_dir, n_shared):
    os.makedirs(out_dir, exist_ok=True)
    models = ordered(pairs_by_model)
    styles = model_styles(models)
    table = bench.table({m: pairs_by_model[m] for m in models})
    rows = {(r["model"], r["stations"], r["season"]): r for r in table}

    # significance vs the reference, per group, all year
    deltas = {}
    for m in models:
        for g in GROUPS:
            if m == ref:
                continue
            a, b = group_pairs(pairs_by_model[m], g), group_pairs(pairs_by_model[ref], g)
            deltas[(m, g, "vector_rmse")] = paired_diff(a, b, "vector_rmse")
            deltas[(m, g, "dir_mae")] = paired_diff(a, b, "dir_mae")

    # CSV: bench's columns + skill + deltas
    with open(os.path.join(out_dir, "leaderboard.csv"), "w", newline="") as f:
        keys = ["model", "stations", "season", "n_matched", "n_dir_scored", "n_days",
                "dir_mae", "dir_mae_ci", "speed_mae", "speed_mae_ci", "speed_bias",
                "vector_rmse", "vector_rmse_ci", "skill_vs_ref",
                "d_vector_rmse_vs_ref", "d_dir_mae_vs_ref"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in table:
            refr = rows.get((ref, r["stations"], r["season"]), {})
            extra = {"skill_vs_ref": skill(r.get("vector_rmse"), refr.get("vector_rmse"))}
            if r["season"] == "all":
                extra["d_vector_rmse_vs_ref"] = deltas.get((r["model"], r["stations"], "vector_rmse"))
                extra["d_dir_mae_vs_ref"] = deltas.get((r["model"], r["stations"], "dir_mae"))
            w.writerow({**r, **extra})

    fig_season(rows, models, styles, os.path.join(out_dir, "fig_season.png"))
    fig_lead(pairs_by_model, models, styles, os.path.join(out_dir, "fig_lead.png"))
    st = station_table(pairs_by_model, ref)
    has_map = fig_stations(st, stations, models, ref, os.path.join(out_dir, "fig_stations.png"))

    lo, hi = SPLITS[split]
    n_days = max((r.get("n_days") or 0) for r in table)
    L = [f"# NorCal wind benchmark — {split} ({lo:%Y-%m-%d} to {hi:%Y-%m-%d})", "",
         f"Leads {LEAD_HOURS[0]}–{LEAD_HOURS[1]} h. Common sample: **{n_shared:,} station-hours** "
         f"forecast by all {len(models)} models, over {n_days} days. Reference for skill and Δ: **{ref}**.",
         "", "Brackets are 95 % day-block bootstrap intervals. Δ is the PAIRED difference from the "
         f"reference (negative = better); ✔ means the whole interval is below zero (better than {ref}), "
         "✘ means the whole interval is above zero (worse).", ""]
    for g in GROUPS:
        L += [f"## {GROUP_TITLE[g]}", "",
              "| Model | Vector RMSE (m/s) | Skill | Δ vector RMSE | Direction MAE (°) | Δ direction MAE | Speed MAE (m/s) | n |",
              "|---|---|---|---|---|---|---|---|"]
        for m in models:
            r = rows.get((m, g, "all"), {})
            refr = rows.get((ref, g, "all"), {})
            L.append(f"| {m} | {_ci(r, 'vector_rmse')} | {_f(skill(r.get('vector_rmse'), refr.get('vector_rmse')))} "
                     f"| {_delta(deltas.get((m, g, 'vector_rmse')))} | {_ci(r, 'dir_mae', '{:.1f}')} "
                     f"| {_delta(deltas.get((m, g, 'dir_mae')), '{:+.1f}')} | {_ci(r, 'speed_mae')} "
                     f"| {r.get('n_matched', 0):,} |")
        L.append("")
    L += ["## By season (vector RMSE, m/s)", "",
          "| Model | Stations | " + " | ".join(SEASONS[1:]) + " |",
          "|---|---|" + "---|" * (len(SEASONS) - 1)]
    for g in GROUPS:
        for m in models:
            L.append(f"| {m} | {g} | " + " | ".join(_f(rows.get((m, g, s), {}).get("vector_rmse"))
                                                   for s in SEASONS[1:]) + " |")
    L += ["", "![Vector RMSE by season](fig_season.png)", "",
          "![Vector RMSE by lead time](fig_lead.png)", ""]
    if has_map:
        L += ["![Per-station skill](fig_stations.png)", ""]
    L += ["Scoring: score.py's protocol (nearest ob within 30 min, log-law height adjustment, "
          "direction scored only when the observed speed is at least 1 m/s). Full table: `leaderboard.csv`.", ""]
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write("\n".join(L))
    return os.path.join(out_dir, "README.md")


def main():
    ap = argparse.ArgumentParser(description="NorCal benchmark report: leaderboard, significance, figures.")
    ap.add_argument("forecasts", nargs="+", help="point-forecast files or glob patterns")
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--ref", default="climatology", help="reference model for skill and Δ")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--out-dir", help="default reports/<split>")
    args = ap.parse_args()

    paths = set()
    for pat in args.forecasts:
        hits = glob.glob(pat)
        if not hits:
            print(f"note: nothing matches {pat!r}; skipping it")
        paths.update(hits)
    paths = sorted(paths)
    if not paths:
        raise SystemExit("no forecast files")
    stations = read_stations(args.stations)
    pairs_by_model = bench.load_pairs(paths, args.split, stations, args.obs_dir)
    if args.ref not in pairs_by_model:
        raise SystemExit(f"reference model {args.ref!r} not among {sorted(pairs_by_model)}")
    pairs_by_model, n_shared = bench.common_sample(pairs_by_model)
    if not n_shared:
        raise SystemExit("no station-hours shared by all models")
    out = build(pairs_by_model, stations, args.split, args.ref,
                args.out_dir or os.path.join("reports", args.split), n_shared)
    print(f"{len(pairs_by_model)} models on {n_shared:,} shared station-hours -> {out}")


if __name__ == "__main__":
    main()
