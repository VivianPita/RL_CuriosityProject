"""Summary figures and table for the report, from the 95 final runs.

    python -m curiosity.final_figures --runs-root runs --out results/final

Writes in ``--out``:
  * ``fig1_noisy_tv.png``       DoorKey, clean vs local noisy TV: final success and time spent watching the TV
  * ``fig2_core_curves.png``    success rate over training on DoorKey, MultiRoom and KeyCorridor (no TV)
  * ``fig3_rnd_distraction.png`` RND with and without the TV: success and TV-in-view over training
  * ``per_seed_doorkey.csv``     per-seed numbers behind fig. 1, including action frequencies

Numbers per seed are over the last 10% of training (as in ``analyze.py``); bars are seed means,
error bars 95% t-intervals over seeds, dots the single seeds. Needs numpy, pandas, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from curiosity.analyze import GRID_POINTS, LAST_FRAC, interp_curve, load_runs, t_ci  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_COLOR = {"none": BLUE, "count": ORANGE, "icm": AQUA, "rnd": VIOLET}
NAMES = {"none": "PPO", "count": "Count", "count-obs": "Count (pixels)", "icm": "ICM",
         "icm_pixels": "ICM (pixels)", "rnd": "RND"}
ENV_NAMES = {"doorkey": "DoorKey-8x8", "multiroom": "MultiRoom-N4-S5", "keycorridor": "KeyCorridorS3R3"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def last_frac(df: pd.DataFrame, col: str) -> float:
    tail = df[df["global_step"] >= (1 - LAST_FRAC) * df["global_step"].max()]
    return float(tail[col].mean())


def per_seed(runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        if r["env"] != "doorkey":
            continue
        df = r["df"]
        row = {"method": r["label"], "tv": r["tv"], "seed": r["seed"],
               "final_success": last_frac(df, "success_rate"),
               "tv_in_view": last_frac(df, "tv_in_view_frac"),
               "ep_distinct_states": last_frac(df, "ep_distinct_states"),
               "ep_len": last_frac(df, "ep_len_mean")}
        row.update({c: last_frac(df, c) for c in df.columns if c.startswith("act_")})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["method", "tv", "seed"])


def bars(ax, groups, values, colors, labels, width=0.38):
    """groups: x positions; values: list of per-seed arrays (None to skip)."""
    for x, v, c in zip(groups, values, colors):
        if v is None:
            continue
        m, h = t_ci(v)
        h = 0.0 if np.isnan(h) else h
        lo, hi = m - h, m + h
        ax.bar(x, m, width=width, color=c, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, m, yerr=[[m - max(lo, 0)], [min(hi, 1) - m]], color=INK, capsize=3, lw=1.2, zorder=3)
        jitter = np.linspace(-width * 0.25, width * 0.25, len(v))
        ax.scatter(x + jitter, v, s=14, color="white", edgecolor=INK, linewidth=0.8, zorder=4)


def fig1(ps: pd.DataFrame, out: str):
    methods = ["none", "count", "count-obs", "icm", "icm_pixels", "rnd"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(methods))
    get = lambda m, tv, col: ps[(ps.method == m) & (ps.tv == tv)][col].to_numpy()  # noqa: E731
    clean = [get(m, "none", "final_success") if len(get(m, "none", "final_success")) else None for m in methods]
    noisy = [get(m, "local", "final_success") for m in methods]
    bars(a, x - 0.2, clean, [BLUE] * len(methods), None)
    bars(a, x + 0.2, noisy, [ORANGE] * len(methods), None)
    a.text(2 - 0.2, 0.03, "n/a", ha="center", color=INK2, fontsize=8)
    a.set_xticks(x, [NAMES[m] for m in methods])
    a.set_ylim(0, 1.25)
    a.set_yticks(np.arange(0, 1.01, 0.2))
    a.set_ylabel("Final success rate (last 10% of training)")
    a.set_title("A. Success on DoorKey-8x8, without and with the noisy TV", loc="left", fontsize=11, color=INK)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
             labels=["no TV", "local noisy TV"], frameon=False, loc="upper center", ncol=2)
    style(a)

    tvm = [get(m, "local", "tv_in_view") for m in methods]
    bars(b, x, tvm, [ORANGE] * len(methods), None, width=0.6)
    base = float(np.mean(get("none", "local", "tv_in_view")))
    b.axhline(base, color=INK2, ls="--", lw=1, label="PPO mean (no curiosity)")
    b.legend(frameon=False, loc="upper left")
    b.set_xticks(x, [NAMES[m] for m in methods], rotation=20)
    b.set_ylim(0, 1.2)
    b.set_yticks(np.arange(0, 1.01, 0.2))
    b.set_ylabel("Fraction of steps with the TV in view")
    b.set_title("B. Time spent looking at the TV (with TV)", loc="left", fontsize=11, color=INK)
    style(b)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_noisy_tv.png"), dpi=160)
    plt.close(fig)


def curve(ax, runs, metric, color, label, ls="-"):
    if not runs:
        return
    T = max(r["total_steps"] for r in runs)
    grid = np.linspace(0, T, GRID_POINTS)
    ys = np.stack([interp_curve(r["df"], metric, grid) for r in runs])
    m = np.nanmean(ys, axis=0)
    h = np.array([t_ci(ys[:, i])[1] for i in range(ys.shape[1])])
    h = np.nan_to_num(h)
    lo, hi = m - h, m + h
    ax.plot(grid / 1e6, m, color=color, lw=2, ls=ls, label=label)
    ax.fill_between(grid / 1e6, np.clip(lo, 0, None), np.clip(hi, None, 1 if metric != "ep_distinct_states" else None),
                    color=color, alpha=0.15, lw=0)


def fig2(runs, out: str):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, env in zip(axes, ["doorkey", "multiroom", "keycorridor"]):
        for m in ["none", "count", "icm", "rnd"]:
            sel = [r for r in runs if r["env"] == env and r["tv"] == "none" and r["label"] == m]
            curve(ax, sel, "success_rate", METHOD_COLOR[m], NAMES[m])
        ax.set_title(ENV_NAMES[env], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Environment steps (millions)")
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel("Success rate (mean, 95% CI over 5 seeds)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_core_curves.png"), dpi=160)
    plt.close(fig)


def fig3(runs, out: str):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for tv, color, name in [("none", BLUE, "no TV"), ("local", ORANGE, "local noisy TV")]:
        sel = [r for r in runs if r["env"] == "doorkey" and r["tv"] == tv and r["label"] == "rnd"]
        curve(a, sel, "success_rate", color, name)
        if tv == "local":
            curve(b, sel, "tv_in_view_frac", color, name)
    ppo = [r for r in runs if r["env"] == "doorkey" and r["tv"] == "local" and r["label"] == "none"]
    curve(b, ppo, "tv_in_view_frac", INK2, "PPO with TV (reference)", ls="--")
    a.set_title("A. RND success rate on DoorKey-8x8", loc="left", fontsize=11, color=INK)
    b.set_title("B. TV in view, with TV", loc="left", fontsize=11, color=INK)
    a.set_ylabel("Success rate (mean, 95% CI over 5 seeds)")
    b.set_ylabel("Fraction of steps with the TV in view")
    for ax in (a, b):
        ax.set_xlabel("Environment steps (millions)")
        ax.set_ylim(0, 1.02)
        style(ax)
    a.legend(frameon=False, loc="upper left")
    b.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_rnd_distraction.png"), dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out", default="results/final")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.runs_root, tags=["core", "noisy", "pixels"])
    ps = per_seed(runs)
    ps.round(4).to_csv(os.path.join(args.out, "per_seed_doorkey.csv"), index=False)
    fig1(ps, args.out)
    fig2(runs, args.out)
    fig3(runs, args.out)
    print(f"{len(runs)} runs -> figures in {args.out}")


if __name__ == "__main__":
    main()
