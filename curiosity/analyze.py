"""Aggregate runs: learning curves (mean +/- 95% CI over seeds) and summary tables.

    python -m curiosity.analyze --runs-root runs --out results

Produces in ``--out``:
  * ``curves_<env>_tv-<tv>_<metric>.png``  learning curves per method
  * ``summary.csv`` / ``summary.md``       one row per (env, tv, method)
  * ``degradation.csv`` / ``.md``          noisy-TV vs clean comparison on the same env

Summary numbers (per seed, then mean and 95% t-interval over seeds)
  * final_success   : mean success rate over the last 10% of training
  * auc_success     : area under the success curve, normalised to [0, 1]
  * steps_to_80     : first env step with success rate >= 0.8 (NaN if never)
  * ep_distinct     : distinct true states per episode (last 10% of training)
  * tv_in_view      : fraction of steps with the TV visible (last 10%)
Degradation = AUC(noisy) / AUC(clean), with a bootstrap 95% CI over seeds.
This module needs numpy, pandas, scipy and matplotlib only (no torch).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

GRID_POINTS = 200
LAST_FRAC = 0.1


def load_runs(runs_root: str, tags=None) -> list[dict]:
    runs = []
    for dirpath, _, files in os.walk(runs_root):
        if "config.json" not in files or "progress.csv" not in files:
            continue
        with open(os.path.join(dirpath, "config.json")) as f:
            cfg = json.load(f)
        try:
            df = pd.read_csv(os.path.join(dirpath, "progress.csv"))
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        if tags and cfg.get("tag", "default") not in tags:
            continue
        label = cfg["method"] + ("-obs" if cfg["method"] == "count" and cfg.get("count_on") == "obs" else "")
        tag = cfg.get("tag", "default")
        if tag == "pilot":
            label += f"@{cfg['int_coef']}"
        elif tag == "icm_lr":
            label += f"@lr{cfg['bonus_lr']:g}"
        elif tag == "rnd_norm":
            label += f"@{cfg.get('rnd_obs_norm', 'pixel')}"
        elif tag not in ("core", "noisy", "pixels", "default"):
            label += f"[{tag}]"  # keep diagnostic runs apart from the real experiments
        runs.append({"dir": dirpath, "env": cfg["env"], "tv": cfg["tv"], "label": label,
                     "seed": cfg["seed"], "total_steps": cfg["total_steps"],
                     "done": "done.json" in files, "df": df})
    return runs


def t_ci(values) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval (NaNs ignored)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def interp_curve(df: pd.DataFrame, metric: str, grid: np.ndarray) -> np.ndarray:
    x, y = df["global_step"].to_numpy(float), df[metric].to_numpy(float)
    ok = ~np.isnan(y)
    if ok.sum() == 0:
        return np.full_like(grid, np.nan)
    out = np.interp(grid, x[ok], y[ok], left=0.0 if metric == "success_rate" else np.nan, right=np.nan)
    return out


def per_seed_numbers(df: pd.DataFrame, total_steps: int) -> dict:
    df = df.copy()
    df["success_rate"] = df["success_rate"].fillna(0.0)
    last = df[df["global_step"] >= (1 - LAST_FRAC) * df["global_step"].max()]
    x, y = df["global_step"].to_numpy(float), df["success_rate"].to_numpy(float)
    xs, ys = np.concatenate([[0.0], x]), np.concatenate([[0.0], y])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapz(ys, xs) / max(total_steps, xs[-1]))
    reached = df.loc[df["success_rate"] >= 0.8, "global_step"]
    return {
        "final_success": float(last["success_rate"].mean()),
        "auc_success": auc,
        "steps_to_80": float(reached.iloc[0]) if len(reached) else float("nan"),
        "ep_distinct": float(last["ep_distinct_states"].mean()),
        "tv_in_view": float(last["tv_in_view_frac"].mean()),
    }


def summarize(runs: list[dict]) -> pd.DataFrame:
    rows = []
    keys = sorted({(r["env"], r["tv"], r["label"]) for r in runs})
    for env, tv, label in keys:
        group = [r for r in runs if (r["env"], r["tv"], r["label"]) == (env, tv, label)]
        nums = pd.DataFrame([per_seed_numbers(r["df"], r["total_steps"]) for r in group])
        row = {"env": env, "tv": tv, "method": label, "seeds": len(group),
               "finished": sum(r["done"] for r in group)}
        for col in nums.columns:
            m, h = t_ci(nums[col])
            row[col], row[col + "_ci"] = m, h
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ratio(num, den, n_boot=10_000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    point = num.mean() / den.mean() if den.mean() > 0 else float("nan")
    a = rng.choice(num, size=(n_boot, len(num))).mean(1)
    b = rng.choice(den, size=(n_boot, len(den))).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return point, float("nan"), float("nan")
    return float(point), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def degradation(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for env in sorted({r["env"] for r in runs}):
        for label in sorted({r["label"] for r in runs if r["env"] == env}):
            clean = [r for r in runs if (r["env"], r["label"], r["tv"]) == (env, label, "none")]
            for tv in sorted({r["tv"] for r in runs if r["env"] == env and r["tv"] != "none"}):
                noisy = [r for r in runs if (r["env"], r["label"], r["tv"]) == (env, label, tv)]
                if not clean or not noisy:
                    continue
                auc_c = [per_seed_numbers(r["df"], r["total_steps"])["auc_success"] for r in clean]
                auc_n = [per_seed_numbers(r["df"], r["total_steps"])["auc_success"] for r in noisy]
                ratio, lo, hi = bootstrap_ratio(auc_n, auc_c)
                rows.append({"env": env, "tv": tv, "method": label, "auc_clean": np.mean(auc_c),
                             "auc_noisy": np.mean(auc_n), "ratio": ratio, "ratio_lo": lo, "ratio_hi": hi})
    return pd.DataFrame(rows)


def plot_curves(runs: list[dict], out: str, metrics=("success_rate", "ep_distinct_states", "tv_in_view_frac")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for env, tv in sorted({(r["env"], r["tv"]) for r in runs}):
        sub = [r for r in runs if (r["env"], r["tv"]) == (env, tv)]
        max_step = max(r["df"]["global_step"].max() for r in sub)
        grid = np.linspace(0, max_step, GRID_POINTS)
        for metric in metrics:
            if metric == "tv_in_view_frac" and tv == "none":
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            for label in sorted({r["label"] for r in sub}):
                curves = np.stack([interp_curve(r["df"], metric, grid) for r in sub if r["label"] == label])
                n = np.sum(~np.isnan(curves), axis=0)
                mean = np.nanmean(curves, axis=0)
                std = np.nanstd(curves, axis=0, ddof=1) if curves.shape[0] > 1 else np.zeros_like(mean)
                tcrit = stats.t.ppf(0.975, np.maximum(n - 1, 1))
                half = np.where(n > 1, tcrit * std / np.sqrt(np.maximum(n, 1)), 0.0)
                ax.plot(grid, mean, label=f"{label} (n={curves.shape[0]})")
                ax.fill_between(grid, mean - half, mean + half, alpha=0.2)
            ax.set_xlabel("environment steps")
            ax.set_ylabel(metric)
            ax.set_title(f"{env}  tv={tv}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"curves_{env}_tv-{tv}_{metric}.png"), dpi=150)
            plt.close(fig)


def _write_md(df: pd.DataFrame, path: str) -> None:
    try:
        text = df.round(3).to_markdown(index=False)
    except ImportError:  # tabulate not installed
        text = df.round(3).to_string(index=False)
    with open(path, "w") as f:
        f.write(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--tags", nargs="*", default=None, help="only runs with these tags (e.g. core noisy pixels)")
    args = p.parse_args(argv)

    runs = load_runs(args.runs_root, args.tags)
    if not runs:
        raise SystemExit(f"no runs found under {args.runs_root}")
    os.makedirs(args.out, exist_ok=True)
    summary = summarize(runs)
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    _write_md(summary, os.path.join(args.out, "summary.md"))
    deg = degradation(runs)
    if not deg.empty:
        deg.to_csv(os.path.join(args.out, "degradation.csv"), index=False)
        _write_md(deg, os.path.join(args.out, "degradation.md"))
    if not args.no_plots:
        plot_curves(runs, args.out)
    print(summary.round(3).to_string(index=False))
    if not deg.empty:
        print("\nNoisy-TV degradation (AUC noisy / AUC clean):")
        print(deg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
