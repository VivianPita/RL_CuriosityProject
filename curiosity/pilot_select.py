"""Choose int_coef from the pilot runs (roadmap steps 4-5), with the rules written in docs/ROADMAP.md.

    python -m curiosity.pilot_select --runs-root runs            # after the DoorKey pilot
    python -m curiosity.pilot_select --runs-root runs --final    # after the MultiRoom check

Stage 1 (DoorKey-8x8, group `pilot`): for each bonus, rank the int_coef values by the mean area under the
success curve (AUC) over the seeds; if two values differ by less than TIE_AUC, the one with more distinct
states per episode wins. The 2 best go to the MultiRoom check. Writes <runs-root>/pilot/pilot_choice.json.

Stage 2 (`--final`, MultiRoom-N4-S5, group `pilot_mr`): between the 2 candidates, the higher mean MultiRoom
AUC wins; if they differ by less than TIE_AUC (e.g. both ~0), the one with more distinct states per episode
on MultiRoom wins; if that is also a tie (< 5%), the DoorKey winner is kept. Writes
<runs-root>/pilot/final_choice.json and prints the DEFAULT_INT_COEF line to put in curiosity/train.py.

Needs numpy and pandas only.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from .analyze import load_runs, per_seed_numbers

TIE_AUC = 0.01
BONUSES = ("count", "icm", "rnd")


def pilot_table(runs_root: str, env: str) -> pd.DataFrame:
    rows = []
    for r in load_runs(runs_root):
        cfg_path = os.path.join(r["dir"], "config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
        if cfg.get("tag") != "pilot" or r["env"] != env or not r["done"]:
            continue
        nums = per_seed_numbers(r["df"], r["total_steps"])
        rows.append({"method": cfg["method"], "int_coef": float(cfg["int_coef"]), "seed": r["seed"],
                     "auc": nums["auc_success"], "final_success": nums["final_success"],
                     "ep_distinct": nums["ep_distinct"]})
    if not rows:
        raise SystemExit(f"no finished pilot runs on {env} under {runs_root}")
    df = pd.DataFrame(rows)
    return (df.groupby(["method", "int_coef"])
              .agg(seeds=("seed", "count"), auc=("auc", "mean"), auc_std=("auc", "std"),
                   final_success=("final_success", "mean"), ep_distinct=("ep_distinct", "mean"))
              .reset_index())


def rank(group: pd.DataFrame) -> list[float]:
    """Sort by AUC; within TIE_AUC of each other, more distinct states first."""
    items = group.to_dict("records")
    items.sort(key=lambda x: -x["auc"])
    changed = True
    while changed:  # bubble pass: swap neighbours that are tied on AUC but explore less
        changed = False
        for i in range(len(items) - 1):
            a, b = items[i], items[i + 1]
            if abs(a["auc"] - b["auc"]) < TIE_AUC and b["ep_distinct"] > a["ep_distinct"]:
                items[i], items[i + 1] = b, a
                changed = True
    return [x["int_coef"] for x in items]


def stage1(runs_root: str) -> dict:
    tab = pilot_table(runs_root, "doorkey")
    missing = tab[(tab.method != "none") & (tab.seeds < 3)]
    if len(missing) or not {"count", "icm", "rnd"} <= set(tab.method):
        raise SystemExit("DoorKey pilot not complete yet (every bonus needs its 4 values x 3 seeds); "
                         "finish the DoorKey sessions first.\n" + tab.round(4).to_string(index=False))
    print("DoorKey-8x8 pilot (mean over seeds):")
    print(tab.round(4).to_string(index=False))
    out = {"methods": {}, "baseline_auc": None}
    base = tab[tab.method == "none"]
    if len(base):
        out["baseline_auc"] = float(base.auc.iloc[0])
    for m in BONUSES:
        g = tab[tab.method == m]
        if g.empty:
            continue
        order = rank(g)
        out["methods"][m] = {"ranking": order, "top2": order[:2]}
        print(f"{m}: ranking {order} -> MultiRoom check with {order[:2]}")
    path = os.path.join(runs_root, "pilot", "pilot_choice.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("written", path)
    return out


def stage2(runs_root: str) -> dict:
    with open(os.path.join(runs_root, "pilot", "pilot_choice.json")) as f:
        choice = json.load(f)["methods"]
    tab = pilot_table(runs_root, "multiroom")
    print("MultiRoom-N4-S5 check (mean over seeds):")
    print(tab.round(4).to_string(index=False))
    final = {}
    for m, info in choice.items():
        dk_best, other = info["top2"][0], info["top2"][-1]
        g = tab[(tab.method == m) & tab.int_coef.isin(info["top2"])].set_index("int_coef")
        if len(g) < len(set(info["top2"])):
            raise SystemExit(f"MultiRoom check incomplete for {m}")
        a, b = g.loc[dk_best], g.loc[other]
        if abs(a.auc - b.auc) >= TIE_AUC:
            pick, why = (dk_best, "higher MultiRoom AUC") if a.auc > b.auc else (other, "higher MultiRoom AUC")
        elif max(a.ep_distinct, b.ep_distinct) > 0 and abs(a.ep_distinct - b.ep_distinct) / max(a.ep_distinct, b.ep_distinct) >= 0.05:
            pick, why = ((dk_best if a.ep_distinct > b.ep_distinct else other),
                         "MultiRoom AUC tied, more distinct states per episode")
        else:
            pick, why = dk_best, "tied on MultiRoom, DoorKey winner kept"
        final[m] = {"int_coef": float(pick), "reason": why}
        print(f"{m}: int_coef = {pick}  ({why})")
    path = os.path.join(runs_root, "pilot", "final_choice.json")
    with open(path, "w") as f:
        json.dump(final, f, indent=2)
    coefs = {m: final[m]["int_coef"] for m in final}
    print("written", path)
    print("\nPut this in curiosity/train.py (roadmap step 5):")
    print("DEFAULT_INT_COEF = {" + ", ".join(
        [f'"none": 0.0'] + [f'"{m}": {coefs.get(m)}' for m in BONUSES if m in coefs] +
        [f'"icm_pixels": {coefs.get("icm")}'] ) + "}")
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--final", action="store_true", help="stage 2: decide using the MultiRoom check")
    args = p.parse_args(argv)
    stage2(args.runs_root) if args.final else stage1(args.runs_root)


if __name__ == "__main__":
    main()
