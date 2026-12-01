"""Experiment matrix from the project plan, and a simple runner.

Groups
  pilot  : DoorKey-8x8, 3 seeds, 2M steps, 4 values of int_coef per bonus + plain PPO (roadmap step 4)
  pilot_mr : MultiRoom-N4-S5, 3 seeds, 2M steps, the 2 best int_coef per bonus from the DoorKey pilot
           (read from <runs-root>/pilot/pilot_choice.json, written by `python -m curiosity.pilot_select`) + plain PPO
  core   : {DoorKey, MultiRoom, KeyCorridor} x {none, count, icm, rnd} x 5 seeds
  noisy  : DoorKey + local noisy TV x {none, count, count(obs), icm, icm_pixels, rnd} x 5 seeds
  pixels : DoorKey clean x icm_pixels x 5 seeds (clean reference for the ablation)
  sanity : DoorKey-5x5, PPO only, 1 seed (week 1 check)
  envcheck : PPO only, 1M steps, 1 seed, on MultiRoom-N4-S5, KeyCorridorS3R3 and the harder
           MultiRoom-N6, KeyCorridorS4R3: do the environments really need exploration?
  diagnosis: DoorKey-8x8 x {none, count, icm, rnd}, 1M steps, 1 seed (check of the bonus scaling)
  icm_lr : ICM on DoorKey-8x8 with bonus_lr {1e-4, 3e-4, 1e-3}, 3 seeds, 1M steps: does a faster
           forward model stop the agent from spinning in place?
  rnd_norm : RND on DoorKey-8x8 with per-pixel vs per-channel observation normalisation, 3 seeds, 1M steps

Examples
  python -m curiosity.sweep --group core --dry-run
  python -m curiosity.sweep --group noisy --parallel 2 --runs-root /content/drive/MyDrive/rl_runs
  python -m curiosity.sweep --group core --only-env doorkey --only-method icm --seeds 0 1

Runs that already have ``done.json`` are skipped, so a sweep can be restarted
after a Colab disconnect. With ``--session-hours H`` the sweep stops after about H hours:
runs still going save a checkpoint and resume the next time the same command is run.
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time

# Initial step budgets per environment: fix them after the week-1 pilot.
STEPS = {"doorkey5": 300_000, "doorkey": 2_000_000, "multiroom": 5_000_000, "keycorridor": 10_000_000,
         "multiroom6": 10_000_000, "keycorridor4": 20_000_000}
SEEDS = [0, 1, 2, 3, 4]
LAUNCH_MARGIN_S = 15 * 60  # do not start new runs in the last 15 minutes of a session


def run_name(spec: dict) -> str:
    name = f"{spec['env']}__{spec['method']}__tv-{spec['tv']}__s{spec['seed']}"
    if spec.get("count_on") == "obs":
        name = name.replace("__count__", "__count-obs__")
    if "int_coef" in spec:
        name += f"__ic{spec['int_coef']}"
    if "bonus_lr" in spec:
        name += f"__lr{spec['bonus_lr']:g}"
    if "rnd_obs_norm" in spec:
        name += f"__norm-{spec['rnd_obs_norm']}"
    return name


def group_specs(group: str, seeds=None, choice=None) -> list[dict]:
    seeds = seeds if seeds is not None else SEEDS
    specs = []
    if group == "sanity":
        specs.append({"env": "doorkey5", "method": "none", "tv": "none", "seed": 0})
    elif group == "envcheck":
        for env in ["multiroom", "keycorridor", "multiroom6", "keycorridor4"]:
            specs.append({"env": env, "method": "none", "tv": "none", "seed": 0, "steps": 1_000_000})
    elif group == "diagnosis":
        for method in ["none", "count", "icm", "rnd"]:
            specs.append({"env": "doorkey", "method": method, "tv": "none", "seed": 0, "steps": 1_000_000})
    elif group == "icm_lr":
        for lr, s in itertools.product([1e-4, 3e-4, 1e-3], seeds[:3]):
            specs.append({"env": "doorkey", "method": "icm", "tv": "none", "seed": s, "steps": 1_000_000,
                          "bonus_lr": lr})
    elif group == "rnd_norm":
        for norm, s in itertools.product(["pixel", "channel"], seeds[:3]):
            specs.append({"env": "doorkey", "method": "rnd", "tv": "none", "seed": s, "steps": 1_000_000,
                          "rnd_obs_norm": norm})
    elif group == "pilot":
        # moved to smaller coefficients after the 2026-11-30 diagnosis
        grid = {"count": [0.001, 0.003, 0.01, 0.03], "icm": [0.05, 0.1, 0.3, 1.0], "rnd": [0.05, 0.1, 0.3, 1.0]}
        for method, coefs in grid.items():
            for c, s in itertools.product(coefs, seeds[:3]):
                specs.append({"env": "doorkey", "method": method, "tv": "none", "seed": s, "int_coef": c})
        for s in seeds[:3]:
            specs.append({"env": "doorkey", "method": "none", "tv": "none", "seed": s, "int_coef": 0.0})
    elif group == "pilot_mr":
        if not choice:
            raise SystemExit("pilot_mr needs <runs-root>/pilot/pilot_choice.json: "
                             "run `python -m curiosity.pilot_select` after the DoorKey pilot")
        for method, info in choice.items():
            for c, s in itertools.product(info["top2"], seeds[:3]):
                specs.append({"env": "multiroom", "method": method, "tv": "none", "seed": s,
                              "int_coef": c, "steps": 2_000_000})
        for s in seeds[:3]:
            specs.append({"env": "multiroom", "method": "none", "tv": "none", "seed": s, "int_coef": 0.0,
                          "steps": 2_000_000})
    elif group == "core":
        for env, method, s in itertools.product(["doorkey", "multiroom", "keycorridor"],
                                                ["none", "count", "icm", "rnd"], seeds):
            specs.append({"env": env, "method": method, "tv": "none", "seed": s})
    elif group == "noisy":
        for method, s in itertools.product(["none", "count", "icm", "icm_pixels", "rnd"], seeds):
            specs.append({"env": "doorkey", "method": method, "tv": "local", "seed": s})
        for s in seeds:
            specs.append({"env": "doorkey", "method": "count", "tv": "local", "seed": s, "count_on": "obs"})
    elif group == "pixels":
        for s in seeds:
            specs.append({"env": "doorkey", "method": "icm_pixels", "tv": "none", "seed": s})
    else:
        raise ValueError(f"unknown group {group!r}")
    for spec in specs:
        spec["group"] = "pilot" if group == "pilot_mr" else group  # one pilot folder and tag for both stages
    return specs


def build_command(spec: dict, runs_root: str, steps_scale: float, extra: list[str]) -> list[str]:
    run_dir = os.path.join(runs_root, spec["group"], run_name(spec))
    cmd = [sys.executable, "-m", "curiosity.train",
           "--env", spec["env"], "--method", spec["method"], "--tv", spec["tv"],
           "--seed", str(spec["seed"]), "--total-steps", str(int(spec.get("steps", STEPS[spec["env"]]) * steps_scale)),
           "--run-dir", run_dir, "--tag", spec["group"]]
    if "int_coef" in spec:
        cmd += ["--int-coef", str(spec["int_coef"])]
    if "count_on" in spec:
        cmd += ["--count-on", spec["count_on"]]
    if "bonus_lr" in spec:
        cmd += ["--bonus-lr", str(spec["bonus_lr"])]
    if "rnd_obs_norm" in spec:
        cmd += ["--rnd-obs-norm", spec["rnd_obs_norm"]]
    return cmd + extra


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, choices=["sanity", "envcheck", "diagnosis", "icm_lr", "rnd_norm", "pilot", "pilot_mr", "core", "noisy", "pixels", "all"])
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--only-env", nargs="*", default=None)
    p.add_argument("--only-method", nargs="*", default=None)
    p.add_argument("--steps-scale", type=float, default=1.0, help="multiply every step budget (e.g. 0.1 for a smoke test)")
    p.add_argument("--parallel", type=int, default=1, help="number of runs executed at the same time")
    p.add_argument("--session-hours", type=float, default=0.0,
                   help="stop after this many hours: running runs save a checkpoint and continue next time")
    p.add_argument("--dry-run", action="store_true")
    args, extra = p.parse_known_args(argv)  # unknown flags are forwarded to curiosity.train

    groups = ["core", "noisy", "pixels"] if args.group == "all" else [args.group]
    choice = None
    choice_path = os.path.join(args.runs_root, "pilot", "pilot_choice.json")
    if os.path.exists(choice_path):
        import json
        with open(choice_path) as f:
            choice = json.load(f)["methods"]
    specs = [s for g in groups for s in group_specs(g, args.seeds, choice)]
    if args.only_env:
        specs = [s for s in specs if s["env"] in args.only_env]
    if args.only_method:
        specs = [s for s in specs if s["method"] in args.only_method]

    deadline = time.time() + args.session_hours * 3600 if args.session_hours > 0 else 0.0
    if deadline:
        extra = extra + ["--deadline", f"{deadline:.0f}"]
    todo = []
    for spec in specs:
        cmd = build_command(spec, args.runs_root, args.steps_scale, extra)
        run_dir = cmd[cmd.index("--run-dir") + 1]
        if os.path.exists(os.path.join(run_dir, "done.json")):
            continue
        todo.append((run_dir, cmd))
    # paused runs (with a checkpoint) first, so that started work is finished before new work begins
    todo.sort(key=lambda x: not os.path.exists(os.path.join(x[0], "checkpoint.pt")))
    n_done = len(specs) - len(todo)
    print(f"{len(specs)} runs in total: {n_done} finished, "
          f"{sum(os.path.exists(os.path.join(d, 'checkpoint.pt')) for d, _ in todo)} paused, "
          f"{len(todo)} still to do", flush=True)
    if args.dry_run:
        for _, cmd in todo:
            print(" ".join(cmd[1:]))
        return

    launched: list = []
    not_started = 0
    for i, (run_dir, cmd) in enumerate(todo):
        while sum(pr.poll() is None for _, pr in launched) >= args.parallel:
            time.sleep(2)
        if deadline and time.time() > deadline - LAUNCH_MARGIN_S:
            not_started = len(todo) - i  # too close to the end of the session: leave them for the next one
            break
        os.makedirs(run_dir, exist_ok=True)
        log = open(os.path.join(run_dir, "stdout.log"), "a")
        print("launch:", run_dir, flush=True)
        launched.append((run_dir, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
    finished = paused = failed = 0
    for run_dir, pr in launched:
        rc = pr.wait()
        if os.path.exists(os.path.join(run_dir, "done.json")):
            finished += 1
        elif rc == 0:
            paused += 1
        else:
            failed += 1
            print(f"FAILED ({rc}): {run_dir} -- see stdout.log")
    total_done = n_done + finished
    print(f"session over: {finished} runs finished, {paused} paused (they continue next time), "
          f"{not_started} not started, {failed} failed runs")
    print(f"PROGRESS: {total_done}/{len(specs)} runs finished"
          + ("  -- ALL DONE" if total_done == len(specs) else ""), flush=True)


if __name__ == "__main__":
    main()
