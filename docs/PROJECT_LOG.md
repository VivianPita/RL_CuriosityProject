# Project log

A running record of what has been run, what came out and what was decided, so every group member can
follow the project without re-running anything. Newest entries at the bottom of each section.
Raw data for every entry is in the repo (paths given below).

## Status

| Week | Plan | Status |
|------|------|--------|
| 1 | Infrastructure, PPO, throughput | ✅ code + tests · ✅ sanity check (PPO solves DoorKey-5x5) |
| 2 | ICM, RND, Count, noisy TV | ✅ code + tests · ✅ smoke test · ⏳ **diagnosis of ICM/RND exploration** |
| 3 | Pilot: tune `int_coef` on DoorKey | to do (after the diagnosis) |
| 4–5 | Core runs, noisy TV, ICM-pixels | to do |
| 6 | Report, demo | to do |

## Machine and software

Main machine: laptop with Intel i5-12500H (12 cores / 16 threads), NVIDIA RTX 3050 Laptop (4 GB), Windows.
Python 3.14, PyTorch 2.14 (CUDA 12.6), Gymnasium 1.4, MiniGrid 3.2. Installed with `scripts/setup_windows.bat`.

---

## 2026-11-30 — Sanity check: PPO on DoorKey-5x5

`scripts/sanity_windows.bat` · data: `runs/sanity/` · plots: `results/sanity/`

PPO without any bonus, 300k steps, 1 seed. Goal: make sure the shared learner (network, PPO, GAE,
environment wrappers) works before comparing bonuses.

![success](../results/sanity/curves_doorkey5_tv-none_success_rate.png)

* Success rate passes 80% at ~47k steps and reaches 1.0 at ~55k; episode length drops to ~10 steps
  (essentially the shortest path: key → door → goal).
* Distinct states per episode fall from ~25 (random wandering) to ~11 once the route is learned.
* Throughput: **~1,190 steps/s** for a single run.

**Verdict: passed.** The PPO pipeline learns; logging and analysis work end to end.

---

## 2026-11-30 — Smoke test: all methods on DoorKey-8x8

`scripts/smoke_windows.bat` · plots and notes: `results/smoke/`

`none`, `count`, `icm`, `rnd`; 1 seed; 200k steps (10% of the DoorKey budget); 4 runs in parallel;
default `int_coef` (0.1 for count, 0.5 for ICM/RND). Goal: check that every bonus runs, and measure speed.

![overview](../results/smoke/smoke_overview.png)

What worked
* All runs finished, no NaN, no crash.
* ICM's inverse model learns (action accuracy 0.23 → ~0.80; chance is 1/7 ≈ 0.14);
  RND's predictor loss falls from 1.9 to 0.015.
* Throughput with 4 parallel runs: ~650 steps/s per run (none, count), ~525 (ICM, RND),
  **~2,350 steps/s in total**. The whole plan (~460M steps) would take **~54 h** on the laptop.
* No method solves DoorKey-8x8 in 200k steps (expected at this budget).

What does not look right
* Count explores far more than everything else (16k distinct states; ~95 per episode).
* **ICM and RND explore *less* than plain PPO**: ~5k distinct states in total vs 8.8k, and 15–20 per
  episode vs ~33. A curiosity bonus should do the opposite.

Hypotheses
1. **Local trap.** The agent found a short loop of actions that keeps the bonus high
   (e.g. spinning on the spot, toggling the door, facing hard-to-predict tiles) and stays there.
2. **Bonus too weak relative to noise.** The normalised intrinsic reward is very small
   (≈0.011 per step for ICM, ≈0.0005 for RND), because the running std used for normalisation is
   dominated by the very large errors of the first rollouts. The policy may then follow noise in the
   extrinsic value estimates rather than the bonus.
3. **Too early.** 200k steps is short; in the literature ICM/RND need a few million steps on DoorKey-8x8.

**Verdict: diagnose before the pilot** — if the bonus is computed or scaled badly, every later run is wasted.

---

## 2026-11-30 — Diagnosis of ICM/RND exploration (in progress)

`scripts/diagnose_windows.bat` · data: `diagnosis/runs/` · plots: `diagnosis/results/` and
`diagnosis/runs/core/<run>/inspect/`

Same four methods on DoorKey-8x8, 1 seed, **1M steps**, 4 in parallel (~30–40 min), then every
trained agent is inspected with `python -m curiosity.inspect_policy`.

New things logged to tell the hypotheses apart:

| What | Where | Tells us |
|------|-------|----------|
| `act_left` … `act_done` | `progress.csv` | how often each action is chosen; a spike in `left`/`right` = spinning, in `toggle` = door games (H1) |
| `noop_frac` | `progress.csv`, `summary.json` | fraction of steps that leave the true state unchanged (bumping walls, useless actions) (H1) |
| `adv_ext_std`, `adv_int_std` | `progress.csv` | size of the extrinsic vs (weighted) intrinsic advantages; if `adv_int_std` ≪ `adv_ext_std` the bonus barely steers the policy (H2) |
| `actions.png`, `heatmap.png`, `episode_0.gif` | `inspect/` | what the trained agent does and where it goes (H1) |
| `int_reward.png`, `int_reward_by_action` | `inspect/` | which actions the bonus rewards most (H1) |
| curves at 1M steps | `diagnosis/results/` | whether ICM/RND catch up with more steps (H3) |

Results: *to be added when the run finishes.*

---

## How to add an entry

Copy the structure above: date and title, the script or command, where the data and plots are,
what was run (methods, seeds, steps), what came out (numbers + one plot), and a verdict with the decision
taken. Commit the data folder, the plots and this file together.
