# Project log

A running record of what has been run, what came out and what was decided, so every group member can
follow the project without re-running anything. Newest entries at the bottom of each section.
Raw data for every entry is in the repo (paths given below).

## Status

| Week | Plan | Status |
|------|------|--------|
| 1 | Infrastructure, PPO, throughput | ✅ code + tests · ✅ sanity check (PPO solves DoorKey-5x5) |
| 2 | ICM, RND, Count, noisy TV | ✅ code + tests · ✅ smoke test · ✅ diagnosis · ✅ fixes · ✅ diagnosis v2 · ✅ diagnosis v3 · ✅ code frozen (`v1.0-frozen`) · ✅ pilot · ✅ coefficients fixed (`v1.1-final-config`) · ✅ resumable training (`v1.2-final-runs`) |
| 3 | Pilot: tune `int_coef` on DoorKey | ✅ 60 runs, checked on MultiRoom · ✅ Count 0.003, ICM 0.05, RND 0.05 |
| 4–5 | Core runs, noisy TV, ICM-pixels | ✅ 95 final runs (60 core, 30 noisy TV, 5 ICM-pixels), 5 seeds each |
| 6 | Report, demo | ✅ analysis · ✅ demo replays · ✅ report and slides (`docs/deliverables/`) |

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

## 2026-11-30 — Diagnosis of ICM/RND exploration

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

### Results (1 seed, 1M steps, default `int_coef`: count 0.1, ICM/RND 0.5)

![diagnosis](../diagnosis/results/diagnosis_overview.png)

| method | success at 1M | distinct states / episode | "forward" actions | steps that change nothing | inspection (20 episodes) |
|--------|---------------|---------------------------|-------------------|---------------------------|--------------------------|
| none (PPO) | **1.00** (80% reached at ~500k) | ~19 | ~60% | ~0% | solves every episode in ~19 steps |
| count | 0.03 | ~100 | ~15% | ~43% | wanders everywhere, rarely finishes |
| ICM | 0.01 | ~90 (only after 750k; ~15 before) | 2–12% | ~27% | stays in the first room, does not pick up the key |
| RND | 0.00 | 5–35 | **<1%** for most of training | **80–98%** | stands still in the first room (see GIF) |

Per-run plots and GIFs: `diagnosis/runs/core/doorkey__<method>__tv-none__s0/inspect/`
(`episode_0.gif`, `heatmap.png`, `actions.png`, `int_reward.png`, `summary.json`).

### What this means

1. **Plain PPO solves DoorKey-8x8** (one seed, ~500k steps): random exploration is enough to find the goal
   at this size. On DoorKey the bonuses can only show a speed-up, not "solve vs. fail".
2. **With the default coefficients every bonus makes things worse.** Hypothesis 3 ("too early") is ruled out:
   at 1M steps the gap is larger, not smaller.
3. **Count: the bonus is too strong.** It explores the most (~100 states per episode) but the weighted
   intrinsic advantage is 5–10× larger than the extrinsic one for the whole run, so reaching the goal
   barely matters. → `int_coef = 0.1` is too high.
4. **ICM and RND: early collapse, then a bonus too weak to recover** (hypotheses 1 + 2 together).
   * In the first ~50k steps, while the bonus is still large and noisy, the policy entropy drops and the
     agent almost stops moving forward; the RND agent ends up doing useless actions (drop / toggle / done
     on nothing) in 80–98% of the steps and never leaves the first room.
   * Afterwards the normalised bonus becomes tiny (≈0.0002–0.002 per step), because the running std used to
     normalise it still remembers the huge errors of the first rollouts. For RND it is below the
     extrinsic noise for almost the whole run (`adv_int_std / adv_ext_std` < 1), so nothing pushes the agent
     out of its corner. ICM drifts below 1 after ~550k steps.
   * ICM's raw error keeps growing in scale (raw rewards in the hundreds to thousands) because its
     features are unbounded: normalisation hides this, but it makes the bonus scale drift.

**Verdict: no bug in the plumbing (tests, logging and the PPO baseline are fine), but the bonus scaling must
be fixed before the pilot.** Running the core experiments as they are would only show "curiosity hurts",
for reasons that have to do with the scaling and not with the methods.

### Proposed fixes (to be agreed before the pilot)

1. **Intrinsic-reward normalisation with a short memory** (exponential moving average instead of the
   whole history), so the bonus keeps a stable scale while the predictor improves.
2. **Bounded ICM features** (L2-normalised or LayerNorm), as several ICM re-implementations do.
3. **Pilot grid moved to smaller coefficients**, e.g. count {0.001, 0.003, 0.01, 0.03} and ICM/RND
   {0.05, 0.1, 0.3, 1.0} after fix 1, and judged on success *and* exploration.
4. **Check that the other environments really need exploration**: 1M steps of plain PPO on
   MultiRoom-N4-S5 and KeyCorridorS3R3. If PPO solves them too, move to harder variants
   (e.g. MultiRoom-N6, KeyCorridorS4R3), otherwise the core comparison cannot show what the bonuses add.
5. Then re-run this diagnosis with the fixes (same script) and compare with the table above.

---

## 2026-11-30 — Fixes to the bonus scaling

Code changes, following the diagnosis above. Nothing re-run yet: see "Diagnosis v2" below.

| # | Change | Where | Why |
|---|--------|-------|-----|
| 1 | Intrinsic rewards normalised with an **exponential moving average** of the std of their discounted sum (`--int-norm ema`, decay 0.95, memory ≈ 20 PPO updates ≈ 40k steps). The old whole-history estimate is still available with `--int-norm rff`. | `utils.EMAMeanStd`, `train.py` | The whole-history std kept the huge errors of the first rollouts, so the normalised bonus shrank to ≈0.0002–0.002 per step and became weaker than the extrinsic noise. |
| 2 | **ICM features L2-normalised** (unit length) by default; `--icm-feat-norm false` restores the original unbounded features. | `bonuses.ICM.features` | Unbounded features grew while the inverse model trained, so the raw bonus drifted into the hundreds–thousands. **Deviation from Pathak et al. 2017, to be stated in the report.** |
| 3 | **Lower provisional coefficients**: count 0.1 → 0.01, ICM / ICM-pixels / RND 0.5 → 0.1. | `train.DEFAULT_INT_COEF` | Count's weighted advantage was 5–10× the extrinsic one; ICM/RND collapsed while the bonus was large. |
| 4 | **Pilot grid moved down**: count {0.001, 0.003, 0.01, 0.03}, ICM and RND {0.05, 0.1, 0.3, 1.0}. | `sweep.py`, group `pilot` | Same reason; the old grid started where things already broke. |
| 5 | **Harder environment variants** available: `multiroom6` (MultiRoom-N6), `keycorridor4` (KeyCorridorS4R3), and an `envcheck` sweep group (plain PPO, 1M steps). | `envs.ENV_IDS`, `sweep.py` | Plain PPO solved DoorKey-8x8; we must check whether MultiRoom-N4-S5 and KeyCorridorS3R3 really need exploration. |
| 6 | Diagnostic runs are labelled by their tag in the analysis (e.g. `none[envcheck]`) and kept in `diagnosis*/` folders. | `analyze.py` | So they never get pooled with the real experiments in `runs/`. |
| 7 | New tests: ICM features have unit length; the EMA normaliser forgets an early large scale. | `tests/test_bonuses.py` | |

---

## 2026-11-30 — Diagnosis v2 (fixes + environment check)

`scripts/diagnose_v2_windows.bat` · data: `diagnosis_v2/runs/` · plots: `diagnosis_v2/results/`

1. **envcheck**: plain PPO, 1M steps, 1 seed on MultiRoom-N4-S5, KeyCorridorS3R3, MultiRoom-N6, KeyCorridorS4R3.
   Decision rule: an environment is useful for the core comparison only if plain PPO is clearly *not*
   solving it at 1M steps (success well below 1, no rising trend). If it is solved, replace it with the
   harder variant.
2. **diagnosis**: none / count / ICM / RND on DoorKey-8x8, 1M steps, 1 seed, with the fixes and the new
   default coefficients. Success criteria: no early collapse (forward actions not near 0, no-op fraction
   not near 1), `adv_int_std / adv_ext_std` staying in a sensible range instead of falling below 1, and
   success not worse than the first diagnosis. Compare with the table of the first diagnosis.

### Results

All 22 tests passed; all 8 runs finished.

![diagnosis v2](../diagnosis_v2/results/diagnosis_v2_overview.png)

*Solid lines: v2 (with the fixes). Dotted: v1. Last panel: plain PPO on the other environments.*

**Environment check (plain PPO, 1M steps, 1 seed)**

| environment | best success during training | verdict |
|-------------|------------------------------|---------|
| MultiRoom-N4-S5 | 0.00 | needs exploration → keep |
| KeyCorridorS3R3 | 0.03 | needs exploration → keep |
| MultiRoom-N6 | 0.00 | not needed (the easier variant already fails) |
| KeyCorridorS4R3 | 0.00 | not needed |

**DoorKey-8x8 with the fixes (1 seed, 1M steps)**

| method | best / final success | AUC | distinct states / episode (end) | behaviour |
|--------|----------------------|-----|---------------------------------|-----------|
| none (PPO) | 0.12 / 0.05 | 0.024 | ~88 | idle (90–100% no-op steps) between 200k and 650k steps, then wanders |
| count | **0.20** / 0.03 | **0.063** | ~82 (up to ~130) | explores the most: 29.6k distinct states vs 21k for PPO |
| ICM | 0.01 / 0.00 | 0.001 | ~43 | **spins in place**: 89% of actions are left/right turns |
| RND | 0.06 / 0.00 | 0.001 | ~26 | **idle**: 77–91% of steps change nothing, stays in the first room |

### What this means

1. **The main environments are the right ones.** Plain PPO does not solve MultiRoom-N4-S5 or KeyCorridorS3R3
   in 1M steps, so they are where a bonus can make the difference. The harder variants are not needed.
2. **The plain-PPO result on DoorKey-8x8 is not reproducible with one seed.** Same seed and same PPO code
   as v1 (the fixes do not touch PPO without a bonus), but this time it did not solve the task within 1M steps,
   while v1 solved it at ~500k. GPU training is not bit-for-bit deterministic, so "seed 0" is not the same run
   twice. DoorKey-8x8 sits on the edge of what plain PPO can do: **single-seed comparisons are unreliable;
   the pilot must use at least 3 seeds** (the core runs already use 5).
3. **The scaling fixes did what they were meant to.** The weighted intrinsic advantage is now of the same
   order as the extrinsic one for all three bonuses (`adv_int_std / adv_ext_std` ≈ 0.5–2), instead of 5–10×
   for count and ≪ 1 for RND.
4. **Count now helps a little**: most exploration and the highest success of the four (one seed, small numbers).
5. **ICM falls into a known trap: spinning.** With bounded features its bonus is highest after turning
   (≈0.11 vs 0.08 for moving forward): rotating the egocentric view is the hardest thing for the forward
   model to predict, so turning in place stays "interesting" forever. This is a real behaviour of ICM with
   egocentric views, not a scaling bug.
6. **The idle behaviour is not RND-specific.** Plain PPO also went idle for ~450k steps in v2 (and less in v1):
   without reward, PPO drifts towards actions that change nothing. RND does not pull the agent out of it, and
   its bonus is ≈3× higher after useless actions (pickup / drop / done ≈ 0.007 vs moves ≈ 0.0025). Likely
   cause: RND normalises the input per pixel, so frames that stare at a wall are statistically unusual and
   get larger prediction errors — the bonus then rewards staring at walls rather than new places.

### Open decisions (to agree before the pilot)

* **ICM spinning**: report it as a finding (it is exactly the kind of "curiosity gets distracted" behaviour
  the project is about), and/or try a stronger forward model (higher `--bonus-lr`) to see if it can learn the
  rotation and lose interest.
* **RND idling**: try per-channel instead of per-pixel observation normalisation (small code change, switchable).
* **Pilot**: at least 3 seeds per setting, on DoorKey-8x8 *and* MultiRoom-N4-S5.

---

## 2026-11-30 — Decisions after diagnosis v2; diagnosis v3

Roadmap written down in [ROADMAP.md](ROADMAP.md) (8 steps from here to the report).

**Decision (group):** the spinning behaviour of ICM is kept as a **result to report**: it is a concrete case of
"curiosity getting distracted" by something the agent itself controls (rotating its own view), which is the
question in the project title. In addition we test whether it is just a matter of the forward model being
too slow to learn the rotation.

`scripts/diagnose_v3_windows.bat` (runs both tests below) · data: `diagnosis_v3/runs/` · plots: `diagnosis_v3/results/`

### Test 1 — ICM learning rate (roadmap step 1), sweep group `icm_lr`

ICM on DoorKey-8x8, 1M steps, `bonus_lr` ∈ {1e-4 (current), 3e-4, 1e-3}, **3 seeds each** (9 runs, ≈1h40).
Labels in the analysis: `icm@lr0.0001`, `icm@lr0.0003`, `icm@lr0.001`.

Decision rule, fixed before running: a learning rate "fixes" spinning if, in at least 2 of 3 seeds, the share
of turning actions at the end of training drops clearly below the ~0.9 of the current setting (say < 0.6) and
distinct states per episode go up. If none does, ICM stays as it is and spinning goes in the report.

### Test 2 — RND observation normalisation (roadmap step 2), sweep group `rnd_norm`

**Decision (group):** test, as a switchable option, whether RND's preference for useless actions comes from
the per-pixel input normalisation (paper default) rather than from RND itself. New option
`--rnd-obs-norm pixel|channel` (default `pixel`, unchanged behaviour).

RND on DoorKey-8x8, 1M steps, per-pixel vs per-channel normalisation, 3 seeds each (6 runs, ≈1 h).
Labels: `rnd@pixel`, `rnd@channel`.

Decision rule, fixed before running: per-channel is adopted if, in at least 2 of 3 seeds, the no-op fraction
drops clearly (now ~0.8) and distinct states per episode go up compared with per-pixel. Otherwise RND keeps the
paper's normalisation and the idle behaviour goes in the report.

**Why 3 seeds:** the same PPO configuration solved DoorKey-8x8 at 500k steps in v1 and not within 1M in v2.
With one seed a method's effect cannot be told from luck; with two, a disagreement has no tie-breaker and the
95% t-interval is very wide (t ≈ 12.7 for n = 2, ≈ 4.3 for n = 3). Three seeds is the compromise for diagnoses
and the pilot; the final runs use five.

### Results (3 seeds per setting, 1M steps; all 24 tests passed, all 15 runs finished)

![diagnosis v3](../diagnosis_v3/results/diagnosis_v3_overview.png)

Per-seed numbers: `diagnosis_v3/results/per_seed_table.csv` (end of training = last 10% of steps).

| setting | turning actions (end) | no-op steps (end) | distinct states / episode (end) | final success (per seed) | AUC (mean) |
|---------|----------------------|-------------------|---------------------------------|--------------------------|------------|
| ICM, lr 1e-4 | 0.95 / 0.90 / 0.92 | 0.03–0.06 | 19 / 46 / 22 | 0 / 0 / 0 | 0.000 |
| ICM, lr 3e-4 | 0.92 / 0.90 / 0.93 | 0.04–0.05 | 34 / 36 / 28 | 0 / 0 / 0 | 0.003 |
| ICM, lr 1e-3 | 0.89 / 0.93 / 0.90 | 0.05–0.07 | 38 / 32 / 40 | 0 / 0 / 0.005 | 0.003 |
| RND, per pixel | 0.18 / 0.24 / 0.26 | **0.72 / 0.69 / 0.59** | 66 / 35 / 77 | 0.04 / 0 / 0.11 | 0.013 |
| RND, per channel | 0.14 / 0.34 / 0.36 | **0.81 / 0.08 / 0.56** | 38 / 23 / 61 | 0 / **1.00** / 0 | 0.103 |

(The "max success = 1.0" values in the raw table at the very start of some runs are an artefact of a
window with only one finished episode; they are ignored.)

### Decisions (applying the rules written before the runs)

* **ICM: no learning rate fixes spinning.** At every learning rate and in every seed, 89–95% of actions at the
  end of training are turns (threshold was < 0.6). A faster forward model does not make the rotation
  predictable enough. → **ICM keeps `bonus_lr = 1e-4`; spinning is reported as a result.**
* **RND: per-channel normalisation is not adopted.** The no-op fraction dropped clearly in only 1 of 3 seeds
  (seed 1: 0.69 → 0.08), it was similar in seed 2 (0.59 → 0.56) and worse in seed 0 (0.72 → 0.81); distinct
  states per episode went *down* in all three. The rule required 2 of 3. → **RND keeps the paper's per-pixel
  normalisation; the idle behaviour is reported.**
* Note for the report: the one per-channel seed that stopped idling also **solved DoorKey-8x8** (success 1.0
  from ~750k steps, AUC 0.29), which is why the mean AUC differs so much (0.103 vs 0.013). With 1 seed out of 3
  this cannot be separated from luck (plain PPO also solves DoorKey in some runs and not in others), so it does
  not change the decision; it is worth mentioning as an observation.

Both decisions keep the defaults already in the code, so **no code change is needed before the freeze**.

---

## 2026-11-30 — Open decisions before the freeze and the pilot

Two choices were left before roadmap step 3 (freeze) and step 4 (pilot). **Decided on 2026-11-30, see below.**

### A. Keep Count in the final experiments?

Count (bonus 1/√N on the true state) is **not in the submitted proposal**; it was added as a reference.

| | keep Count | drop Count |
|---|-----------|------------|
| Cost | +13 pilot runs (~3 h), +~25 final runs | — |
| For | so far the only bonus that explores well; a strong, simple reference; with the noisy TV it separates "novelty of the true state" (immune) from "novelty of the pixels" (`count-obs`, fooled) | stays exactly on the proposal |
| In the report | presented as an extra reference, not as a studied method | — |

### B. Pilot environments

The pilot only **tunes `int_coef`**; it is not a final result. MultiRoom-N4-S5 stays in the final (core)
experiments in every option below.

| option | runs (3 seeds, 2M steps) | time (laptop) | comment |
|--------|--------------------------|---------------|---------|
| 1. DoorKey-8x8 only | 39 (with Count) | ~9 h | DoorKey is where plain PPO sometimes succeeds, so differences between coefficients show up in success and AUC; it is also the noisy-TV environment |
| 2. DoorKey + reduced MultiRoom | 39 + 21 | ~14 h | on MultiRoom only the 2 best coefficients per method from DoorKey + plain PPO: checks that the choice transfers |
| 3. DoorKey + full MultiRoom | 39 + 39 | ~18 h | full grid on both |

Things to weigh:
* At 2M steps plain PPO never succeeded on MultiRoom (diagnosis v2, 1M steps); bonuses may also stay at zero
  success, so the full MultiRoom grid could give AUC ≈ 0 everywhere and choose nothing. Exploration metrics
  (distinct states) would still be informative.
* Tuning on one environment and applying the values to the others is common practice, but the best
  coefficient can depend on the environment (MultiRoom episodes are short and the rooms are many). Option 2
  is the cheap check for that.
* Time is the main cost: the final runs already need ~40–50 h.

### Decisions

* **A — Count is kept**, presented in the report as an **ideal reference**, not as a studied method. Reasons:
  1. It measures novelty exactly (on the true state), which ICM and RND can only approximate from pixels.
     This separates two explanations when ICM/RND fail: a bad *approximation of novelty* (Count works, they do
     not) or a limit of bonus-driven exploration in general (everything fails).
  2. With the noisy TV, Count on the true state is immune by construction while `count-obs` (exact pixel
     frames) is fooled: the pair isolates the mechanism "the TV fools any pixel-based novelty measure".
  3. So far it is the only bonus that explores well (~100–130 distinct states per episode vs 20–45).
  4. Cheap to run (no networks). Caveat for the report: it uses privileged information (the true state).
* **B — Pilot option 2**: full grid on DoorKey-8x8 + a reduced check on MultiRoom-N4-S5 (~14 h).

---

## 2026-11-30 — Code frozen (`v1.0-frozen`) and pilot ready

Roadmap step 3. The methods (PPO, Count, ICM, ICM-pixels, RND, the noisy TV, the analysis) are frozen at git
tag **`v1.0-frozen`**. From here on only configuration changes: the `int_coef` values chosen by the pilot
(step 5). Settings fixed by the diagnoses: ICM `bonus_lr = 1e-4` with L2-normalised features; RND per-pixel
normalisation (paper); intrinsic rewards normalised with an EMA of the std (decay 0.95).

### Pilot (roadmap step 4)

`scripts/pilot_windows.bat` (~14 h, restartable) · data: `runs/pilot/` · plots: `results/pilot/` ·
choices: `runs/pilot/pilot_choice.json`, `runs/pilot/final_choice.json`

1. **DoorKey-8x8**, 2M steps, 3 seeds: Count {0.001, 0.003, 0.01, 0.03}, ICM {0.05, 0.1, 0.3, 1.0},
   RND {0.05, 0.1, 0.3, 1.0}, plain PPO (39 runs).
2. `python -m curiosity.pilot_select` ranks each bonus's values by mean AUC over seeds (ties within 0.01 broken
   by more distinct states per episode) and keeps the **2 best**.
3. **MultiRoom-N4-S5**, 2M steps, 3 seeds: those 2 values per bonus + plain PPO (21 runs).
4. `python -m curiosity.pilot_select --final` picks one value per bonus: higher MultiRoom AUC; if tied within
   0.01 (e.g. both ≈ 0), more distinct states per episode on MultiRoom (≥ 5% difference); otherwise the DoorKey
   winner. It prints the `DEFAULT_INT_COEF` line for step 5.

ICM-pixels is not in the pilot (it is an ablation of ICM): it uses ICM's coefficient.

To avoid running the laptop for ~15 h in a row, the pilot can also be run as **5 sessions of ~2.5–3.5 h**
(`scripts/pilot_session1…5_*.bat`, table in ROADMAP.md). The selection refuses to run until the DoorKey part is
complete (all values × 3 seeds), so sessions cannot be mixed up.

### Results (60 runs, all finished; tests passed before every session)

![pilot](../results/pilot/pilot_overview.png)

Per-seed numbers: `results/pilot/per_seed_table.csv`; curves: `results/pilot/curves_*.png`;
choices: `runs/pilot/pilot_choice.json`, `runs/pilot/final_choice.json`.

**DoorKey-8x8 (mean over 3 seeds, 2M steps)**

| method | int_coef | AUC | final success | distinct states / episode |
|--------|----------|-----|---------------|---------------------------|
| PPO (none) | — | 0.05 | 0.33 | 24 |
| Count | 0.001 / **0.003** / 0.01 / 0.03 | 0.25 / **0.53** / 0.21 / 0.04 | 0.44 / **1.00** / 0.36 / 0.03 | 65 / 21 / 53 / 78 |
| ICM | **0.05** / 0.1 / 0.3 / 1.0 | **0.22** / 0.15 / 0.18 / 0.00 | **0.33** / 0.33 / 0.33 / 0.00 | 22 / 28 / 30 / 35 |
| RND | 0.05 / 0.1 / 0.3 / 1.0 | 0.63 / 0.54 / 0.53 / **0.66** | 1.00 / 1.00 / 1.00 / 0.97 | 19 / 19 / 20 / 28 |

**MultiRoom-N4-S5 check (2 best values per bonus, 3 seeds, 2M steps)**

| method | int_coef | AUC | final success | distinct states / episode |
|--------|----------|-----|---------------|---------------------------|
| PPO (none) | — | 0.00 | 0.00 | 13 |
| Count | 0.001 / **0.003** | 0.00 / 0.00 | 0 / 0 | 29 / **35** |
| ICM | **0.05** / 0.3 | 0.00 / 0.00 | 0 / 0 | 7 / 7 |
| RND | **0.05** / 1.0 | **0.45** / 0.10 | **1.00** / 0.10 | 34 / 39 |

### Decisions (roadmap step 5, rules applied by `pilot_select`)

| bonus | chosen int_coef | why |
|-------|-----------------|-----|
| Count | **0.003** | best on DoorKey; tied at 0 success on MultiRoom, more distinct states (35 vs 29) |
| ICM | **0.05** | best on DoorKey; tied on MultiRoom (both ≈ 0), DoorKey winner kept |
| RND | **0.05** | 2nd on DoorKey (0.63 vs 0.66, within noise), clearly best on MultiRoom (0.45 vs 0.10) — the MultiRoom check changed the choice |
| ICM-pixels | 0.05 | not tuned (ablation), uses ICM's value |

Set in `curiosity/train.py` (`DEFAULT_INT_COEF`), tag **`v1.1-final-config`**.

### What the pilot already shows (to confirm with 5 seeds)

* **RND is the clear winner so far**: it solves DoorKey-8x8 in every seed and **solves MultiRoom-N4-S5**
  (success ≈ 1 in all 3 seeds at 2M steps), where plain PPO, Count and ICM never succeed. With well-scaled
  bonuses the idle behaviour seen in the 1M-step diagnoses does not prevent learning at 2M steps.
* **Count** solves DoorKey with the right coefficient (all 3 seeds) but not MultiRoom at 2M steps: exploring
  the true state space is not enough there within this budget.
* **ICM** succeeds in only 1 of 3 seeds on DoorKey and explores very little on MultiRoom (7 distinct states
  per episode, less than plain PPO): consistent with the spinning behaviour.
* **The coefficient matters a lot**: Count goes from AUC 0.53 to 0.04 between 0.003 and 0.03; ICM collapses at 1.0.

---

## 2026-12-01 — Final runs: budget and sessions

Measured in the pilot (4 runs in parallel on the laptop), minutes per 2M steps: PPO ~35, Count ~41,
RND ~71, ICM ~77. Estimated cost of the final runs with the planned budgets:

| group | runs | budget | estimated time |
|-------|------|--------|----------------|
| core DoorKey-8x8 | 20 | 2M | ~5 h |
| core MultiRoom-N4-S5 | 20 | 5M | ~12 h |
| core KeyCorridorS3R3 | 20 | 10M | ~23 h |
| noisy TV (DoorKey, 6 settings) | 30 | 2M | ~7 h |
| ICM-pixels clean (DoorKey) | 5 | 2M | ~1.5 h |
| **total** | **95** | | **~48 h ≈ 16 sessions of 3 h** |

KeyCorridor alone is about half of the total.

### Decision

* **Option 1: the full plan** (budgets unchanged: 2M / 5M / 10M steps, 5 seeds), **on the group laptop only**,
  deadline for the whole project: mid-January 2027
* Work split into **sessions of ~3 hours**, as long as this does not change the results.

Because single KeyCorridor runs of ICM and RND take 6–6.5 h, sessions of 3 h need runs that can be paused and
resumed. Training was made **resumable** (`curiosity/train.py`, `--deadline`, `--checkpoint-every`;
`curiosity/sweep.py --session-hours`):

* the checkpoint stores everything needed to continue the same run: networks and optimisers (PPO and the bonus),
  intrinsic-reward normalisers, Count table and RND observation statistics, episode statistics, the random-number
  generators and **the environments themselves** (pickled), so a paused run continues the same episodes;
* this is infrastructure only: **the methods, hyperparameters and coefficients are unchanged** (`v1.1-final-config`);
* a new test pauses a run after its first update, resumes it and checks that it ends with the same number of updates
  and steps as an uninterrupted run;
* GPU training is not bit-for-bit deterministic anyway, so a resumed run is as valid as any other run of the same seed.

Fix found by the new test on the first session (2026-12-01): the checkpoint was loaded straight onto the GPU,
which moved the saved random-generator states there too, and PyTorch only accepts them on the CPU
(`TypeError: RNG state must be a torch.ByteTensor`). The checkpoint is now loaded on the CPU; networks and
optimiser states are copied to the GPU when they are loaded into the models. No run had started (the session stops
when a test fails), so no result is affected. The tag `v1.2-final-runs` points to the fixed commit.

All 95 final runs are produced with the same code (tag **`v1.2-final-runs`**). Script: `scripts/final_session.bat`
(see "Final runs" in ROADMAP.md).

## 2026-12-02 — First 3 final sessions checked; run check script

**Check of sessions 1–3** (28/95 runs finished, 2 paused, 0 failed): every finished run has exactly the planned
number of updates (976 on DoorKey, 2441 on MultiRoom), updates are consecutive with no repeats or gaps, also in the
8 runs that were paused and resumed once (ICM DoorKey s2–s4, RND DoorKey s0, PPO MultiRoom s0–s3); no Python
errors; every run uses the coefficients chosen by the pilot. Early results (not final):

| Env | Method | Seeds | Final success (mean) | Min – max over seeds |
|---|---|---|---|---|
| DoorKey | PPO | 5 | 0.62 | 0.02 – 1.00 |
| DoorKey | Count | 5 | 0.98 | 0.89 – 1.00 |
| DoorKey | ICM | 5 | 0.40 | 0 – 1.00 |
| DoorKey | RND | 5 | 0.80 | 0 – 1.00 |
| MultiRoom | PPO | 5 | 0.00 | 0 – 0 |
| MultiRoom | Count | 3 of 5 | 0.13 | 0 – 0.36 |

(Final success = mean `success_rate` over the last 10% of training.) With 5 seeds the spread between seeds is large
for PPO, ICM and RND on DoorKey: this is why the final runs use 5 seeds instead of the 3 of the pilot.

**New script `scripts/check_runs.bat`** (`curiosity/check_runs.py`, test `tests/test_check_runs.py`): the same
technical checks, run locally between sessions; it prints OK or the problems (see "Final runs" in ROADMAP.md).

**Fix found while writing it**: if a session is killed abruptly (window closed, PC switched off) between two
periodic checkpoints, `progress.csv` keeps rows logged after the last checkpoint; on resume those updates are run
again and would have been logged twice. On resume, rows after the checkpoint are now dropped before continuing.
This had not happened in any run so far (all pauses were clean, at the session deadline), so no result is
affected; the pause/resume test now covers this case. Infrastructure only: methods and hyperparameters unchanged.

## 2026-12-06 — Final results: 95/95 runs (roadmap steps 6–7)

**Script**: `scripts/final_session.bat`, 19 sessions of ~3 h between 2026-12-01 and 2026-12-06, 0 failed runs;
`scripts/check_runs.bat` OK on all 95 runs (updates consecutive across every pause/resume, finished runs have
exactly the planned number of updates, no errors, no NaN). Code: tag `v1.2-final-runs` + the resume fix of
2026-12-02. **Data**: `runs/core/`, `runs/noisy/`, `runs/pixels/` (config, progress.csv, done.json).
**Tables and figures**: `results/final/` (`summary.md`, `degradation.md`, `per_seed_doorkey.csv`,
`fig1_noisy_tv.png`, `fig2_core_curves.png`, `fig3_rnd_distraction.png`, per-environment curves), made with
`python -m curiosity.analyze --runs-root runs --tags core noisy pixels --out results/final` and
`python -m curiosity.final_figures --runs-root runs --out results/final`.

Numbers: final success = mean success rate over the last 10% of training, per seed; mean over 5 seeds ± half-width
of the 95% t-interval; "solved" = seeds with final success > 0.5.

### Core: no TV (3 environments × 4 methods × 5 seeds)

| Env | PPO | Count | ICM | RND |
|---|---|---|---|---|
| DoorKey-8x8 | 0.62 ± 0.53 (3/5) | **0.98 ± 0.06 (5/5)** | 0.40 ± 0.68 (2/5) | 0.80 ± 0.55 (4/5) |
| MultiRoom-N4-S5 | 0.00 (0/5) | 0.28 ± 0.53 (1/5) | 0.00 (0/5) | **1.00 ± 0.00 (5/5)** |
| KeyCorridorS3R3 | 0.01 (0/5) | 0.00 (0/5) | 0.00 (0/5) | **1.00 ± 0.00 (5/5)** |

* RND solves the two harder environments on every seed (no other method more than 1/5), MultiRoom in ~1 M steps and
  KeyCorridor in ~1.9 M of 10 M.
* Count visits by far the most distinct states per episode on KeyCorridor (147 vs 26–31) but never solves it:
  exploring every state is not the same as finding the key → door → ball sequence.
* ICM visits fewer states than PPO alone on MultiRoom (7 vs 18) and KeyCorridor (14 vs 31): the spinning in
  place found in the diagnoses (2026-11) persists with the final configuration.

### Noisy TV: DoorKey-8x8, local TV vs no TV (5 seeds)

| Method | Success, no TV | Success, TV | AUC ratio TV/no TV (bootstrap 95% CI) | TV in view (with TV) |
|---|---|---|---|---|
| PPO | 0.62 (3/5) | 0.61 (3/5) | 1.72 [0.39, 8.86] | 0.35 |
| Count (true state) | 0.98 (5/5) | 0.76 (4/5) | 1.07 [0.47, 1.85] | 0.35 |
| Count (pixels) | — | **0.00 (0/5)** | — | **0.84** |
| ICM | 0.40 (2/5) | 0.20 (1/5) | 0.52 [0.00, 76.9] | 0.40 |
| ICM-pixels | 0.60 (3/5) | 0.93 (5/5) | 1.07 [0.45, 3.82] | 0.35 |
| RND | 0.80 (4/5) | **0.00 (0/5)** | **0.009 [0.004, 0.020]** | **0.98** |

* **RND gets distracted, completely.** All 5 seeds stop solving the task; by ~0.75 M steps the agent keeps the
  TV in view 98% of the time (PPO: 35%), and its actions switch from walking (`forward` 49% without TV) to the
  actions that do not move it (`pickup`, `drop`, `toggle`, `done`, ~94% together; `forward` 0%): it parks in front
  of the TV and watches. The ratio interval excludes 1 by a wide margin: this is the clearest result of the project.
* **Count on raw observations** (control) is captured the same way (TV in view 84%, success 0): every noisy frame
  is a new observation, so its count stays at 1. **Count on the true state** ignores the TV by construction and
  is not attracted (35% TV in view, same as PPO); its drop from 5/5 to 4/5 seeds is within noise (ratio CI
  includes 1).
* **ICM** is inconclusive: 1/5 seeds with TV vs 2/5 without, slightly more TV in view (40%), but the interval is
  very wide because ICM already fails on most seeds without TV.
* **ICM-pixels is not distracted** in our setting (TV in view 35%, success 0.93). Possible reason, not tested:
  the TV covers one 8×8 tile of the 56×56 image (~2% of the pixels), so its unpredictability is a small part of
  the forward model's pixel error, whereas RND normalises every pixel separately (per-pixel statistics, clip ±5),
  which turns the noisy tile into a large, always-new input. This is a hypothesis to state as such in the report.

**Answer to the project question** ("Does curiosity get distracted?"): yes for novelty bonuses that look at raw
observations — RND and counting pixels — which are fully captured by a local noisy TV on DoorKey-8x8; no for a
count on the true state and, in this setting, for both ICM variants. RND is at the same time the best explorer
without the TV, so the trade-off is sharp.

**Limits to state in the report**: 5 seeds and a success rate that is mostly 0 or 1 per seed give wide intervals
(only RND's and Count-pixels' collapses are clear-cut); one TV size and one environment for the noisy-TV test;
ICM features and RND observation normalisation as chosen in the diagnoses (2026-11).

**Next (step 8)**: demo GIFs with `curiosity.inspect_policy` (RND with TV, RND without TV, Count), report, slides.

## 2026-12-06 — Demo replays, report and slides (roadmap step 8)

**Script**: `scripts/demo_windows.bat` (first runs the replay test, then `curiosity.inspect_policy` on 8 final
agents, 20 episodes each, stochastic policy, evaluation seeds from 10000). **Output**: `results/demo/<agent>/`
(`episode_0.gif`, `actions.png`, `heatmap.png`, `int_reward.png` for learned bonuses, `summary.json`) and
`results/demo/fig4_demo_frames.png` (two frames for the report).

**Fix to the replay GIFs** (`curiosity/inspect_policy.py`): the first version drew only MiniGrid's full map, where
the noisy TV does not exist (it lives only in the observation), so RND's GIF showed an agent standing still for no
visible reason. Each frame now has two panels: the full map with the TV cell outlined in magenta (noise while it is
in the agent's view) and, beside it, the 56×56 image the agent receives. Drawing only; the agents, the statistics
and every training result are unchanged.

| Agent (seed) | Success (20 ep.) | Mean length | Steps not moving | Behaviour |
|---|---|---|---|---|
| RND, DoorKey, no TV (s0) | 20/20 | 19 | 0% | key, door, goal |
| RND, DoorKey, TV (s0) | 0/20 | 640 (limit) | 92% | turns to the TV and stays facing it |
| Count, DoorKey, TV (s1) | 20/20 | 19 | 0% | solves, TV ignored |
| Count-pixels, DoorKey, TV (s0) | 0/20 | 640 (limit) | 99% | stays facing the TV |
| ICM-pixels, DoorKey, TV (s0) | 20/20 | 19 | 0% | solves, TV ignored |
| ICM, MultiRoom (s0) | 0/20 | 120 (limit) | 0% | 99% of actions are turns: spins in place |
| RND, MultiRoom (s0) | 20/20 | 39 | 0% | opens every door, reaches the goal |
| RND, KeyCorridor (s0) | 20/20 | 24 | 0% | key, door, ball |

The replays confirm the training metrics: RND and the frame count park in front of the TV, the other bonuses go
past it; ICM's poor exploration on MultiRoom is spinning in place.

**Report and slides** (English) drafted from these results: abstract, methods, setup, results with and without
the TV, behaviour of the trained agents, discussion, limitations, references, plus a section on the
**differences from the original ICM paper** (Pathak et al. 2017), checked against the paper:

| Aspect | Pathak et al. (2017) | This project |
|---|---|---|
| RL algorithm | A3C (policy loss weight λ = 0.1, β = 0.2) | PPO with extrinsic and intrinsic value heads, β = 0.2 |
| Environments | VizDoom (MyWayHome), Super Mario Bros | MiniGrid DoorKey-8x8, MultiRoom-N4-S5, KeyCorridorS3R3 |
| Observations | 42×42 grayscale, 4 stacked frames | 56×56 RGB egocentric, 1 frame |
| Methods | ICM, ICM-pixels, A3C, VIME, TRPO | ICM, ICM-pixels, PPO, RND, true-state count, frame count |
| Bonus scale | fixed η | running-std normalisation, coefficient tuned per method in the pilot |
| ICM features | unnormalised | L2-normalised (2026-11-30 diagnosis) |
| Noise | fixed white noise over 40% of the image, always visible | local TV in one cell (~2% of the image), can be sought |
| Statistics | learning curves | 5 seeds, 95% t-intervals, bootstrap AUC ratio |

The paper tests whether ICM ignores noise it is forced to see (ICM-pixels fails there, ICM does not); this project
tests whether a bonus pulls the agent toward noise it can choose to watch. It is an extension, not a reproduction;
`--tv global` (fixed noise) is implemented but not in the final runs.

## 2026-12-06 — Do the results make sense? Check per method; report and slides as PDF

**Files**: `docs/RESULTS_ANALYSIS.md` (full check, English), section 11 of `docs/SPIEGAZIONE_PROGETTO.md` (Italian
summary), `docs/deliverables/report.pdf` (12 pages, A4) and `docs/deliverables/slides.pdf` (13 slides).

**Verdict**: the results are coherent. The two controls behave as designed — PPO is not affected by the TV
(negative control) and the frame count is captured (positive control). RND, both counts and PPO agree with
published work: RND is reported susceptible to noisy TVs in MiniGrid by Mavor-Parker et al. (2022), while the RND
paper (Burda et al., 2018b) argues only for robustness to stochastic *transitions* and does not test random
observations; counts and RND solve the easier MiniGrid tasks in Raileanu & Rocktäschel (2020). ICM is the exception:
it fails where earlier MiniGrid work reports success, most likely because of pixel input, short budgets, the
L2-normalised features and egocentric turns (not tested one by one). ICM-pixels is not comparable with Pathak et al.
(2017), whose noise covered 40% of the image.

**New evidence from the replays** (`results/demo/*/summary.json`, raw bonus of the final networks):
RND with the TV still receives ~0.041 per step vs ~0.0004 without the TV (~100×); ICM on MultiRoom receives 0.15
(left) and 0.24 (right) after a turn vs 0.019 after a forward step (8–13×). Both are now in the report's Discussion.

**Report** gained a "Consistency with prior work, method by method" subsection and two references (Mavor-Parker
et al. 2022; Raileanu & Rocktäschel 2020). **Slides PDF** is rendered from the deck's own slide files with headless
Chrome, so the headings use Inter instead of Space Grotesk and the demo GIFs appear as single frames; the live deck
keeps the animations.

## 2026-12-06 — Slides with animated demo GIFs

A PDF cannot play animations, so the demo slide of `slides.pdf` shows still frames. Two more versions of the same
13 slides are in `docs/deliverables/`:

* `slides_with_gifs.pptx`: each slide is a full-slide picture of the deck; on the Demo slide the three replays (RND
  without the TV, RND with the TV, Count with the TV) are real animated GIFs placed over it, which play in
  PowerPoint's slideshow (and in Google Slides). Speaker notes are included. Text is not editable in this version:
  edit the live deck instead and rebuild.
* `slides_with_gifs.html`: one self-contained file (images embedded) that shows all slides one under the other and
  plays the GIFs in any browser; on GitHub, download it first (GitHub does not render HTML).

Both are rendered from the deck's slide files with headless Chrome, so headings use Inter instead of Space Grotesk.
The RND-with-TV GIF is cut to its first 160 frames to keep the file small; the agent's behaviour is the same for
the rest of the episode (`results/demo/rnd_doorkey_noisy_tv/episode_0.gif` has the full 297 frames).

## 2026-12-22 — Corrections to the documents

No code, run or result changed.

* **MultiRoom has 6 rooms, not 4.** `MiniGrid-MultiRoom-N4-S5-v0` generates 6 rooms (5 doors) despite the "N4" in its
  name: checked on 200 resets with MiniGrid 3.3.0. It fits the 120-step limit (20 per room) and the 5 doors opened in
  the RND replays. The report, the slides (all three files) and `SPIEGAZIONE_PROGETTO.md` said four rooms; now fixed.
* **`report.pdf`**: the advantage formula in Section 2 was printed as LaTeX source; it is now typeset.
* **README**: the intrinsic coefficients were still the ones from before the pilot (count 0.01, others 0.1). It now gives
  the values used in the final runs (count 0.003, others 0.05).
* **Status table** above: weeks 3–6 marked as done.
* **`SPIEGAZIONE_PROGETTO.md`**: the choice to keep Count, section 9 and section 10 now describe the finished project.

## 2026-12-22 — Authors and a further limitation

* The report and the slide cover now name the group: Francesca Forghieri, Davide Timperi, Alexandru Vivian Pita.
* **Pilot and final seeds overlap** (added to Section 7 of the report). The pilot used seeds 0–2, which are also among
  the final seeds 0–4, so tuning and evaluation are not fully independent.
* **The same seed does not reproduce a run exactly.** 12 DoorKey-8x8 runs exist in both `runs/pilot/` and `runs/core/`
  with the same method, coefficient and seed (PPO, Count 0.003, ICM 0.05, RND 0.05; seeds 0–2). Their `progress.csv`
  differ within the first 4 updates, and 4 of 12 change outcome (final success above or below 0.5): PPO seeds 0 and 1,
  ICM seeds 0 and 1. All Count and RND pairs agree (solved both times).

---

## How to add an entry

Copy the structure above: date and title, the script or command, where the data and plots are,
what was run (methods, seeds, steps), what came out (numbers + one plot), and a verdict with the decision
taken. Commit the data folder, the plots and this file together.
