# RL_CuriosityProject — Does Curiosity Get Distracted?

Intrinsic motivation with **ICM** (Pathak et al. 2017, [arXiv:1705.05363](https://arxiv.org/abs/1705.05363))
and **RND** (Burda et al. 2018) on sparse-reward MiniGrid, with a **noisy-TV** distractor test.

**Roadmap: [`docs/ROADMAP.md`](docs/ROADMAP.md) · project log with all results so far: [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md) ·
the project explained from scratch, study notes in Italian: [`docs/SPIEGAZIONE_PROGETTO.md`](docs/SPIEGAZIONE_PROGETTO.md).**

All methods share the same PPO learner and differ only in the exploration bonus:

| method        | intrinsic reward                                                                 |
|---------------|----------------------------------------------------------------------------------|
| `none`        | — (PPO baseline, the reference number)                                           |
| `count`       | `1/sqrt(N(s'))` on the true state (`--count-on obs`: on exact observations)      |
| `icm`         | forward-model error in features learned by the inverse model                     |
| `icm_pixels`  | ablation: forward model predicts the next frame in pixel space, no inverse model |
| `rnd`         | error of a predictor imitating a fixed random network                            |

Environments: `doorkey` (DoorKey-8x8), `multiroom` (MultiRoom-N4-S5), `keycorridor` (KeyCorridorS3R3),
plus `doorkey5` (DoorKey-5x5) as a sanity check and the harder `multiroom6` (MultiRoom-N6) and
`keycorridor4` (KeyCorridorS4R3) in case plain PPO solves the main ones. Observations are egocentric RGB images (56×56×3).

## Noisy TV (`--tv`)

| mode     | what happens                                                                                       |
|----------|-----------------------------------------------------------------------------------------------------|
| `global` | one fixed tile of the image is random noise at every step (uniform, does not attract the agent)    |
| `local`  | **main setting**: a TV on a random reachable floor cell shows noise whenever it is visible          |
| `action` | like `local`, but noise only when the agent uses the unused `done` action ("changing the channel") |

The TV only changes observations. Rewards, dynamics and the true-state hash used for counting and for the
"distinct states" metric are unaffected.

## Results (final runs, 95 runs, 5 seeds each)

**Report and slides (PDF): [`docs/deliverables/report.pdf`](docs/deliverables/report.pdf) ·
[`docs/deliverables/slides.pdf`](docs/deliverables/slides.pdf) · slides with the animated demo GIFs:
[`slides_with_gifs.pptx`](docs/deliverables/slides_with_gifs.pptx) (PowerPoint, plays in slideshow) and
[`slides_with_gifs.html`](docs/deliverables/slides_with_gifs.html) (download and open in a browser).** Full tables:
[`results/final/summary.md`](results/final/summary.md) and [`results/final/degradation.md`](results/final/degradation.md);
method-by-method check against our own metrics and published work: [`docs/RESULTS_ANALYSIS.md`](docs/RESULTS_ANALYSIS.md);
discussion in `docs/PROJECT_LOG.md` (2026-12-06).

* **Without the TV**, RND solves MultiRoom-N4-S5 and KeyCorridorS3R3 on all 5 seeds (no other method more than 1/5);
  Count is best on DoorKey-8x8; ICM never solves the two harder environments.
* **With the local noisy TV**, RND collapses: success 0/5 seeds, the agent keeps the TV in view 98% of the time
  and stops walking. Counting raw observations (Count-pixels) is captured the same way. Count on the true state,
  ICM-pixels and plain PPO are not attracted by the TV; ICM is inconclusive (wide interval).

![Noisy TV](results/final/fig1_noisy_tv.png)
![Core](results/final/fig2_core_curves.png)
![RND and the TV](results/final/fig3_rnd_distraction.png)

## Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
```

On Colab use `notebooks/colab.ipynb`.

## Running

```bash
# a single run
python -m curiosity.train --env doorkey --method icm --seed 0 --total-steps 2000000
python -m curiosity.train --env doorkey --method rnd --tv local --seed 0

# the experiment matrix from the plan (finished runs are skipped)
python -m curiosity.sweep --group sanity            # week 1: PPO must solve DoorKey-5x5
python -m curiosity.sweep --group envcheck          # PPO alone, 1M steps: do the envs need exploration?
python -m curiosity.sweep --group diagnosis         # every method on DoorKey, 1M steps, 1 seed
python -m curiosity.sweep --group pilot             # int_coef sweep on DoorKey-8x8, 3 seeds
python -m curiosity.pilot_select                    # rank the values, keep the 2 best per bonus
python -m curiosity.sweep --group pilot_mr          # check those 2 on MultiRoom-N4-S5
python -m curiosity.pilot_select --final            # final int_coef per bonus
python -m curiosity.sweep --group core  --parallel 2
python -m curiosity.sweep --group noisy --parallel 2
python -m curiosity.sweep --group pixels
python -m curiosity.sweep --group core --dry-run    # print the commands only

# analysis: curves with 95% CI, summary table, noisy-TV degradation
python -m curiosity.analyze --runs-root runs --out results

# final runs in sessions of 3 hours (resumable; run the same command again to continue)
python -m curiosity.sweep --group all --parallel 4 --session-hours 3
python -m curiosity.analyze --runs-root runs --tags core noisy pixels --out results/final
```

Training is resumable: `--deadline <unix time>` saves `checkpoint.pt` and stops at the first PPO update after that
time; running the same command again continues the run. `--checkpoint-every N` also saves every N updates.

Every `curiosity.train` flag can be passed through `curiosity.sweep` too (e.g. `--frame-stack 4`).
Step budgets are in `curiosity/sweep.py` (`STEPS`); the intrinsic coefficients chosen by the pilot are
in `curiosity/train.py` (`DEFAULT_INT_COEF`). These are the values used for the final runs.

## Outputs

Each run writes `runs/<group>/<env>__<method>__tv-<tv>__s<seed>/` with `config.json`,
`progress.csv` (one row per PPO update), `model.pt` and `done.json`.

Logged per update: `success_rate`, `return_mean`, `ep_len_mean` (rolling window of the last 100 training
episodes), `ep_distinct_states` (distinct true states per episode), `distinct_states_total`,
`tv_in_view_frac`, raw and normalised intrinsic reward, PPO and bonus losses (e.g. ICM inverse-model
accuracy), `sps`, and diagnostics: action frequencies (`act_left` … `act_done`), `noop_frac` (steps that
leave the true state unchanged) and the scale of the extrinsic and weighted intrinsic advantages
(`adv_ext_std`, `adv_int_std`).

`curiosity.analyze` reports, as mean ± 95% t-interval over seeds: final success (last 10% of training),
area under the success curve, steps to 80% success, distinct states per episode, fraction of time with the
TV in view, and the degradation ratio AUC(noisy) / AUC(clean) with a bootstrap CI.

## Sharing results through git

`config.json`, `progress.csv` and `done.json` of every run are tracked (a few hundred KB per run),
and so is `results/`. Models (`*.pt`) and `stdout.log` are ignored. Workflow for the group:

1. each member runs their share of the matrix (e.g. one `--group` each, or `--only-env`);
2. `git add runs results && git commit -m "runs: <group>" && git pull --rebase && git push`;
3. whoever writes the report pulls and runs `python -m curiosity.analyze --runs-root runs --out results`.

Run folders are named by env, method, TV mode and seed, so runs from different machines never collide.
Do not run the same group/seed on two machines.

## Windows one-click scripts (`scripts/`)

| script | what it does | output |
|--------|--------------|--------|
| `setup_windows.bat` | venv, PyTorch with CUDA, requirements, tests | `setup_log.txt` |
| `sanity_windows.bat` | week-1 check: PPO alone on DoorKey-5x5, 300k steps | `runs/sanity`, `results/sanity` |
| `smoke_windows.bat` | every method on DoorKey-8x8, 200k steps, 4 in parallel | `runs_smoke/` (not tracked) |
| `diagnose_windows.bat` | every method on DoorKey-8x8, 1M steps, then policy inspection (first diagnosis) | `diagnosis/` |
| `final_session.bat` | roadmap steps 6–7: the 95 final runs, one ~3 h session per double-click, resumable; repeat until "ALL DONE" | `runs/core`, `runs/noisy`, `runs/pixels`, `results/final/` |
| `demo_windows.bat` | roadmap step 8: replays 8 trained agents (RND with/without TV, Count, Count-pixels, ICM-pixels, MultiRoom, KeyCorridor) and copies GIF, plots and summary | `results/demo/<name>/` |
| `check_runs.bat` | technical check of the final runs between two sessions (pauses/resumes, errors, NaN); prints OK or the problems | `check_log.txt` (not tracked) |
| `pilot_session1…5_*.bat` | roadmap step 4 split into 5 sessions of ~3 h (see `docs/ROADMAP.md`) | `runs/pilot/`, `results/pilot/` |
| `pilot_windows.bat` | the whole pilot in one go (~14 h, restartable) | `runs/pilot/`, `results/pilot/` |
| `diagnose_v3_windows.bat` | roadmap steps 1–2: ICM with three forward-model learning rates, RND with per-pixel vs per-channel normalisation, 3 seeds, 1M steps | `diagnosis_v3/` |
| `diagnose_v2_windows.bat` | after the fixes: PPO alone on MultiRoom/KeyCorridor (+ harder variants) and every method on DoorKey-8x8, 1M steps, inspection | `diagnosis_v2/` |

## Looking at a trained agent

```bash
python -m curiosity.inspect_policy --run-dir runs/core/doorkey__icm__tv-none__s0 --episodes 20
```

Writes `inspect/` inside the run folder: action frequencies, a visit heatmap, the intrinsic reward along an
episode, a GIF of one episode and `summary.json`. The GIF has two panels: left, the full map (with a noisy TV, its
cell is outlined in magenta and shows noise while it is in the agent's view); right, the image the agent receives.

Replays of 8 final agents (RND with and without the TV, Count, Count-pixels, ICM-pixels, ICM on MultiRoom, RND on
MultiRoom and KeyCorridor) are in [`results/demo/`](results/demo), made with `scripts/demo_windows.bat`.

![RND watching the TV, Count ignoring it](results/demo/fig4_demo_frames.png)

## Implementation notes

* PPO (CleanRL-style): 16 envs × 128 steps, 4 epochs, 4 minibatches, clip 0.2, entropy 0.01, LR annealing.
* Two value heads: extrinsic (episodic) and intrinsic (non-episodic, `--int-episodic` to change);
  advantage = `ext_coef * A_ext + int_coef * A_int`.
* Intrinsic rewards of ICM / ICM-pixels / RND are divided by the std of their discounted sum, as in the
  RND paper, but the std is an **exponential moving average** (`--int-norm ema`, `--int-norm-decay 0.95`,
  memory ≈ 20 PPO updates) instead of a whole-history estimate (`--int-norm rff`). Count rewards are left
  raw (`--norm-int` to override). Reason: see the 2026-11-30 diagnosis in the project log.
* ICM features are trained only by the inverse loss; the forward model works on detached features.
  Loss = `(1-β) L_inv + β L_fwd`, β = 0.2. Features are **L2-normalised** by default
  (`--icm-feat-norm false` for the original, unbounded features).
* RND observation normalisation: per pixel (`--rnd-obs-norm pixel`, as in the paper, default) or per
  colour channel (`--rnd-obs-norm channel`).
* Intrinsic coefficients (`DEFAULT_INT_COEF`), fixed by the pilot: count 0.003, ICM and RND 0.05. ICM-pixels was
  not tuned and uses ICM's value.
* RND sees the latest frame, normalised per pixel and clipped to [-5, 5].
* Success and return are measured on training episodes (stochastic policy).
* The original ICM paper uses A3C; here every method uses PPO, as in Burda et al. 2018.

## Layout

```
curiosity/
  envs.py      MiniGrid wrappers, noisy TV, true-state key, vector envs
  models.py    CNN trunk, actor-critic with two value heads
  bonuses.py   count, ICM, ICM-pixels, RND
  train.py     PPO training loop and CLI
  sweep.py     experiment matrix and runner
  analyze.py   aggregation, plots, tables (no torch needed)
  final_figures.py  the 3 summary figures of the report and the per-seed DoorKey table (no torch needed)
  check_runs.py     health check of the runs between sessions
  inspect_policy.py  replay a trained agent: actions, heatmap, GIF
  pilot_select.py    choose int_coef from the pilot runs (rules in docs/ROADMAP.md)
  utils.py     running statistics, GAE
tests/         pytest suite (includes a tiny end-to-end training of every method)
scripts/       Windows one-click scripts
docs/          roadmap, project log, study notes (Italian)
results/       plots and tables of finished experiments
runs/          per-run config.json / progress.csv / done.json
notebooks/     Colab notebook
```
