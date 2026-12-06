# Roadmap

From "the code runs" to the final results. Steps 1–5 prepare the final experiments; steps 6–8 produce the
results that go into the report. Detailed results of every step are in [PROJECT_LOG.md](PROJECT_LOG.md).

Time estimates are for the group laptop (i5-12500H + RTX 3050, ~2,350 steps/s with 4 runs in parallel) and
are rough. Steps 6–7 can be split across the laptop, Colab and other members' machines (see
"Sharing results through git" in the README).

| # | Step | Kind | Script / command | Output | Time | Status |
|---|------|------|------------------|--------|------|--------|
| 0 | Code, tests, sanity check, smoke test, diagnoses v1–v2, scaling fixes | preparation | — | `results/sanity`, `results/smoke`, `diagnosis/`, `diagnosis_v2/` | — | ✅ done |
| 1 | **ICM forward-model learning rate** (does ICM stop spinning in place?) | diagnosis | `scripts/diagnose_v3_windows.bat` (group `icm_lr`) | `diagnosis_v3/` | ~1 h 40 | ✅ done: no — keep `bonus_lr = 1e-4`, report spinning |
| 2 | **RND observation normalisation**: per pixel (paper) vs per channel | diagnosis | same script (group `rnd_norm`) | `diagnosis_v3/` | ~1 h | ✅ done: keep per-pixel (paper), report idling |
| 3 | **Freeze the code**: pick ICM `bonus_lr` and RND normalisation from steps 1–2; from here on no change to the methods | decision | — | tag `v1.0-frozen` in git | — | ✅ done (Count kept as ideal reference; pilot option 2) |
| 4 | **Pilot**: tune `int_coef` per bonus, 3 seeds: full grid on DoorKey-8x8, then the 2 best values per bonus checked on MultiRoom-N4-S5 | tuning | `scripts/pilot_session1…5_*.bat` (5 sessions of ~2.5–3.5 h) or `scripts/pilot_windows.bat` (all at once) | `runs/pilot/`, `results/pilot/` | ~14–16 h | ✅ done |
| 5 | **Fix the coefficients** chosen by the pilot as defaults (`DEFAULT_INT_COEF`, printed by `pilot_select --final`) | decision | — | commit + tag `v1.1-final-config` | — | ✅ done: Count 0.003, ICM 0.05, RND 0.05 (ICM-pixels 0.05) |
| 6 | **Core**: 3 environments × {none, count, ICM, RND} × 5 seeds | **final** | `scripts/final_session.bat` (group `all`, sessions of 3 h) | `runs/core/`, `results/final/` | ~40 h | ✅ done (60 runs, 19 sessions in total with step 7) |
| 7 | **Noisy TV + ICM-pixels**: DoorKey with the noisy TV, all methods + ICM-pixels, 5 seeds | **final** | same script | `runs/noisy/`, `runs/pixels/`, `results/final/` | ~8 h | ✅ done (35 runs) |
| 8 | **Analysis, report, demo** | final | `python -m curiosity.analyze --runs-root runs --tags core noisy pixels --out results/final` + `python -m curiosity.final_figures --runs-root runs --out results/final` | `results/final/` | — | ✅ analysis, demo replays (`results/demo/`, `scripts/demo_windows.bat`), report and slides drafted (PROJECT_LOG, 2026-12-06) |

## Why steps 1–5 come first

The final runs compare methods; that comparison is only fair if each method works as intended and gets the
same tuning effort.

* **Steps 1–2 are debugging, not tuning.** They check that ICM and RND do what the papers describe in our
  setting. Each test is switchable (`--bonus-lr`, `--rnd-obs-norm`), and the decision rule is written in the
  project log *before* the results come in. A deviation from the original paper is adopted only if the test
  clearly supports it, and is stated in the report.
* **Step 3 freezes the code** so that every final run uses the same version of every method.
* **Step 4 is the real tuning.** Every method gets the same budget (4 values of `int_coef`, same seeds, same
  steps). Tuning happens only on the pilot runs, never on the final ones: the coefficients are fixed before
  step 6 starts, so the final numbers are not tuned on themselves.
* **Several seeds everywhere from step 1 on.** The same PPO configuration solved DoorKey-8x8 at 500k steps in
  one run and not within 1M in another (diagnosis v2), so one seed cannot tell a method's effect from luck.
  Diagnoses and pilot use 3 seeds; the final runs use 5.

## Decision rules (written before the results)

* **Step 1 (ICM):** a learning rate fixes spinning if, in at least 2 of 3 seeds, the share of turning actions
  at the end of training drops below ~0.6 (now ~0.9) and distinct states per episode go up. Otherwise ICM stays
  at `bonus_lr = 1e-4` and spinning is reported as a result.
* **Step 2 (RND):** per-channel normalisation is adopted if, in at least 2 of 3 seeds, the no-op fraction drops
  clearly (now ~0.8) and distinct states per episode go up compared with per-pixel. Otherwise RND keeps the
  paper's per-pixel normalisation and the idle behaviour is reported.
* **Step 4 (pilot), DoorKey stage:** for each bonus, rank `int_coef` by mean area under the success curve over the
  3 seeds; values within 0.01 are tied and the one with more distinct states per episode wins. The 2 best go on.
* **Step 4 (pilot), MultiRoom stage:** between the 2 candidates, the higher mean MultiRoom AUC wins; if within
  0.01 (e.g. both ≈ 0), more distinct states per episode on MultiRoom (≥ 5% difference); otherwise the DoorKey
  winner is kept. ICM-pixels uses ICM's value. All of this is implemented in `curiosity/pilot_select.py`.

## Running long steps in sessions

Long steps are split into sessions of about 3 hours, so the laptop does not have to run for 15 hours in a row:

| session | script | what | runs | time |
|---------|--------|------|------|------|
| 1 | `pilot_session1_ppo_count.bat` | DoorKey: plain PPO + Count | 15 | ~3.5 h |
| 2 | `pilot_session2_icm.bat` | DoorKey: ICM | 12 | ~3.5 h |
| 3 | `pilot_session3_rnd.bat` | DoorKey: RND, then choice of the 2 best values per bonus | 12 | ~3.5 h |
| 4 | `pilot_session4_multiroom_a.bat` | MultiRoom check: Count + ICM | 12 | ~3 h |
| 5 | `pilot_session5_multiroom_b.bat` | MultiRoom check: RND + plain PPO, then final choice and plots | 9 | ~2.5 h |

Run them in order, with breaks in between as needed. Each run saves its results only when it finishes, so the
safe moment to stop is when a session ends. Stopping in the middle (closing the window) loses only the runs in
progress (up to 4, each ~1 h of work); running the same session again skips everything already finished.

### Final runs (steps 6–7): one script, ~16–17 sessions of 3 hours

Single runs of the final experiments are longer than 3 hours (a KeyCorridor run of ICM takes ~6.5 h with 4 runs in
parallel), so training is **resumable** (from `v1.2-final-runs`): `scripts/final_session.bat` runs for 3 hours, then
every run still going saves `checkpoint.pt` (networks, optimisers, normalisers, statistics, random generators and the
environments themselves) and stops; the next session resumes it exactly where it was. Paused runs are resumed before
new ones start, and no new run starts in the last 15 minutes of a session.

How to use it: double-click `scripts/final_session.bat`, wait for "Sessione finita", repeat until it prints
`PROGRESS: 95/95 runs finished -- ALL DONE`. Sessions can be days apart. Closing the window in the middle of a
session loses at most the work since the last periodic checkpoint (every ~400k steps) of the runs in progress.
Each session ends by refreshing the plots in `results/final/`.

**Check between sessions**: after a session (never while one is running) double-click `scripts/check_runs.bat`.
It changes nothing: it reads every run folder and prints `OK - nessun problema trovato.`, or, for each run with a
problem, what is wrong (updates repeated or missing across a pause, a finished run with the wrong number of updates,
a Python error in `stdout.log`, NaN losses, a run stopped without a checkpoint, failed runs in the last session).
The output is also saved in `check_log.txt`. If it prints a problem, send it before starting the next session.
A full analysis of the results is done at milestones: first KeyCorridor runs, first noisy-TV runs, first
ICM-pixels runs, and at the end.
