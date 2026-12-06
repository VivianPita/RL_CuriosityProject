# Do the results make sense? Method-by-method check

Written 2026-12-06, after the 95 final runs and the demo replays. For each method: what we measured, whether it
is internally consistent (do our own metrics agree with each other), and whether it agrees with published work.
Numbers come from `results/final/summary.md`, `results/final/degradation.md`, `results/final/per_seed_doorkey.csv`
and `results/demo/*/summary.json`.

**Short answer.** The results are coherent. Two built-in controls behave as designed: PPO without curiosity is not
affected by the TV (the TV alone does not make the task harder), and counting raw frames is captured by the TV
(the TV is a real distractor). Within that frame, RND, both counts and PPO agree with prior work. ICM's weak
exploration without the TV disagrees with earlier MiniGrid results and is best read as specific to our setting.
ICM-pixels under the TV is not comparable with the original paper (different kind of noise).

## Summary table

| Method | What we found | Internally consistent? | Agrees with prior work? |
|---|---|---|---|
| PPO (no bonus) | DoorKey 3/5 seeds, harder tasks 0/5; TV changes nothing (success 0.62 → 0.61, TV in view 35%) | Yes | Yes |
| Count (true state) | best on DoorKey (5/5), MultiRoom 1/5, KeyCorridor 0/5; ignores the TV | Yes | Yes |
| Count (pixels) | with the TV: 0/5, TV in view 84%, 99% of steps not moving | Yes | Yes (textbook noisy-TV failure) |
| ICM | DoorKey 2/5, MultiRoom and KeyCorridor 0/5; spins in place; with the TV 1/5 (inconclusive) | Yes | Partly: fails where earlier MiniGrid work reports success |
| ICM-pixels | with the TV 5/5, TV in view 35% | Yes | Not comparable (Pathak et al. used 40%-of-image fixed noise) |
| RND | MultiRoom 5/5, KeyCorridor 5/5, DoorKey 4/5; with the TV 0/5, TV in view 98% | Yes | Yes |

## Method by method

### PPO without a bonus (reference)

* **Found.** DoorKey-8x8: 3/5 seeds solved, very spread (final success 0.02–1.00). MultiRoom and KeyCorridor: 0/5.
  With the TV: success 0.61 vs 0.62, TV in view 35%, AUC ratio 1.72 [0.39, 8.86] (interval contains 1).
* **Makes sense?** Yes. DoorKey-8x8 is at the edge of what random exploration reaches in 2 M steps, so some seeds
  find the key–door–goal sequence and some never do; the larger tasks are out of reach. The TV does not hurt PPO:
  this is the **negative control** — the TV itself does not make the task harder, so any drop for a curious agent
  comes from its bonus.
* **Prior work.** Agents with no intrinsic reward fail on all but the easiest sparse MiniGrid tasks (Raileanu &
  Rocktäschel, 2020, IMPALA baseline).

### Count on the true state (ideal reference)

* **Found.** Best and most stable on DoorKey (5/5, 0.98 ± 0.06). MultiRoom 1/5. KeyCorridor 0/5 although it visits
  by far the most distinct states per episode (147 vs 26–31). With the TV: TV in view 35% (same as PPO), one seed
  fewer solved (5/5 → 4/5), AUC ratio 1.07 [0.47, 1.85].
* **Makes sense?** Yes. Its count is on the grid state, which the TV does not change, so it is blind to the TV by
  construction; the one lost seed is within seed noise. On KeyCorridor counting rewards visiting *any* new state,
  so the agent covers the rooms but has no reason to do the specific key → door → ball sequence.
* **Prior work.** Counts solve the easier MiniGrid tasks and become less effective as tasks grow (Raileanu &
  Rocktäschel, 2020). It is an idealised reference: a real pixel agent does not have the true state.

### Count on raw frames (control)

* **Found.** With the TV: 0/5 seeds, TV in view 84%, 0% forward moves; replay: 99% of steps not moving.
* **Makes sense?** Yes, and it is expected: every noisy frame is a never-seen observation, so its count stays at 1
  and the bonus never decays. This is the **positive control**: it shows the TV is a working distractor for any
  bonus that measures novelty on raw observations.
* **Prior work.** This is the classic noisy-TV failure described by Burda et al. (2018a, 2018b).

### ICM (inverse-model features, L2-normalised)

* **Found.** DoorKey 2/5, MultiRoom 0/5, KeyCorridor 0/5. Fewer distinct states per episode than PPO on the harder
  tasks (7 vs 18 on MultiRoom). Replay on MultiRoom: 99% of actions are turns; the final bonus after a turn is
  0.15 (left) and 0.24 (right) against 0.019 after a forward step, 8–13 times more. With the TV: 1/5 vs 2/5, TV in
  view 40%, AUC ratio 0.52 [0.00, 76.9] (inconclusive).
* **Internally consistent?** Yes: low state coverage, turning in place and the per-action bonus all tell the same
  story — the agent is rewarded for turning, so it turns.
* **Prior work.** Partly at odds. Raileanu & Rocktäschel (2020) report ICM solving the easier MiniGrid tasks, and
  Burda et al. (2018a) find inverse-dynamics features slowed down by a TV rather than immune to it.
* **Likely reasons, not tested one by one.** (1) Earlier MiniGrid work feeds the compact symbolic grid and trains
  for tens of millions of frames; we use RGB pixels and 2–10 M steps. (2) Our features are L2-normalised (a change
  from Pathak et al., made because the raw bonus diverged). (3) In an egocentric pixel view a turn changes the whole
  image, so the forward model is least accurate after turns, which the replay numbers confirm. **Reading:** our ICM
  result is specific to this setting, not evidence that ICM cannot explore MiniGrid.

### ICM-pixels (forward model on the next frame, no inverse model)

* **Found.** With the TV: 5/5 seeds (better than without the TV, 3/5), TV in view 35%, AUC ratio 1.07
  [0.45, 3.82]. Replay: solves in 19 steps, TV ignored.
* **Makes sense?** Plausibly. Our TV covers ~2% of the image (one 8×8 tile of 56×56, 4×4 of the 28×28 frame the
  model predicts), so its unpredictable pixels are a small share of the total prediction error, which is dominated
  by the scene changing as the agent moves. The improvement with the TV (3/5 → 5/5) is within seed noise.
* **Prior work.** Not directly comparable. Pathak et al. (2017) add fixed white noise over **40%** of the image,
  always visible, and find ICM-pixels "suffers significantly" while ICM succeeds. Our noise is 20 times smaller and
  can be avoided. A larger TV would test the size explanation.

### RND (per-pixel observation normalisation, as in the RND paper)

* **Found.** Without the TV: the strongest explorer — MultiRoom 5/5 (~1 M steps), KeyCorridor 5/5 (~1.9 M of 10 M),
  DoorKey 4/5. With the TV: 0/5, TV in view 98% (all seeds 0.96–0.98), forward moves 49% → 0%, AUC ratio 0.009
  [0.004, 0.020] — the only interval far from 1. Replay: the trained agent with the TV still receives a raw bonus of
  ~0.041 per step, about 100 times the ~0.0004 of the agent without the TV.
* **Internally consistent?** Yes: training curves, TV-in-view, actions, replays and the per-step bonus all agree —
  the bonus stays high in front of the TV, so the agent stays there.
* **Prior work.** Consistent. The RND paper argues RND avoids noise coming from stochastic *transitions*, because
  its target is a deterministic function of the observation, but it does not test a source of random
  *observations* (Burda et al., 2018b). Mavor-Parker et al. (2022) report that RND, "usually assumed to be robust to
  stochasticity", is susceptible to noisy TVs in MiniGrid. RND's success on MultiRoom and KeyCorridor without the TV
  matches reports of RND solving the easier MiniGrid tasks (Raileanu & Rocktäschel, 2020).
* **Why so strong an effect.** Per-pixel normalisation divides each pixel by its own running standard deviation;
  in MiniGrid most pixels are nearly constant, so the noisy tile becomes a large input that the predictor can never
  learn.

## What remains open

* ICM's failure without the TV: the three explanations above would need ablations (symbolic input, unnormalised
  features with a clipped bonus, longer training).
* ICM-pixels under a larger or fixed TV (`--tv global` exists but was not run).
* Seeds: with 5 seeds and mostly 0-or-1 outcomes, only the collapses of RND and of the frame count are clear-cut.

## References

* Burda et al. (2018a), Large-Scale Study of Curiosity-Driven Learning, arXiv:1808.04355.
* Burda et al. (2018b), Exploration by Random Network Distillation, arXiv:1810.12894.
* Mavor-Parker et al. (2022), How to Stay Curious while Avoiding Noisy TVs using Aleatoric Uncertainty Estimation, ICML.
* Pathak et al. (2017), Curiosity-driven Exploration by Self-supervised Prediction, ICML.
* Raileanu & Rocktäschel (2020), RIDE: Rewarding Impact-Driven Exploration for Procedurally-Generated Environments, ICLR.
