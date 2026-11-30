# Smoke test (not a report result)

DoorKey-8x8, methods none / count / icm / rnd, 1 seed, 200k steps (10% of the budget),
4 runs in parallel on an i5-12500H + RTX 3050 Laptop. Default int_coef (0.1 count, 0.5 icm/rnd).

Purpose: check that every bonus runs end to end and measure throughput.

- All runs finished, no NaN. Throughput: ~650 steps/s per run for none/count, ~525 for icm/rnd,
  ~2,350 steps/s in total with 4 runs.
- No method solves DoorKey-8x8 in 200k steps (expected).
- Count explores the most (16k distinct states, ~95 per episode).
- ICM and RND visit *fewer* states than plain PPO (≈5k vs 8.8k in total, 15–20 vs ~33 per episode):
  to be investigated before the pilot.
