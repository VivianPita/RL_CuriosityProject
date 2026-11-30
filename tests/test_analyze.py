import json
import os

import numpy as np
import pandas as pd

from curiosity import analyze


def _fake_run(root, env, tv, method, seed, speed):
    d = os.path.join(root, f"{env}_{tv}_{method}_{seed}")
    os.makedirs(d)
    steps = np.arange(1, 101) * 2048
    succ = np.clip(steps / (steps[-1] * speed), 0, 1)
    pd.DataFrame({"global_step": steps, "success_rate": succ, "ep_distinct_states": 10 + succ,
                  "tv_in_view_frac": 0.1 if tv != "none" else 0.0}).to_csv(os.path.join(d, "progress.csv"), index=False)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"env": env, "tv": tv, "method": method, "seed": seed, "total_steps": int(steps[-1]),
                   "tag": "core", "count_on": "state", "int_coef": 0.5}, f)
    open(os.path.join(d, "done.json"), "w").write("{}")


def test_t_ci():
    m, h = analyze.t_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and abs(h - 2.4841) < 1e-3


def test_pipeline(tmp_path):
    for s in range(3):
        _fake_run(tmp_path, "doorkey", "none", "icm", s, 0.5)
        _fake_run(tmp_path, "doorkey", "local", "icm", s, 1.0)
    runs = analyze.load_runs(str(tmp_path))
    summary = analyze.summarize(runs)
    assert len(summary) == 2
    deg = analyze.degradation(runs)
    assert len(deg) == 1 and deg.loc[0, "ratio"] < 1.0
    analyze.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "out")])
    assert os.path.exists(tmp_path / "out" / "curves_doorkey_tv-local_success_rate.png")
