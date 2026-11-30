import json
import os

import numpy as np
import pandas as pd

from curiosity import pilot_select


def _run(root, env, method, coef, seed, speed, states=10.0):
    d = os.path.join(root, "pilot", f"{env}__{method}__s{seed}__ic{coef}")
    os.makedirs(d)
    steps = np.arange(1, 51) * 40_000
    succ = np.clip(steps / (steps[-1] * speed), 0, 1) if speed else np.zeros(len(steps))
    pd.DataFrame({"global_step": steps, "success_rate": succ, "ep_distinct_states": states,
                  "tv_in_view_frac": 0.0}).to_csv(os.path.join(d, "progress.csv"), index=False)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"env": env, "tv": "none", "method": method, "seed": seed, "total_steps": int(steps[-1]),
                   "tag": "pilot", "count_on": "state", "int_coef": coef}, f)
    open(os.path.join(d, "done.json"), "w").write("{}")


def test_stage1_refuses_incomplete_pilot(tmp_path):
    import pytest
    _run(str(tmp_path), "doorkey", "icm", 0.1, 0, 0.5)
    with pytest.raises(SystemExit):
        pilot_select.stage1(str(tmp_path))


def test_two_stage_selection(tmp_path):
    root = str(tmp_path)
    for s in range(3):
        _run(root, "doorkey", "none", 0.0, s, 2.0)
        for m in ("count", "icm", "rnd"):
            for c, speed in ((0.1, 0.5), (0.3, 0.8), (1.0, 3.0), (0.05, 0)):
                _run(root, "doorkey", m, c, s, speed)
    choice = pilot_select.stage1(root)
    assert choice["methods"]["icm"]["top2"] == [0.1, 0.3]
    for s in range(3):
        _run(root, "multiroom", "none", 0.0, s, 0)
        for m in ("count", "icm", "rnd"):
            _run(root, "multiroom", m, 0.1, s, 0, states=10.0)   # MultiRoom: AUC tied at 0 ...
            _run(root, "multiroom", m, 0.3, s, 0, states=20.0)   # ... more exploration with 0.3
    final = pilot_select.stage2(root)
    assert final["icm"]["int_coef"] == 0.3 and "distinct" in final["icm"]["reason"]
