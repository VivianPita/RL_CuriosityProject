"""End-to-end: a few PPO updates for every method, then policy inspection."""
import json
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("minigrid")

from curiosity import inspect_policy  # noqa: E402
from curiosity.train import Config, train  # noqa: E402


@pytest.mark.parametrize("method", ["none", "count", "icm", "icm_pixels", "rnd"])
def test_train_and_inspect(tmp_path, method):
    cfg = Config(env="doorkey5", method=method, tv="local", total_steps=64, num_envs=2, num_steps=16,
                 num_minibatches=2, update_epochs=1, run_dir=str(tmp_path / method)).finalize()
    run_dir = train(cfg)
    for f in ("config.json", "progress.csv", "model.pt", "done.json"):
        assert os.path.exists(os.path.join(run_dir, f))
    inspect_policy.main(["--run-dir", run_dir, "--episodes", "1"])
    with open(os.path.join(run_dir, "inspect", "summary.json")) as f:
        summary = json.load(f)
    assert abs(sum(summary["action_frac"].values()) - 1.0) < 1e-6
    assert os.path.exists(os.path.join(run_dir, "inspect", "episode_0.gif"))


@pytest.mark.parametrize("method", ["count", "rnd"])
def test_pause_and_resume(tmp_path, method):
    """A run stopped at its deadline resumes from checkpoint.pt and ends like an uninterrupted run."""
    import csv
    import time

    run_dir = str(tmp_path / method)
    common = dict(env="doorkey5", method=method, total_steps=128, num_envs=2, num_steps=16,
                  num_minibatches=2, update_epochs=1, run_dir=run_dir)
    train(Config(**common, deadline=time.time() - 1).finalize())  # stops after the first update
    assert os.path.exists(os.path.join(run_dir, "checkpoint.pt"))
    assert not os.path.exists(os.path.join(run_dir, "done.json"))
    # a session killed after the checkpoint leaves extra rows: they must be dropped on resume
    with open(os.path.join(run_dir, "progress.csv"), newline="") as f:
        extra = list(csv.DictReader(f))[-1]
    extra["update"], extra["global_step"] = "2", "64"
    with open(os.path.join(run_dir, "progress.csv"), "a", newline="") as f:
        csv.DictWriter(f, fieldnames=list(extra.keys())).writerow(extra)
    train(Config(**common).finalize())  # resumes and finishes
    assert os.path.exists(os.path.join(run_dir, "done.json"))
    assert not os.path.exists(os.path.join(run_dir, "checkpoint.pt"))
    with open(os.path.join(run_dir, "progress.csv")) as f:
        rows = list(csv.DictReader(f))
    assert [int(r["update"]) for r in rows] == [1, 2, 3, 4]
    assert int(rows[-1]["global_step"]) == 128
