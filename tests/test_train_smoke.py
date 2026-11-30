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
