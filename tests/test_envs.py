import numpy as np
import pytest

pytest.importorskip("minigrid")

from curiosity.envs import DONE_ACTION, make_env, make_vec_env  # noqa: E402


def test_obs_shape_and_state_key():
    env = make_env("doorkey", frame_stack=2)
    obs, info = env.reset(seed=0)
    assert obs.shape == (6, 56, 56) and obs.dtype == np.uint8
    assert isinstance(info["state_key"], int) and info["tv_in_view"] is False
    k0 = info["state_key"]
    _, _, _, _, info = env.step(0)  # turn left: direction changes -> new state
    assert info["state_key"] != k0


def test_state_key_ignores_tv():
    clean, noisy = make_env("doorkey"), make_env("doorkey", tv="global")
    _, i1 = clean.reset(seed=3)
    _, i2 = noisy.reset(seed=3)
    assert i1["state_key"] == i2["state_key"]


@pytest.mark.parametrize("mode", ["global", "local", "action"])
def test_tv_modes(mode):
    env = make_env("doorkey", tv=mode)
    seen_noise = False
    obs, info = env.reset(seed=1)
    for t in range(300):
        a = DONE_ACTION if mode == "action" and t % 2 else np.random.randint(3)
        obs2, _, term, trunc, info = env.step(a)
        if info["tv_in_view"]:
            seen_noise = True
        if term or trunc:
            obs2, info = env.reset()
        obs = obs2
    assert seen_noise


def test_local_tv_noise_only_when_visible():
    env = make_env("doorkey", tv="local")
    clean = make_env("doorkey")
    for seed in range(5):
        o1, i1 = env.reset(seed=seed)
        o2, _ = clean.reset(seed=seed)
        if not i1["tv_in_view"]:
            assert np.array_equal(o1, o2)
        else:
            assert not np.array_equal(o1, o2)


def test_vec_env_final_obs():
    venv = make_vec_env("doorkey5", num_envs=2, seed=0)
    venv.reset()
    for _ in range(400):
        o, r, term, trunc, infos, final_obs, final_infos = venv.step(np.random.randint(3, size=2))
        for i in np.flatnonzero(term | trunc):
            assert final_obs[i] is not None and "state_key" in final_infos[i]
    venv.close()
