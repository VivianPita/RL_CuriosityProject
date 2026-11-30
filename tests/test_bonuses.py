import numpy as np
import pytest

torch = pytest.importorskip("torch")

from curiosity.bonuses import ICM, RND, CountBonus, ICMPixels  # noqa: E402
from curiosity.models import ActorCritic  # noqa: E402
from curiosity.utils import EMAMeanStd, gae  # noqa: E402

SHAPE, A, B = (3, 56, 56), 7, 64


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 256, (B, *SHAPE), dtype=torch.uint8, generator=g)
    nxt = torch.randint(0, 256, (B, *SHAPE), dtype=torch.uint8, generator=g)
    act = torch.randint(0, A, (B,), generator=g)
    return obs, act, nxt


def test_actor_critic_shapes():
    logits, ve, vi = ActorCritic(SHAPE, A)(_batch()[0])
    assert logits.shape == (B, A) and ve.shape == (B,) and vi.shape == (B,)


def test_count_bonus():
    c = CountBonus("state")
    keys = np.array([1, 1, 2], dtype=np.int64)
    r = c.compute(None, None, None, keys)
    assert np.allclose(r, [1.0, 1 / np.sqrt(2), 1.0])


@pytest.mark.parametrize("cls", [ICMPixels, RND])
def test_learned_bonus_decreases_on_repeated_batch(cls):
    torch.manual_seed(0)
    bonus = cls(SHAPE, A) if cls is not RND else RND(SHAPE, A, lr=1e-3)
    obs, act, nxt = _batch()
    if isinstance(bonus, RND):
        bonus.update_obs_stats(nxt)
    r0 = bonus.compute(obs, act, nxt, np.zeros(B, dtype=np.int64))
    assert r0.shape == (B,) and np.all(np.isfinite(r0))
    for _ in range(50):
        bonus.update(obs, act, nxt)
    r1 = bonus.compute(obs, act, nxt, np.zeros(B, dtype=np.int64))
    assert r1.mean() < r0.mean()


def test_icm_components_learn():
    """ICM's raw error is measured in features that keep moving while the inverse
    model trains, so it need not decrease. Test the two parts separately."""
    obs, act, nxt = _batch()
    keys = np.zeros(B, dtype=np.int64)
    # forward model only (beta=1: no inverse loss, encoder frozen) -> error must drop
    torch.manual_seed(0)
    fwd = ICM(SHAPE, A, beta=1.0, lr=1e-3)
    r0 = fwd.compute(obs, act, nxt, keys)
    for _ in range(50):
        fwd.update(obs, act, nxt)
    assert fwd.compute(obs, act, nxt, keys).mean() < r0.mean()
    # inverse model only (beta=0) -> inverse loss must drop
    torch.manual_seed(0)
    inv = ICM(SHAPE, A, beta=0.0, lr=1e-3)
    first = inv.update(obs, act, nxt)["icm_inv_loss"]
    for _ in range(50):
        last = inv.update(obs, act, nxt)["icm_inv_loss"]
    assert last < first


def test_gae_nonepisodic_ignores_dones():
    r = np.ones((3, 1), np.float32)
    v = np.zeros((3, 1), np.float32)
    d = np.array([[False], [True], [False]])
    adv_e, _ = gae(r, v, np.zeros(1, np.float32), d, 0.9, 1.0, episodic=True)
    adv_n, _ = gae(r, v, np.zeros(1, np.float32), d, 0.9, 1.0, episodic=False)
    assert np.isclose(adv_e[0, 0], 1 + 0.9) and np.isclose(adv_n[0, 0], 1 + 0.9 + 0.81)


def test_icm_features_are_unit_length():
    icm = ICM(SHAPE, A, feat_norm=True)
    phi = icm.features(_batch()[0])
    assert torch.allclose(phi.norm(dim=1), torch.ones(B), atol=1e-5)


def test_ema_forgets_early_scale():
    ema = EMAMeanStd(decay=0.9)
    ema.update(np.random.normal(0, 100, 1000))  # huge early values
    for _ in range(100):
        ema.update(np.random.normal(0, 1, 1000))
    assert 0.5 < np.sqrt(ema.var) < 2.0


@pytest.mark.parametrize("norm", ["pixel", "channel"])
def test_rnd_obs_norm(norm):
    rnd = RND(SHAPE, A, obs_norm=norm)
    obs, act, nxt = _batch()
    rnd.update_obs_stats(nxt)
    assert rnd._mean.shape == ((3, 56, 56) if norm == "pixel" else (3, 1, 1))
    r = rnd.compute(obs, act, nxt, np.zeros(B, dtype=np.int64))
    assert r.shape == (B,) and np.all(np.isfinite(r))
