"""Small numeric helpers shared by training code (numpy only)."""
from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """Running mean/variance with the parallel (Chan et al.) update."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}


class EMAMeanStd:
    """Mean/variance with exponential forgetting (short memory).

    Each ``update`` with a batch moves the estimates a fraction ``1 - decay``
    towards the batch statistics, so old batches are forgotten after roughly
    ``1 / (1 - decay)`` updates. Used to normalise intrinsic rewards, whose
    scale shrinks quickly as the bonus model learns: a whole-history estimate
    keeps remembering the huge early values and makes the bonus vanish.
    """

    def __init__(self, decay: float = 0.95):
        self.decay = decay
        self.mean, self.var, self.count = 0.0, 1.0, 0

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if self.count == 0:
            self.mean, self.var = float(x.mean()), float(x.var())
        else:
            d = self.decay
            self.mean = d * self.mean + (1 - d) * float(x.mean())
            self.var = d * self.var + (1 - d) * float(x.var())
        self.count += 1

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count, "decay": self.decay}


class RewardForwardFilter:
    """Discounted running sum of rewards, used to normalise intrinsic rewards (RND paper)."""

    def __init__(self, gamma: float):
        self.gamma = gamma
        self.rewems = None

    def update(self, rews: np.ndarray) -> np.ndarray:
        self.rewems = rews.copy() if self.rewems is None else self.rewems * self.gamma + rews
        return self.rewems


def gae(rewards, values, last_values, dones, gamma, lam, episodic=True):
    """Generalised advantage estimation on (T, N) arrays.

    ``dones[t]`` is True if the episode ended with transition t. With
    ``episodic=False`` episode ends are ignored (used for the intrinsic
    stream, which is treated as a non-episodic task as in Burda et al.).
    Returns (advantages, returns).
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(T)):
        next_v = last_values if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t].astype(np.float32) if episodic else np.ones_like(last)
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values
