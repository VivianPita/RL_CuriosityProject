"""Exploration bonuses (intrinsic rewards).

Every bonus exposes
  * ``compute(obs, actions, next_obs, state_keys) -> np.ndarray (B,)``: raw
    intrinsic reward of each transition, in the order given (t-major).
  * ``update(obs, actions, next_obs) -> dict``: one gradient step on a
    minibatch (no-op for non-learned bonuses); returns scalars to log.

``obs`` / ``next_obs`` are uint8 tensors (B, C, H, W) on the training device,
``actions`` a long tensor (B,), ``state_keys`` an int64 numpy array (B,).
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import conv_trunk, layer_init, to_float, trunk_out_dim
from .utils import RunningMeanStd

METHODS = ("none", "count", "icm", "icm_pixels", "rnd")


def _batched(fn, *tensors, batch_size=1024):
    out = []
    n = tensors[0].shape[0]
    for i in range(0, n, batch_size):
        out.append(fn(*(t[i : i + batch_size] for t in tensors)))
    return torch.cat(out).cpu().numpy()


class Bonus(nn.Module):
    learned = False

    def compute(self, obs, actions, next_obs, state_keys) -> np.ndarray:
        raise NotImplementedError

    def update(self, obs, actions, next_obs) -> dict:
        return {}


class NoBonus(Bonus):
    def compute(self, obs, actions, next_obs, state_keys):
        return np.zeros(obs.shape[0], dtype=np.float32)


class CountBonus(Bonus):
    """r_int = 1 / sqrt(N(s')).

    ``count_on="state"`` counts the true state (blind to the noisy TV);
    ``count_on="obs"`` counts exact observations (fooled by the noisy TV,
    since every noisy frame is new).
    """

    def __init__(self, count_on: str = "state"):
        super().__init__()
        if count_on not in ("state", "obs"):
            raise ValueError(count_on)
        self.count_on = count_on
        self.counts: dict[int, int] = {}

    def _keys(self, next_obs, state_keys):
        if self.count_on == "state":
            return [int(k) for k in state_keys]
        frames = next_obs[:, -3:].cpu().numpy()  # most recent frame only
        return [hashlib.blake2b(f.tobytes(), digest_size=8).digest() for f in frames]

    def compute(self, obs, actions, next_obs, state_keys):
        out = np.empty(len(state_keys), dtype=np.float32)
        for i, k in enumerate(self._keys(next_obs, state_keys)):
            n = self.counts.get(k, 0) + 1
            self.counts[k] = n
            out[i] = 1.0 / np.sqrt(n)
        return out


class ICM(Bonus):
    """Intrinsic Curiosity Module (Pathak et al. 2017).

    phi = feature encoder, trained only through the inverse model
    (predict a_t from phi(s_t), phi(s_{t+1})). The forward model predicts
    phi(s_{t+1}) from phi(s_t) and a_t on detached features.
    r_int = eta / 2 * ||f(phi(s_t), a_t) - phi(s_{t+1})||^2.
    Loss = (1 - beta) * L_inverse + beta * L_forward.

    ``feat_norm=True`` L2-normalises phi (unit-length features). Without it the
    features grow without bound while the inverse model trains, and so does the
    raw bonus (see docs/PROJECT_LOG.md, diagnosis of 2026-11-30). This is a
    deviation from the original paper, kept switchable for the report.
    """

    learned = True

    def __init__(self, obs_shape, n_actions, feat_dim=256, beta=0.2, eta=1.0, lr=1e-4, feat_norm=True):
        super().__init__()
        self.n_actions, self.beta, self.eta, self.feat_norm = n_actions, beta, eta, feat_norm
        trunk = conv_trunk(obs_shape[0], act=nn.ELU)
        self.encoder = nn.Sequential(trunk, nn.Linear(trunk_out_dim(trunk, obs_shape), feat_dim))
        self.inverse = nn.Sequential(nn.Linear(2 * feat_dim, 256), nn.ReLU(), nn.Linear(256, n_actions))
        self.forward_model = nn.Sequential(
            nn.Linear(feat_dim + n_actions, 256), nn.ReLU(), nn.Linear(256, feat_dim)
        )
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def features(self, obs):
        phi = self.encoder(to_float(obs))
        return F.normalize(phi, dim=1) if self.feat_norm else phi

    def _forward_error(self, obs, actions, next_obs):
        phi, phi_next = self.features(obs), self.features(next_obs)
        a = F.one_hot(actions.long(), self.n_actions).float()
        pred = self.forward_model(torch.cat([phi.detach(), a], dim=1))
        err = 0.5 * (pred - phi_next.detach()).pow(2).sum(dim=1)
        return err, phi, phi_next

    @torch.no_grad()
    def compute(self, obs, actions, next_obs, state_keys):
        return self.eta * _batched(lambda o, a, n: self._forward_error(o, a, n)[0], obs, actions, next_obs)

    def update(self, obs, actions, next_obs):
        err, phi, phi_next = self._forward_error(obs, actions, next_obs)
        logits = self.inverse(torch.cat([phi, phi_next], dim=1))
        inv_loss = F.cross_entropy(logits, actions.long())
        fwd_loss = err.mean()
        loss = (1 - self.beta) * inv_loss + self.beta * fwd_loss
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        inv_acc = (logits.argmax(dim=1) == actions).float().mean()
        return {"icm_inv_loss": inv_loss.item(), "icm_fwd_loss": fwd_loss.item(), "icm_inv_acc": inv_acc.item()}


class ICMPixels(Bonus):
    """Ablation "ICM-pixels": no inverse model, the forward model predicts the
    next frame in pixel space (downsampled 2x). r_int = eta * pixel MSE."""

    learned = True

    def __init__(self, obs_shape, n_actions, eta=1.0, lr=1e-4):
        super().__init__()
        c, h, w = obs_shape
        self.n_actions, self.eta = n_actions, eta
        self.out_shape = (3, h // 2, w // 2)
        trunk = conv_trunk(c, act=nn.ELU)
        self.encoder = nn.Sequential(trunk, nn.Linear(trunk_out_dim(trunk, obs_shape), 256), nn.ELU())
        self.decoder = nn.Sequential(
            nn.Linear(256 + n_actions, 512), nn.ReLU(), nn.Linear(512, int(np.prod(self.out_shape))), nn.Sigmoid()
        )
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def _error(self, obs, actions, next_obs):
        a = F.one_hot(actions.long(), self.n_actions).float()
        pred = self.decoder(torch.cat([self.encoder(to_float(obs)), a], dim=1)).view(-1, *self.out_shape)
        target = F.avg_pool2d(to_float(next_obs[:, -3:]), 2)
        return 0.5 * (pred - target).pow(2).flatten(1).mean(dim=1)

    @torch.no_grad()
    def compute(self, obs, actions, next_obs, state_keys):
        return self.eta * _batched(self._error, obs, actions, next_obs)

    def update(self, obs, actions, next_obs):
        loss = self._error(obs, actions, next_obs).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return {"pix_fwd_loss": loss.item()}


class RND(Bonus):
    """Random Network Distillation (Burda et al. 2018).

    A fixed random target network and a trained predictor see the latest
    frame of s_{t+1}, normalised and clipped to [-5, 5].
    r_int = ||predictor(s') - target(s')||^2 (mean over features).

    ``obs_norm="pixel"`` (default, as in the RND paper) uses one mean/std per
    pixel; ``obs_norm="channel"`` one per colour channel. In MiniGrid many pixels
    are almost constant, so per-pixel statistics can blow up small changes
    (see docs/PROJECT_LOG.md, diagnosis v2).
    """

    learned = True

    def __init__(self, obs_shape, n_actions, out_dim=512, lr=1e-4, update_proportion=1.0, obs_norm="pixel"):
        super().__init__()
        _, h, w = obs_shape
        in_shape = (3, h, w)
        if obs_norm not in ("pixel", "channel"):
            raise ValueError(obs_norm)
        self.obs_norm = obs_norm
        self.update_proportion = update_proportion
        self.obs_rms = RunningMeanStd(shape=in_shape if obs_norm == "pixel" else (3,))

        t_trunk = conv_trunk(3, act=nn.LeakyReLU)
        self.target = nn.Sequential(t_trunk, layer_init(nn.Linear(trunk_out_dim(t_trunk, in_shape), out_dim)))
        p_trunk = conv_trunk(3, act=nn.LeakyReLU)
        self.predictor = nn.Sequential(
            p_trunk,
            layer_init(nn.Linear(trunk_out_dim(p_trunk, in_shape), 512)), nn.ReLU(),
            layer_init(nn.Linear(512, 512)), nn.ReLU(),
            layer_init(nn.Linear(512, out_dim)),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self._mean = self._std = None

    def update_obs_stats(self, next_obs: torch.Tensor) -> None:
        """Call once per rollout, before ``compute``."""
        x = next_obs[:, -3:].float().cpu().numpy()
        if self.obs_norm == "channel":
            x = x[:, :, ::2, ::2].transpose(0, 2, 3, 1).reshape(-1, 3)  # pixels as samples (subsampled)
        self.obs_rms.update(x)
        self._refresh_norm(next_obs.device)

    def load_obs_stats(self, state: dict, device) -> None:
        """Restore the observation statistics saved in a checkpoint."""
        self.obs_rms.mean, self.obs_rms.var, self.obs_rms.count = state["mean"], state["var"], state["count"]
        self._refresh_norm(device)

    def _refresh_norm(self, device) -> None:
        self._mean = torch.as_tensor(self.obs_rms.mean, dtype=torch.float32, device=device)
        self._std = torch.as_tensor(np.sqrt(self.obs_rms.var) + 1e-8, dtype=torch.float32, device=device)
        if self.obs_norm == "channel":
            self._mean, self._std = self._mean.view(3, 1, 1), self._std.view(3, 1, 1)

    def _norm(self, next_obs):
        return ((next_obs[:, -3:].float() - self._mean) / self._std).clamp(-5.0, 5.0)

    def _error(self, next_obs):
        x = self._norm(next_obs)
        return (self.predictor(x) - self.target(x)).pow(2).mean(dim=1)

    @torch.no_grad()
    def compute(self, obs, actions, next_obs, state_keys):
        return _batched(self._error, next_obs)

    def update(self, obs, actions, next_obs):
        err = self._error(next_obs)
        if self.update_proportion < 1.0:
            mask = (torch.rand_like(err) < self.update_proportion).float()
            loss = (err * mask).sum() / mask.sum().clamp(min=1.0)
        else:
            loss = err.mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return {"rnd_loss": loss.item()}


def make_bonus(method: str, obs_shape, n_actions, cfg) -> Bonus:
    if method == "none":
        return NoBonus()
    if method == "count":
        return CountBonus(count_on=cfg.count_on)
    if method == "icm":
        return ICM(obs_shape, n_actions, beta=cfg.icm_beta, eta=cfg.icm_eta, lr=cfg.bonus_lr,
                   feat_norm=bool(getattr(cfg, "icm_feat_norm", False)))
    if method == "icm_pixels":
        return ICMPixels(obs_shape, n_actions, eta=cfg.icm_eta, lr=cfg.bonus_lr)
    if method == "rnd":
        return RND(obs_shape, n_actions, lr=cfg.bonus_lr, update_proportion=cfg.rnd_update_proportion,
                   obs_norm=getattr(cfg, "rnd_obs_norm", "pixel"))
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
