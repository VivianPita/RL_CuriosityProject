"""Neural networks: shared CNN trunk and the PPO actor-critic with two value heads."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def conv_trunk(in_channels: int, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """3 strided convs: 56x56 -> 7x7x64 (works for any H, W divisible by 8)."""
    return nn.Sequential(
        layer_init(nn.Conv2d(in_channels, 32, 3, stride=2, padding=1)), act(),
        layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), act(),
        layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), act(),
        nn.Flatten(),
    )


def trunk_out_dim(trunk: nn.Module, obs_shape) -> int:
    with torch.no_grad():
        return int(trunk(torch.zeros(1, *obs_shape)).shape[1])


def to_float(obs: torch.Tensor) -> torch.Tensor:
    return obs.float() / 255.0


class ActorCritic(nn.Module):
    """Policy + extrinsic value head + intrinsic value head (Burda et al. 2018)."""

    def __init__(self, obs_shape, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = conv_trunk(obs_shape[0])
        self.fc = nn.Sequential(layer_init(nn.Linear(trunk_out_dim(self.trunk, obs_shape), hidden)), nn.ReLU())
        self.actor = layer_init(nn.Linear(hidden, n_actions), std=0.01)
        self.v_ext = layer_init(nn.Linear(hidden, 1), std=1.0)
        self.v_int = layer_init(nn.Linear(hidden, 1), std=1.0)

    def forward(self, obs: torch.Tensor):
        h = self.fc(self.trunk(to_float(obs)))
        return self.actor(h), self.v_ext(h).squeeze(-1), self.v_int(h).squeeze(-1)
