"""MiniGrid environments, the noisy-TV variants and the vectorised env used by PPO.

Observations are egocentric RGB images (7x7 view, ``tile_size`` px per cell,
so 56x56x3 with the default tile size), returned channel-first and optionally
frame-stacked: shape ``(3 * frame_stack, H, W)``, dtype uint8.

Every step's ``info`` carries
  * ``state_key``  -- a 64-bit hash of the *true* environment state (agent
    position/direction, carried object, doors, keys, balls, boxes). It ignores
    the observation, so the noisy TV cannot inflate it. Used for count-based
    exploration and for the "distinct states visited" metric.
  * ``tv_in_view`` -- whether the noisy TV is visible in this observation
    (always False without a TV).
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
from collections import deque
from functools import partial

import gymnasium as gym
import minigrid  # noqa: F401  (registers the MiniGrid-* environments)
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper

ENV_IDS = {
    "doorkey": "MiniGrid-DoorKey-8x8-v0",
    "multiroom": "MiniGrid-MultiRoom-N4-S5-v0",
    "keycorridor": "MiniGrid-KeyCorridorS3R3-v0",
    # small sanity-check environment (PPO alone solves it quickly)
    "doorkey5": "MiniGrid-DoorKey-5x5-v0",
    # harder variants, in case PPO alone solves the main ones (see docs/PROJECT_LOG.md)
    "multiroom6": "MiniGrid-MultiRoom-N6-v0",
    "keycorridor4": "MiniGrid-KeyCorridorS4R3-v0",
}

TV_MODES = ("none", "global", "local", "action")
DONE_ACTION = 6  # MiniGrid's "done" action, unused by these tasks
ACTION_NAMES = ("left", "right", "forward", "pickup", "drop", "toggle", "done")


def resolve_env_id(name: str) -> str:
    return ENV_IDS.get(name, name)


# --------------------------------------------------------------------------- #
# Noisy TV
# --------------------------------------------------------------------------- #
class NoisyTVWrapper(gym.Wrapper):
    """Adds a source of unpredictable observations ("noisy TV").

    Modes
      * ``global``: a fixed one-tile patch (top-left corner of the egocentric
        image) is random noise at every step. Always present, so it raises the
        bonus roughly uniformly and does not attract the agent to any place.
      * ``local`` (main setting): at reset a TV is placed on a random empty
        floor cell reachable from the agent's start without crossing doors.
        Whenever that cell is visible, its tile in the image is random noise.
        The agent can *seek* the noise by walking to it and looking at it.
      * ``action``: like ``local``, but the TV only shows noise on steps where
        the agent uses the otherwise useless ``done`` action ("changing the
        channel", as in Burda et al. 2018); otherwise it shows a constant grey
        tile.

    The TV only changes the observation: rewards, dynamics and ``state_key``
    are unchanged.
    """

    def __init__(self, env: gym.Env, mode: str = "local", tile_size: int = 8):
        super().__init__(env)
        if mode not in TV_MODES or mode == "none":
            raise ValueError(f"invalid noisy-TV mode {mode!r}")
        self.mode = mode
        self.ts = tile_size
        self.tv_pos: tuple[int, int] | None = None
        self._rng = np.random.default_rng()

    # -- helpers ------------------------------------------------------------ #
    def _reachable_empty_cells(self) -> list[tuple[int, int]]:
        u = self.unwrapped
        start = (int(u.agent_pos[0]), int(u.agent_pos[1]))
        seen = {start}
        queue = deque([start])
        cells = []
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < u.width and 0 <= ny < u.height) or (nx, ny) in seen:
                    continue
                if u.grid.get(nx, ny) is None:  # empty floor only
                    seen.add((nx, ny))
                    queue.append((nx, ny))
                    cells.append((nx, ny))
        return cells

    def _tv_view_slice(self):
        """Pixel slice of the TV tile in the egocentric image, or None if not visible."""
        u = self.unwrapped
        if self.tv_pos is None:
            return None
        x, y = self.tv_pos
        if (x, y) == (int(u.agent_pos[0]), int(u.agent_pos[1])):
            return None  # standing on it: that tile shows the agent itself
        coords = u.relative_coords(x, y)
        if coords is None:
            return None
        vx, vy = coords
        _, vis_mask = u.gen_obs_grid()
        if not vis_mask[vx, vy]:
            return None
        ts = self.ts
        return (slice(vy * ts, (vy + 1) * ts), slice(vx * ts, (vx + 1) * ts))

    def _noise(self, shape) -> np.ndarray:
        return self._rng.integers(0, 256, size=shape, dtype=np.uint8)

    def _apply(self, obs: np.ndarray, action: int | None) -> tuple[np.ndarray, bool]:
        obs = obs.copy()
        ts = self.ts
        if self.mode == "global":
            obs[0:ts, 0:ts] = self._noise((ts, ts, obs.shape[2]))
            return obs, True
        sl = self._tv_view_slice()
        if sl is None:
            return obs, False
        if self.mode == "local" or action == DONE_ACTION:
            obs[sl] = self._noise((ts, ts, obs.shape[2]))
        else:  # "action" mode, TV switched off
            obs[sl] = 100
        return obs, True

    # -- gym API ------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng(seed + 12345)
        self.tv_pos = None
        if self.mode != "global":
            cells = self._reachable_empty_cells()
            if cells:
                self.tv_pos = cells[int(self._rng.integers(len(cells)))]
        obs, in_view = self._apply(obs, None)
        info["tv_in_view"] = in_view
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs, in_view = self._apply(obs, int(action))
        info["tv_in_view"] = in_view
        return obs, reward, terminated, truncated, info


# --------------------------------------------------------------------------- #
# True-state key, channel-first frame stacking
# --------------------------------------------------------------------------- #
def true_state_key(u) -> int:
    """64-bit hash of the true MiniGrid state (independent of the observation)."""
    parts = [int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)]
    c = u.carrying
    parts += [OBJECT_TO_IDX[c.type], COLOR_TO_IDX[c.color]] if c is not None else [0, 0]
    for idx, obj in enumerate(u.grid.grid):
        if obj is None or obj.type not in ("door", "key", "ball", "box"):
            continue
        parts += [
            idx,
            OBJECT_TO_IDX[obj.type],
            COLOR_TO_IDX[obj.color],
            int(getattr(obj, "is_open", False)),
            int(getattr(obj, "is_locked", False)),
        ]
    digest = hashlib.blake2b(np.asarray(parts, dtype=np.int64).tobytes(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


class StateInfoWrapper(gym.Wrapper):
    """Adds ``state_key`` and a default ``tv_in_view`` to every info dict."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["state_key"] = true_state_key(self.unwrapped)
        info.setdefault("tv_in_view", False)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["state_key"] = true_state_key(self.unwrapped)
        info.setdefault("tv_in_view", False)
        return obs, reward, terminated, truncated, info


class FrameStackCHW(gym.Wrapper):
    """HWC uint8 image -> CHW, stacking the last ``k`` frames along channels."""

    def __init__(self, env: gym.Env, k: int = 1):
        super().__init__(env)
        self.k = k
        h, w, c = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, shape=(c * k, h, w), dtype=np.uint8)
        self.frames: deque = deque(maxlen=k)

    def _obs(self):
        return np.concatenate(list(self.frames), axis=0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = np.transpose(obs, (2, 0, 1))
        for _ in range(self.k):
            self.frames.append(frame)
        return self._obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(np.transpose(obs, (2, 0, 1)))
        return self._obs(), reward, terminated, truncated, info


def make_env(env_id: str, tv: str = "none", tile_size: int = 8, frame_stack: int = 1) -> gym.Env:
    env = gym.make(resolve_env_id(env_id))
    env = RGBImgPartialObsWrapper(env, tile_size=tile_size)
    env = ImgObsWrapper(env)
    if tv != "none":
        env = NoisyTVWrapper(env, mode=tv, tile_size=tile_size)
    env = StateInfoWrapper(env)
    env = FrameStackCHW(env, k=frame_stack)
    return env


# --------------------------------------------------------------------------- #
# Vectorised envs with explicit final observations
# --------------------------------------------------------------------------- #
class SyncVecEnv:
    """Minimal sequential vector env.

    ``step`` auto-resets finished envs and returns the *final* observation and
    info of each finished episode separately, so intrinsic rewards can be
    computed on the true last transition (independent of gymnasium's
    autoreset conventions, which changed between versions).
    """

    def __init__(self, env_fns, seeds):
        self.envs = [fn() for fn in env_fns]
        self.seeds = list(seeds)
        self.num_envs = len(self.envs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self):
        results = [env.reset(seed=s) for env, s in zip(self.envs, self.seeds)]
        obs, infos = zip(*results)
        return np.stack(obs), list(infos)

    def step(self, actions):
        out = [_step_autoreset(env, a) for env, a in zip(self.envs, actions)]
        return _collate(out)

    def close(self):
        for env in self.envs:
            env.close()


def _step_autoreset(env, action):
    obs, rew, term, trunc, info = env.step(int(action))
    final_obs = final_info = None
    if term or trunc:
        final_obs, final_info = obs, info
        obs, info = env.reset()
    return obs, rew, term, trunc, info, final_obs, final_info


def _collate(out):
    obs, rew, term, trunc, infos, final_obs, final_infos = zip(*out)
    return (
        np.stack(obs),
        np.asarray(rew, dtype=np.float32),
        np.asarray(term, dtype=bool),
        np.asarray(trunc, dtype=bool),
        list(infos),
        list(final_obs),
        list(final_infos),
    )


def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(_step_autoreset(env, data))
            elif cmd == "reset":
                remote.send(env.reset(seed=data))
            elif cmd == "spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class SubprocVecEnv:
    """Same interface as SyncVecEnv, one process per env (useful with many CPU cores)."""

    def __init__(self, env_fns, seeds):
        ctx = mp.get_context("spawn")
        self.seeds = list(seeds)
        self.num_envs = len(env_fns)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.procs = []
        for work_remote, remote, fn in zip(work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(work_remote, remote, fn), daemon=True)
            p.start()
            work_remote.close()
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        self.observation_space, self.action_space = self.remotes[0].recv()

    def reset(self):
        for remote, s in zip(self.remotes, self.seeds):
            remote.send(("reset", s))
        obs, infos = zip(*[r.recv() for r in self.remotes])
        return np.stack(obs), list(infos)

    def step(self, actions):
        for remote, a in zip(self.remotes, actions):
            remote.send(("step", int(a)))
        return _collate([r.recv() for r in self.remotes])

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


def make_vec_env(env_id, num_envs, seed, tv="none", tile_size=8, frame_stack=1, vec="sync"):
    fns = [partial(make_env, env_id, tv, tile_size, frame_stack) for _ in range(num_envs)]
    seeds = [seed * 1000 + i for i in range(num_envs)]
    cls = SubprocVecEnv if vec == "subproc" else SyncVecEnv
    return cls(fns, seeds)
