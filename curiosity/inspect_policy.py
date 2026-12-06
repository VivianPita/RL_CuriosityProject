"""Look at what a trained agent actually does.

    python -m curiosity.inspect_policy --run-dir runs/core/doorkey__icm__tv-none__s0

Loads ``model.pt`` from the run, plays ``--episodes`` episodes with the
stochastic policy (as in training; ``--greedy`` for argmax) and writes to
``<run-dir>/inspect/``:

  * ``summary.json``    success rate, episode length, action frequencies,
                        distinct states per episode, no-op fraction, door toggles,
                        mean intrinsic reward per action
  * ``actions.png``     how often each action is chosen
  * ``heatmap.png``     where the agent spends its time (cells of the grid, all episodes)
  * ``int_reward.png``  intrinsic reward along the first episode, by action
  * ``episode_0.gif``   the first episode: left, the full map (agent's view highlighted;
                        with a noisy TV, its cell has a magenta border and shows noise
                        while it is in the agent's view); right, the image the agent
                        actually receives (the policy's input)

The intrinsic reward is computed with the bonus as it is at the end of
training (ICM, ICM-pixels, RND). Count bonuses do not save their table, so
they show zero here.
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import Categorical

from .bonuses import RND, make_bonus
from .envs import ACTION_NAMES, NoisyTVWrapper, make_env
from .models import ActorCritic

MAX_GIF_FRAMES = 300
MAP_TILE = 24
TV_BORDER = np.array([214, 51, 132], dtype=np.uint8)  # magenta: not a MiniGrid object colour


def find_tv(env):
    """The NoisyTVWrapper inside ``env``, or None."""
    e = env
    while e is not None:
        if isinstance(e, NoisyTVWrapper):
            return e
        e = getattr(e, "env", None)
    return None


def demo_frame(env, obs, tv_in_view: bool, rng) -> np.ndarray:
    """Full map (with the TV drawn) beside the agent's own view, as one RGB image."""
    u = env.unwrapped
    m = u.get_frame(highlight=True, tile_size=MAP_TILE).copy()
    tv = find_tv(env)
    if tv is not None and tv.tv_pos is not None:
        x, y = tv.tv_pos
        ys, xs = slice(y * MAP_TILE, (y + 1) * MAP_TILE), slice(x * MAP_TILE, (x + 1) * MAP_TILE)
        if tv_in_view:
            m[ys, xs] = rng.integers(0, 256, size=(MAP_TILE, MAP_TILE, 3), dtype=np.uint8)
        b = 3
        m[ys, xs][:b], m[ys, xs][-b:] = TV_BORDER, TV_BORDER
        m[ys, xs][:, :b], m[ys, xs][:, -b:] = TV_BORDER, TV_BORDER
    view = np.asarray(obs)[-3:].transpose(1, 2, 0)  # latest frame, HWC
    h = m.shape[0]
    k = max(1, h // view.shape[0])
    view = view.repeat(k, axis=0).repeat(k, axis=1)
    pad = np.full((h, view.shape[1], 3), 255, dtype=np.uint8)
    pad[: min(h, view.shape[0])] = view[:h]
    gap = np.full((h, 12, 3), 255, dtype=np.uint8)
    return np.concatenate([m, gap, pad], axis=1)


def load_run(run_dir: str, device):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location=device, weights_only=False)
    env = make_env(cfg["env"], cfg["tv"], cfg["tile_size"], cfg["frame_stack"])
    obs_shape, n_actions = env.observation_space.shape, env.action_space.n
    agent = ActorCritic(obs_shape, n_actions).to(device)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    bonus = make_bonus(cfg["method"], obs_shape, n_actions, SimpleNamespace(**cfg)).to(device)
    bonus.load_state_dict(ckpt["bonus"])
    if isinstance(bonus, RND) and "rnd_obs_rms" in ckpt:
        bonus.load_obs_stats(ckpt["rnd_obs_rms"], device)
    return cfg, env, agent, bonus


def play(env, agent, bonus, device, episodes: int, greedy: bool, seed: int, gif_path: str | None):
    u = env.unwrapped
    n_actions = env.action_space.n
    visits = np.zeros((u.width, u.height), dtype=np.int64)
    ep_stats, int_by_action = [], [[] for _ in range(n_actions)]
    first_trace, frames = [], []
    learned = bonus.learned and not (isinstance(bonus, RND) and bonus._mean is None)
    draw_rng = np.random.default_rng(seed)

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        u = env.unwrapped
        states, actions, noops, toggles, done, ret = {info["state_key"]}, [], 0, 0, False, 0.0
        while not done:
            x, y = int(u.agent_pos[0]), int(u.agent_pos[1])
            if x < visits.shape[0] and y < visits.shape[1]:
                visits[x, y] += 1
            if ep == 0 and gif_path and len(frames) < MAX_GIF_FRAMES:
                frames.append(demo_frame(env, obs, bool(info.get("tv_in_view", False)), draw_rng))
            o = torch.as_tensor(obs, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, _, _ = agent(o)
            a = int(logits.argmax(-1)) if greedy else int(Categorical(logits=logits).sample())
            prev_key = info["state_key"]
            obs2, r, term, trunc, info = env.step(a)
            done = term or trunc
            ret += float(r)
            if learned:
                o2 = torch.as_tensor(obs2, device=device).unsqueeze(0)
                ri = float(bonus.compute(o, torch.tensor([a], device=device), o2, np.array([info["state_key"]]))[0])
                int_by_action[a].append(ri)
                if ep == 0:
                    first_trace.append((a, ri))
            actions.append(a)
            noops += int(info["state_key"] == prev_key)
            toggles += int(a == 5 and info["state_key"] != prev_key)
            states.add(info["state_key"])
            obs = obs2
        ep_stats.append({"return": ret, "success": float(ret > 0), "length": len(actions),
                         "distinct_states": len(states), "noop_frac": noops / len(actions),
                         "effective_toggles": toggles,
                         "action_counts": np.bincount(actions, minlength=n_actions).tolist()})
    return visits, ep_stats, int_by_action, first_trace, frames


def save_outputs(out, cfg, visits, ep_stats, int_by_action, first_trace, frames, greedy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [ACTION_NAMES[a] if a < len(ACTION_NAMES) else str(a) for a in range(len(int_by_action))]
    counts = np.sum([e["action_counts"] for e in ep_stats], axis=0)
    frac = counts / counts.sum()
    summary = {
        "run": cfg["run_dir"], "env": cfg["env"], "method": cfg["method"], "tv": cfg["tv"],
        "episodes": len(ep_stats), "policy": "greedy" if greedy else "stochastic",
        "success_rate": float(np.mean([e["success"] for e in ep_stats])),
        "return_mean": float(np.mean([e["return"] for e in ep_stats])),
        "length_mean": float(np.mean([e["length"] for e in ep_stats])),
        "distinct_states_mean": float(np.mean([e["distinct_states"] for e in ep_stats])),
        "noop_frac_mean": float(np.mean([e["noop_frac"] for e in ep_stats])),
        "effective_toggles_mean": float(np.mean([e["effective_toggles"] for e in ep_stats])),
        "action_frac": {n: float(f) for n, f in zip(names, frac)},
        "int_reward_by_action": {n: (float(np.mean(v)) if v else None) for n, v in zip(names, int_by_action)},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    title = f"{cfg['env']} | {cfg['method']} | tv={cfg['tv']} | seed {cfg['seed']}"
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(names, frac)
    ax.set_ylabel("fraction of steps")
    ax.set_title(f"Actions chosen — {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "actions.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(np.log1p(visits.T), cmap="magma", origin="upper")
    fig.colorbar(im, ax=ax, label="log(1 + visits)")
    ax.set_title(f"Where the agent goes\n{title}", fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "heatmap.png"), dpi=130)
    plt.close(fig)

    if first_trace:
        a, r = np.array(first_trace).T
        fig, ax = plt.subplots(figsize=(8, 3))
        for k, n in enumerate(names):
            m = a == k
            if m.any():
                ax.scatter(np.flatnonzero(m), r[m], s=8, label=n)
        ax.set_xlabel("step of episode 0")
        ax.set_ylabel("raw intrinsic reward")
        ax.set_title(f"Intrinsic reward along one episode — {title}", fontsize=9)
        ax.legend(fontsize=7, ncol=4)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "int_reward.png"), dpi=130)
        plt.close(fig)

    if frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(os.path.join(out, "episode_0.gif"), save_all=True, append_images=imgs[1:], duration=120, loop=0)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, env, agent, bonus = load_run(args.run_dir, device)
    out = os.path.join(args.run_dir, "inspect")
    os.makedirs(out, exist_ok=True)
    visits, ep_stats, int_by_action, trace, frames = play(
        env, agent, bonus, device, args.episodes, args.greedy, args.seed,
        None if args.no_gif else os.path.join(out, "episode_0.gif"))
    summary = save_outputs(out, cfg, visits, ep_stats, int_by_action, trace, frames, args.greedy)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
