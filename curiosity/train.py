"""PPO with an optional exploration bonus on MiniGrid.

Example:
    python -m curiosity.train --env doorkey --method icm --seed 0 --total-steps 2000000
    python -m curiosity.train --env doorkey --method rnd --tv local --seed 0

Writes ``<run_dir>/config.json``, ``progress.csv`` (one row per PPO update),
``model.pt`` and finally ``done.json``.

Resumable: every ``--checkpoint-every`` updates, and when ``--deadline`` (unix time) is
reached, the full training state is saved to ``checkpoint.pt`` (networks, optimisers,
normalisers, statistics, random-number generators and the environments themselves).
Running the same command again continues from there. Without ``--deadline`` a run
simply goes to the end. ``checkpoint.pt`` is deleted when the run finishes.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .bonuses import METHODS, RND, make_bonus
from .envs import ACTION_NAMES, TV_MODES, SyncVecEnv, make_vec_env, resolve_env_id
from .models import ActorCritic
from .utils import EMAMeanStd, RewardForwardFilter, RunningMeanStd, gae

# Intrinsic-reward coefficients chosen by the pilot (roadmap steps 4-5, docs/PROJECT_LOG.md):
# DoorKey-8x8 grid + MultiRoom-N4-S5 check, 3 seeds, rules in curiosity/pilot_select.py.
# ICM-pixels is not tuned (ablation of ICM) and uses ICM's value.
DEFAULT_INT_COEF = {"none": 0.0, "count": 0.003, "icm": 0.05, "icm_pixels": 0.05, "rnd": 0.05}


@dataclass
class Config:
    # experiment
    env: str = "doorkey"
    method: str = "none"
    tv: str = "none"
    seed: int = 0
    total_steps: int = 2_000_000
    run_dir: str = ""
    runs_root: str = "runs"
    tag: str = "default"
    device: str = "auto"
    vec: str = "sync"  # sync | subproc
    # observations
    tile_size: int = 8
    frame_stack: int = 1
    # PPO
    num_envs: int = 16
    num_steps: int = 128
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gamma_int: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ext_coef: float = 1.0
    int_coef: float = -1.0  # <0 -> DEFAULT_INT_COEF[method]
    int_episodic: bool = False
    norm_int: int = -1  # -1 -> on for icm/icm_pixels/rnd, off for count
    int_norm: str = "ema"  # ema (short memory, default) | rff (whole history, RND paper; the old default)
    int_norm_decay: float = 0.95  # EMA memory ~ 1 / (1 - decay) PPO updates
    # bonuses
    bonus_lr: float = 1e-4
    icm_beta: float = 0.2
    icm_eta: float = 1.0
    rnd_update_proportion: float = 1.0
    rnd_obs_norm: str = "pixel"  # pixel (RND paper) | channel
    count_on: str = "state"  # state | obs
    icm_feat_norm: bool = True  # L2-normalise ICM features (False = original paper)
    # logging
    window: int = 100  # episodes in the rolling success/return window
    # resuming (infrastructure only: does not change what is learned)
    deadline: float = 0.0  # unix time; at the first update after it, save checkpoint.pt and stop (0 = never)
    checkpoint_every: int = 200  # PPO updates between checkpoints (~400k steps; 0 = only at the deadline)
    save_model: bool = True
    extra: dict = field(default_factory=dict)

    def finalize(self) -> "Config":
        if self.method not in METHODS:
            raise ValueError(f"--method must be one of {METHODS}")
        if self.tv not in TV_MODES:
            raise ValueError(f"--tv must be one of {TV_MODES}")
        if self.int_coef < 0:
            self.int_coef = DEFAULT_INT_COEF[self.method]
        if self.int_norm not in ("ema", "rff"):
            raise ValueError("--int-norm must be ema or rff")
        if self.norm_int < 0:
            self.norm_int = int(self.method in ("icm", "icm_pixels", "rnd"))
        if not self.run_dir:
            name = f"{self.env}__{self.method}__tv-{self.tv}__s{self.seed}"
            self.run_dir = os.path.join(self.runs_root, self.tag, name)
        return self


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            p.add_argument(flag, type=type(default), default=default)
    return Config(**vars(p.parse_args(argv))).finalize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _save_checkpoint(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash while saving never leaves a broken checkpoint


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def train(cfg: Config) -> str:
    set_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if cfg.device == "auto" else cfg.device))
    os.makedirs(cfg.run_dir, exist_ok=True)
    with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "env_id": resolve_env_id(cfg.env)}, f, indent=2)

    envs = make_vec_env(cfg.env, cfg.num_envs, cfg.seed, cfg.tv, cfg.tile_size, cfg.frame_stack, cfg.vec)
    obs_shape = envs.observation_space.shape
    n_actions = envs.action_space.n
    T, N = cfg.num_steps, cfg.num_envs
    batch_size = T * N
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = max(1, cfg.total_steps // batch_size)
    use_int = cfg.method != "none" and cfg.int_coef > 0

    agent = ActorCritic(obs_shape, n_actions).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    bonus = make_bonus(cfg.method, obs_shape, n_actions, cfg).to(device)
    int_rff = RewardForwardFilter(cfg.gamma_int)
    int_rms = EMAMeanStd(cfg.int_norm_decay) if cfg.int_norm == "ema" else RunningMeanStd()

    # rollout storage
    obs_buf = torch.zeros((T, N, *obs_shape), dtype=torch.uint8, device=device)
    next_obs_buf = torch.zeros_like(obs_buf)
    act_buf = torch.zeros((T, N), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=bool)
    vext_buf = np.zeros((T, N), dtype=np.float32)
    vint_buf = np.zeros((T, N), dtype=np.float32)
    key_buf = np.zeros((T, N), dtype=np.int64)
    prev_key_buf = np.zeros((T, N), dtype=np.int64)
    tv_buf = np.zeros((T, N), dtype=bool)

    # episode statistics
    ep_ret = np.zeros(N, dtype=np.float64)
    ep_len = np.zeros(N, dtype=np.int64)
    ep_states = [set() for _ in range(N)]
    window = deque(maxlen=cfg.window)  # (return, success, length, distinct states)
    all_states: set = set()
    episodes = 0

    obs_np, infos = envs.reset()
    cur_keys = np.array([info["state_key"] for info in infos], dtype=np.int64)
    for i, info in enumerate(infos):
        ep_states[i].add(info["state_key"])
        all_states.add(info["state_key"])
    next_obs = torch.as_tensor(obs_np, device=device)

    csv_path = os.path.join(cfg.run_dir, "progress.csv")
    ckpt_path = os.path.join(cfg.run_dir, "checkpoint.pt")
    global_step, start_update = 0, 1
    writer = None

    if os.path.exists(ckpt_path):  # ---------------- resume ---------------- #
        # load on the CPU: random-generator states must stay CPU tensors; load_state_dict below
        # copies network and optimiser tensors to the training device
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ck["agent"])
        optimizer.load_state_dict(ck["optimizer"])
        bonus.load_state_dict(ck["bonus"])
        if ck.get("bonus_opt") is not None:
            bonus.opt.load_state_dict(ck["bonus_opt"])
        for attr, val in ck.get("bonus_extra", {}).items():
            setattr(bonus, attr, val)
        int_rff, int_rms = ck["int_rff"], ck["int_rms"]
        global_step, episodes, start_update = ck["global_step"], ck["episodes"], ck["update"] + 1
        ep_ret, ep_len, ep_states = ck["ep_ret"], ck["ep_len"], ck["ep_states"]
        window = deque(ck["window"], maxlen=cfg.window)
        all_states = ck["all_states"]
        if ck.get("envs") is not None and isinstance(envs, SyncVecEnv):
            envs.close()
            envs.envs = ck["envs"]
            next_obs = torch.as_tensor(ck["next_obs"], device=device)
            cur_keys = ck["cur_keys"]
        else:  # environments could not be saved: continue from fresh episodes
            ep_ret[:], ep_len[:] = 0.0, 0
            ep_states = [{int(k)} for k in cur_keys]
        _set_rng_state(ck["rng"])
        print(f"resumed {cfg.run_dir} at step {global_step} (update {ck['update']}/{num_updates})", flush=True)
        # drop rows logged after the checkpoint (a session killed between two periodic checkpoints):
        # those updates are run again now, so keeping them would duplicate them
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            fieldnames = next(reader)
            u_col = fieldnames.index("update")
            kept = [r for r in reader if r and int(float(r[u_col])) <= ck["update"]]
        with open(csv_path + ".tmp", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fieldnames)
            w.writerows(kept)
        os.replace(csv_path + ".tmp", csv_path)
        csv_file = open(csv_path, "a", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    else:
        csv_file = open(csv_path, "w", newline="")
    step0, start = global_step, time.time()

    def checkpoint(update: int) -> None:
        envs_state = None
        if isinstance(envs, SyncVecEnv):
            try:
                import pickle
                pickle.dumps(envs.envs)
                envs_state = envs.envs
            except Exception as e:  # noqa: BLE001
                print("warning: environments not saved in the checkpoint:", e, flush=True)
        extra = {a: getattr(bonus, a) for a in ("counts", "obs_rms") if hasattr(bonus, a)}
        _save_checkpoint(ckpt_path, {
            "update": update, "global_step": global_step, "episodes": episodes,
            "agent": agent.state_dict(), "optimizer": optimizer.state_dict(), "bonus": bonus.state_dict(),
            "bonus_opt": bonus.opt.state_dict() if hasattr(bonus, "opt") else None, "bonus_extra": extra,
            "int_rff": int_rff, "int_rms": int_rms, "ep_ret": ep_ret, "ep_len": ep_len, "ep_states": ep_states,
            "window": list(window), "all_states": all_states, "envs": envs_state,
            "next_obs": next_obs.cpu().numpy(), "cur_keys": cur_keys, "rng": _rng_state(),
        })

    for update in range(start_update, num_updates + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)

        # ---------------- rollout ---------------- #
        for t in range(T):
            obs_buf[t] = next_obs
            prev_key_buf[t] = cur_keys
            with torch.no_grad():
                logits, v_e, v_i = agent(next_obs)
                dist = Categorical(logits=logits)
                action = dist.sample()
            act_buf[t], logp_buf[t] = action, dist.log_prob(action)
            vext_buf[t], vint_buf[t] = v_e.cpu().numpy(), v_i.cpu().numpy()

            o, r, term, trunc, infos, final_obs, final_infos = envs.step(action.cpu().numpy())
            done = term | trunc
            real_next = o.copy()
            for i in np.flatnonzero(done):
                real_next[i] = final_obs[i]
            step_infos = [final_infos[i] if done[i] else infos[i] for i in range(N)]

            next_obs_buf[t] = torch.as_tensor(real_next, device=device)
            rew_buf[t], done_buf[t] = r, done
            key_buf[t] = [inf["state_key"] for inf in step_infos]
            tv_buf[t] = [inf["tv_in_view"] for inf in step_infos]

            ep_ret += r
            ep_len += 1
            for i in range(N):
                k = int(key_buf[t, i])
                ep_states[i].add(k)
                all_states.add(k)
                if done[i]:
                    window.append((ep_ret[i], float(ep_ret[i] > 0), ep_len[i], len(ep_states[i])))
                    episodes += 1
                    ep_ret[i], ep_len[i] = 0.0, 0
                    ep_states[i] = {infos[i]["state_key"]}
                    all_states.add(infos[i]["state_key"])
            cur_keys = np.array([inf["state_key"] for inf in infos], dtype=np.int64)
            next_obs = torch.as_tensor(o, device=device)
            global_step += N

        with torch.no_grad():
            _, last_ve, last_vi = agent(next_obs)
        last_ve, last_vi = last_ve.cpu().numpy(), last_vi.cpu().numpy()

        # ---------------- intrinsic rewards ---------------- #
        flat_obs = obs_buf.reshape(batch_size, *obs_shape)
        flat_next = next_obs_buf.reshape(batch_size, *obs_shape)
        flat_act = act_buf.reshape(batch_size)
        if isinstance(bonus, RND):
            bonus.update_obs_stats(flat_next)
        int_raw = bonus.compute(flat_obs, flat_act, flat_next, key_buf.reshape(-1)).reshape(T, N)
        int_rew = int_raw
        if use_int and cfg.norm_int:
            rffs = np.stack([int_rff.update(int_raw[t]) for t in range(T)])
            int_rms.update(rffs.reshape(-1))
            int_rew = int_raw / np.sqrt(float(int_rms.var) + 1e-8)

        # ---------------- advantages ---------------- #
        adv_e, ret_e = gae(rew_buf, vext_buf, last_ve, done_buf, cfg.gamma, cfg.gae_lambda, episodic=True)
        if use_int:
            adv_i, ret_i = gae(int_rew.astype(np.float32), vint_buf, last_vi, done_buf, cfg.gamma_int,
                               cfg.gae_lambda, episodic=cfg.int_episodic)
            adv = cfg.ext_coef * adv_e + cfg.int_coef * adv_i
        else:
            adv_i = np.zeros_like(adv_e)
            ret_i = np.zeros_like(ret_e)
            adv = adv_e

        b_adv = torch.as_tensor(adv.reshape(-1), device=device)
        b_ret_e = torch.as_tensor(ret_e.reshape(-1), device=device)
        b_ret_i = torch.as_tensor(ret_i.reshape(-1), device=device)
        b_logp = logp_buf.reshape(-1)

        # ---------------- PPO + bonus update ---------------- #
        stats = {"approx_kl": [], "clipfrac": [], "pg_loss": [], "v_loss": [], "entropy": []}
        bonus_stats: dict = {}
        idx = np.arange(batch_size)
        for _ in range(cfg.update_epochs):
            np.random.shuffle(idx)
            for s in range(0, batch_size, minibatch_size):
                mb = torch.as_tensor(idx[s : s + minibatch_size], device=device)
                logits, v_e, v_i = agent(flat_obs[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(flat_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                v_loss = 0.5 * (v_e - b_ret_e[mb]).pow(2).mean()
                if use_int:
                    v_loss = v_loss + 0.5 * (v_i - b_ret_i[mb]).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optimizer.step()

                if bonus.learned:
                    for k, v in bonus.update(flat_obs[mb], flat_act[mb], flat_next[mb]).items():
                        bonus_stats.setdefault(k, []).append(v)

                with torch.no_grad():
                    stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                stats["pg_loss"].append(pg_loss.item())
                stats["v_loss"].append(v_loss.item())
                stats["entropy"].append(entropy.item())

        # ---------------- logging ---------------- #
        w = np.array(window) if window else np.full((1, 4), np.nan)
        act_frac = np.bincount(act_buf.cpu().numpy().ravel(), minlength=n_actions) / batch_size
        diag = {
            # scale of the two advantage streams after weighting: if adv_int_std << adv_ext_std
            # the bonus barely affects the policy
            "adv_ext_std": float(np.std(cfg.ext_coef * adv_e)),
            "adv_int_std": float(np.std(cfg.int_coef * adv_i)) if use_int else 0.0,
            # fraction of steps whose true state did not change (bumping walls, useless actions)
            "noop_frac": float(np.mean(key_buf == prev_key_buf)),
            **{f"act_{ACTION_NAMES[a] if a < len(ACTION_NAMES) else a}": float(act_frac[a]) for a in range(n_actions)},
        }
        row = {
            "update": update,
            "global_step": global_step,
            "episodes": episodes,
            "success_rate": float(np.mean(w[:, 1])),
            "return_mean": float(np.mean(w[:, 0])),
            "ep_len_mean": float(np.mean(w[:, 2])),
            "ep_distinct_states": float(np.mean(w[:, 3])),
            "distinct_states_total": len(all_states),
            "tv_in_view_frac": float(tv_buf.mean()),
            "int_reward_raw_mean": float(np.mean(int_raw)),
            "int_reward_mean": float(np.mean(int_rew)),
            "ext_reward_mean": float(rew_buf.mean()),
            "sps": int((global_step - step0) / max(time.time() - start, 1e-6)),
            **diag,
            **{k: float(np.mean(v)) for k, v in stats.items()},
            **{k: float(np.mean(v)) for k, v in bonus_stats.items()},
        }
        if writer is None:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in writer.fieldnames})
        csv_file.flush()
        if update % 10 == 0 or update == num_updates:
            print(f"[{cfg.env}|{cfg.method}|tv={cfg.tv}|s{cfg.seed}] step {global_step:>9d} "
                  f"succ {row['success_rate']:.2f} ret {row['return_mean']:.3f} "
                  f"states {row['distinct_states_total']} tv {row['tv_in_view_frac']:.2f} sps {row['sps']}",
                  flush=True)
        if update < num_updates:
            if cfg.deadline and time.time() >= cfg.deadline:
                checkpoint(update)
                csv_file.close()
                envs.close()
                print(f"PAUSED {cfg.run_dir} at step {global_step}: run the same command again to continue",
                      flush=True)
                return cfg.run_dir
            if cfg.checkpoint_every and update % cfg.checkpoint_every == 0:
                checkpoint(update)

    csv_file.close()
    envs.close()
    if cfg.save_model:
        ckpt = {"agent": agent.state_dict(), "bonus": bonus.state_dict(), "config": dataclasses.asdict(cfg),
                "int_rms": int_rms.state_dict()}
        if isinstance(bonus, RND):
            ckpt["rnd_obs_rms"] = bonus.obs_rms.state_dict()
        torch.save(ckpt, os.path.join(cfg.run_dir, "model.pt"))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    with open(os.path.join(cfg.run_dir, "done.json"), "w") as f:
        json.dump({"global_step": global_step, "minutes": (time.time() - start) / 60}, f)
    return cfg.run_dir


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
