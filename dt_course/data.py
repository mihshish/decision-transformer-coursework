"""Сбор фиксированных offline-данных, RTG и выборка последовательностей."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from .envs import make_env, specification, controller


def returns_to_go(rewards):
    """Недисконтированный возврат до конца эпизода, независимо от окна K."""
    return np.cumsum(np.asarray(rewards, dtype=np.float64)[::-1])[::-1].astype(np.float32)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def collect_dataset(name: str, episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    env = make_env(name)
    trajectories = []
    # Случайные действия промежуточных шагов MemoryCue независимы от сигнала.
    # Поэтому они не могут заменить память о начальном наблюдении.
    if name == 'pendulum_full':
        from .pendulum import NOISE, teacher_action
        noise_levels = NOISE
    elif name == 'pendulum_angle':
        raise ValueError('Сначала соберите полные траектории, затем скройте скорость')
    else:
        noise_levels = [0.0, 0.05, 0.15, 0.3, 0.5] if name == "cartpole" else [0.0, 0.25, 0.5]
    for episode in range(episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = env.reset(seed=ep_seed)
        noise = noise_levels[episode % len(noise_levels)]
        states, actions, rewards = [], [], []
        done = False
        while not done:
            if name == "memory":
                action = int(rng.integers(2)) if env.t < env.horizon - 1 else env.cue
                if env.t == env.horizon - 1 and rng.random() < noise:
                    action = 1 - action
            elif name == 'pendulum_full':
                action = int(rng.integers(3)) if rng.random() < noise else teacher_action(obs)
            else:
                action = int(rng.integers(2)) if rng.random() < noise else controller(obs)
            states.append(np.asarray(obs, dtype=np.float32))
            actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated or truncated
        rewards = np.array(rewards, dtype=np.float32)
        trajectories.append({"states": np.array(states, dtype=np.float32),
                             "actions": np.array(actions, dtype=np.int64),
                             "rewards": rewards, "rtg": returns_to_go(rewards),
                             "episode_id": episode, "seed": ep_seed, "noise": noise})
    env.close()
    return trajectories


def save_dataset(trajectories, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(t["actions"]) for t in trajectories], dtype=np.int64)
    arrays = {key: np.concatenate([t[key] for t in trajectories])
              for key in ["states", "actions", "rewards", "rtg"]}
    arrays.update(lengths=lengths,
                  episode_ids=np.array([t["episode_id"] for t in trajectories]),
                  seeds=np.array([t["seed"] for t in trajectories]),
                  noise=np.array([t["noise"] for t in trajectories]))
    np.savez_compressed(path, **arrays)


def load_dataset(path: Path):
    trajectories = []
    with np.load(path, allow_pickle=False) as arrays:
        # NPZ members are compressed: materialize each array once, rather
        # than decompressing the full archive again for each trajectory.
        sequence={k:arrays[k] for k in ('states','actions','rewards','rtg')}
        episode_ids,seeds,noise=(arrays[k] for k in ('episode_ids','seeds','noise'))
        start = 0
        for i, length in enumerate(arrays["lengths"]):
            stop = start + int(length)
            trajectory = {k: value[start:stop].copy() for k,value in sequence.items()}
            trajectory.update(episode_id=int(episode_ids[i]),seed=int(seeds[i]),noise=float(noise[i]))
            trajectories.append(trajectory)
            start = stop
    return trajectories


def split_episodes(trajectories, seed=20261101):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    boundary = int(0.8 * len(order))
    return ([trajectories[int(i)] for i in order[:boundary]],
            [trajectories[int(i)] for i in order[boundary:]])


@dataclass
class SequenceSampler:
    trajectories: list
    context: int
    return_scale: float
    seed: int
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        all_states = np.concatenate([t["states"] for t in self.trajectories])
        if self.mean is None:
            self.mean = all_states.mean(axis=0)
        if self.std is None:
            self.std = np.maximum(all_states.std(axis=0), 1e-3)
        # Равномерно выбираем целевое действие; при изменении K набор целей тот же.
        self.offsets = np.cumsum([0] + [len(t["actions"]) for t in self.trajectories])

    def batch(self, size, device="cpu", final_only=False):
        state_dim = len(self.mean)
        states = np.zeros((size, self.context, state_dim), dtype=np.float32)
        actions = np.zeros((size, self.context), dtype=np.int64)
        rtg = np.zeros((size, self.context), dtype=np.float32)
        times = np.zeros((size, self.context), dtype=np.int64)
        mask = np.zeros((size, self.context), dtype=np.bool_)
        labels = np.zeros(size, dtype=np.int64)
        for b in range(size):
            if final_only:
                ep = int(self.rng.integers(len(self.trajectories)))
                end = len(self.trajectories[ep]["actions"]) - 1
            else:
                target = int(self.rng.integers(self.offsets[-1]))
                ep = int(np.searchsorted(self.offsets, target, side="right") - 1)
                end = target - int(self.offsets[ep])
            trajectory = self.trajectories[ep]
            begin = max(0, end - self.context + 1)
            length = end - begin + 1
            sl = slice(self.context - length, self.context)
            states[b, sl] = (trajectory["states"][begin:end + 1] - self.mean) / self.std
            actions[b, sl] = trajectory["actions"][begin:end + 1]
            rtg[b, sl] = trajectory["rtg"][begin:end + 1] / self.return_scale
            times[b, sl] = np.arange(begin, end + 1)
            mask[b, sl] = True
            labels[b] = trajectory["actions"][end]
        return {"states": torch.as_tensor(states, device=device),
                "actions": torch.as_tensor(actions, device=device),
                "rtg": torch.as_tensor(rtg, device=device),
                "times": torch.as_tensor(times, device=device),
                "mask": torch.as_tensor(mask, device=device),
                "labels": torch.as_tensor(labels, device=device)}
