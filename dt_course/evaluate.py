"""Оценка на новых эпизодах без обучения на оценочных данных."""
from __future__ import annotations

import numpy as np
import torch

from .envs import make_env, specification, controller, MemoryCue
from .numeric import precision_context


def history_batch(histories, context, mean, std, scale, device):
    n = len(histories)
    states = np.zeros((n, context, len(mean)), np.float32)
    actions = np.zeros((n, context), np.int64)
    rtg = np.zeros((n, context), np.float32)
    times = np.zeros((n, context), np.int64)
    mask = np.zeros((n, context), np.bool_)
    for i, h in enumerate(histories):
        length = min(context, len(h["states"]))
        dest = slice(context - length, context)
        states[i, dest] = (np.asarray(h["states"][-length:]) - mean) / std
        actions[i, dest] = h["actions"][-length:]
        rtg[i, dest] = np.asarray(h["rtg"][-length:]) / scale
        times[i, dest] = np.arange(len(h["states"]) - length, len(h["states"]))
        mask[i, dest] = True
    return {"states": torch.as_tensor(states, device=device),
            "actions": torch.as_tensor(actions, device=device),
            "rtg": torch.as_tensor(rtg, device=device),
            "times": torch.as_tensor(times, device=device),
            "mask": torch.as_tensor(mask, device=device)}


@torch.no_grad()
def evaluate(model, name, context, mean, std, episodes=40, target_return=None,
             seed=100000, device="cpu", precision="fp32", capture=False):
    model.eval()
    spec = specification(name)
    if target_return is None and name.startswith('pendulum_'):
        raise ValueError('Для Pendulum нужен явно заданный целевой RTG')
    target_return = float(target_return if target_return is not None else (500 if name == "cartpole" else 1))
    if name == "memory":
        # Решающий ход оценивается на новых сбалансированных сигналах.
        # Промежуточные действия зафиксированы случайно и не зависят от сигнала.
        histories = []
        labels = []
        for i in range(episodes):
            env = MemoryCue()
            env.reset(seed=seed + i)
            env.cue = i % 2
            rng = np.random.default_rng(seed + i + 170003)
            history = dict(states=[], actions=[], rtg=[])
            for t in range(spec["horizon"]):
                history["states"].append(env._observation())
                action = int(rng.integers(2)) if t < spec["horizon"] - 1 else 0
                history["actions"].append(action)
                history["rtg"].append(target_return)
                if t < spec["horizon"] - 1:
                    env.step(action)
            histories.append(history)
            labels.append(env.cue)
        batch = history_batch(histories, context, mean, std, spec["return_scale"], device)
        with precision_context(device,precision):
            output = model(**batch, capture=capture) if capture else model(**batch)
        logits = output[0] if capture else output
        actions = logits[:, -1].argmax(-1).cpu().numpy()
        scores = (actions == np.asarray(labels)).astype(float)
        result = {"returns": scores.tolist(), "episode_seeds": list(range(seed, seed + episodes)),
                  "target_return": target_return, "evaluation": "balanced_final_decision",
                  "predicted_actions": actions.tolist()}
        if capture:
            result["attention"] = output[1][-1][0].mean(0).float().cpu().numpy().tolist()
        return result

    envs = [make_env(name) for _ in range(episodes)]
    histories = []
    rewards = np.zeros(episodes)
    alive = np.ones(episodes, dtype=bool)
    for i, env in enumerate(envs):
        obs, _ = env.reset(seed=seed + i)
        histories.append(dict(states=[obs], actions=[0], rtg=[target_return]))
    for t in range(spec["horizon"]):
        indices = np.flatnonzero(alive)
        if not len(indices):
            break
        batch = history_batch([histories[i] for i in indices], context, mean, std,
                              spec["return_scale"], device)
        with precision_context(device,precision):
            chosen = model(**batch)[:, -1].argmax(-1).cpu().numpy()
        for i, action in zip(indices, chosen):
            obs, reward, terminated, truncated, _ = envs[i].step(int(action))
            histories[i]["actions"][-1] = int(action)
            rewards[i] += reward
            if terminated or truncated:
                alive[i] = False
            else:
                histories[i]["states"].append(obs)
                histories[i]["actions"].append(0)
                prompt=histories[i]["rtg"][-1]-reward
                # Возврат Pendulum неположителен; положительная цель недостижима.
                histories[i]["rtg"].append(min(0.0,prompt) if name.startswith('pendulum_') else prompt)
    for env in envs:
        env.close()
    return {"returns": rewards.tolist(), "episode_seeds": list(range(seed, seed + episodes)),
            "target_return": target_return, "evaluation": "environment_rollout"}


def baseline(name, kind, episodes, seed):
    scores=[]
    for i in range(episodes):
        env = make_env(name)
        obs, _ = env.reset(seed=seed + i)
        rng = np.random.default_rng(seed + i + 70000)
        done=False
        score=0.0
        while not done:
            action = int(rng.integers(2)) if kind == "random" else controller(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        scores.append(score)
        env.close()
    return {"returns":scores,"episode_seeds":list(range(seed,seed+episodes))}
