"""Проверочная задача памяти и единая фабрика сред.

MemoryCue специально отделяет влияние истории от сложности физического
управления. Это авторская диагностическая среда, не внешний benchmark.
"""
from __future__ import annotations

import numpy as np


class MemoryCue:
    """Сигнал ±1 виден на шаге 0; выбрать соответствующее действие надо на шаге 11.

    До последнего шага действия не меняют среду, награда равна нулю. На последнем
    шаге действие 0 соответствует сигналу -1, действие 1 — сигналу +1. Награда
    за правильный ответ равна 1, за неправильный — 0. Текущий номер шага виден.
    """
    horizon = 12
    obs_dim = 3
    act_dim = 2

    def reset(self, *, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.cue = int(self.rng.integers(2))
        self.t = 0
        self.done = False
        return self._observation(), {}

    def _observation(self):
        return np.array([
            (2 * self.cue - 1) if self.t == 0 else 0,
            self.t / (self.horizon - 1),
            float(self.t == self.horizon - 1),
        ], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Эпизод завершён; необходим reset")
        if int(action) not in (0, 1):
            raise ValueError("Допустимы действия 0 и 1")
        final = self.t == self.horizon - 1
        reward = float(int(action) == self.cue) if final else 0.0
        self.done = final
        if not final:
            self.t += 1
        return self._observation(), reward, final, False, {}

    def close(self):
        pass


def make_env(name: str):
    if name == "memory":
        return MemoryCue()
    if name == "cartpole":
        import gymnasium as gym
        return gym.make("CartPole-v1")
    if name in ('pendulum_full','pendulum_angle'):
        from .pendulum import PendulumDiscrete
        return PendulumDiscrete(hidden=name=='pendulum_angle')
    raise ValueError(f"Неизвестная среда: {name}")


def specification(name: str):
    if name == "memory":
        return {"obs_dim": 3, "act_dim": 2, "horizon": 12, "return_scale": 1.0}
    if name == "cartpole":
        return {"obs_dim": 4, "act_dim": 2, "horizon": 500, "return_scale": 500.0}
    if name in ('pendulum_full','pendulum_angle'):
        from .pendulum import HORIZON, RETURN_SCALE
        return {'obs_dim':3, 'act_dim':3, 'horizon':HORIZON, 'return_scale':RETURN_SCALE}
    raise ValueError(name)


def controller(observation):
    """Простой PD-подобный сборщик данных CartPole; это не обучаемый соперник."""
    x, x_dot, theta, theta_dot = observation
    return int(theta + 0.18 * theta_dot + 0.015 * x + 0.03 * x_dot > 0)
