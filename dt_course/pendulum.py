"""Дискретное управление Pendulum-v1 с полным и угловым наблюдениями."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

TORQUES = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
NOISE = (0.0, 0.10, 0.25, 0.45)
GAMMA = 0.98
N_ANGLE, N_VELOCITY = 180, 161
HORIZON = 200
RETURN_SCALE = 200.0


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


def step_equations(theta, speed, torque):
    """Динамика и вознаграждение Gymnasium 1.2.2 с g=10, m=l=1."""
    reward = -(wrap_angle(theta)**2 + 0.1*speed**2 + 0.001*torque**2)
    new_speed = np.clip(speed + (15*np.sin(theta) + 3*torque)*0.05, -8, 8)
    return wrap_angle(theta + new_speed*0.05), new_speed, reward


def grid_coordinates(theta, speed):
    t = (wrap_angle(theta) + np.pi) * (N_ANGLE / (2 * np.pi))
    v = (np.clip(speed, -8, 8) + 8) * ((N_VELOCITY - 1) / 16)
    t0 = np.floor(t).astype(np.int64) % N_ANGLE
    v0 = np.minimum(np.floor(v).astype(np.int64), N_VELOCITY - 2)
    return t0, (t0+1) % N_ANGLE, v0, v0+1, t-np.floor(t), v-v0


def interpolate(values, coords):
    t0,t1,v0,v1,a,b=coords
    return ((1-a)*(1-b)*values[t0,v0] + a*(1-b)*values[t1,v0]
            + (1-a)*b*values[t0,v1] + a*b*values[t1,v1])


@lru_cache(maxsize=1)
def teacher_grid():
    """Стационарный решатель Беллмана на сетке; он только собирает данные."""
    angles=np.linspace(-np.pi,np.pi,N_ANGLE,endpoint=False)[:,None,None]
    speeds=np.linspace(-8,8,N_VELOCITY)[None,:,None]
    torque=TORQUES[None,None,:]
    next_theta,next_speed,reward=step_equations(angles,speeds,torque)
    coords=grid_coordinates(next_theta,next_speed)
    values=np.zeros((N_ANGLE,N_VELOCITY),dtype=np.float64)
    # Fixed number of iterations; no train/test rollouts used to fit the teacher.
    for _ in range(180):
        values=np.max(reward + GAMMA*interpolate(values,coords),axis=-1)
    residual=float(np.max(np.abs(np.max(reward+GAMMA*interpolate(values,coords),axis=-1)-values)))
    values.flags.writeable=False
    return values,residual


def teacher_action(observation):
    c,s,v=observation
    theta=np.arctan2(s,c)
    nt,nv,reward=step_equations(theta,v,TORQUES)
    scores=reward+GAMMA*interpolate(teacher_grid()[0],grid_coordinates(nt,nv))
    return int(np.argmax(scores))


def view(observation, hidden):
    result=np.array(observation,dtype=np.float32,copy=True)
    if hidden:result[...,2]=0.0
    return result


class PendulumDiscrete:
    def __init__(self, hidden):
        import gymnasium as gym
        self.env=gym.make('Pendulum-v1')
        self.hidden=hidden

    def reset(self, *, seed=None):
        observation,info=self.env.reset(seed=seed)
        return view(observation,self.hidden),info

    def step(self, action):
        i=int(action)
        if i not in (0,1,2):raise ValueError('Допустимы действия 0, 1 и 2')
        obs,reward,terminal,truncated,info=self.env.step(np.array([TORQUES[i]],dtype=np.float32))
        return view(obs,self.hidden),reward,terminal,truncated,info

    def close(self):
        self.env.close()
