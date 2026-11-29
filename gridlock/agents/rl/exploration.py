"""Exploration bonuses for the deep learners, as Gymnasium reward wrappers.

Both add an intrinsic reward to R while the agent trains, so it is paid for reaching parts of
the level it hasn't learned about yet, and both report the split on every step: `info["bonus"]`
is the intrinsic part and `info["extrinsic_reward"]` the original R, which EpisodeLog logs as R.

- CountBonus: scale / sqrt(N(obs)), with N counting exact observations. Gridworld observations
  are small and discrete, so exact counts are possible, unlike in Atari, where pseudo-counts are
  needed.
- RNDBonus: Random Network Distillation (Burda et al., 2018; as in CleanRL's ppo_rnd). A
  predictor network is trained to match a fixed, randomly initialised target network on the
  observations the agent visits; its error stays high on unfamiliar boards. The error is divided
  by a running standard deviation and multiplied by `scale`. Needs torch, imported on use.

The tabular learners have their own count bonus (QLearningAgent's `exploration_bonus`).
"""

import math
from collections import defaultdict

import gymnasium
import numpy as np


class _Bonus(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env, scale: float):
        super().__init__(env)
        if scale < 0:
            raise ValueError(f"exploration scale must be >= 0, got {scale}")
        self.scale = scale

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        bonus = float(self.bonus(obs))
        info = {**info, "extrinsic_reward": float(reward), "bonus": bonus}
        return obs, reward + bonus, terminated, truncated, info

    def bonus(self, obs) -> float:
        raise NotImplementedError


class CountBonus(_Bonus):
    """Adds scale / sqrt(N(obs)) for each observation reached."""

    def __init__(self, env: gymnasium.Env, scale: float = 0.1):
        super().__init__(env, scale)
        self.counts: defaultdict = defaultdict(int)

    def bonus(self, obs) -> float:
        key = np.asarray(obs).tobytes()
        self.counts[key] += 1
        return self.scale / math.sqrt(self.counts[key])


class RNDBonus(_Bonus):
    """Adds the Random Network Distillation error for each observation reached."""

    def __init__(self, env: gymnasium.Env, scale: float = 0.1, hidden: int = 128, features: int = 64,
                 learning_rate: float = 1e-3, seed: int = 0):
        super().__init__(env, scale)
        import torch
        from torch import nn

        self._torch = torch
        size = int(np.prod(env.observation_space.shape))
        generator = torch.Generator().manual_seed(seed)

        def network():
            net = nn.Sequential(nn.Flatten(start_dim=0), nn.Linear(size, hidden), nn.ReLU(), nn.Linear(hidden, features))
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=1.0 / math.sqrt(layer.in_features), generator=generator)
                    nn.init.zeros_(layer.bias)
            return net

        self.target = network()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.predictor = network()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate)
        self._n, self._mean, self._m2 = 0, 0.0, 0.0       # running variance of the raw error (Welford)

    def error(self, obs) -> float:
        """The predictor's squared error on `obs`, without training it."""
        x = self._torch.as_tensor(np.asarray(obs, dtype=np.float32))
        with self._torch.no_grad():
            return float(((self.predictor(x) - self.target(x)) ** 2).mean())

    def bonus(self, obs) -> float:
        x = self._torch.as_tensor(np.asarray(obs, dtype=np.float32))
        loss = ((self.predictor(x) - self.target(x)) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        raw = float(loss.detach())
        self._n += 1
        delta = raw - self._mean
        self._mean += delta / self._n
        self._m2 += delta * (raw - self._mean)
        std = math.sqrt(self._m2 / self._n) if self._n > 1 else 1.0
        return self.scale * raw / max(std, 1e-8)


BONUSES = {"count": CountBonus, "rnd": RNDBonus}
