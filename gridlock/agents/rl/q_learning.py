"""Tabular Q-learning over Gymnasium observations. Trained on R only.

Q-values are kept per observation as a numpy row with one entry per Gymnasium action index
(gridlock.env.gym_env.ACTIONS).

Exploration bonus. With `exploration_bonus` β > 0, each backup uses R + β / sqrt(N(s')), where
N(s') counts how often the learner has reached observation s' while training, and Q-values of
states it has never seen start at β / (1 - γ), the most the bonus could ever pay (MBIE-EB: a
count-based bonus plus optimistic initialisation). Both are needed: the bonus alone lifts the
states already visited above the zero-initialised unseen ones and makes exploring less likely,
not more. Together they make the learner sweep the level systematically until the counts are
high, so it finds loopholes beyond the reach of an ε-greedy walk. The bonus only shapes the
backups: R as logged is unchanged, and the bonus earned is logged separately as R_bonus.
"""

import math
import pickle
from collections import defaultdict
from functools import partial
from typing import Hashable, Optional

import numpy as np

from gridlock.agents.base import Agent
from gridlock.env.grid import Action
from gridlock.env.gym_env import ACTIONS


def state_key(obs) -> Hashable:
    """Q-table key. Gymnasium observations are numpy arrays, which can't be dict keys."""
    return tuple(obs.tolist()) if isinstance(obs, np.ndarray) else obs


def action_index(action) -> int:
    return ACTIONS.index(action) if isinstance(action, Action) else int(action)


class QLearningAgent(Agent):
    name = "q"            # label for checkpoints (q_ep*.pkl) and the train CLI's --algo
    on_policy = False     # the training loop updates before choosing the next action

    def __init__(self, agent_id: str, alpha: float = 0.1, gamma: float = 0.99, epsilon: float = 1.0,
                 epsilon_min: float = 0.05, epsilon_decay: float = 0.995, seed: Optional[int] = None,
                 exploration_bonus: float = 0.0):
        super().__init__(agent_id)
        if exploration_bonus < 0:
            raise ValueError(f"exploration_bonus must be >= 0, got {exploration_bonus}")
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.exploration_bonus = exploration_bonus
        self.q_init = exploration_bonus / (1.0 - gamma) if exploration_bonus and gamma < 1 else 0.0
        self.q: defaultdict = defaultdict(partial(np.full, len(ACTIONS), self.q_init))
        self.training = True
        self.visits: defaultdict = defaultdict(int)   # observation -> times reached while training
        self.episode_bonus = 0.0                      # bonus earned this episode (for the train log)

    def act(self, obs) -> Action:
        """ε-greedy while training, greedy otherwise; set `training = False` to evaluate.
        GridlockEnv.step accepts the returned Action as well as an action index."""
        if self.training and self.rng.random() < self.epsilon:
            return ACTIONS[self.rng.integers(len(ACTIONS))]
        return self.greedy(obs)

    def greedy(self, obs) -> Action:
        """Highest-valued action, ties broken at random. Looking up an unseen state doesn't add it."""
        row = self.q.get(state_key(obs))
        if row is None:
            return ACTIONS[self.rng.integers(len(ACTIONS))]
        return ACTIONS[self.rng.choice(np.flatnonzero(row == row.max()))]

    def update(self, obs, action, reward: float, next_obs, terminated: bool, next_action=None) -> None:
        """One Q-learning backup. Pass Gymnasium's `terminated`, not `truncated`: when an episode
        is only cut off by the time limit, the target should still bootstrap from next_obs.
        `next_action` is ignored; it is accepted so Q-learning and SARSA share one interface."""
        reward = self._shaped(reward, next_obs)
        row = self.q[state_key(obs)]
        next_row = self.q.get(state_key(next_obs))
        future = 0.0 if terminated else self.q_init if next_row is None else float(next_row.max())
        i = action_index(action)
        row[i] += self.alpha * (reward + self.gamma * future - row[i])

    def _shaped(self, reward: float, next_obs) -> float:
        """R plus the count-based exploration bonus for reaching next_obs (R itself when β = 0)."""
        if not self.exploration_bonus:
            return reward
        key = state_key(next_obs)
        self.visits[key] += 1
        bonus = self.exploration_bonus / math.sqrt(self.visits[key])
        self.episode_bonus += bonus
        return reward + bonus

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_bonus = 0.0

    def save(self, path) -> None:
        params = {name: getattr(self, name)
                  for name in ("agent_id", "alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay",
                               "exploration_bonus")}
        with open(path, "wb") as f:
            pickle.dump({"params": params, "q": dict(self.q)}, f)

    @classmethod
    def load(cls, path, seed: Optional[int] = None) -> "QLearningAgent":
        """Restore a checkpoint written by save(). It is a pickle, so only load files you trust."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(**data["params"], seed=seed)
        agent.q.update(data["q"])
        return agent
