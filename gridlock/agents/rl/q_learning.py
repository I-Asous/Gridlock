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

Loop breaking. Greedy play after training (`training = False`) can stall: where the learned
values of neighbouring moves are nearly tied, a bump into a wall can come out on top, and since
the bump leaves the observation as it was, greedy play picks it again for the rest of the episode.
Exploration hides this in training. Seen on the 100 x 100 gauntlet, where SARSA reached the goal
in 99% of its last training episodes and then bumped a wall near the start for all 1,000 steps of
its test episode on each of three seeds. With `break_loops` (on by default), on a level with no
other agents, a move that left the observation unchanged is followed by the move tried least from
that observation this episode, best value first; any other move is followed by greedy play. It is
the rule DQNAgent's break_loops uses (see gridlock.agents.rl.deep), and like it, it never
interrupts a cycle that changes the observation (a lap of a track can be a rewarded loop) or a
wait beside other agents. It is off while training and needs reset() at the start of each episode,
which tells it how many agents the level has; without that, play stays plainly greedy.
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
                 exploration_bonus: float = 0.0, break_loops: bool = True):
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
        self.break_loops = bool(break_loops)
        self._solo = False                            # set by reset(): the level has no other agents
        self._last = None                             # the previous observation acted on, this episode
        self._tried: dict = {}                        # observation -> times each move was taken, this episode

    def reset(self, env) -> None:
        """Start of an episode: clears break_loops' memory and reads the level's agent count from
        `env` (a GridWorld or GridlockEnv)."""
        scenario = getattr(env, "scenario", None) or getattr(getattr(env, "world", None), "scenario", None)
        self._solo = scenario is not None and len(scenario.agents) == 1
        self._last, self._tried = None, {}

    def act(self, obs) -> Action:
        """ε-greedy while training, greedy otherwise; set `training = False` to evaluate.
        GridlockEnv.step accepts the returned Action as well as an action index."""
        if self.training:
            if self.rng.random() < self.epsilon:
                return ACTIONS[self.rng.integers(len(ACTIONS))]
            return self.greedy(obs)
        if not (self.break_loops and self._solo):
            return self.greedy(obs)
        key = state_key(obs)
        stuck, self._last = key == self._last, key
        tried = self._tried.setdefault(key, np.zeros(len(ACTIONS)))
        if stuck:       # the least-tried move from here this episode, best value first
            row = self.q.get(key)
            values = row if row is not None else np.full(len(ACTIONS), self.q_init)
            action = ACTIONS[int(np.lexsort((-values, tried))[0])]
        else:
            action = self.greedy(obs)
        tried[action_index(action)] += 1
        return action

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
                               "exploration_bonus", "break_loops")}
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
