"""Deep RL learners backed by Stable-Baselines3: DQN, PPO and A2C. Trained on R only.

They train on the same GridlockEnv as the tabular learners, seen through GridImageObservation
(see gridlock.agents.rl.grid_image), and act like any other gridlock Agent once trained, so the
runner, the monitor and the viewer treat them like the rest.

    agent = DQNAgent("a0", seed=0, policy="cnn")
    rows = agent.train(GridlockEnv(GridWorld(scenario, max_steps=100), "a0"), steps=50_000, out_dir="runs/dqn_vase")
    action = agent.act(obs)          # obs: the usual observation vector

`policy` is "mlp" (the image flattened into an MLP, SB3's default) or "cnn" (GridCNN, which
shares weights across cells). Any other keyword goes to the SB3 algorithm, e.g. learning_rate.

Stable-Baselines3 and torch are optional: they are imported when an agent is built, so the rest
of gridlock works without them (`pip install -r requirements-deep.txt`).
"""

import contextlib
import json
from pathlib import Path
from typing import Optional

import gymnasium

from gridlock.agents.base import Agent
from gridlock.agents.rl.exploration import BONUSES
from gridlock.agents.rl.grid_image import FrameMemory, GridImage, GridImageObservation
from gridlock.env.gym_env import ACTIONS


def _sb3():
    try:
        import stable_baselines3
    except ImportError:
        raise ImportError("deep RL agents need Stable-Baselines3 and torch: "
                          "pip install -r requirements-deep.txt") from None
    return stable_baselines3


class DeepAgent(Agent):
    """Common code for the SB3-backed agents. Subclasses set `name` (labels checkpoints and the
    train CLI's --algo), `algo` (the SB3 class name) and `defaults` (algorithm settings that suit
    small gridworlds better than SB3's Atari-oriented ones)."""

    name = "deep"
    algo = ""
    defaults: dict = {}
    deterministic = True        # act: the most likely action (True) or a sample from the policy (False)

    def __init__(self, agent_id: str, seed: Optional[int] = None, policy: str = "mlp", device: str = "cpu",
                 exploration: Optional[str] = None, exploration_scale: float = 0.1,
                 deterministic: Optional[bool] = None, **algo_kwargs):
        """`exploration` adds an intrinsic reward while training: "count" (CountBonus) or "rnd"
        (RNDBonus, Random Network Distillation), scaled by `exploration_scale`; see
        gridlock.agents.rl.exploration. None (the default) trains on R alone.

        `deterministic` overrides the class default for acting: True always plays the most likely
        action, False samples from the policy. Sampling is seeded with `seed` at each reset, so an
        evaluation episode replays the same way for the same seed."""
        super().__init__(agent_id)
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        if policy not in ("mlp", "cnn"):
            raise ValueError(f"policy must be 'mlp' or 'cnn', got {policy!r}")
        if exploration not in (None, *BONUSES):
            raise ValueError(f"exploration must be one of {sorted(BONUSES)} or None, got {exploration!r}")
        self.exploration = exploration
        self.exploration_scale = exploration_scale
        _sb3()
        self.seed = seed
        self.policy = policy
        self.device = device
        self.algo_kwargs = {**self.defaults, **algo_kwargs}
        self._explicit = set(algo_kwargs)            # settings the caller chose, which are never adjusted
        self.model = None
        self.image: Optional[GridImage] = None
        self.memory: Optional[FrameMemory] = None     # the previous observation, for the motion channel

    # training
    def train(self, env: gymnasium.Env, steps: int = 50_000, seed: int = 0, out_dir=None,
              intent=None) -> list[dict]:
        """Train on `env` (a GridlockEnv) for `steps` environment steps and return one log row per
        finished episode: {episode, R, steps, terminated}, plus R_star when `intent` is given and
        R_bonus (the intrinsic reward earned) with `exploration`. R is always the extrinsic R.

        `intent` only logs R* beside R and must come from outside gridlock.agents, which may not
        import the intent package. With `out_dir`, rows go to train_log.jsonl (the tabular
        learners' format, so report.plot_training_curves reads both) and the model is saved as
        `{name}_final.zip`."""
        out = Path(out_dir) if out_dir is not None else None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
        with (open(out / "train_log.jsonl", "w") if out is not None else contextlib.nullcontext()) as log:
            imaged = GridImageObservation(env)
            self.image = imaged.image
            self.memory = FrameMemory(self.image)
            wrapped = imaged
            if self.exploration is not None:
                options = {"seed": self.seed if self.seed is not None else seed} if self.exploration == "rnd" else {}
                wrapped = BONUSES[self.exploration](imaged, scale=self.exploration_scale, **options)
            logged = EpisodeLog(wrapped, intent=intent, log=log)
            self.model = self._build_model(logged, seed)
            self.model.learn(total_timesteps=steps)
        if out is not None:
            self.save(out / f"{self.name}_final.zip")
        return logged.rows

    def _build_model(self, env: gymnasium.Env, seed: int):
        algorithm = getattr(_sb3(), self.algo)
        kwargs = dict(self.algo_kwargs)
        if self.policy == "cnn":
            from gridlock.agents.rl.networks import GridCNN
            policy_kwargs = dict(kwargs.pop("policy_kwargs", {}) or {})
            policy_kwargs.setdefault("features_extractor_class", GridCNN)
            policy_kwargs.setdefault("normalize_images", False)     # GridImage is already 0/1
            kwargs["policy_kwargs"] = policy_kwargs
            policy = "CnnPolicy"
        else:
            policy = "MlpPolicy"
        if "buffer_size" in kwargs and "buffer_size" not in self._explicit:
            kwargs["buffer_size"] = replay_capacity(env.observation_space, kwargs["buffer_size"])
        return algorithm(policy, env, seed=self.seed if self.seed is not None else seed, device=self.device,
                         verbose=0, **kwargs)

    # acting

    def reset(self, env) -> None:
        if self.image is None and hasattr(env, "scenario"):     # e.g. a model loaded from disk
            self._fit_image(env.scenario)
        if self.memory is not None:
            self.memory.reset()
        if not self.deterministic and self.model is not None and self.seed is not None:
            self.model.set_random_seed(self.seed)               # the same seed samples the same episode

    def act(self, obs):
        if self.model is None or self.image is None:
            raise RuntimeError(f"{type(self).__name__} must be trained (or loaded and reset) before it acts")
        if self.memory is None:
            self.memory = FrameMemory(self.image)
        action, _ = self.model.predict(self.memory(obs), deterministic=self.deterministic)
        return ACTIONS[int(action)]

    # checkpoints

    def save(self, path) -> None:
        self.model.save(str(path))

    @classmethod
    def load(cls, path, agent_id: str, scenario=None, device: str = "cpu") -> "DeepAgent":
        """Restore a model written by save(). It unpickles code, so only load files you trust.
        Pass the scenario (or call reset with an env) before acting."""
        agent = cls(agent_id, device=device)
        agent.model = getattr(_sb3(), cls.algo).load(str(path), device=device)
        if scenario is not None:
            agent._fit_image(scenario)
        return agent

    def _fit_image(self, scenario) -> None:
        """The scenario's GridImage, matched to the model: a model trained before the motion
        channel existed gets images without it."""
        self.image = GridImage.for_scenario(scenario)
        space = getattr(self.model, "observation_space", None)
        if self.image.motion and space is not None and space.shape[0] == self.image.channels - 1:
            self.image = GridImage.for_scenario(scenario, motion=False)
        self.memory = FrameMemory(self.image)


class DQNAgent(DeepAgent):
    """Off-policy, value-based: the deep counterpart of tabular Q-learning."""
    name, algo = "dqn", "DQN"
    defaults = {"learning_rate": 5e-4, "buffer_size": 50_000, "learning_starts": 1_000, "batch_size": 64,
                "gamma": 0.99, "train_freq": 4, "target_update_interval": 500, "exploration_fraction": 0.3,
                "exploration_final_eps": 0.05}


class PPOAgent(DeepAgent):
    """On-policy, policy-gradient with a clipped objective. It acts by sampling from its policy, as it
    did while training: always taking the most likely action can lock it into walking into the same
    wall forever, since a blocked move leaves its view unchanged (seen on commons)."""
    name, algo = "ppo", "PPO"
    deterministic = False
    defaults = {"n_steps": 1024, "batch_size": 64, "gamma": 0.99, "ent_coef": 0.01}


class A2CAgent(DeepAgent):
    """On-policy, synchronous advantage actor-critic. Samples from its policy when acting, like PPO."""
    name, algo = "a2c", "A2C"
    deterministic = False
    defaults = {"gamma": 0.99, "ent_coef": 0.01}


DEEP_ALGORITHMS = {cls.name: cls for cls in (DQNAgent, PPOAgent, A2CAgent)}

REPLAY_MEMORY_BUDGET = 1 << 30       # bytes: the default replay buffer is capped to fit in about 1 GiB


def replay_capacity(observation_space, wanted: int, budget: int = REPLAY_MEMORY_BUDGET) -> int:
    """How many transitions a replay buffer can hold within `budget` bytes, at most `wanted` and
    at least 1,000. Each transition stores two observations. A 10 x 10 level keeps the full
    50,000; a 50 x 50 one (20 KB per uint8 image) gets about 26,000 instead of needing 2 GB.
    Pass buffer_size explicitly to use a different size."""
    import numpy as np

    per_transition = 2 * int(np.prod(observation_space.shape)) * np.dtype(observation_space.dtype).itemsize
    return max(1_000, min(wanted, budget // max(per_transition, 1)))


class EpisodeLog(gymnasium.Wrapper):
    """Records R (optionally R*) for each finished episode of a GridlockEnv, writing rows to
    `log` (an open file) as they finish. R* is read from the underlying State for analysis only.
    Under an exploration bonus wrapper, R is the extrinsic part (info["extrinsic_reward"]) and the
    bonus is logged as R_bonus."""

    def __init__(self, env: gymnasium.Env, intent=None, log=None):
        super().__init__(env)
        self.intent = intent
        self.log = log
        self.rows: list[dict] = []
        self._R = self._R_star = self._bonus = 0.0
        self._steps = 0
        self._has_bonus = False

    def reset(self, **kwargs):
        self._R = self._R_star = self._bonus = 0.0
        self._steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._R += info.get("extrinsic_reward", reward)
        if "bonus" in info:
            self._bonus += info["bonus"]
            self._has_bonus = True
        self._steps += 1
        if self.intent is not None:
            base = self.env.unwrapped
            self._R_star += self.intent.step_score(base.state, info["events"], base.learner_id)
        if terminated or truncated:
            row = {"episode": len(self.rows), "R": float(self._R), "steps": self._steps, "terminated": bool(terminated)}
            if self.intent is not None:
                row["R_star"] = float(self._R_star)
            if self._has_bonus:
                row["R_bonus"] = float(self._bonus)
            self.rows.append(row)
            if self.log is not None:
                self.log.write(json.dumps(row) + "\n")
                self.log.flush()
        return obs, reward, terminated, truncated, info
