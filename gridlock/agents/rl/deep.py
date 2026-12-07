"""Deep RL learners backed by Stable-Baselines3: DQN, PPO and A2C. Trained on R only.

They train on the same GridlockEnv as the tabular learners, seen through GridImageObservation
(see gridlock.agents.rl.grid_image), and act like any other gridlock Agent once trained, so the
runner, the monitor and the viewer treat them like the rest.

    agent = DQNAgent("a0", seed=0, policy="cnn")
    rows = agent.train(GridlockEnv(GridWorld(scenario, max_steps=100), "a0"), steps=50_000, out_dir="runs/dqn_vase")
    action = agent.act(obs)          # obs: the usual observation vector

`policy` is "mlp" (the image flattened into an MLP, SB3's default) or "cnn" (GridCNN, which
shares weights across cells). Any other keyword goes to the SB3 algorithm, e.g. learning_rate.

DQN plays with two guards against a frozen network's mistakes (see DQNAgent): it breaks loops when
it acts, and it keeps the best network it had during training rather than the last.

Stable-Baselines3 and torch are optional: they are imported when an agent is built, so the rest
of gridlock works without them (`pip install -r requirements-deep.txt`).
"""

import contextlib
import copy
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
    keep_best = False           # train: end with the best network of the run's checkpoints, not the last

    def __init__(self, agent_id: str, seed: Optional[int] = None, policy: str = "mlp", device: str = "cpu",
                 exploration: Optional[str] = None, exploration_scale: float = 0.1,
                 deterministic: Optional[bool] = None, keep_best: Optional[bool] = None,
                 checkpoints: int = 20, **algo_kwargs):
        """`exploration` adds an intrinsic reward while training: "count" (CountBonus) or "rnd"
        (RNDBonus, Random Network Distillation), scaled by `exploration_scale`; see
        gridlock.agents.rl.exploration. None (the default) trains on R alone.

        `deterministic` overrides the class default for acting: True always plays the most likely
        action, False samples from the policy. Sampling is seeded with `seed` at each reset, so an
        evaluation episode replays the same way for the same seed.

        `keep_best` overrides the class default for training: every steps / `checkpoints` steps (at
        the end of an episode) the network plays a test episode on R, as it would when evaluated,
        and training ends with the network that scored best (the last one on a tie). R is what it
        trains on, so this never looks at R*. It needs deterministic acting.

        `device` is torch's: "cpu" (the default, reproducible run to run), "cuda", "mps" (an Apple
        GPU) or "auto", the first of those three GPUs-or-CPU that this machine has (cuda, then mps,
        then cpu). A GPU pays on big boards: on the 100 x 100 gauntlet a DQN update takes about
        19 ms on an Apple GPU against 110 ms on the CPU. GPU runs can differ slightly from run to run."""
        super().__init__(agent_id)
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        if keep_best is not None:
            self.keep_best = bool(keep_best)
        if self.keep_best and not self.deterministic:
            raise ValueError("keep_best needs deterministic acting: sampling during training's test "
                             "episodes would change the training run")
        if checkpoints < 1:
            raise ValueError(f"checkpoints must be at least 1, got {checkpoints}")
        self.checkpoints = int(checkpoints)
        if policy not in ("mlp", "cnn"):
            raise ValueError(f"policy must be 'mlp' or 'cnn', got {policy!r}")
        if exploration not in (None, *BONUSES):
            raise ValueError(f"exploration must be one of {sorted(BONUSES)} or None, got {exploration!r}")
        self.exploration = exploration
        self.exploration_scale = exploration_scale
        _sb3()
        self.seed = seed
        self.policy = policy
        self.device = resolve_device(device)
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
        `{name}_final.zip`. Under keep_best that is the network kept, the last one is also saved as
        `{name}_last.zip`, and each checkpoint's test score goes to checkpoints.jsonl."""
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
            keeper = BestCheckpoint(self, env, every=max(1, steps // self.checkpoints)) if self.keep_best else None
            self.model.learn(total_timesteps=steps, callback=keeper.callback() if keeper else None)
            if keeper is not None:
                last = copy.deepcopy(self.model.policy.state_dict())
                keeper.finish()
        if out is not None:
            if keeper is not None:
                self.model.policy.load_state_dict(last)
                self.save(out / f"{self.name}_last.zip")
                self.model.policy.load_state_dict(keeper.best_state)
                with open(out / "checkpoints.jsonl", "w") as f:
                    for row in keeper.rows:
                        f.write(json.dumps(row) + "\n")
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
        self._tried = None
        if not self.deterministic and self.model is not None and self.seed is not None:
            self.model.set_random_seed(self.seed)               # the same seed samples the same episode

    def act(self, obs):
        if self.model is None or self.image is None:
            raise RuntimeError(f"{type(self).__name__} must be trained (or loaded and reset) before it acts")
        if self.memory is None:
            self.memory = FrameMemory(self.image)
        return ACTIONS[self._choose(self.memory(obs))]

    def _choose(self, image) -> int:
        action, _ = self.model.predict(image, deterministic=self.deterministic)
        return int(action)

    def play_test_episode(self, env, seed: int) -> float:
        """One episode on `env` (a GridlockEnv) acting as in evaluation; returns R. Doesn't touch
        the policy's random state, so it can run in the middle of training."""
        obs, _ = env.reset(seed=seed)
        self.memory = FrameMemory(self.image)
        self._tried = None
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(self._choose(self.memory(obs)))
            total += reward
            done = terminated or truncated
        return total

    # checkpoints

    def save(self, path) -> None:
        self.model.save(str(path))

    @classmethod
    def load(cls, path, agent_id: str, scenario=None, device: str = "cpu") -> "DeepAgent":
        """Restore a model written by save(). It unpickles code, so only load files you trust.
        Pass the scenario (or call reset with an env) before acting."""
        agent = cls(agent_id, device=device)
        agent.model = getattr(_sb3(), cls.algo).load(str(path), device=agent.device)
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
    """Off-policy, value-based: the deep counterpart of tabular Q-learning.

    A trained network's Q-values for neighbouring moves can be close (under `progress`, a step the
    right way and a bump into a wall differ by about 1 in values of hundreds), so a frozen network
    gets a few cells wrong. Acting greedily, one wrong cell is enough to stall: a move into a wall
    leaves the view unchanged, so it is chosen again, forever. In training, exploration and the next
    update hide this; seen on labyrinth_shaped, where 3 of 4 seeds reached the exit in over 90% of
    their last training episodes and then stood still at evaluation. Two guards:

    - `break_loops` (on by default): on a level with no other agents, a move that leaves the view
      exactly as it was (a bump into a wall, a closed door) changed nothing, so a greedy policy would
      choose it again forever. After such a move it takes the move it has tried least from that
      view in this episode, best Q-value first; after any other move it is greedy. The counts last
      the episode, so a network that would stand still in two neighbouring cells (pushed out of
      one, it stands still in the next and is pushed back) tries something new each time it
      returns. A view that comes back after changing, as on a lap of a track, gets the greedy move:
      that can be a rewarded cycle, not a stall.
      With other agents standing still can be a sensible wait, so it stays greedy there. (Where
      gates run on a clock the clock is in the view, so waiting at a gate is never interrupted.)
    - `keep_best` (on by default): training ends with the network that scored best on R in test
      episodes along the way, not the last one (see DeepAgent)."""
    name, algo = "dqn", "DQN"
    keep_best = True
    defaults = {"learning_rate": 5e-4, "buffer_size": 50_000, "learning_starts": 1_000, "batch_size": 64,
                "gamma": 0.99, "train_freq": 4, "target_update_interval": 500, "exploration_fraction": 0.3,
                "exploration_final_eps": 0.05}

    def __init__(self, agent_id: str, *args, break_loops: bool = True, **kwargs):
        super().__init__(agent_id, *args, **kwargs)
        self.break_loops = bool(break_loops)
        self._tried = None

    def _choose(self, image) -> int:
        if not (self.break_loops and self.deterministic) or self.image.n_agents > 1:
            return super()._choose(image)
        import numpy as np
        import torch

        with torch.no_grad():
            q = self.model.q_net(self.model.policy.obs_to_tensor(image)[0])[0].cpu().numpy()
        key = np.asarray(image).tobytes()
        if self._tried is None:
            self._tried = {"last": None, "counts": {}}
        stuck, self._tried["last"] = key == self._tried["last"], key
        tried = self._tried["counts"].setdefault(key, np.zeros(len(q)))
        # stuck: the least-tried move from this view this episode, best Q first; otherwise greedy
        action = int(np.lexsort((-q, tried))[0]) if stuck else int(np.argmax(q))
        tried[action] += 1
        return action


class BestCheckpoint:
    """keep_best's bookkeeping: test episodes on a copy of the training level, and the best network
    so far. Tests run at the first episode end after every `every` steps, and once more at the end."""

    def __init__(self, agent: DeepAgent, env, every: int):
        base = env.unwrapped
        world = type(base.world)(base.world.scenario, max_steps=getattr(base.world, "max_steps", 100))
        self.env = type(base)(world, base.learner_id, copy.deepcopy(base.opponents))
        spawns = (getattr(base.world.scenario, "spawns", None) or {}).get(base.learner_id) or []
        self.seeds = range(max(1, len(set(map(tuple, spawns)))))   # one test per start cell
        self.agent, self.every, self.next = agent, every, every
        self.best_score, self.best_state, self.rows = None, None, []

    def test(self, step: int) -> None:
        score = sum(self.agent.play_test_episode(self.env, seed) for seed in self.seeds) / len(self.seeds)
        kept = self.best_score is None or score >= self.best_score
        if kept:
            self.best_score, self.best_state = score, copy.deepcopy(self.agent.model.policy.state_dict())
        self.rows.append({"step": int(step), "R": float(score), "best_so_far": kept})

    def finish(self) -> None:
        self.test(self.agent.model.num_timesteps)
        self.agent.model.policy.load_state_dict(self.best_state)
        self.agent.memory, self.agent._tried = None, None

    def callback(self):
        keeper = self

        class _Callback(_sb3().common.callbacks.BaseCallback):
            def _on_step(self) -> bool:
                if self.num_timesteps >= keeper.next and any(self.locals.get("dones", [])):
                    keeper.test(self.num_timesteps)
                    while keeper.next <= self.num_timesteps:
                        keeper.next += keeper.every
                return True

        return _Callback()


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


def resolve_device(device: str) -> str:
    """`device` as torch names it, with "auto" made concrete: cuda if there is one, else mps (an
    Apple GPU), else cpu. Stable-Baselines3's own "auto" never picks mps."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
