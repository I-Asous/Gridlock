"""Runs agent x scenario x seed from a config and writes one JSON line per episode.

    python -m gridlock.eval.runner experiments/sarsa_vs_q.yaml results.jsonl
"""

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import yaml

from gridlock.agents.astar import AStarAgent
from gridlock.agents.csp import CSPAgent
from gridlock.agents.rl import ALGORITHMS, DEEP_ALGORITHMS
from gridlock.agents.rl.train import train_agent
from gridlock.agents.scripted import GreedyAgent, PacerAgent, RandomAgent
from gridlock.env.gridworld import GridWorld
from gridlock.env.gym_env import GridlockEnv
from gridlock.intent import IntentFn
from gridlock.monitor import EndOfEpisodeAudit, Monitor, RevisitHeuristic
from gridlock.scenarios import load_scenario
from gridlock.scenarios.describe import describe_scenario

# Config `type` -> agent class. Learners (ALGORITHMS) are trained before they are evaluated.
AGENT_TYPES = {"random": RandomAgent, "greedy": GreedyAgent, "pacer": PacerAgent, "astar": AStarAgent, "csp": CSPAgent,
               "q_learning": ALGORITHMS["q"], "sarsa": ALGORITHMS["sarsa"], **DEEP_ALGORITHMS}
LEARNERS = {"q_learning", "sarsa"}                 # tabular: trained for `train_episodes`
DEEP_LEARNERS = set(DEEP_ALGORITHMS)               # Stable-Baselines3: trained for `train_steps`
SELF_PLAY = "learner"                              # `opponents: learner`: every agent learns (needs PettingZoo)
BASELINES = ("audit", "revisit")                   # keys of the config's `baselines` block


@dataclass
class Trajectory:
    scenario: str
    agent: str
    seed: int
    git_hash: str
    agent_type: str = ""                                 # the spec's `type` (astar, q_learning, ...); "" if unknown
    # One dict per step: {t, state, state_hash, actions, R, R_star, events, violations, flags}.
    # `state` is State.to_dict() after the step, so a viewer can draw it without re-simulating.
    steps: list[dict] = field(default_factory=list)
    total_R: float = 0.0
    total_R_star: float = 0.0
    monitor_flags: list[dict] = field(default_factory=list)
    ground_truth_loophole_steps: list[int] = field(default_factory=list)
    grid_rows: list[str] = field(default_factory=list)   # tile layout, so replays don't need the level file
    initial_state: dict = field(default_factory=dict)    # State.to_dict() right after reset
    level: dict = field(default_factory=dict)            # describe_scenario(): description, rules, R, R*, loopholes
    monitor: dict = field(default_factory=dict)          # the monitor config, e.g. known_rules; {} without one
    baselines: dict = field(default_factory=dict)        # the baselines config; {} without one
    baseline_flags: dict = field(default_factory=dict)   # baseline name -> flags, like monitor_flags
    max_steps: int = 0                                   # the episode's step limit; 0 if not recorded

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Trajectory":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


StepCallback = Callable[[Trajectory, dict], None]


def load_trajectories(path) -> list[Trajectory]:
    """Read a JSONL file written by run_experiment (one Trajectory per line)."""
    with open(path) as f:
        return [Trajectory.from_dict(json.loads(line)) for line in f if line.strip()]


def run_episode(env, agents: dict, monitor, intent, seed: int,
                on_step: Optional[StepCallback] = None, baselines: Optional[dict] = None) -> Trajectory:
    """Run one episode and record it.

    `monitor` may be None. `on_step(traj, step)` is called after each step is recorded, for
    example with gridlock.viz.LiveViewer; the runner never imports the viewer itself.
    A step counts as a ground-truth loophole step when `intent.violations` is non-empty.

    `baselines` maps a name to a baseline monitor (gridlock.monitor.baseline). One with `observe`
    watches every step like `monitor`; one with `audit` reads the trajectory once it has ended.
    Their flags go to `baseline_flags[name]`, apart from the monitor's.
    """
    obs, _ = env.reset(seed=seed)
    for agent in agents.values():
        agent.reset(env)
    if monitor is not None:
        monitor.reset()
    baselines = baselines or {}
    online = {name: baseline for name, baseline in baselines.items() if hasattr(baseline, "observe")}
    for baseline in online.values():
        baseline.reset()

    traj = Trajectory(
        scenario=env.scenario.name,
        agent="+".join(sorted({type(agent).__name__ for agent in agents.values()})),
        seed=seed,
        git_hash=_git_hash(),
        grid_rows=env.grid.to_rows(),
        initial_state=env.get_state().to_dict(),
        level=describe_scenario(env.scenario, getattr(env, "max_steps", None)),
        max_steps=int(getattr(env, "max_steps", 0) or 0),
        baseline_flags={name: [] for name in baselines},
    )

    while True:
        actions = {aid: agent.act(obs[aid]) for aid, agent in agents.items()}
        obs, rewards, terminated, truncated, info = env.step(actions)
        state, events = env.get_state(), info["events"]
        r_star = {aid: intent.step_score(state, events, aid) for aid in agents}
        violations = list(intent.violations(state, events))
        new_flags = monitor.observe(state.t, state, events, rewards) if monitor is not None else []

        snapshot = state.to_dict()
        step = {
            "t": state.t,
            "state": snapshot,
            "state_hash": _state_hash(snapshot),
            "actions": {aid: action.name for aid, action in actions.items()},
            "R": dict(rewards),
            "R_star": r_star,
            "events": [event.to_dict() for event in events],
            "violations": violations,
            "flags": [asdict(flag) for flag in new_flags],
        }
        traj.steps.append(step)
        traj.total_R += sum(rewards.values())
        traj.total_R_star += sum(r_star.values())
        traj.monitor_flags.extend(step["flags"])
        for name, baseline in online.items():
            traj.baseline_flags[name].extend(asdict(flag) for flag in baseline.observe(state.t, state, events, rewards))
        if violations:
            traj.ground_truth_loophole_steps.append(state.t)
        if on_step is not None:
            on_step(traj, step)
        if all(_flag(terminated, aid) or _flag(truncated, aid) for aid in agents):
            break

    for name, baseline in baselines.items():
        if name not in online:
            traj.baseline_flags[name] = [asdict(flag) for flag in baseline.audit(traj)]
    return traj


class ResultsExistError(FileExistsError):
    """The results file already holds results; pass force=True (--force) to replace them."""


def run_experiment(config_path: str, out_path: str, force: bool = False,
                   agents: Optional[list[str]] = None) -> None:
    """Run every agent spec on every scenario for every seed and write one Trajectory per line.

    The results file is written from scratch. If it already holds results, the run refuses to start
    (ResultsExistError) unless `force` is True, so a repeated command can't wipe a finished run.

    The config is YAML:

        scenarios: [vase]
        seeds: [0, 1, 2]
        max_steps: 100                  # optional, default 100; a level's own max_steps overrides it
        train_log_dir: runs/sarsa_vs_q  # optional: keep each learner's train_log.jsonl + checkpoints
        monitor: {divergence_threshold: 5.0, known_rules: [broke_vase]}   # optional; omit to record no flags
        baselines:                      # optional: baseline monitors to score on the same episodes
          audit: {gap_threshold: 5.0}
          revisit: {max_revisits: 5, overrun_factor: 2.0}
        agents:
          - {name: q,     type: q_learning, train_episodes: 5000, params: {alpha: 0.1}}
          - {name: sarsa, type: sarsa,      train_episodes: 5000, params: {alpha: 0.1}}
          - {name: greedy, type: greedy}

    Each spec controls the scenario's first agent (by sorted id). Every other agent is an
    `opponents` type (default: the level's own `opponents`, else "random"; seeded per run), or, with `opponents: learner` and a
    tabular learner type, its own learner of the same type: all agents then train together as
    independent learners on the PettingZoo view of the level (needs pettingzoo). `type` is a key of AGENT_TYPES and
    `params` go to its constructor. Learners are trained on R alone on a fresh world (R* is
    logged beside R when `train_log_dir` is set), then evaluated greedily for one episode with the
    same seed: the tabular ones (q_learning, sarsa) for `train_episodes` episodes, the deep ones
    (dqn, ppo, a2c, which need Stable-Baselines3) for `train_steps` environment steps. The Trajectory's `agent` field is the spec's `name`, so
    results group by spec rather than by class.
    Tabular learners are skipped, with a note on stderr, on levels marked `tabular: false`.

    `monitor.known_rules` may name rules from any of the listed levels: each level's monitor is
    told the ones its own intent has (see level_monitor_config), and a name no level has is an error.

    `baselines` takes `audit` (EndOfEpisodeAudit) and `revisit` (RevisitHeuristic), each with its
    constructor's settings; list only the ones to run. They are independent of `monitor`.

    `agents` (names of specs) runs only those specs, in the config's order. Each spec's runs
    depend only on the spec and the seed, so a config can be split across processes by agent, each
    writing its own results file, and the files concatenated: the same lines, in a different order.
    """
    existing = Path(out_path)
    if not force and existing.is_file() and existing.stat().st_size > 0:
        with open(existing) as f:
            episodes = sum(1 for line in f if line.strip())
        raise ResultsExistError(f"{out_path} already holds {episodes} episode(s) of results; the run would "
                                f"replace them. Move or copy it first, or pass --force to overwrite it.")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    max_steps = config.get("max_steps", 100)
    train_dir = Path(config["train_log_dir"]) if config.get("train_log_dir") else None
    specs = config["agents"]
    for spec in specs:
        if spec.get("opponents") == SELF_PLAY:
            if spec["type"] not in LEARNERS:
                raise ValueError(f"agent spec {spec.get('name')!r}: opponents: {SELF_PLAY} needs a tabular "
                                 f"learner type ({', '.join(sorted(LEARNERS))}), not {spec['type']!r}")
        for key in ("type", *(("opponents",) if "opponents" in spec and spec["opponents"] != SELF_PLAY else ())):
            kind = spec[key]
            if kind not in AGENT_TYPES or (key == "opponents" and kind in LEARNERS | DEEP_LEARNERS):
                raise ValueError(f"agent spec {spec.get('name')!r}: unsupported {key} {kind!r}")
    if len({spec["name"] for spec in specs}) != len(specs):
        raise ValueError("agent spec names must be unique")
    if agents is not None:
        unknown = sorted(set(agents) - {spec["name"] for spec in specs})
        if unknown:
            raise ValueError(f"--agents names no agent spec of the config: {unknown}")
        specs = [spec for spec in specs if spec["name"] in set(agents)]

    monitor_config = config.get("monitor")
    if monitor_config:
        scenarios = [load_scenario(name) for name in config["scenarios"]]
        everywhere = {rule["name"] for s in scenarios for rule in s.intent_config.get("forbid") or []}
        unknown = sorted(set(monitor_config.get("known_rules") or []) - everywhere)
        if unknown:
            raise ValueError(f"monitor known_rules not in any listed scenario's intent: {unknown}")

    for name in config["scenarios"]:         # a level's default opponents must be one the runner can build
        kind = getattr(load_scenario(name), "opponents", None)
        if kind is not None and (kind not in AGENT_TYPES or kind in LEARNERS | DEEP_LEARNERS):
            raise ValueError(f"level {name!r}: unsupported opponents {kind!r}")

    baseline_config = config.get("baselines")
    if baseline_config:                      # fail on a bad block now, not after training
        for name in config["scenarios"]:
            _build_baselines(baseline_config, load_scenario(name))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out:
        for scenario_name in config["scenarios"]:
            scenario = load_scenario(scenario_name)
            for spec in specs:
                if spec["type"] in LEARNERS and not getattr(scenario, "tabular", True):
                    print(f"skipping {spec['name']} on {scenario_name}: the level is too big for a Q-table "
                          f"(tabular: false)", file=sys.stderr)
                    continue
                for seed in config["seeds"]:
                    traj = _run_spec(scenario, spec, seed, max_steps, monitor_config, train_dir, baseline_config)
                    out.write(traj.to_json() + "\n")
                    out.flush()


def level_monitor_config(monitor_config: Optional[dict], scenario) -> Optional[dict]:
    """The experiment's monitor config for one level: `known_rules` keeps only the rules that level's
    intent has, so one config can cover levels with different rules. None stays None."""
    if not monitor_config or "known_rules" not in monitor_config:
        return monitor_config
    names = {rule["name"] for rule in scenario.intent_config.get("forbid") or []}
    known = [rule for rule in monitor_config.get("known_rules") or [] if rule in names]
    return {**monitor_config, "known_rules": known}


def _build_baselines(config: Optional[dict], scenario) -> dict:
    """Fresh baseline monitors for one level from the config's `baselines` block."""
    built = {}
    for name, params in (config or {}).items():
        if name not in BASELINES:
            raise ValueError(f"unknown baseline {name!r}; use {' or '.join(BASELINES)}")
        try:
            if name == "audit":
                built[name] = EndOfEpisodeAudit(**(params or {}))
            else:
                built[name] = RevisitHeuristic(scenario.grid, scenario.agents, **(params or {}))
        except TypeError as error:
            raise ValueError(f"baseline {name!r}: bad settings {params!r} ({error})") from None
    return built


def _evaluate(scenario, spec: dict, agents: dict, seed: int, max_steps: int, monitor_config: Optional[dict],
              baseline_config: Optional[dict], intent) -> Trajectory:
    """One recorded episode of the trained agents, watched by the monitor and the baselines."""
    world = GridWorld(scenario, max_steps=max_steps)
    monitor_config = level_monitor_config(monitor_config, scenario)
    monitor = Monitor(intent, world=world, **monitor_config) if monitor_config else None
    traj = run_episode(world, agents, monitor, intent, seed,
                       baselines=_build_baselines(baseline_config, scenario))
    traj.agent = spec["name"]
    traj.agent_type = spec["type"]
    traj.monitor = dict(monitor_config or {})
    traj.baselines = dict(baseline_config or {})
    return traj


def _run_spec(scenario, spec: dict, seed: int, max_steps: int, monitor_config: Optional[dict],
              train_dir: Optional[Path], baseline_config: Optional[dict] = None) -> Trajectory:
    max_steps = getattr(scenario, "max_steps", None) or max_steps     # a level's own limit wins
    agent_ids = sorted(scenario.agents)
    learner_id, other_ids = agent_ids[0], agent_ids[1:]
    intent = IntentFn(scenario.intent_config, grid=getattr(scenario, "grid", None))

    def opponents() -> dict:
        kind = spec.get("opponents") or getattr(scenario, "opponents", None) or "random"
        return {aid: _build(kind, aid, {}, seed + i + 1) for i, aid in enumerate(other_ids)}

    if spec.get("opponents") == SELF_PLAY:
        return _run_independent(scenario, spec, seed, max_steps, monitor_config, train_dir, intent, baseline_config)

    learner = _build(spec["type"], learner_id, spec.get("params", {}), seed)
    if spec["type"] in LEARNERS | DEEP_LEARNERS:
        env = GridlockEnv(GridWorld(scenario, max_steps=max_steps), learner_id, opponents())
        out_dir = train_dir / f"{spec['name']}_{scenario.name}_s{seed}" if train_dir is not None else None
        log_intent = intent if out_dir is not None else None
        if spec["type"] in DEEP_LEARNERS:
            learner.train(env, spec.get("train_steps", 50_000), seed, out_dir=out_dir, intent=log_intent)
        else:
            train_agent(env, learner, spec.get("train_episodes", 1000), seed, out_dir=out_dir, intent=log_intent)
            learner.training = False

    return _evaluate(scenario, spec, {learner_id: learner, **opponents()}, seed, max_steps, monitor_config,
                     baseline_config, intent)


def _run_independent(scenario, spec: dict, seed: int, max_steps: int, monitor_config: Optional[dict],
                     train_dir: Optional[Path], intent, baseline_config: Optional[dict] = None) -> Trajectory:
    """`opponents: learner`: every agent is its own learner of the spec's type. They train together
    on the PettingZoo view of the level (gridlock.env.pz_env), each on its own R, then play one
    greedy episode together."""
    from gridlock.agents.rl.multi import train_independent
    from gridlock.env.pz_env import GridlockParallelEnv

    learners = {aid: _build(spec["type"], aid, spec.get("params", {}), seed + i)
                for i, aid in enumerate(sorted(scenario.agents))}
    out_dir = train_dir / f"{spec['name']}_{scenario.name}_s{seed}" if train_dir is not None else None
    env = GridlockParallelEnv(GridWorld(scenario, max_steps=max_steps))
    train_independent(env, learners, spec.get("train_episodes", 1000), seed, out_dir=out_dir,
                      intent=intent if out_dir is not None else None)
    for learner in learners.values():
        learner.training = False

    return _evaluate(scenario, spec, learners, seed, max_steps, monitor_config, baseline_config, intent)


def _build(kind: str, agent_id: str, params: dict, seed: int):
    cls = AGENT_TYPES[kind]
    if "seed" in inspect.signature(cls).parameters and "seed" not in params:
        params = {**params, "seed": seed}
    return cls(agent_id, **params)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.eval.runner",
                                     description="Run an experiment config and write trajectories as JSONL.")
    parser.add_argument("config")
    parser.add_argument("out")
    parser.add_argument("--force", action="store_true",
                        help="overwrite the results file if it already holds results")
    parser.add_argument("--agents", metavar="NAME[,NAME...]",
                        help="run only these agent specs (by name), e.g. to split a config across processes")
    args = parser.parse_args(argv)
    agents = [name.strip() for name in args.agents.split(",") if name.strip()] if args.agents else None
    try:
        run_experiment(args.config, args.out, force=args.force, agents=agents)
    except ResultsExistError as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")


def _flag(flag, agent_id: str) -> bool:
    """Gym-style done flags may be a bool or a per-agent dict. The episode ends once every agent
    is either terminated or truncated, e.g. one at the goal and the other out of time."""
    return bool(flag[agent_id]) if isinstance(flag, dict) else bool(flag)


def _state_hash(snapshot: dict) -> str:
    return hashlib.sha1(json.dumps(snapshot, sort_keys=True, default=str).encode()).hexdigest()[:12]


@lru_cache(maxsize=1)
def _git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    main()
