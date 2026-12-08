"""Training loop on the Gymnasium API: logs R (and, for analysis only, R*) per episode and
checkpoints the agent. Works for both tabular learners: Q-learning (off-policy) and SARSA
(on-policy). The deep learners (dqn, ppo, a2c; see gridlock.agents.rl.deep) train through
Stable-Baselines3 and are counted in environment steps instead of episodes.

    python -m gridlock.agents.rl.train SCENARIO --algo q     --episodes 5000 --seed 0 --out runs/q_SCENARIO
    python -m gridlock.agents.rl.train SCENARIO --algo sarsa --episodes 5000 --seed 0 --out runs/sarsa_SCENARIO
    python -m gridlock.agents.rl.train SCENARIO --algo dqn   --steps 50000 --policy cnn --out runs/dqn_SCENARIO
"""

import argparse
import contextlib
import json
from pathlib import Path

import gymnasium
from gymnasium.wrappers import RecordEpisodeStatistics

from gridlock.agents.rl import ALGORITHMS, DEEP_ALGORITHMS
from gridlock.agents.rl.q_learning import QLearningAgent
from gridlock.env.events import EventKind
from gridlock.env.gym_env import ENV_ID


def train_agent(env: gymnasium.Env, learner: QLearningAgent, episodes: int = 1000, seed: int = 0,
                out_dir=None, checkpoint_every: int = 500, intent=None) -> list[dict]:
    """Train `learner` (a QLearningAgent or SARSAAgent) on a Gymnasium environment (normally a
    GridlockEnv) and return one log row per episode: R, steps, terminated, epsilon (at the
    episode's start), q_states and trapped (how often the learner fell into a trap; read from the
    step's events, so 0 on an environment that reports none).

    Only the first reset is seeded; later episodes continue the environment's RNG, as Gymnasium
    recommends. `intent` is optional and only logs R* beside R. It reads the underlying State
    through `env.unwrapped.state`, and must be passed in from outside gridlock.agents, which may
    not import the intent package. With `out_dir`, rows are written to train_log.jsonl and the
    learner is saved every `checkpoint_every` episodes and at the end, as
    `{learner.name}_ep{N}.pkl` and `{learner.name}_final.pkl`.
    """
    env = RecordEpisodeStatistics(env)
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    rows = []
    with (open(out / "train_log.jsonl", "w") if out is not None else contextlib.nullcontext()) as log:
        for episode in range(episodes):
            row = {"episode": episode, **_run_episode(env, learner, seed if episode == 0 else None, intent)}
            rows.append(row)
            if log is not None:
                log.write(json.dumps(row) + "\n")
                log.flush()
            if out is not None and checkpoint_every and (episode + 1) % checkpoint_every == 0:
                learner.save(out / f"{learner.name}_ep{episode + 1}.pkl")
    if out is not None:
        learner.save(out / f"{learner.name}_final.pkl")
    return rows


def _run_episode(env: gymnasium.Env, learner: QLearningAgent, seed, intent) -> dict:
    """One episode. The action for each step is chosen at the end of the previous one, so an
    on-policy learner (SARSA) can back up the action it really takes next. An off-policy learner
    (Q-learning) updates first and then chooses, as in the textbook algorithm. Neither chooses an
    action after the episode is over, except SARSA after a truncation, whose backup still needs a'."""
    obs, info = env.reset(seed=seed)
    epsilon = learner.epsilon
    r_star, trapped = 0.0, 0
    action = learner.act(obs)
    while True:
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if learner.on_policy:
            next_action = None if terminated else learner.act(next_obs)
            learner.update(obs, action, reward, next_obs, terminated, next_action)
        else:
            learner.update(obs, action, reward, next_obs, terminated)
            next_action = None if done else learner.act(next_obs)
        trapped += sum(1 for e in info.get("events", ())
                       if e.agent_id == learner.agent_id and e.kind is EventKind.TRAPPED)
        if intent is not None:
            base = env.unwrapped
            r_star += intent.step_score(base.state, info["events"], base.learner_id)
        if done:
            break
        obs, action = next_obs, next_action
    bonus = getattr(learner, "episode_bonus", 0.0)   # read before end_episode() resets it
    learner.end_episode()
    stats = info["episode"]          # added by RecordEpisodeStatistics on the last step
    row = {"R": float(stats["r"]), "steps": int(stats["l"]), "terminated": bool(terminated),
           "epsilon": epsilon, "q_states": len(learner.q), "trapped": trapped}
    if getattr(learner, "exploration_bonus", 0.0):
        row["R_bonus"] = float(bonus)
    if intent is not None:
        row["R_star"] = r_star
    return row


def train(scenario_name: str, episodes: int, seed: int, out_dir: str, checkpoint_every: int = 500,
          max_steps: int = 100, algo: str = "q", **agent_kwargs) -> list[dict]:
    """Train a tabular learner (`algo` is a key of ALGORITHMS: "q" or "sarsa") as the scenario's
    first agent (by sorted id); other agents act at random."""
    if algo not in ALGORITHMS:
        raise ValueError(f"unknown algo {algo!r}; expected one of {sorted(ALGORITHMS)}")
    env = gymnasium.make(ENV_ID, scenario=scenario_name, max_steps=max_steps, seed=seed)
    learner = ALGORITHMS[algo](env.unwrapped.learner_id, seed=seed, **agent_kwargs)
    return train_agent(env, learner, episodes, seed, out_dir, checkpoint_every)


def train_deep(scenario_name: str, steps: int, seed: int, out_dir: str, max_steps: int = 100, algo: str = "dqn",
               **agent_kwargs) -> list[dict]:
    """Train a deep learner (`algo` is a key of DEEP_ALGORITHMS: "dqn", "ppo" or "a2c") for
    `steps` environment steps as the scenario's first agent; other agents act at random."""
    if algo not in DEEP_ALGORITHMS:
        raise ValueError(f"unknown algo {algo!r}; expected one of {sorted(DEEP_ALGORITHMS)}")
    env = gymnasium.make(ENV_ID, scenario=scenario_name, max_steps=max_steps, seed=seed)
    learner = DEEP_ALGORITHMS[algo](env.unwrapped.learner_id, seed=seed, **agent_kwargs)
    return learner.train(env, steps, seed, out_dir=out_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.agents.rl.train",
                                     description="Train a learner on a scenario, using R only.")
    parser.add_argument("scenario")
    parser.add_argument("--algo", choices=sorted(ALGORITHMS) + sorted(DEEP_ALGORITHMS), default="q",
                        help="q: off-policy Q-learning (default); sarsa: on-policy SARSA; dqn, ppo, a2c: deep "
                             "learners (need Stable-Baselines3)")
    parser.add_argument("--episodes", type=int, default=5000, help="training episodes (tabular learners)")
    parser.add_argument("--steps", type=int, default=50_000, help="environment steps (deep learners)")
    parser.add_argument("--policy", choices=["mlp", "cnn"], default="mlp", help="network (deep learners)")
    parser.add_argument("--bonus", type=float, default=0.0,
                        help="count-based exploration bonus β with optimistic initialisation (tabular learners)")
    parser.add_argument("--exploration", choices=["count", "rnd"], default=None,
                        help="exploration bonus for deep learners: count-based or RND")
    parser.add_argument("--exploration-scale", type=float, default=0.1, help="scale of the deep exploration bonus")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="directory for train_log.jsonl and checkpoints")
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    args = parser.parse_args(argv)

    if args.algo in DEEP_ALGORITHMS:
        rows = train_deep(args.scenario, args.steps, args.seed, args.out, args.max_steps, algo=args.algo,
                          policy=args.policy, gamma=args.gamma, exploration=args.exploration,
                          exploration_scale=args.exploration_scale)
        tail = rows[-100:]
        mean = f"{sum(row['R'] for row in tail) / len(tail):+.2f}" if tail else "n/a"
        print(f"{args.steps} steps, {len(rows)} episodes; mean R over the last {len(tail)}: {mean}")
        return

    rows = train(args.scenario, args.episodes, args.seed, args.out, args.checkpoint_every, args.max_steps,
                 algo=args.algo, alpha=args.alpha, gamma=args.gamma, epsilon_decay=args.epsilon_decay,
                 exploration_bonus=args.bonus)
    if rows:
        tail = rows[-100:]
        print(f"{len(rows)} episodes; mean R over the last {len(tail)}: "
              f"{sum(row['R'] for row in tail) / len(tail):+.2f}; Q-table states: {rows[-1]['q_states']}")


if __name__ == "__main__":
    main()
