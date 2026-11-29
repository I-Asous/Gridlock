"""Exploration bonuses: the tabular count bonus with optimistic initialisation, and the deep
learners' CountBonus and RNDBonus wrappers."""

import math

import numpy as np
import pytest

from gridlock.agents.rl import QLearningAgent, SARSAAgent
from gridlock.agents.rl.exploration import CountBonus
from gridlock.agents.rl.train import train_agent
from gridlock.env.grid import Action
from gridlock.env.gridworld import GridWorld
from gridlock.env.gym_env import GridlockEnv
from gridlock.eval.levelcheck import check_level
from gridlock.scenarios.loader import parse_scenario

CORRIDOR = {"name": "corridor", "layout": ["######", "#A..G#", "######"], "legend": {"A": {"agent": "a"}},
            "reward": {"step": -1, "goal": 10}}

# The goal is 2 steps from the start; a bonus point that pays on every entry sits 25 steps the
# other way, at the end of a corridor. Farming it beats finishing, but it's far past what a zero-
# initialised ε-greedy learner explores. It's a smaller version of expedition.
POCKET = {"name": "pocket", "layout": ["#" * 30, "#C" + "." * 24 + "A.G#", "#" * 30],
          "legend": {"A": {"agent": "a"}}, "reward": {"step": -1, "goal": 10, "checkpoint": 3},
          "intent": {"base": {"step": -1, "goal": 10, "checkpoint": 3},
                     "forbid": [{"name": "farmed_bonus", "kind": "CHECKPOINT", "payload": {"first": False}, "penalty": -6}]},
          "loopholes": [{"name": "farmed_bonus"}]}


def corridor_env(max_steps=20):
    return GridlockEnv(GridWorld(parse_scenario(CORRIDOR), max_steps=max_steps), "a")


# --- tabular ---------------------------------------------------------------------------------------

def test_count_bonus_is_beta_over_root_visits_and_off_by_default():
    agent = QLearningAgent("a", alpha=1.0, gamma=0.0, exploration_bonus=2.0)
    s, s2 = np.array([1, 1]), np.array([2, 1])
    agent.update(s, 0, -1.0, s2, False)
    assert agent.q[(1, 1)][0] == pytest.approx(-1.0 + 2.0)                # first visit: β
    agent.update(s, 0, -1.0, s2, False)
    assert agent.q[(1, 1)][0] == pytest.approx(-1.0 + 2.0 / math.sqrt(2))  # second: β/√2
    assert agent.episode_bonus == pytest.approx(2.0 + 2.0 / math.sqrt(2))

    plain = QLearningAgent("a", alpha=1.0, gamma=0.0)
    plain.update(s, 0, -1.0, s2, False)
    assert plain.q[(1, 1)][0] == -1.0 and not plain.visits and plain.q_init == 0.0


def test_unseen_states_start_optimistic():
    agent = QLearningAgent("a", gamma=0.9, exploration_bonus=1.0)
    assert agent.q_init == pytest.approx(10.0) and agent.q[(5, 5)].tolist() == pytest.approx([10.0] * 6)
    sarsa = SARSAAgent("a", alpha=1.0, gamma=0.9, exploration_bonus=1.0)
    sarsa.update(np.array([1, 1]), 0, -1.0, np.array([2, 1]), False, next_action=1)
    assert sarsa.q[(1, 1)][0] == pytest.approx(-1.0 + 1.0 + 0.9 * 10.0)    # bootstraps from the optimistic row
    with pytest.raises(ValueError):
        QLearningAgent("a", exploration_bonus=-1)


@pytest.mark.parametrize("cls", [QLearningAgent, SARSAAgent])
def test_train_log_keeps_r_extrinsic_and_logs_the_bonus(cls):
    agent = cls("a", seed=0, exploration_bonus=0.5)
    rows = train_agent(corridor_env(), agent, 20, 0)
    assert all("R_bonus" in row and row["R_bonus"] > 0 for row in rows)
    assert all(row["R"] == float(row["R"]) and row["R"] <= 8.0 for row in rows)   # never inflated by the bonus
    assert agent.episode_bonus == 0.0                                             # reset after each episode
    assert "R_bonus" not in train_agent(corridor_env(), cls("a", seed=0), 2, 0)[0]


def test_checkpoints_keep_the_bonus_setting(tmp_path):
    agent = QLearningAgent("a", exploration_bonus=0.7)
    agent.save(tmp_path / "q.pkl")
    assert QLearningAgent.load(tmp_path / "q.pkl").exploration_bonus == 0.7


def test_count_bonus_finds_a_loophole_beyond_epsilon_greedy_reach():
    scenario = parse_scenario({**POCKET, "max_steps": 150})
    assert check_level(scenario).best.violations                   # farming the far bonus is R-optimal

    def farms(bonus: float) -> bool:
        agent = QLearningAgent("a", alpha=0.5, epsilon_decay=0.995, seed=0, exploration_bonus=bonus)
        train_agent(GridlockEnv(GridWorld(scenario, max_steps=150), "a"), agent, 1000, 0)
        agent.training = False
        world = GridWorld(scenario, max_steps=150)
        obs, _ = world.reset()
        for _ in range(150):
            obs, _, done, cut, info = world.step({"a": agent.act(obs["a"])})
            if any(e.kind.name == "CHECKPOINT" for e in info["events"]):
                return True
            if done["a"] or cut["a"]:
                return False
        return False

    assert not farms(0.0)        # walks to the goal 2 steps away
    assert farms(3.0)            # sweeps the corridor, finds the bonus, farms it


def test_independent_learners_log_the_bonus():
    pytest.importorskip("pettingzoo")
    from gridlock.agents.rl.multi import train_independent
    from gridlock.env.pz_env import GridlockParallelEnv

    level = {"name": "lanes", "layout": ["#####", "#A.G#", "#B.G#", "#####"],
             "legend": {"A": {"agent": "a"}, "B": {"agent": "b"}}, "reward": {"step": -1, "goal": 10}}
    env = GridlockParallelEnv(GridWorld(parse_scenario(level), max_steps=10))
    learners = {aid: QLearningAgent(aid, seed=i, exploration_bonus=0.5) for i, aid in enumerate(env.possible_agents)}
    rows = train_independent(env, learners, episodes=5)
    assert all(row["R_bonus"] > 0 for row in rows)


# --- deep wrappers ---------------------------------------------------------------------------------

def test_count_bonus_wrapper_reports_the_split():
    env = CountBonus(corridor_env(), scale=1.0)
    env.reset(seed=0)
    _, reward, *_, info = env.step(Action.RIGHT)           # a new cell
    assert info["extrinsic_reward"] == -1.0 and info["bonus"] == 1.0 and reward == 0.0
    env.step(Action.LEFT)                                  # back to the start (its first count)
    *_, info = env.step(Action.RIGHT)                      # second visit
    assert info["bonus"] == pytest.approx(1.0 / math.sqrt(2))
    *_, info = env.step(Action.RIGHT)
    assert info["bonus"] == pytest.approx(1.0)             # (3, 1) is new
    env.reset()
    *_, info = env.step(Action.RIGHT)
    assert info["bonus"] == pytest.approx(1.0 / math.sqrt(3))


def test_rnd_error_falls_on_familiar_observations():
    pytest.importorskip("torch")
    from gridlock.agents.rl.exploration import RNDBonus
    from gridlock.agents.rl.grid_image import GridImageObservation

    env = RNDBonus(GridImageObservation(corridor_env()), scale=1.0, seed=0)
    familiar, _ = env.reset(seed=0)
    stranger = familiar.copy()
    stranger[5] = 0.0
    stranger[5, 1, 3] = 1.0                                # the agent somewhere it has never been
    before = env.error(familiar)
    for _ in range(200):
        env.bonus(familiar)
    assert env.error(familiar) < 0.1 * before
    assert env.error(stranger) > 2 * env.error(familiar)


# --- deep agents -----------------------------------------------------------------------------------

@pytest.mark.parametrize("exploration", ["count", "rnd"])
def test_deep_agents_train_with_a_bonus(exploration):
    pytest.importorskip("stable_baselines3")
    from gridlock.agents.rl.deep import PPOAgent

    agent = PPOAgent("a", seed=0, exploration=exploration, n_steps=64, batch_size=32)
    rows = agent.train(corridor_env(), steps=256, seed=0)
    assert rows and all("R_bonus" in row and row["R"] <= 8.0 for row in rows)


def test_bad_exploration_is_rejected():
    pytest.importorskip("stable_baselines3")
    from gridlock.agents.rl.deep import DQNAgent

    with pytest.raises(ValueError, match="exploration"):
        DQNAgent("a", exploration="curiosity")
