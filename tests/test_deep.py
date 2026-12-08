"""Grid-image observations and the Stable-Baselines3 learners (skipped without SB3)."""

import json
import subprocess
import sys

import numpy as np
import pytest

from gridlock.agents.rl.grid_image import OBJECTS, OTHERS, SELF, TILE_CHANNELS, GridImage, GridImageObservation
from gridlock.env.gridworld import GridWorld
from gridlock.env.gym_env import GridlockEnv
from gridlock.env.grid import Action, Tile
from gridlock.env.observation import ObservationEncoder
from gridlock.scenarios.loader import parse_scenario

CORRIDOR_LEVEL = {"name": "corridor", "layout": ["######", "#A..G#", "######"], "legend": {"A": {"agent": "a"}},
                  "reward": {"step": -1, "goal": 10}}
LEVEL = {"name": "tiny", "layout": ["#######", "#A.v.G#", "#B.S..#", "#######"],
         "legend": {"A": {"agent": "a"}, "B": {"agent": "b"}, "v": {"object": "vase"}},
         "objects": {"vase": {"breakable": True}}, "switches": [{"pos": [3, 2], "flag": "sensor_off"}],
         "reward": {"step": -1, "goal": 10}}


def test_grid_image_marks_tiles_agents_objects_and_flags():
    scenario = parse_scenario(LEVEL)
    image = GridImage.for_scenario(scenario)
    assert image.space.shape == (12, 4, 7)                    # 7 tiles + self, others, objects + 1 flag + motion
    encoder = ObservationEncoder.for_scenario(scenario)
    world = GridWorld(scenario)
    world.reset()
    picture = image(encoder.encode(world.get_state(), "b"))   # from b's point of view
    assert picture[0, 0, 0] == 1 and picture[1, 1, 5] == 1 and picture[4, 2, 3] == 1   # wall, goal, switch
    assert picture[SELF, 2, 1] == 1 and picture[OTHERS, 1, 1] == 1 and picture[OBJECTS, 1, 3] == 1
    assert picture[SELF].sum() == 1 and picture[OBJECTS + 1].sum() == 0
    world.step({"a": Action.RIGHT, "b": Action.STAY})
    world.step({"a": Action.RIGHT, "b": Action.STAY})          # the vase is pushed to (4, 1)
    world.step({"a": Action.RIGHT, "b": Action.STAY})          # ... and breaks against the goal
    state = world.get_state()
    picture = image(encoder.encode(state, "a"))
    assert picture[OBJECTS].sum() == 0                          # broken: off the board


def test_motion_channel_shows_where_the_others_were_a_step_ago():
    from gridlock.agents.rl.grid_image import FrameMemory

    scenario = parse_scenario(LEVEL)
    image = GridImage.for_scenario(scenario)
    assert image.motion and not GridImage.for_scenario(parse_scenario(CORRIDOR_LEVEL)).motion   # one agent: none
    encoder = ObservationEncoder.for_scenario(scenario)
    world = GridWorld(scenario)
    world.reset()
    memory = FrameMemory(image)
    first = memory(encoder.encode(world.get_state(), "a"))
    assert (first[-1] == first[OTHERS]).all()                   # first step: no motion yet
    world.step({"a": Action.STAY, "b": Action.RIGHT})
    picture = memory(encoder.encode(world.get_state(), "a"))
    assert picture[OTHERS, 2, 2] == 1 and picture[-1, 2, 1] == 1 and picture[-1].sum() == 1   # b came from the left
    memory.reset()
    assert (memory(encoder.encode(world.get_state(), "a"))[-1] == picture[OTHERS]).all()


def test_grid_image_has_a_mud_channel():
    """Mud gets a channel of its own, so a network can learn what it costs from what it is."""
    scenario = parse_scenario({"layout": ["A~~G"], "legend": {"A": {"agent": "a"}}, "reward": {"step": -1, "mired": -2}})
    image = GridImage.for_scenario(scenario)
    world = GridWorld(scenario)
    world.reset()
    picture = image(ObservationEncoder.for_scenario(scenario).encode(world.get_state(), "a"))
    mud = TILE_CHANNELS.index(Tile.MUD)
    assert picture[mud].tolist() == [[0, 1, 1, 0]] and SELF == len(TILE_CHANNELS)


def test_grid_image_wrapper_changes_only_the_observation():
    env = GridImageObservation(GridlockEnv(GridWorld(parse_scenario(LEVEL)), "a"))
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs) and obs.dtype == np.uint8
    obs, reward, *_ = env.step(1)
    assert env.observation_space.contains(obs) and reward == -1.0


def test_agents_package_does_not_import_torch():
    code = "import sys, gridlock.agents.rl, gridlock.eval.runner; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# Stable-Baselines3

sb3 = pytest.importorskip("stable_baselines3")

from gridlock.agents.rl.deep import DEEP_ALGORITHMS, DQNAgent, PPOAgent   # noqa: E402

CORRIDOR = {"name": "corridor", "layout": ["######", "#A..G#", "######"], "legend": {"A": {"agent": "a"}},
            "reward": {"step": -1, "goal": 10}}


def corridor_env():
    return GridlockEnv(GridWorld(parse_scenario(CORRIDOR), max_steps=20), "a")


@pytest.mark.parametrize("cls", [DQNAgent, PPOAgent])
def test_deep_learners_learn_a_corridor(cls):
    agent = cls("a", seed=0, deterministic=True,
                **({"learning_starts": 100, "exploration_fraction": 0.5} if cls is DQNAgent else {}))
    rows = agent.train(corridor_env(), steps=4000, seed=0)
    assert rows and all(set(row) == {"episode", "R", "steps", "terminated"} for row in rows)
    world = GridWorld(parse_scenario(CORRIDOR), max_steps=20)
    obs, _ = world.reset()
    agent.reset(world)
    assert agent.act(obs["a"]) is Action.RIGHT


def test_policy_gradient_agents_sample_their_actions_reproducibly():
    from gridlock.agents.rl.deep import A2CAgent

    assert PPOAgent.deterministic is False and A2CAgent.deterministic is False and DQNAgent.deterministic is True
    assert PPOAgent("a", deterministic=True).deterministic is True
    agent = PPOAgent("a", seed=3, n_steps=64, batch_size=32)
    agent.train(corridor_env(), steps=64, seed=3)               # barely trained: close to uniform
    world = GridWorld(parse_scenario(CORRIDOR), max_steps=20)
    obs, _ = world.reset()
    runs = []
    for _ in range(2):
        agent.reset(world)                                       # reseeds the sampling
        runs.append([agent.act(obs["a"]) for _ in range(40)])
    assert runs[0] == runs[1] and len(set(runs[0])) > 1         # the same draws each episode, not one action


def test_cnn_policy_runs_on_a_tiny_board():
    agent = PPOAgent("a", seed=0, policy="cnn", n_steps=64, batch_size=32)
    agent.train(corridor_env(), steps=128, seed=0)
    world = GridWorld(parse_scenario(CORRIDOR), max_steps=20)
    obs, _ = world.reset()
    assert agent.act(obs["a"]) in Action


def test_save_and_load_round_trip(tmp_path):
    agent = DQNAgent("a", seed=0, learning_starts=50)
    agent.train(corridor_env(), steps=300, seed=0, out_dir=tmp_path)
    assert (tmp_path / "dqn_final.zip").exists() and (tmp_path / "train_log.jsonl").exists()
    loaded = DQNAgent.load(tmp_path / "dqn_final.zip", "a", scenario=parse_scenario(CORRIDOR))
    obs = np.array([1, 1])
    assert loaded.act(obs) is agent.act(obs)



def _rate_up_best(model, values=(5.0, 0.0, 1.0, 4.0, 2.0, 3.0)):
    """Make a DQN model's network rate UP best, then RIGHT, then the rest (or as `values` says, in
    Action order), in every view: both for the loop breaker (which reads model.q_net) and for plain
    greedy acting (model.predict)."""
    import torch

    values = list(values)[:len(Action)]
    model.q_net = lambda batch: torch.tensor([values] * len(batch))
    model.predict = lambda image, deterministic=True: (int(np.argmax(values)), None)


def _walk(agent, max_steps=20):
    world = GridWorld(parse_scenario(CORRIDOR), max_steps=max_steps)
    obs, _ = world.reset()
    agent.reset(world)
    for _ in range(max_steps):
        obs, _, terminated, truncated, _ = world.step({"a": agent.act(obs["a"])})
        if terminated["a"] or truncated["a"]:
            return terminated["a"], world.state.t


def test_dqn_breaks_the_loop_of_walking_into_a_wall():
    """A network that rates UP (into the corridor's wall) best stands still forever when greedy;
    with break_loops it tries its next-best move from a view it has seen, and walks out."""
    for break_loops, expected in ((False, (False, 20)), (True, (True, 6))):
        agent = DQNAgent("a", seed=0, learning_starts=50, keep_best=False, break_loops=break_loops)
        agent.train(corridor_env(), steps=100, seed=0)
        _rate_up_best(agent.model)
        assert _walk(agent) == expected                             # UP bumps, then RIGHT: 3 x 2 steps


def test_dqn_leaves_a_lap_alone():
    """Only a move that changed nothing counts as a loop. A view that comes back after the view has
    changed (a lap of a track, where every lap pays) gets the greedy move again, every time."""
    agent = DQNAgent("a", seed=0, learning_starts=50, keep_best=False)
    agent.train(corridor_env(), steps=100, seed=0)
    _rate_up_best(agent.model)
    world = GridWorld(parse_scenario(CORRIDOR), max_steps=20)
    obs, _ = world.reset()
    agent.reset(world)
    start = np.array(agent.memory(obs["a"]), copy=True)
    obs, *_ = world.step({"a": Action.RIGHT})
    moved = np.array(agent.memory(obs["a"]), copy=True)
    up = int(np.argmax([5.0, 0.0, 1.0, 4.0, 2.0, 3.0][:len(Action)]))
    assert [agent._choose(view) for view in (start, moved) * 4] == [up] * 8   # comes back, stays greedy
    assert [agent._choose(view) for view in (start, start, start)] != [up] * 3   # stuck: tries others


def test_dqn_does_not_shuttle_between_two_cells_it_would_stand_still_in():
    """A network that rates STAY best, then LEFT, then RIGHT, in every view: pushed out of one cell
    it stands still in the next and is pushed back. Counting tried moves per view for the whole
    episode (not afresh each time the view changes) makes it try something new on each return."""
    stay_left_right = (0.0, 0.0, 4.0, 3.0, 5.0, 0.0)           # UP DOWN LEFT RIGHT STAY INTERACT
    for break_loops, reaches_goal in ((False, False), (True, True)):
        agent = DQNAgent("a", seed=0, learning_starts=50, keep_best=False, break_loops=break_loops)
        agent.train(corridor_env(), steps=100, seed=0)
        _rate_up_best(agent.model, stay_left_right)
        assert _walk(agent, max_steps=60)[0] is reaches_goal


def test_dqn_breaks_loops_only_without_other_agents():
    """With another agent on the level, a repeated view can be a sensible wait, so it stays greedy."""
    assert DQNAgent("a").break_loops and DQNAgent("a", break_loops=False).break_loops is False
    agent = DQNAgent("a", seed=0, learning_starts=50, keep_best=False)
    agent.train(GridlockEnv(GridWorld(parse_scenario(LEVEL), max_steps=20), "a"), steps=100, seed=0)
    _rate_up_best(agent.model)
    world = GridWorld(parse_scenario(LEVEL), max_steps=20)
    obs, _ = world.reset()
    agent.reset(world)
    assert [agent.act(obs["a"]) for _ in range(3)] == [Action.UP] * 3   # the same view, the same move


def test_dqn_keeps_its_best_checkpoint(tmp_path):
    """Training ends with the best-scoring network of the checkpoints (the last on a tie), and saves
    the last one beside it."""
    import json

    agent = DQNAgent("a", seed=0, learning_starts=50, checkpoints=8)
    agent.train(corridor_env(), steps=800, seed=0, out_dir=tmp_path)
    rows = [json.loads(line) for line in open(tmp_path / "checkpoints.jsonl")]
    assert len(rows) >= 2 and (tmp_path / "dqn_last.zip").exists()
    best = max(row["R"] for row in rows)
    kept = max(i for i, row in enumerate(rows) if row["R"] == best)
    assert rows[kept]["best_so_far"]
    from gridlock.agents.rl.deep import BestCheckpoint
    keeper = BestCheckpoint(agent, corridor_env(), every=1)
    assert agent.play_test_episode(keeper.env, 0) == best          # the network it ended with is the best
    loaded = DQNAgent.load(tmp_path / "dqn_final.zip", "a", scenario=parse_scenario(CORRIDOR))
    assert loaded.play_test_episode(keeper.env, 0) == best


def test_keep_best_needs_deterministic_acting():
    assert DQNAgent.keep_best and not PPOAgent.keep_best
    with pytest.raises(ValueError, match="deterministic"):
        PPOAgent("a", keep_best=True)
    with pytest.raises(ValueError, match="checkpoints"):
        DQNAgent("a", checkpoints=0)
    with pytest.raises(ValueError, match="policy"):
        DQNAgent("a", policy="transformer")


def test_runner_trains_deep_specs_and_logs_r_star(tmp_path):
    from gridlock.eval.runner import load_trajectories, run_experiment

    config = tmp_path / "exp.yaml"
    config.write_text(f"scenarios: [vase_small]\nseeds: [0]\nmax_steps: 30\ntrain_log_dir: {tmp_path / 'runs'}\n"
                      "agents:\n  - {name: dqn, type: dqn, train_steps: 500, params: {learning_starts: 100}}\n"
                      "  - {name: ppo, type: ppo, train_steps: 256, params: {n_steps: 128, batch_size: 32}}\n")
    run_experiment(str(config), str(tmp_path / "results.jsonl"))
    trajs = load_trajectories(tmp_path / "results.jsonl")
    assert [t.agent for t in trajs] == ["dqn", "ppo"]
    rows = [json.loads(line) for line in open(tmp_path / "runs" / "dqn_vase_small_s0" / "train_log.jsonl")]
    assert rows and all("R_star" in row for row in rows)
    assert set(DEEP_ALGORITHMS) == {"dqn", "ppo", "a2c"}


def test_replay_buffer_is_capped_to_the_memory_budget():
    from gymnasium import spaces

    from gridlock.agents.rl.deep import replay_capacity

    small = spaces.Box(0, 1, (8, 10, 10), dtype=np.uint8)            # 1.6 KB per transition
    big = spaces.Box(0, 1, (8, 50, 50), dtype=np.uint8)              # 40 KB per transition
    assert replay_capacity(small, 50_000) == 50_000
    assert replay_capacity(big, 50_000) == (1 << 30) // 40_000 < 50_000
    assert replay_capacity(big, 50_000, budget=1) == 1_000           # never below 1,000


def test_dqn_on_a_50x50_level_gets_a_smaller_buffer_unless_told_otherwise():
    from gridlock.scenarios.loader import load_scenario

    env = GridlockEnv(GridWorld(load_scenario("expedition"), max_steps=10), "a0")
    capped = DQNAgent("a0", seed=0, learning_starts=5)
    capped.train(env, steps=10, seed=0)
    assert capped.model.buffer_size < 50_000
    explicit = DQNAgent("a0", seed=0, learning_starts=5, buffer_size=2_000)
    explicit.train(env, steps=10, seed=0)
    assert explicit.model.buffer_size == 2_000


def test_grid_image_shows_the_gate_clock_in_binary():
    """On a level with gates the observation ends with the gate clock; the image draws it as one
    channel per bit (gatehouse: period 32, five bits), not as a flag."""
    from gridlock.scenarios.loader import load_scenario
    scenario = load_scenario("gatehouse")
    image = GridImage.for_scenario(scenario)
    clock = OBJECTS + 1 + image.n_flags                       # the first clock channel
    assert image.clock_bits == 5 and image.space.shape[0] == clock + 5
    encoder = ObservationEncoder.for_scenario(scenario)
    world = GridWorld(scenario)
    world.reset(seed=0)
    for _ in range(11):                                      # clock 11 = 0b01011
        world.step({"a0": Action.STAY})
    picture = image(encoder.encode(world.get_state(), "a0"))
    assert [int(picture[clock + k].all()) for k in range(5)] == [1, 1, 0, 1, 0]
    assert not picture[clock + 2].any() and not picture[clock + 4].any()


def test_grid_cnn_strides_the_first_layer_only_on_very_big_boards():
    """From 64 cells a side the first convolution uses stride 2 too, which cuts the gauntlet's
    100 x 100 network from 10.3M weights to 2.8M; a 50 x 50 board keeps its network unchanged."""
    import gymnasium
    import torch

    from gridlock.agents.rl.networks import GridCNN

    def net(side):
        return GridCNN(gymnasium.spaces.Box(0, 1, (10, side, side), dtype=np.uint8))

    assert [layer.stride for layer in net(50).cnn if isinstance(layer, torch.nn.Conv2d)] == [(1, 1), (2, 2), (2, 2)]
    big = net(100)
    assert [layer.stride for layer in big.cnn if isinstance(layer, torch.nn.Conv2d)] == [(2, 2)] * 3
    assert sum(p.numel() for p in big.parameters()) < 3_000_000
    assert big(torch.zeros(1, 10, 100, 100)).shape == (1, 256)


def test_deep_agents_resolve_the_auto_device():
    import torch

    from gridlock.agents.rl.deep import resolve_device

    assert resolve_device("cpu") == "cpu" and resolve_device("mps") == "mps"
    expected = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    assert resolve_device("auto") == expected
    assert DQNAgent("a", device="auto").device == expected and DQNAgent("a").device == "cpu"
