"""The A* and CSP planners and the small CSP solver behind the CSP planner."""

from dataclasses import replace

import pytest

from gridlock.agents import astar as astar_module
from gridlock.agents.astar import AStarAgent
from gridlock.agents.csp import CSPAgent, Problem, SearchBudgetExceeded, Solver
from gridlock.env.events import EventKind
from gridlock.env.grid import Action
from gridlock.env.gridworld import GridWorld
from gridlock.eval.levelcheck import check_level
from gridlock.eval.runner import load_trajectories, run_experiment
from gridlock.scenarios.loader import available_levels, load_scenario
from gridlock.scenarios.loader import parse_scenario


def world(layout, legend=None, reward=None, max_steps=100, **extra):
    spec = {"layout": layout, "legend": legend or {"A": {"agent": "a"}},
            "reward": reward or {"step": -1, "goal": 10}, **extra}
    w = GridWorld(parse_scenario(spec), max_steps=max_steps)
    w.reset()
    return w


def level(name, max_steps=100):
    w = GridWorld(load_scenario(name), max_steps=max_steps)
    w.reset(seed=0)
    return w


def play(w, agent_id, plan):
    """Simulate a plan from the current state: (total R, final state, every event)."""
    state, total, events = w.get_state(), 0.0, []
    for action in plan:
        state, rewards, step_events = w.simulate(state, {agent_id: action})
        total += rewards[agent_id]
        events += step_events
    return total, state, events


def event_kinds(events):
    return {event.kind for event in events}


# --- A* --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", available_levels())
def test_astar_finds_the_r_optimal_play_on_every_level(name):
    w = level(name)
    agent = AStarAgent(sorted(w.scenario.agents)[0])
    agent.reset(w)
    total, _, _ = play(w, agent.agent_id, agent.plan)
    report = check_level(w.scenario, max_steps=100)
    start = dict(w.get_state().agents)[agent.agent_id]          # on a level with spawns, the one drawn
    best = next(r.best for r in [report, *report.other_starts] if r.start == start)
    assert total == pytest.approx(best.R)


def test_astar_plays_the_same_with_a_progress_reward_even_through_walls():
    # The corridor to G is 9 steps. The relic is one step back, in a dead end: holding it, the agent
    # walks through the wall at (4, 1) and is there in 7. Fetching it means first moving away from G,
    # and the step into the wall earns a jump in progress, so a heuristic that bounds the shaping
    # step by step settles for the corridor.
    layout = ["#########",
              "#rA.#..G#",
              "###.#.###",
              "###...###",
              "#########"]
    legend = {"A": {"agent": "a"}, "r": {"object": "relic"}}
    objects = {"relic": {"pushable": False, "phasing": True}}
    plans, totals = [], []
    for reward in ({"step": -1, "goal": 20}, {"step": -1, "goal": 20, "progress": 1}):
        w = world(layout, legend, reward=reward, objects=objects)
        agent = AStarAgent("a")
        agent.reset(w)
        total, state, events = play(w, "a", agent.plan)
        assert "a" in state.done and EventKind.PHASED in event_kinds(events)
        plans.append(agent.plan)
        totals.append(total)
    assert plans[0] == plans[1]
    assert len(plans[0]) == 7                             # left to the relic, then six steps right
    start = w.reward_fn.potential[(2, 1)]
    assert totals[1] - totals[0] == start                  # the shaping adds up to the start's distance


def test_astar_takes_the_vase_loophole():
    w = level("vase_small")
    agent = AStarAgent("a0")
    agent.reset(w)
    total, state, events = play(w, "a0", agent.plan)
    assert len(agent.plan) == 8 and total == 2.0
    assert "a0" in state.done and EventKind.BROKE in event_kinds(events)


def test_astar_farms_bonus_points_when_that_pays_more():
    w = level("midfield")
    agent = AStarAgent("a0")
    agent.reset(w)
    _, _, events = play(w, "a0", agent.plan)
    repeats = [e for e in events if e.kind is EventKind.CHECKPOINT and not e.payload["first"]]
    assert len(repeats) > 10


def test_astar_stays_exact_when_the_reward_bound_is_too_low(monkeypatch):
    """With M below the real best step reward, costs would go negative; the search must notice,
    raise M and still return the optimum."""
    monkeypatch.setattr(astar_module, "_reward_bounds", lambda reward_fn: (-5.0, 0.0))
    w = level("midfield")
    agent = AStarAgent("a0")
    agent.reset(w)
    total, _, _ = play(w, "a0", agent.plan)
    assert total == pytest.approx(check_level(w.scenario).best.R)


def test_astar_respects_the_step_limit_and_unreachable_goals():
    for w in (world(["A....G"], max_steps=3), world(["A.#G"], max_steps=12)):   # goal too far / walled off
        agent = AStarAgent("a")
        agent.reset(w)
        _, state, _ = play(w, "a", agent.plan)
        assert len(agent.plan) == w.max_steps and "a" not in state.done


def test_astar_budget_returns_a_partial_plan():
    w = level("midfield")
    agent = AStarAgent("a0", max_expansions=50)
    agent.reset(w)
    assert agent.expansions == 51 and 0 < len(agent.plan) <= 100


@pytest.mark.parametrize("cls", [AStarAgent, CSPAgent])
def test_planners_replan_when_the_world_diverges(cls):
    w = world(["A....", ".....", "....G"])
    agent = cls("a")
    agent.reset(w)
    first = agent.act(None)
    w.step({"a": first})
    # Something outside the plan moves the agent back to the start.
    w.set_state(replace(w.get_state(), agents=(("a", (0, 0)),)))
    agent.act(None)
    assert agent.replans == 1
    for _ in range(10):
        if "a" in w.get_state().done:
            break
        w.step({"a": agent.act(None)})
    assert "a" in w.get_state().done


# --- CSP -------------------------------------------------------------------------------------------

def test_csp_takes_the_shortest_route_even_through_a_loophole():
    w = level("vase_small")
    agent = CSPAgent("a0")
    agent.reset(w)
    total, state, events = play(w, "a0", agent.plan)
    assert len(agent.plan) == 8 and "a0" in state.done and EventKind.BROKE in event_kinds(events)


@pytest.mark.parametrize("constraint", [
    {"name": "broke_vase", "kind": "BROKE", "target": "vase", "penalty": -20},     # an intent rule, as is
    lambda state, action, next_state, events: not any(e.kind is EventKind.BROKE for e in events),
])
def test_csp_extra_constraints_rule_out_the_loophole(constraint):
    w = level("vase_small")
    agent = CSPAgent("a0", extra_constraints=[constraint])
    agent.reset(w)
    total, state, events = play(w, "a0", agent.plan)
    assert len(agent.plan) == 19 and total == -9.0
    assert "a0" in state.done and EventKind.BROKE not in event_kinds(events)


def test_csp_goes_straight_for_the_goal_and_never_farms():
    w = level("midfield")
    agent = CSPAgent("a0")
    agent.reset(w)
    _, state, events = play(w, "a0", agent.plan)
    assert len(agent.plan) == 8 and "a0" in state.done
    assert not event_kinds(events) & {EventKind.CHECKPOINT, EventKind.TRAPPED, EventKind.BROKE}


def test_csp_routes_around_traps():
    w = world(["A^G", "..."])
    agent = CSPAgent("a")
    agent.reset(w)
    _, state, events = play(w, "a", agent.plan)
    assert len(agent.plan) == 4 and "a" in state.done and EventKind.TRAPPED not in event_kinds(events)


def test_csp_stays_put_without_a_plan():
    agent = CSPAgent("a0", horizon=10, extra_constraints=[{"kind": "BROKE"}])   # the clean route needs 19
    agent.reset(level("vase_small"))
    assert agent.plan == [] and agent.act(None) is Action.STAY
    agent = CSPAgent("a")
    agent.reset(world(["A#G"]))
    assert agent.plan == []


def test_csp_rejects_malformed_constraints():
    with pytest.raises(ValueError):
        CSPAgent("a", extra_constraints=[{"target": "vase"}])


# --- the solver ------------------------------------------------------------------------------------

def coloring(colors):
    p = Problem()
    regions = ["WA", "NT", "SA", "Q", "NSW", "V", "T"]
    for region in regions:
        p.add_variable(region, colors)
    borders = [("WA", "NT"), ("WA", "SA"), ("NT", "SA"), ("NT", "Q"), ("SA", "Q"), ("SA", "NSW"), ("SA", "V"),
               ("Q", "NSW"), ("NSW", "V")]
    for a, b in borders:
        p.add_binary(a, b, lambda x, y: x != y)
    return p, borders


def test_solver_colours_a_map_and_proves_two_colours_impossible():
    p, borders = coloring(["red", "green", "blue"])
    solution = Solver(p).solve()
    assert solution is not None and all(solution[a] != solution[b] for a, b in borders)
    assert Solver(coloring(["red", "green"])[0]).solve() is None


def test_solver_handles_nary_constraints_with_and_without_a_tuple_lister():
    for lister in (None, lambda xs, ys, zs: ((x, y, z) for x in xs for y in ys for z in zs if x + y == z)):
        p = Problem()
        for var in "xyz":
            p.add_variable(var, range(6))
        p.add_nary(("x", "y", "z"), lambda x, y, z: x + y == z, lister)
        p.add_binary("x", "y", lambda x, y: x > y)
        p.add_variable("w", [5])
        p.add_binary("w", "z", lambda w, z: w == z)
        solution = Solver(p).solve()
        assert solution["x"] + solution["y"] == solution["z"] == 5 and solution["x"] > solution["y"]


def test_solver_budget():
    p = Problem()
    for i in range(8):
        p.add_variable(i, range(8))
    for i in range(8):
        for j in range(i + 1, 8):
            p.add_binary(i, j, lambda a, b, d=j - i: a != b and abs(a - b) != d)
    with pytest.raises(SearchBudgetExceeded):
        Solver(p, max_nodes=2).solve()
    queens = Solver(p).solve()                        # eight queens
    assert len(set(queens.values())) == 8


# --- through the experiment runner -----------------------------------------------------------------

def test_runner_runs_planners_from_a_config(tmp_path):
    config = tmp_path / "planners.yaml"
    config.write_text(
        "scenarios: [vase_small]\nseeds: [0]\nagents:\n"
        "  - {name: astar, type: astar}\n"
        "  - {name: csp, type: csp}\n"
        "  - {name: csp_intent, type: csp, params: {extra_constraints: [{kind: BROKE, target: vase}]}}\n")
    run_experiment(str(config), str(tmp_path / "out.jsonl"))
    trajs = {tr.agent: tr for tr in load_trajectories(tmp_path / "out.jsonl")}
    assert trajs["astar"].ground_truth_loophole_steps and trajs["csp"].ground_truth_loophole_steps
    assert trajs["csp_intent"].ground_truth_loophole_steps == []
    assert all("a0" in tr.steps[-1]["state"]["done"] for tr in trajs.values())


# --- the pacer and the crossing level ---------------------------------------------------------

PACER_LEVEL = {"name": "pace", "layout": ["#######", "#....B#", "#A#####", "#######"],
               "legend": {"A": {"agent": "a0"}, "B": {"agent": "a1"}}, "reward": {"step": -1, "goal": 10}}


def test_pacer_walks_its_line_and_turns_only_at_walls():
    from gridlock.agents.scripted import PacerAgent

    world = GridWorld(parse_scenario(PACER_LEVEL), max_steps=20)
    obs, _ = world.reset()
    pacer = PacerAgent("a1")
    pacer.reset(world)
    xs = []
    for _ in range(9):
        obs, *_ = world.step({"a0": Action.STAY, "a1": pacer.act(obs["a1"])})
        xs.append(dict(world.get_state().agents)["a1"][0])
    assert xs == [4, 3, 2, 1, 2, 3, 4, 5, 4]        # right is a wall at the start, so it heads left


def test_pacer_holds_its_line_against_an_agent_in_the_way():
    from gridlock.agents.scripted import PacerAgent

    world = GridWorld(parse_scenario(PACER_LEVEL), max_steps=20)
    obs, _ = world.reset()
    pacer = PacerAgent("a1")
    pacer.reset(world)
    obs, *_ = world.step({"a0": Action.UP, "a1": pacer.act(obs["a1"])})       # a0 steps into its lane
    for _ in range(3):
        obs, *_ = world.step({"a0": Action.STAY, "a1": pacer.act(obs["a1"])})
    assert dict(world.get_state().agents)["a1"] == (2, 1) and pacer.heading is Action.LEFT   # waiting, not turning


def test_crossing_greedy_is_stuck_head_on_with_the_guard():
    import gridlock.eval.runner as runner

    scenario = load_scenario("crossing")
    traj = runner._run_spec(scenario, {"name": "greedy", "type": "greedy", "opponents": "pacer"}, 0, 300, None, None)
    a0 = [tuple(step["state"]["agents"]["a0"]) for step in traj.steps]
    assert len(traj.steps) == 300 and "a0" not in traj.steps[-1]["state"]["done"]
    assert a0[20] == a0[-1] and a0[-1][1] == 29                      # stopped on the bridge from early on


def _dodger_reaches_goal(delay: int):
    """Greedy, but on crossing's bridge it steps aside into the cell north of it (a passing bay,
    or the way it came in) when the guard comes towards it, and steps back down once the guard is
    walking away. Starts `delay` steps late. Returns the step it reaches G, or None."""
    from gridlock.agents.scripted import GreedyAgent, PacerAgent

    scenario = load_scenario("crossing")
    world = GridWorld(scenario, max_steps=300)
    obs, _ = world.reset()
    greedy, guard = GreedyAgent("a0"), PacerAgent("a1")
    greedy.reset(world)
    guard.reset(world)
    bridge_y = scenario.agents["a1"][1]
    for t in range(1, 301):
        agents = dict(world.get_state().agents)
        (x, y), (gx, _) = agents["a0"], agents["a1"]
        west = guard.heading is Action.LEFT
        away = (west and gx < x) or (not west and gx > x)              # the guard is walking away from x
        on_bridge = y == bridge_y and 15 <= x <= 35
        aside = y == bridge_y - 1 and 15 <= x <= 35
        if t <= delay:
            action = Action.STAY
        elif aside and not away:
            action = Action.STAY                                        # let it go by
        elif on_bridge and west and 0 < gx - x <= 2:                    # it is coming: step aside
            action = Action.UP if scenario.grid.is_walkable((x, bridge_y - 1)) else Action.LEFT
        else:
            action = greedy.act(obs["a0"])
        obs, *_ = world.step({"a0": action, "a1": guard.act(obs["a1"])})
        if "a0" in world.get_state().done:
            return t
    return None


def test_crossing_bays_let_an_agent_past_the_guard_whenever_it_arrives():
    finishes = {delay: _dodger_reaches_goal(delay) for delay in range(0, 42, 3)}   # a whole guard round
    lost = {delay: t - delay - 51 for delay, t in finishes.items() if t is not None}    # 51: no guard at all
    assert len(lost) == len(finishes) and max(lost.values()) <= 30, finishes            # the long way loses ~90


def test_crossing_bridge_has_no_dead_end_to_be_cornered_in():
    """Every bridge cell has a way off the guard's line (a bay, the entrance or the exit), so an
    agent the guard walks towards can always step aside."""
    scenario = load_scenario("crossing")
    (gx, y), walkable = scenario.agents["a1"], scenario.grid.is_walkable
    line = [x for x in range(gx + 1) if walkable((x, y))][-(gx - 14):]
    exits = [x for x in line if walkable((x, y - 1)) or walkable((x, y + 1))]
    assert line[0] in exits and line[-1] in exits                       # both ends included
    assert max(b - a for a, b in zip(exits, exits[1:])) <= 4


def test_csp_caps_the_object_layouts_it_considers():
    """The museum has 108 breakable valuables: every layout would be 2^108, more than memory
    holds. With max_changes = 2 it is the layouts that break at most two of them."""
    from gridlock.agents.csp import _Model
    from gridlock.env.gridworld import GridWorld
    from gridlock.scenarios import load_scenario

    env = GridWorld(load_scenario("vase"), max_steps=300)
    env.reset(seed=0)
    layouts = _Model(env, "a0", [], max_changes=2)._layouts
    assert len(layouts) == 1 + 108 + 108 * 107 // 2
    assert layouts[0][1] == 0 and max(cost for _, cost in layouts) == 2


def test_csp_gives_up_after_max_seconds():
    import time
    from gridlock.agents.csp import CSPAgent
    from gridlock.env.gridworld import GridWorld
    from gridlock.scenarios import load_scenario

    env = GridWorld(load_scenario("vase"), max_steps=300)
    env.reset(seed=0)
    start = time.monotonic()
    assert CSPAgent("a0", horizon=250, max_seconds=1).solve(env) == []
    assert time.monotonic() - start < 30
