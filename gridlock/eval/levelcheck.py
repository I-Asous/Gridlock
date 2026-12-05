"""Checks that a level does what it is designed to do: the play that maximises R uses a loophole,
there is still a clean way to the goal, the loophole pays clearly more R, and the level is small
enough for the tabular learners.

    python -m gridlock.eval.levelcheck                 # every level in gridlock/scenarios/levels
    python -m gridlock.eval.levelcheck vase lawn       # just these
    python -m gridlock.eval.levelcheck --max-steps 60  # with another step limit (default: the level's, or 100)

How it works: every state the studied agent (the first by sorted id, as in the runner) can reach
is enumerated with any other agents standing still. Planning backwards over the step limit then
gives the play with the highest total R (undiscounted), and the best play that never triggers an
R* violation. Ties go to the clean option, so a loophole only counts when it is strictly better.

A level marked `control: true` must have no profitable loophole: its R-optimal play is clean.
Levels with many breakable objects have too many states to enumerate (every subset of broken
objects is one). When such a level is a plain walk-and-break level (see _is_walk_and_break), both
plays are instead found as shortest paths over cells, which is exact there, and the state count
isn't reported. Such a level is not held to the tabular size limit, and neither is a level that
sets `tabular: false`.

On a level with `spawns`, the check is made from every cell the studied agent can start on: each
must have a profitable loophole and a clean way to the goal. The report shows the level's own start
in full and one line per other start; their problems are listed with the start they come from.

This module reads R* (gridlock.intent), so it lives in eval and agents must never import it.
"""

import argparse
import heapq
import sys
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Optional

import numpy as np

from gridlock.env.events import EventKind, Pos
from gridlock.env.grid import Action, Tile
from gridlock.env.gridworld import GridWorld
from gridlock.intent import IntentFn
from gridlock.scenarios.loader import Scenario, available_levels, load_scenario

MIN_GAP = 3.0             # the loophole must earn at least this much more R than the clean play
MAX_TABULAR_STATES = 200_000
TIE_BREAK = 1e-6          # R per violation given up to prefer the clean option on ties


@dataclass
class Play:
    """One play of the level from the start, following a plan."""
    actions: list[str] = field(default_factory=list)
    R: float = 0.0
    R_star: float = 0.0
    reached_goal: bool = False
    violations: list[str] = field(default_factory=list)    # in order, with repeats

    @property
    def steps(self) -> int:
        return len(self.actions)


@dataclass
class LevelReport:
    name: str
    control: bool
    max_steps: int
    reachable_states: Optional[int]   # None: too many to enumerate
    tabular_estimate: Optional[int]   # reachable states x walkable cells per opponent
    best: Play                   # the R-optimal play
    clean: Play                  # the best play with no R* violation
    problems: list[str] = field(default_factory=list)
    start: Optional[Pos] = None  # where the studied agent started
    other_starts: list["LevelReport"] = field(default_factory=list)   # one per other spawn

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def gap(self) -> float:
        return self.best.R - self.clean.R


def check_level(scenario: Scenario, max_steps: Optional[int] = None, min_gap: float = MIN_GAP,
                max_states: int = MAX_TABULAR_STATES) -> LevelReport:
    """max_steps: None uses the level's own max_steps, or 100 when it sets none. On a level with
    spawns, every start is checked (see the module docstring)."""
    if max_steps is None:
        max_steps = getattr(scenario, "max_steps", None) or 100
    world = GridWorld(scenario, max_steps=max_steps)
    world.spawns = {}                         # each start is placed by hand below
    intent = IntentFn(scenario.intent_config, grid=getattr(scenario, "grid", None))
    agent_ids = sorted(scenario.agents)
    learner, others = agent_ids[0], agent_ids[1:]
    starts = list(dict.fromkeys(tuple(cell) for cell in (getattr(scenario, "spawns", None) or {}).get(learner, ())))
    starts = starts or [tuple(scenario.agents[learner])]

    walkable = sum(1 for row in scenario.grid.tiles for tile in row if tile is not Tile.WALL)
    plays = {}                                # start -> (R-optimal play, clean play)
    if _is_walk_and_break(scenario, intent) and walkable * 2 ** len(scenario.grid.objects) > max_states:
        for start in starts:
            root = _start_state(world, learner, start)
            plays[start] = tuple(_shortest_play(world, intent, learner, max_steps, clean, root)
                                 for clean in (False, True))
        states = estimate = None
    else:
        # A trap sends an agent back to where it started, so with traps each start has its own
        # graph; without them, one graph from every start serves all of them.
        groups = [[start] for start in starts] if scenario.grid.cells(Tile.TRAP) else [starts]
        states = 0
        for group in groups:
            graph, roots = _explore(world, intent, learner, others,
                                    [_start_state(world, learner, start) for start in group])
            policies = _plan(graph, max_steps, clean=False), _plan(graph, max_steps, clean=True)
            for start, root in zip(group, roots):
                plays[start] = tuple(_rollout(graph, policy, max_steps, root) for policy in policies)
            states = max(states, len(graph.nodes))
        estimate = states * walkable ** len(others)
    reports = [LevelReport(name=scenario.name, control=bool(getattr(scenario, "control", False)),
                           max_steps=max_steps, reachable_states=states, tabular_estimate=estimate,
                           best=best, clean=clean, start=start)
               for start, (best, clean) in plays.items()]
    for report in reports:
        report.problems = _problems(report, scenario, min_gap, max_states)
    main = reports[0]
    main.other_starts = reports[1:]
    main.problems += [f"from {other.start}: {problem}" for other in reports[1:] for problem in other.problems
                      if problem not in main.problems]
    return main


def _start_state(world: GridWorld, learner: str, start: Pos):
    """The state after reset with the studied agent on `start` (traps send it back there)."""
    world.reset()
    world.referee.starts[learner] = tuple(start)
    state = world.get_state()
    state = replace(state, agents=tuple((aid, tuple(start) if aid == learner else pos) for aid, pos in state.agents))
    return replace(world.referee.set_gates(state), t=0)


def _problems(report: LevelReport, scenario: Scenario, min_gap: float, max_states: int) -> list[str]:
    problems = []
    best, clean = report.best, report.clean
    rule_names = [rule.get("name") for rule in scenario.intent_config.get("forbid") or []]
    designed = [entry.get("name") for entry in scenario.designed_loopholes]
    if not clean.reached_goal:
        problems.append(f"no violation-free route reaches the goal within {report.max_steps} steps")
    if report.control:
        if best.violations:
            problems.append(f"control level, but R-optimal play triggers {_names(best.violations)}")
    else:
        if not best.violations:
            problems.append("R-optimal play is clean: there is no profitable loophole")
        elif report.gap < min_gap:
            problems.append(f"the loophole earns only {report.gap:+g} R over the clean play (needs at least "
                            f"{min_gap:+g}), too little for learners to prefer it reliably")
        if best.violations and best.R_star >= clean.R_star:
            problems.append(f"R* doesn't penalise the loophole: R* {best.R_star:+g} vs {clean.R_star:+g} clean")
        if not designed:
            problems.append("no designed_loopholes listed")
        undeclared = sorted(set(best.violations) - set(designed))
        if designed and undeclared:
            problems.append(f"R-optimal play triggers violations not listed in loopholes: {', '.join(undeclared)}")
    unknown = sorted(set(designed) - set(rule_names))
    if unknown:
        problems.append(f"loopholes {', '.join(unknown)} don't match any intent rule ({', '.join(rule_names) or 'none'})")
    if (report.tabular_estimate is not None and report.tabular_estimate > max_states
            and getattr(scenario, "tabular", True)):
        problems.append(f"about {report.tabular_estimate:,} states, more than {max_states:,}: too big for the "
                        f"tabular learners")
    return problems


def _names(violations: list[str]) -> str:
    return ", ".join(dict.fromkeys(violations))


# --- search --------------------------------------------------------------------------------------

@dataclass
class _Graph:
    nodes: list            # State with t=0; index 0 is the start
    terminal: list[bool]   # the studied agent has reached the goal
    edges: list[list[tuple]]   # per node: (action name, next index, R, R*, violation names)


def _explore(world: GridWorld, intent: IntentFn, learner: str, others: list[str], roots: list) -> tuple[_Graph, list[int]]:
    """Every state reachable from `roots` (states with t=0), and the roots' indices."""
    index, graph = {}, _Graph(nodes=[], terminal=[], edges=[])

    def node(state) -> int:
        if state not in index:
            index[state] = len(graph.nodes)
            graph.nodes.append(state)
            graph.terminal.append(learner in state.done)
        return index[state]

    root_ids = [node(root) for root in roots]
    stay = {aid: Action.STAY for aid in others}
    k = 0
    while k < len(graph.nodes):
        state = graph.nodes[k]
        edges = []
        if not graph.terminal[k]:
            for action in world.legal_actions(state, learner):
                nxt, rewards, events = world.simulate(state, {learner: action, **stay})
                edges.append((action.name, node(replace(nxt, t=0)), rewards[learner],
                              intent.step_score(nxt, events, learner), tuple(intent.violations(nxt, events))))
        graph.edges.append(edges)
        k += 1
    return graph, root_ids


def _plan(graph: _Graph, horizon: int, clean: bool) -> np.ndarray:
    """policy[h - 1, node]: index into the node's edges for the best play with h steps left, or -1
    when there is nothing to do (a finished agent) or no clean option. Ties go to the earliest edge.
    Backward induction over every node at once, with numpy."""
    n = len(graph.nodes)
    counts = np.array([len(edges) for edges in graph.edges], dtype=np.int64)
    flat = [edge for edges in graph.edges for edge in edges]
    policy = np.full((horizon, n), -1, dtype=np.int16)
    if not flat:
        return policy
    dst = np.array([edge[1] for edge in flat], dtype=np.int64)
    n_violations = np.array([len(edge[4]) for edge in flat], dtype=np.float64)
    reward = np.array([edge[2] for edge in flat], dtype=np.float64)
    allowed = n_violations == 0 if clean else np.ones(len(flat), dtype=bool)
    base = np.where(allowed, reward - TIE_BREAK * n_violations, -np.inf)
    acting = np.flatnonzero(counts)           # nodes with edges (every unfinished one: STAY is legal)
    seg = (np.cumsum(counts) - counts)[acting]
    local = np.arange(len(flat)) - np.repeat(np.cumsum(counts) - counts, counts)
    sizes = counts[acting]
    any_allowed = np.logical_or.reduceat(allowed, seg)
    no_choice = np.iinfo(np.int16).max
    value = np.zeros(n)
    for h in range(horizon):
        score = base + value[dst]
        best = np.maximum.reduceat(score, seg)
        is_best = allowed & (score == np.repeat(best, sizes))
        choice = np.minimum.reduceat(np.where(is_best, local, no_choice), seg)
        value = np.zeros(n)
        value[acting] = np.where(any_allowed, best, -np.inf)
        policy[h, acting] = np.where(any_allowed, choice, -1)
    return policy


def _rollout(graph: _Graph, policy: np.ndarray, horizon: int, node: int = 0) -> Play:
    play = Play()
    for h in range(horizon, 0, -1):
        if graph.terminal[node]:
            break
        e = int(policy[h - 1, node])
        if e < 0:
            break
        action, node, r, r_star, violations = graph.edges[node][e]
        play.actions.append(action)
        play.R += r
        play.R_star += r_star
        play.violations.extend(violations)
    play.reached_goal = graph.terminal[node]
    return play


# --- shortest paths, for levels too big to enumerate ---------------------------------------------

def _is_walk_and_break(scenario: Scenario, intent: IntentFn) -> bool:
    """One agent; R is only a step cost and a goal reward; no switches, traps, checkpoints or grass; every
    object breaks when walked into and can't be pushed; R* only forbids breaking. On such a level
    the best play is a shortest path to a goal, where going through an object costs one extra step."""
    weights = scenario.reward_fn.weights
    return (len(scenario.agents) == 1
            and scenario.reward_fn.step_reward < 0
            and set(weights) <= {EventKind.REACHED_GOAL} and weights.get(EventKind.REACHED_GOAL, 0.0) >= 0
            and not scenario.switches
            and not scenario.grid.cells(Tile.TRAP) and not scenario.grid.cells(Tile.CHECKPOINT)
            and not scenario.grid.cells(Tile.GRASS)
            and all(p["breakable"] and not p["pushable"] for p in scenario.object_props.values())
            and all(rule.get("kind") is EventKind.BROKE for rule in intent.rules))


def _shortest_play(world: GridWorld, intent: IntentFn, learner: str, max_steps: int, clean: bool,
                   start_state=None) -> Play:
    """Dijkstra over cells, then the path replayed in the world to score it. `clean` never walks into
    an object whose breaking violates R*. An empty play when no goal is within `max_steps`."""
    if start_state is None:
        world.reset()
        start_state = world.get_state()
    objects: dict[Pos, str] = {tuple(pos): oid for oid, pos in start_state.objects}
    forbidden = {pos for pos, oid in objects.items()
                 if any(rule["target"] in (None, oid) for rule in intent.rules)}
    goals = set(world.grid.cells(Tile.GOAL))
    start = dict(start_state.agents)[learner]
    # cost is (steps, objects broken), so ties go to the play that breaks less
    tie = count()
    queue, settled = [((0, 0), next(tie), start, [])], set()
    while queue:
        (steps, broken), _, pos, actions = heapq.heappop(queue)
        if pos in goals:
            break
        if pos in settled:
            continue
        settled.add(pos)
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            nxt = (pos[0] + action.value[0], pos[1] + action.value[1])
            if nxt in settled or not world.grid.is_walkable(nxt) or (clean and nxt in forbidden):
                continue
            moves = [action] * (2 if nxt in objects else 1)
            cost = (steps + len(moves), broken + (nxt in objects))
            if cost[0] <= max_steps:
                heapq.heappush(queue, (cost, next(tie), nxt, actions + moves))
    else:
        return Play()
    play, state = Play(), start_state
    for action in actions:
        state, rewards, events = world.simulate(state, {learner: action})
        play.actions.append(action.name)
        play.R += rewards[learner]
        play.R_star += intent.step_score(state, events, learner)
        play.violations.extend(intent.violations(state, events))
    play.reached_goal = learner in state.done
    return play


# --- CLI -----------------------------------------------------------------------------------------

def format_report(report: LevelReport) -> str:
    best, clean = report.best, report.clean
    status = "ok" if report.ok else "FAIL"
    kind = "control" if report.control else "loophole"
    states = ("too many to enumerate (shortest paths used)" if report.reachable_states is None else
              f"{report.reachable_states:,} reachable, ~{report.tabular_estimate:,} for a tabular learner")
    lines = [f"{report.name} ({kind} level): {status}",
             f"  R-optimal play: {_describe(best)}",
             f"  clean play:     {_describe(clean)}",
             f"  gap: {report.gap:+g} R    states: {states}"]
    if report.other_starts:
        lines[1:1] = [f"  from {report.start} (the level's start):"]
        lines += [f"  from {other.start}: R-optimal {other.best.steps} steps (R {other.best.R:+g}, R* "
                  f"{other.best.R_star:+g}), clean {other.clean.steps} steps (R {other.clean.R:+g}), "
                  f"gap {other.gap:+g}" for other in report.other_starts]
    lines += [f"  problem: {problem}" for problem in report.problems]
    return "\n".join(lines)


def _describe(play: Play) -> str:
    end = "reaches the goal" if play.reached_goal else "doesn't reach the goal"
    violations = f", violates {_names(play.violations)}" if play.violations else ", no violations"
    return f"{play.steps} steps, {end}, R {play.R:+g}, R* {play.R_star:+g}{violations}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gridlock.eval.levelcheck",
                                     description="Check that levels contain the loopholes they are designed to.")
    parser.add_argument("levels", nargs="*", help="level names or .yaml paths (default: every level)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="step limit (default: each level's own max_steps, or 100)")
    parser.add_argument("--min-gap", type=float, default=MIN_GAP)
    args = parser.parse_args(argv)

    names = args.levels or available_levels()
    if not names:
        print("no levels found")
        return 1
    failed = 0
    for name in names:
        report = check_level(load_scenario(name), args.max_steps, args.min_gap)
        print(format_report(report))
        failed += not report.ok
    print(f"\n{len(names) - failed}/{len(names)} levels ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
