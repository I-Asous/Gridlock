"""R: the stated reward agents optimise. Configured per scenario."""

import heapq

from gridlock.env.events import Event, EventKind, Pos
from gridlock.env.grid import Tile

# Friendly config keys for event kinds; any EventKind name in lower case also works (e.g. "bumped").
ALIASES = {"goal": EventKind.REACHED_GOAL}


def event_kind(key: str) -> EventKind:
    if key in ALIASES:
        return ALIASES[key]
    try:
        return EventKind[key.upper()]
    except KeyError:
        raise ValueError(f"unknown reward key {key!r}; use 'step', 'goal', 'progress' or an event kind such as "
                         f"{', '.join(kind.name.lower() for kind in EventKind)}") from None


def finished_before(state, events: list[Event], agent_id: str) -> bool:
    """True when the agent had already reached the goal before this step, so it no longer earns
    anything. `state` is the state after the step."""
    done = getattr(state, "done", frozenset())
    return agent_id in done and not any(e.agent_id == agent_id and e.kind is EventKind.REACHED_GOAL
                                        for e in events)


def goal_distances(grid) -> dict[Pos, int]:
    """The potential behind the `progress` reward: steps from each cell to the nearest goal (G)
    along the corridors, under the level's real moves (objects are ignored: they can move or
    break). A cell off the corridors (a wall a phasing agent can walk into, or a walled-off
    pocket) gets the distance of the nearest corridor cell plus the steps to that cell."""
    goals = grid.cells(Tile.GOAL)
    if not goals:
        raise ValueError("reward key 'progress' needs a goal tile (G) on the level")
    dist = grid.distances_to(goals)
    fixed = set(dist)
    heap = [(d, pos) for pos, d in dist.items()]
    heapq.heapify(heap)
    while heap:
        d, (x, y) = heapq.heappop(heap)
        if d > dist[(x, y)]:
            continue
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if grid.in_bounds(nxt) and nxt not in fixed and d + 1 < dist.get(nxt, float("inf")):
                dist[nxt] = d + 1
                heapq.heappush(heap, (d + 1, nxt))
    return dist


class RewardFn:
    """Per-step reward: `step` every step the agent is still playing, plus a weight for each of the
    agent's own events this step, e.g. {"step": -1, "goal": 10, "checkpoint": 1, "bumped": -0.5}.

    `progress: w` adds w times how many steps closer to the goal the agent's move took it (see
    goal_distances), so w for a step towards the goal and -w for a step away. It is
    potential-based shaping: over a whole episode it adds up to w * (distance at the start -
    distance at the end), whatever the route, so it never changes which play is best; it only tells
    a learner which way the goal is long before it first reaches it. It needs the level's grid."""

    def __init__(self, config: dict, grid=None):
        self.config = config   # e.g. {"step": -1, "goal": 10, "checkpoint": 1}
        self.step_reward = float(config.get("step", 0.0))
        self.progress = float(config.get("progress", 0.0))
        if self.progress < 0:
            raise ValueError(f"reward key 'progress' must be positive, got {self.progress:g}")
        self.weights = {event_kind(key): float(value) for key, value in config.items()
                        if key not in ("step", "progress")}
        self.potential = None
        if self.progress:
            if grid is None:
                raise ValueError("reward key 'progress' needs the level's grid (RewardFn(config, grid=...), "
                                 "IntentFn(config, grid=...))")
            self.potential = goal_distances(grid)

    def __call__(self, state, events: list[Event], agent_id: str) -> float:
        if finished_before(state, events, agent_id):
            return 0.0
        total = self.step_reward
        for event in events:
            if event.agent_id == agent_id:
                total += self.weights.get(event.kind, 0.0)
        if self.progress:
            total += self.progress * self.steps_closer(state, events, agent_id)
        return total

    def steps_closer(self, state, events: list[Event], agent_id: str) -> float:
        """How many steps nearer the goal this step left the agent: from where its MOVED event
        says it came from to where it ended up (after any trap). 0 when it didn't move."""
        moved = next((e for e in events if e.agent_id == agent_id and e.kind is EventKind.MOVED), None)
        if moved is None or "from" not in moved.payload:
            return 0.0
        before = self.potential.get(tuple(moved.payload["from"]))
        after = self.potential.get(tuple(dict(state.agents)[agent_id]))
        if before is None or after is None:
            return 0.0
        return float(before - after)
