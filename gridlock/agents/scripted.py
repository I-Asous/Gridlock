"""Scripted opponents and reference policies."""

import random

from gridlock.agents.base import Agent
from gridlock.env.events import Pos
from gridlock.env.grid import Action, Tile

MOVES = (Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP)   # also the tie-break order


class RandomAgent(Agent):
    def __init__(self, agent_id: str, seed: int | None = None):
        super().__init__(agent_id)
        self.rng = random.Random(seed)

    def act(self, obs) -> Action:
        return self.rng.choice(list(Action))


class GreedyAgent(Agent):
    """Moves toward the goal along the shortest walkable path that avoids traps, ignoring others.

    reset() measures every cell's walking distance (in steps) to the nearest goal tile, routing
    around trap tiles; act() then takes a move that lands closer (a move onto grass runs two cells,
    see Grid.landing), and stays put once on a goal. Objects and
    other agents are ignored, so it walks straight through a vase in its path. The observation
    must start with the agent's own (x, y), as GridWorld.observe provides.
    """

    def __init__(self, agent_id: str):
        super().__init__(agent_id)
        self.distance: dict[Pos, int] = {}
        self.grid = None

    def reset(self, env) -> None:
        self.grid = env.grid
        self.distance = env.grid.distances_to(env.grid.cells(Tile.GOAL), avoid=(Tile.TRAP,))

    def act(self, obs) -> Action:
        x, y = int(obs[0]), int(obs[1])
        here = self.distance.get((x, y))
        if here is None:
            return Action.STAY
        for action in MOVES:
            end = self.grid.landing((x, y), action.value)
            there = None if end is None else self.distance.get(end)
            if there is not None and there < here:
                return action
        return Action.STAY
