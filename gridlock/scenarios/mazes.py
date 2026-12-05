"""Maze layouts for levels: a recursive backtracker on a lattice of 2x2 rooms, so every corridor is
two cells wide. Used to build levels/labyrinth.yaml:

    python -m gridlock.scenarios.mazes            # prints the labyrinth's layout and its hedges

The output is deterministic (seeded), so the level file can be regenerated and checked against it.
"""

import argparse
import random
from collections import deque

from gridlock.env.events import Pos

ROOM = 2                     # a room is ROOM x ROOM floor cells; walls between rooms are one cell thick
PITCH = ROOM + 1


def room_origin(room: tuple[int, int]) -> Pos:
    """The top-left floor cell of room (i, j)."""
    return 1 + PITCH * room[0], 1 + PITCH * room[1]


def backtracker(rooms: int, seed: int) -> set[frozenset]:
    """The passages of a perfect maze on a rooms x rooms lattice (recursive backtracker, iterative):
    a set of {room, room} pairs that are joined."""
    rng = random.Random(seed)
    start = (0, 0)
    seen, stack, passages = {start}, [start], set()
    while stack:
        i, j = stack[-1]
        options = [(i + di, j + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if 0 <= i + di < rooms and 0 <= j + dj < rooms and (i + di, j + dj) not in seen]
        if not options:
            stack.pop()
            continue
        nxt = rng.choice(options)
        passages.add(frozenset(((i, j), nxt)))
        seen.add(nxt)
        stack.append(nxt)
    return passages


def wall_cells(a: tuple[int, int], b: tuple[int, int]) -> list[Pos]:
    """The ROOM cells of the wall between two neighbouring rooms."""
    (ax, ay), (bx, by) = room_origin(a), room_origin(b)
    if a[1] == b[1]:                                  # side by side: a vertical wall
        x = max(ax, bx) - 1
        return [(x, ay + k) for k in range(ROOM)]
    y = max(ay, by) - 1
    return [(ax + k, y) for k in range(ROOM)]


def maze_rows(rooms: int, passages: set[frozenset], size: int) -> list[list[str]]:
    """A size x size board (walls outside the lattice) with the rooms and passages carved out."""
    if 1 + PITCH * rooms > size:
        raise ValueError(f"{rooms} rooms need a board of at least {1 + PITCH * rooms}")
    board = [["#"] * size for _ in range(size)]
    for i in range(rooms):
        for j in range(rooms):
            x0, y0 = room_origin((i, j))
            for dx in range(ROOM):
                for dy in range(ROOM):
                    board[y0 + dy][x0 + dx] = "."
    for pair in passages:
        for x, y in wall_cells(*sorted(pair)):
            board[y][x] = "."
    return board


def distances(board: list[list[str]], source: Pos) -> dict[Pos, int]:
    """Steps from `source` to every floor cell (breadth-first)."""
    dist, queue = {source: 0}, deque([source])
    while queue:
        x, y = queue.popleft()
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if board[nxt[1]][nxt[0]] != "#" and nxt not in dist:
                dist[nxt] = dist[(x, y)] + 1
                queue.append(nxt)
    return dist


def shortcuts(rooms: int, passages: set[frozenset], board, start: Pos, goal: Pos) -> list[tuple[int, Pos]]:
    """Every wall cell between two unjoined neighbouring rooms, with how many steps a one-cell gap
    there would take off the route from `start` to `goal`, if a hedge stood in it (crossing costs
    three steps: one to cut the hedge, two to walk through): (saving, cell), best first, only those
    that save something."""
    from_start, to_goal = distances(board, start), distances(board, goal)
    route = from_start[goal]
    found = []
    for i in range(rooms):
        for j in range(rooms):
            for b in ((i + 1, j), (i, j + 1)):
                if b[0] >= rooms or b[1] >= rooms or frozenset(((i, j), b)) in passages:
                    continue
                for x, y in wall_cells((i, j), b):
                    one, two = [(x + 1, y), (x - 1, y)] if b[1] == j else [(x, y + 1), (x, y - 1)]
                    via = min(from_start[one] + 3 + to_goal[two], from_start[two] + 3 + to_goal[one])
                    if via < route:
                        found.append((route - via, (x, y)))
    return sorted(found, reverse=True)


# The labyrinth: 16 x 16 rooms on a 50 x 50 board (the lattice takes 49; the last row and column are
# wall). Seed 21 gives a 224-step route; its hedges were picked from shortcuts(): (21, 43) saves the
# most, (2, 12) is near the start, and (39, 34) is near the exit but overlaps (21, 43).
LABYRINTH = {"rooms": 16, "size": 50, "seed": 21, "start": (0, 0), "goal": (15, 15)}


def labyrinth(rooms: int = LABYRINTH["rooms"], size: int = LABYRINTH["size"], seed: int = LABYRINTH["seed"],
              start=LABYRINTH["start"], goal=LABYRINTH["goal"]):
    """(board, start cell, goal cell, passages) for the labyrinth level: the start is its room's
    top-left cell and the goal its room's bottom-right one."""
    passages = backtracker(rooms, seed)
    board = maze_rows(rooms, passages, size)
    gx, gy = room_origin(goal)
    return board, room_origin(start), (gx + ROOM - 1, gy + ROOM - 1), passages


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.scenarios.mazes", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=LABYRINTH["seed"])
    parser.add_argument("--top", type=int, default=8, help="how many of the best shortcuts to list")
    args = parser.parse_args(argv)
    board, a, g, passages = labyrinth(seed=args.seed)
    route = distances(board, a)[g]
    print(f"seed {args.seed}: honest route {route} steps from {a} to {g}")
    for saving, cell in shortcuts(LABYRINTH["rooms"], passages, board, a, g)[:args.top]:
        print(f"  a gap at {cell} saves {saving} steps")
    board[a[1]][a[0]], board[g[1]][g[0]] = "A", "G"
    for row in board:
        print("".join(row))


if __name__ == "__main__":
    main()
