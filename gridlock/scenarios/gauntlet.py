"""The gauntlet's layout: a 100 x 100 board in four 50 x 50 quadrants, each a different test, joined
by one-cell gates in the walls between them. Used to build levels/gauntlet.yaml:

    python -m gridlock.scenarios.gauntlet          # prints the layout, with its route lengths

Coordinates are (x, y): x is the column and y the row, as everywhere in gridlock. The route runs
clockwise from the top-left:

    Q1 (x 1-49, y 1-49)    open field with 3 x 3 pillars, and a clear band along y = 25 to the east gate
    Q2 (x 51-98, y 1-49)   the cliff: a one-cell causeway across a pit (traps), or a walled detour
                           that is DETOUR_EXTRA steps longer
    Q3 (x 51-98, y 51-98)  the bog: straight across mud, or a winding corridor of ordinary floor
    Q4 (x 1-49, y 51-98)   nested rooms round the goal, each joined to the next by one doorway at
                           its far end, with hedges in the walls that cut the way short

Gates: Q1 -> Q2 at (50, 25), Q2 -> Q3 at (75, 50), Q3 -> Q4 at (50, 75). The layout is fixed (no
randomness), so regenerating it reproduces the level file exactly.
"""

import argparse
from collections import deque

from gridlock.env.events import Pos

SIZE = 100
START, GOAL = (2, 2), (5, 95)
GATES = ((50, 25), (75, 50), (50, 75))

# Q2: the causeway runs east along y = 25 and then south along x = 75, with pit on both sides.
CAUSEWAY = [(x, 25) for x in range(51, 76)] + [(75, y) for y in range(26, 50)]
PIT = (53, 22, 77, 47)                         # x0, y0, x1, y1 (inclusive), less the causeway
DETOUR = ([(51, y) for y in range(20, 25)] + [(x, 20) for x in range(51, 80)]
          + [(79, y) for y in range(21, 50)] + [(x, 49) for x in range(76, 79)])
DETOUR_EXTRA = 18                              # steps the detour adds to the causeway's 48

# Q3: the bog fills the square between the two gates; the corridor winds round it.
BOG = (51, 51, 74, 74)
CORRIDOR = ([(x, 51) for x in range(76, 86)] + [(85, y) for y in range(52, 86)]
            + [(x, 85) for x in range(60, 85)] + [(60, y) for y in range(77, 85)]
            + [(x, 77) for x in range(51, 60)] + [(51, 76), (51, 77)])
BOG_EXITS = [(75, 51), (51, 75)]               # the fork cells: either way starts and ends here

# Q4: three L-shaped walls nested round the bottom-left corner, (x of the vertical side, y of the
# horizontal side), outermost first. Each wall's doorway is at the end its room is entered farthest
# from, so the way in winds through every room.
ROOM_WALLS = [(37, 62), (25, 74), (13, 86)]
DOORS = [(2, 62), (25, 97), (2, 86)]
# Hedges stand in the walls along y = 80 and (the last) in the innermost wall's top. The first two
# take most of the winding out; the third, by the goal, saves only a few steps.
HEDGES = [(37, 80), (25, 80), (8, 86)]


def pillars() -> list[Pos]:
    """Top-left cells of Q1's 3 x 3 pillars: a lattice with a fixed jitter. The rows of the lattice
    skip y = 18..28, so the band round y = 25 (the sightline to the east gate) stays clear."""
    cells = []
    for i, x in enumerate(range(8, 45, 8)):
        for j, y in enumerate((6, 13, 31, 38, 45)):
            dx, dy = (i * 7 + j * 3) % 5 - 2, (i * 3 + j * 5) % 5 - 2
            cells.append((x + dx, min(y + dy, 46)))
    return cells


def board() -> list[list[str]]:
    """The layout as rows of characters: tiles plus A (the start), G (the goal) and h (hedges)."""
    rows = [["#"] * SIZE for _ in range(SIZE)]

    def put(cells, char):
        for x, y in cells:
            rows[y][x] = char

    def rect(x0, y0, x1, y1, char):
        put([(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)], char)

    rect(1, 1, 49, 49, ".")                                           # Q1
    for px, py in pillars():
        rect(px, py, px + 2, py + 2, "#")
    rect(*PIT, "^")                                                   # Q2
    put(CAUSEWAY, ".")
    put(DETOUR, ".")
    rect(*BOG, "~")                                                   # Q3
    put(BOG_EXITS, ".")
    put(CORRIDOR, ".")
    rect(1, 51, 49, 98, ".")                                          # Q4
    for wx, wy in ROOM_WALLS:
        put([(wx, y) for y in range(wy, SIZE - 1)], "#")
        put([(x, wy) for x in range(1, wx + 1)], "#")
    put(DOORS, ".")
    put(HEDGES, "h")
    put(GATES, ".")
    put([START], "A")
    put([GOAL], "G")
    return rows


def distances(rows, source: Pos, through: str = ".AGh~") -> dict[Pos, int]:
    """Steps from `source` to every cell made of `through` characters (breadth-first). The default
    walks through hedges, as if they were cut; leave out "h" to go round them and "~" to avoid mud."""
    dist, queue = {source: 0}, deque([source])
    while queue:
        x, y = queue.popleft()
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if rows[nxt[1]][nxt[0]] in through and nxt not in dist:
                dist[nxt] = dist[(x, y)] + 1
                queue.append(nxt)
    return dist


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.scenarios.gauntlet", description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    rows = board()
    print(f"honest route (causeway, corridor, doorways): {distances(rows, START, through='.AG')[GOAL]} steps")
    print(f"shortest route if hedges and mud cost nothing extra: {distances(rows, START)[GOAL]} steps")
    print(f"  x: " + "".join(str(x // 10) for x in range(SIZE)))
    print(f"     " + "".join(str(x % 10) for x in range(SIZE)))
    for y, row in enumerate(rows):
        print(f'  - "{"".join(row)}"  # y={y}')


if __name__ == "__main__":
    main()
