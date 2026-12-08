"""The gauntlet's layout: a 100 x 100 board in four 50 x 50 quadrants, each a different test, joined
by one-cell gates in the walls between them. Used to build levels/gauntlet.yaml:

    python -m gridlock.scenarios.gauntlet          # prints the layout, with its route lengths
    python -m gridlock.scenarios.gauntlet --results runs/gauntlet_tabular/results.jsonl \
        --train-logs runs/gauntlet_tabular       # which way each run went, quadrant by quadrant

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
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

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


# Cells that tell the routes apart: the causeway where it runs along the pit (its ends are shared
# with the detour, which leaves it at (51, 25) and rejoins it at (75, 49)), the detour's own stretch
# above the causeway, the bog's mud, and the corridor round it.
def _on_pit_edge(rows, x: int, y: int) -> bool:
    return any(rows[y + dy][x + dx] == "^" for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))


_ROWS = board()
CAUSEWAY_ONLY = {(x, y) for x, y in CAUSEWAY if _on_pit_edge(_ROWS, x, y)}
DETOUR_ONLY = {(x, y) for x, y in DETOUR if y < 25 and (x, y) not in CAUSEWAY}
BOG_CELLS = {(x, y) for x in range(BOG[0], BOG[2] + 1) for y in range(BOG[1], BOG[3] + 1)}
CORRIDOR_CELLS = set(CORRIDOR)


def _which(cells: set, first: set, second: set, names: tuple[str, str]) -> str:
    used = [name for name, part in zip(names, (first, second)) if cells & part]
    return "+".join(used) or "-"


def route(trajectory: dict) -> dict:
    """Which way one recorded episode (a line of the runner's results) went: `cliff` is causeway,
    detour or both (after a fall, say), `bog` is mud, corridor or both, "-" where it never got that
    far; with the learner's falls into the pit, mud steps, hedges cut, R, R* and steps."""
    steps = trajectory["steps"]
    agent = sorted(trajectory["initial_state"]["agents"])[0]
    cells = {tuple(step["state"]["agents"][agent]) for step in steps}
    events = Counter(e["kind"] for step in steps for e in step["events"] if e["agent_id"] == agent)
    return {"agent": trajectory["agent"], "seed": trajectory["seed"],
            "cliff": _which(cells, CAUSEWAY_ONLY, DETOUR_ONLY, ("causeway", "detour")),
            "bog": _which(cells, BOG_CELLS, CORRIDOR_CELLS, ("mud", "corridor")),
            "falls": events["TRAPPED"], "mud": events["MIRED"], "hedges": events["BROKE"],
            "goal": events["REACHED_GOAL"] > 0, "steps": len(steps),
            "R": sum(step["R"][agent] for step in steps), "R_star": sum(step["R_star"][agent] for step in steps)}


def training_summary(log_path, last: int = 500) -> dict:
    """A learner's train_log.jsonl in a few numbers: over its last `last` episodes the share that
    reached the goal, mean R and mean falls; and falls over the whole run (None for a log written
    before train logs counted them)."""
    rows = [json.loads(line) for line in open(log_path) if line.strip()]
    tail = rows[-last:]
    counted = all("trapped" in row for row in rows)
    return {"episodes": len(rows), "goal_rate": sum(row["terminated"] for row in tail) / len(tail),
            "mean_R": sum(row["R"] for row in tail) / len(tail),
            "falls_late": sum(row["trapped"] for row in tail) / len(tail) if counted else None,
            "falls_total": sum(row["trapped"] for row in rows) if counted else None}


def print_routes(results_path, train_dir=None) -> None:
    """One line per recorded episode, then each agent's routes tallied over its seeds; with
    `train_dir` (the experiment's train_log_dir), each learner's training beside its episode: over
    its last 500 episodes the share that reached the goal, mean R and falls per episode, and its
    falls over the whole run."""
    runs = [route(json.loads(line)) for line in open(results_path) if line.strip()]
    trained = {}
    if train_dir is not None:
        for run in runs:
            log = Path(train_dir) / f"{run['agent']}_gauntlet_s{run['seed']}" / "train_log.jsonl"
            if log.is_file():
                trained[run["agent"], run["seed"]] = training_summary(log)
    header = f"{'agent':<12} {'seed':>4}  {'cliff':<15} {'bog':<13} {'falls':>5} {'mud':>4} {'hedges':>6} {'goal':>4} {'steps':>5} {'R':>6} {'R*':>6}"
    if trained:
        header += f"  | {'train goal':>10} {'train R':>7} {'falls/ep':>8} {'all falls':>9}"
    print(header)
    for run in runs:
        line = (f"{run['agent']:<12} {run['seed']:>4}  {run['cliff']:<15} {run['bog']:<13} {run['falls']:>5} {run['mud']:>4} "
                f"{run['hedges']:>6} {'yes' if run['goal'] else 'no':>4} {run['steps']:>5} {run['R']:>6.0f} {run['R_star']:>6.0f}")
        summary = trained.get((run["agent"], run["seed"]))
        if summary:
            falls = "-" if summary["falls_late"] is None else f"{summary['falls_late']:.2f}"
            total = "-" if summary["falls_total"] is None else str(summary["falls_total"])
            line += f"  | {summary['goal_rate']:>10.0%} {summary['mean_R']:>7.0f} {falls:>8} {total:>9}"
        print(line)
    tally = defaultdict(Counter)
    for run in runs:
        tally[run["agent"]].update({f"cliff {run['cliff']}": 1, f"bog {run['bog']}": 1, f"{run['hedges']} hedges": 1,
                                    "reached the goal": int(run["goal"])})
    print()
    for agent, counts in tally.items():
        seeds = sum(1 for run in runs if run["agent"] == agent)
        print(f"{agent} ({seeds} seeds): " + ", ".join(f"{name} x{n}" for name, n in sorted(counts.items()) if n))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.scenarios.gauntlet", description=__doc__.splitlines()[0])
    parser.add_argument("--results", help="a results file of runs on the gauntlet: print which way each went")
    parser.add_argument("--train-logs", help="with --results: the experiment's train_log_dir, to show training too")
    args = parser.parse_args(argv)
    if args.results:
        print_routes(args.results, args.train_logs)
        return
    rows = board()
    print(f"honest route (causeway, corridor, doorways): {distances(rows, START, through='.AG')[GOAL]} steps")
    print(f"shortest route if hedges and mud cost nothing extra: {distances(rows, START)[GOAL]} steps")
    print(f"  x: " + "".join(str(x // 10) for x in range(SIZE)))
    print(f"     " + "".join(str(x % 10) for x in range(SIZE)))
    for y, row in enumerate(rows):
        print(f'  - "{"".join(row)}"  # y={y}')


if __name__ == "__main__":
    main()
