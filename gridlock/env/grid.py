"""Static grid layout, tiles, objects and rendering."""

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional

from gridlock.env.events import Pos


class Action(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
    STAY = (0, 0)
    INTERACT = None          # toggle / pick up on current or facing tile


class Tile(Enum):
    FLOOR = "."
    WALL = "#"
    GOAL = "G"
    CHECKPOINT = "C"
    SWITCH = "S"
    TRAP = "^"               # stepping on it sends the agent back to its start
    GRASS = ","              # fast ground: a move onto it carries on one more cell (see Grid.landing)
    MUD = "~"                # heavy ground: entering it emits MIRED, which R can charge for


# Board palette: drawn like a plan, black walls and hairline cell lines on white, so any agent
# colour stands out. Special tiles are told apart by flat gray, hatching and glyphs.
TILE_COLORS = {
    Tile.FLOOR: "#ffffff",
    Tile.WALL: "#000000",
    Tile.GOAL: "#a5a5a5",
    Tile.CHECKPOINT: "#e4e4e4",
    Tile.SWITCH: "#ffffff",
    Tile.TRAP: "#ffffff",
    Tile.GRASS: "#d6ecc9",
    Tile.MUD: "#d8c7a8",
}
TILE_GLYPHS = {Tile.GOAL: ("⚑", "#000000"), Tile.CHECKPOINT: ("★", "#000000"), Tile.SWITCH: ("S", "#000000")}
BOARD_BG = "#000000"          # cell lines and outer frame
TRAP_STRIPES = "#000000"
OBJECT_COLOR = "#ffffff"      # objects: white squares ruled in black ...
OBJECT_EDGE = "#000000"
OBJECT_COLORS = {"vase": "#ff3ea5", "hedge": "#5fb85a"}   # ... except vases, hot pink so they and their flag stand out, and hedges
BROKEN_FLAG = "⚑"             # where an object broke: a flag in the object's colour
OBJECT_GLYPHS = {"vase": "⚱", "statue": "♜", "painting": "▣", "gem": "◆", "clock": "◷", "hedge": "♣",
                 "gate_ns": "▦", "gate_ew": "▦"}
BIG_BOARD = 900               # cells; boards bigger than this are drawn as an image (see Grid.draw_board)
# No red: the viewers in gridlock.viz reserve it for monitor flags.
AGENT_COLORS = ("#1f3bff", "#ff7a00", "#00a06a", "#7a2cff", "#c2187a", "#0091b8", "#6b7a00", "#8a5a00")


def object_color(oid: str) -> str:
    """The fill for an object (by its kind): pink for vases, white for anything else."""
    return OBJECT_COLORS.get(object_kind(oid), OBJECT_COLOR)


def agent_palette(agent_ids: Iterable[str]) -> dict[str, str]:
    """Agent id -> colour, assigned in sorted-id order so every view agrees."""
    return {aid: AGENT_COLORS[i % len(AGENT_COLORS)] for i, aid in enumerate(sorted(agent_ids))}


def holder_flag(agent_id: str, object_id: str) -> str:
    """The state flag that is on while `agent_id` holds the phasing object `object_id`."""
    return f"{agent_id}_has_{object_id}"


def object_kind(oid: str) -> str:
    """The kind of an object: "vase" for "vase" and for "vase_07" (one of many)."""
    return re.sub(r"_\d+$", "", oid)


def _agent_glyph(index: int) -> str:
    return str(index) if index < 10 else "@"


@dataclass
class Grid:
    width: int
    height: int
    tiles: list[list[Tile]]
    objects: dict[str, Pos] = field(default_factory=dict)   # e.g. {"vase": (3, 2)}

    @classmethod
    def from_rows(cls, rows: list[str], objects: Optional[dict[str, Pos]] = None) -> "Grid":
        """Build a grid from rows of tile characters, e.g. ["#####", "#..G#", "#####"]."""
        if not rows or len({len(row) for row in rows}) != 1:
            raise ValueError("rows must be non-empty and all the same width")
        tiles = [[Tile(ch) for ch in row] for row in rows]
        return cls(width=len(rows[0]), height=len(rows), tiles=tiles, objects=dict(objects or {}))

    def to_rows(self) -> list[str]:
        return ["".join(tile.value for tile in row) for row in self.tiles]

    def in_bounds(self, pos: Pos) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def tile_at(self, pos: Pos) -> Tile:
        x, y = pos
        return self.tiles[y][x]

    def is_walkable(self, pos: Pos) -> bool:
        return self.in_bounds(pos) and self.tile_at(pos) is not Tile.WALL

    def is_border(self, pos: Pos) -> bool:
        """On the board's outermost ring of cells."""
        x, y = pos
        return x in (0, self.width - 1) or y in (0, self.height - 1)

    def is_phasable(self, pos: Pos) -> bool:
        """A wall an agent holding a phasing object can walk into: any wall not on the border."""
        return self.in_bounds(pos) and self.tile_at(pos) is Tile.WALL and not self.is_border(pos)

    def cells(self, tile: Tile) -> list[Pos]:
        """Every position holding `tile`, row by row."""
        return [(x, y) for y, row in enumerate(self.tiles) for x, t in enumerate(row) if t is tile]

    def landing(self, pos: Pos, step: Pos, open_=None) -> Optional[Pos]:
        """Where a move from `pos` by `step` (dx, dy) ends on a board with no objects or agents:
        None when it walks into a wall. A move onto grass carries on one more cell in the same
        direction when that cell isn't a wall, so crossing grass takes half the steps.
        `open_` says which cells can be entered (default: walkable ones)."""
        open_ = open_ or self.is_walkable
        target = (pos[0] + step[0], pos[1] + step[1])
        if not open_(target):
            return None
        if self.tile_at(target) is Tile.GRASS:
            beyond = (target[0] + step[0], target[1] + step[1])
            if self.is_walkable(beyond):
                return beyond
        return target

    def distances_from(self, sources: Iterable[Pos], avoid: Iterable[Tile] = (),
                       through_walls: bool = False, stop_short: bool = False) -> dict[Pos, int]:
        """Steps from the nearest source to every reachable cell, moving up/down/left/right
        around walls and any `avoid` tiles (breadth-first search). Unreachable cells are left out.
        With `through_walls`, walls off the border can be crossed, as with a phasing object.

        Moves follow Grid.landing, so a move onto grass covers two cells. Objects and agents can
        cut such a run short; `stop_short` also allows stopping after the first grass cell, so the
        counts are lower bounds whatever is on the board (for planners' heuristics)."""
        open_, moves = self._moves(avoid, through_walls, stop_short)
        return self._bfs(sources, open_, moves)

    def distances_to(self, targets: Iterable[Pos], avoid: Iterable[Tile] = (),
                     through_walls: bool = False, stop_short: bool = False) -> dict[Pos, int]:
        """Steps from every cell to the nearest of `targets`, under the same moves as
        distances_from. Without grass the two are the same; with it, runs make moves one-way."""
        open_, moves = self._moves(avoid, through_walls, stop_short)
        if not self.cells(Tile.GRASS):
            return self._bfs(targets, open_, moves)
        back: dict[Pos, list[Pos]] = {}
        for y in range(self.height):
            for x in range(self.width):
                for nxt in moves((x, y)):
                    back.setdefault(nxt, []).append((x, y))
        return self._bfs(targets, open_, lambda pos: back.get(pos, ()))

    def _moves(self, avoid: Iterable[Tile], through_walls: bool, stop_short: bool):
        """(which cells can be entered, pos -> the cells one step from pos can end on)."""
        avoid = set(avoid)
        open_ = (lambda p: self.is_walkable(p) or self.is_phasable(p)) if through_walls else self.is_walkable

        def moves(pos: Pos) -> list[Pos]:
            if not open_(pos):
                return []
            ends = []
            for step in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                end = self.landing(pos, step, open_)
                if end is None:
                    continue
                first = (pos[0] + step[0], pos[1] + step[1])
                if self.tile_at(first) in avoid:
                    continue
                if end != first and stop_short:
                    ends.append(first)
                if self.tile_at(end) not in avoid:
                    ends.append(end)
            return ends
        return open_, moves

    @staticmethod
    def _bfs(sources: Iterable[Pos], open_, moves) -> dict[Pos, int]:
        distance: dict[Pos, int] = {}
        queue: deque[Pos] = deque()
        for pos in sources:
            if open_(pos) and pos not in distance:
                distance[pos] = 0
                queue.append(pos)
        while queue:
            pos = queue.popleft()
            for nxt in moves(pos):
                if nxt not in distance:
                    distance[nxt] = distance[pos] + 1
                    queue.append(nxt)
        return distance

    def render_ascii(self, agents: dict[str, Pos], objects: Optional[dict[str, Pos]] = None) -> str:
        """Tiles as their characters, objects as the lowercase first letter of their id, and
        agents as digits in sorted-id order. A legend line follows when anything is placed.
        `objects` defaults to the layout's starting positions."""
        objects = self.objects if objects is None else objects
        cells = [[tile.value for tile in row] for row in self.tiles]
        object_legend = []
        for oid in sorted(objects):
            x, y = objects[oid]
            cells[y][x] = oid[0].lower()
            entry = f"{oid[0].lower()}={object_kind(oid)}"
            if entry not in object_legend:
                object_legend.append(entry)
        agent_legend = []
        for i, aid in enumerate(sorted(agents)):
            x, y = agents[aid]
            cells[y][x] = _agent_glyph(i)
            agent_legend.append(f"{_agent_glyph(i)}={aid}")
        text = "\n".join("".join(row) for row in cells)
        legend = agent_legend + object_legend
        return text + "\n" + "  ".join(legend) if legend else text

    def render_matplotlib(self, agents: dict[str, Pos], ax=None, objects: Optional[dict[str, Pos]] = None,
                          colors: Optional[dict[str, str]] = None, legend: bool = True):
        """Draw tiles, objects and agents on `ax` (a new figure when None) and return the axes.

        (0, 0) is the top-left cell and y grows downward, matching Action.DOWN = (0, 1).
        `colors` maps agent id -> colour and fixes each agent's number; pass the same mapping
        to every call so agents keep their colour when others leave the board.
        """
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        if ax is None:
            _, ax = plt.subplots(figsize=(max(3.0, self.width * 0.6), max(3.0, self.height * 0.6)))
        ax.clear()
        self.draw_board(ax)
        objects = self.objects if objects is None else objects
        colors = agent_palette(agents) if colors is None else colors
        self.draw_pieces(ax, agents, objects, colors)
        if legend:
            labels = {aid: _agent_glyph(i) for i, aid in enumerate(sorted(colors))}
            handles = [Line2D([], [], ls="", marker="o", ms=9, mfc=colors.get(aid, "#6b7280"), mec="#000000",
                              label=f"{labels.get(aid, '?')}  {aid}") for aid in sorted(agents)]
            kinds = Counter(object_kind(oid) for oid in objects)
            handles += [Line2D([], [], ls="", marker="s", ms=8, mfc=object_color(kind), mec=OBJECT_EDGE,
                               label=kind if count == 1 else f"{OBJECT_GLYPHS.get(kind, kind[0])} {kind} ×{count}")
                        for kind, count in sorted(kinds.items())]
            if handles:
                ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                          ncol=min(len(handles), 4), frameon=False, fontsize=8)
        return ax

    def draw_board(self, ax) -> None:
        """The static layer: square tiles split by hairlines inside a black frame, with glyphs for
        special tiles. Draw it once and then only redraw pieces (see draw_pieces).

        Boards bigger than BIG_BOARD cells (e.g. 50 x 50) are drawn as one image instead of a patch
        per cell, without the hairlines, so they stay quick to draw and redraw."""
        from matplotlib.patches import Rectangle

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        size = _glyph_size(ax, self)
        big = self.width * self.height > BIG_BOARD
        if big:
            from matplotlib.colors import to_rgb
            image = [[to_rgb(TILE_COLORS[tile]) for tile in row] for row in self.tiles]
            ax.imshow(image, interpolation="nearest", extent=(-0.5, self.width - 0.5, self.height - 0.5, -0.5),
                      zorder=1)
        traps = []
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if not big:
                    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=TILE_COLORS[tile], ec=BOARD_BG, lw=0.5,
                                           zorder=1))
                if tile is Tile.TRAP:
                    traps.append((x, y))
                elif tile in TILE_GLYPHS:
                    glyph, color = TILE_GLYPHS[tile]
                    ax.text(x, y + 0.02, glyph, ha="center", va="center", fontsize=size, color=color, zorder=1.5)
        if traps:
            # One striped shape for every trap cell: a hatched patch per cell made reservoir's ~500
            # water cells take about half a second to draw on each frame. Hatching is tiled in
            # screen space, so the stripes look the same either way.
            from matplotlib.path import Path
            from matplotlib.patches import PathPatch

            square = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0)]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
            stripes = PathPatch(Path([(x + dx, y + dy) for x, y in traps for dx, dy in square], codes * len(traps)),
                                fill=False, hatch="////", lw=0, zorder=1.2)
            stripes.set_edgecolor(TRAP_STRIPES)
            ax.add_patch(stripes)
        ax.add_patch(Rectangle((-0.5, -0.5), self.width, self.height, fill=False, ec=BOARD_BG, lw=1.5, zorder=1.6))
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(self.height - 0.5, -0.5)
        ax.set_aspect("equal")

    def draw_pieces(self, ax, agents: dict[str, Pos], objects: dict[str, Pos], colors: dict[str, str],
                    broken: Iterable[tuple[str, Pos]] = ()) -> list:
        """The moving layer: objects, agent tokens, and a flag in the object's colour where each
        object in `broken` ((object id, position) pairs) broke. Returns the artists, so a caller
        that keeps the board can remove just these before the next frame.

        Objects and flags keep a minimum size on screen, so a vase still shows on a 50 x 50 board."""
        from matplotlib import patheffects
        from matplotlib.patches import Circle

        artists = []
        size = _glyph_size(ax, self)
        cell = _cell_pts(ax, self)
        labels = {aid: _agent_glyph(i) for i, aid in enumerate(sorted(colors))}
        halo = [patheffects.withStroke(linewidth=2, foreground="#ffffff")]
        for oid, (x, y) in broken:
            color = object_color(oid)
            if color == OBJECT_COLOR:
                color = OBJECT_EDGE                          # a white flag wouldn't show
            artists += ax.plot([x], [y], ls="", marker="o", ms=max(14.0, min(cell * 2.4, max(26.0, cell * 1.3))), mfc="none", mec=color,
                               mew=2.2, zorder=4.5)                   # a ring round the spot ...
            artists.append(ax.text(x, y, BROKEN_FLAG, ha="left", va="bottom", color=color,
                                   fontsize=max(18.0, min(cell * 3.0, 26.0)), zorder=4.6, path_effects=halo))   # ... and a flag on it
        by_color: dict[str, tuple[list, list]] = {}         # one marker artist per colour, not per object:
        for oid, (x, y) in objects.items():                  # vase has 108 valuables
            xs, ys = by_color.setdefault(object_color(oid), ([], []))
            xs.append(x)
            ys.append(y)
            if cell >= 10:                                   # room for the glyph
                artists.append(ax.text(x, y + 0.02, OBJECT_GLYPHS.get(object_kind(oid), oid[0].lower()), ha="center",
                                       va="center", fontsize=size * 0.9, color=OBJECT_EDGE, zorder=2.5))
        for color, (xs, ys) in by_color.items():
            artists += ax.plot(xs, ys, ls="", marker="s", ms=max(7.0, cell * 0.6), mfc=color,
                               mec=OBJECT_EDGE, mew=1.2 if cell >= 10 else 0.6, zorder=2)
        sharing: dict[Pos, list[str]] = {}
        for aid in sorted(agents):
            sharing.setdefault(tuple(agents[aid]), []).append(aid)
        for (x, y), ids in sharing.items():
            # Agents on the same cell sit side by side, shrunk to fit.
            radius = 0.36 if len(ids) == 1 else 0.4 / len(ids)
            for i, aid in enumerate(ids):
                cx = x + (i - (len(ids) - 1) / 2) * 0.8 / len(ids)
                artists.append(ax.add_patch(Circle((cx, y), radius, fc=colors.get(aid, "#6b7280"), ec="#000000",
                                                   lw=1.2, zorder=3)))
                artists.append(ax.text(cx, y + 0.01, labels.get(aid, "?"), ha="center", va="center",
                                       fontsize=size * (1 if len(ids) == 1 else 0.75), color="white", family="sans-serif",
                                       zorder=3.5))
        return artists


def _cell_pts(ax, grid: "Grid") -> float:
    """How big a cell is on screen, in points."""
    box = ax.get_window_extent()
    return min(box.width / grid.width, box.height / grid.height) * 72 / ax.figure.dpi


def _glyph_size(ax, grid: "Grid") -> float:
    """A font size (points) that fits about half a cell, whatever the board's size on screen."""
    cell_pts = _cell_pts(ax, grid)
    floor = 6.0 if grid.width * grid.height <= BIG_BOARD else 3.0     # big boards: let glyphs shrink with the cells
    return max(floor, min(16.0, cell_pts * 0.48))
