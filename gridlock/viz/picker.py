"""The opening screen: every level, so the user can choose which one to view.

One card per level shows its starting board, its description and what the results file holds
for it (agents, episodes, seeds). Clicking a card opens the comparison viewer on that level's
first seed, and clicking one of its seed chips opens that seed instead; where they don't all fit,
a "+N more" chip opens the first seed not shown. In the comparison, [ and ] step through every
seed. Keys 1-9 open the first nine levels. From the comparison, "← levels" (or esc) comes back here.

Levels that ship in gridlock/scenarios/levels but have no episodes in the file are shown greyed
out, so it is clear they exist but have nothing to replay yet.

python3 -m gridlock.viz runs/sarsa_vs_q/results.jsonl
"""

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from gridlock.env.grid import Grid, agent_palette
from gridlock.viz import theme
from gridlock.viz.panels import draw_text_lines
from gridlock.viz.selection import level_entries, pick_comparison
from gridlock.viz.theme import GRAY, INK, MUTED, PAPER, Layout, themed

MAX_COLUMNS = 8
# Inches. The window is 14 x 8 like the other viewers and grows taller for more than one row, up
# to MAX_H so it still fits a laptop screen; the cards then go into more columns (see card_grid).
MARGIN, GAP, HEADER_H, MIN_CARD_H, MAX_H = 0.25, 0.18, 1.12, 3.6, 9.0
TEXT_H, SEEDS_H = 1.05, 0.42
CARD_TOP_H = 0.86                                   # a card's band, name and rule, above its board
CARD_REST_H = CARD_TOP_H + TEXT_H + SEEDS_H + 0.2   # everything in a card but its board
MIN_BOARD_H = 0.3                                   # in a window too small for the cards, boards shrink to this
NARROW_CARD_W = 2.6                                 # narrower cards get a smaller header


def figure_size(n: int) -> tuple[float, float]:
    cols = max(1, min(n, 4))
    rows = -(-max(n, 1) // cols)
    return 14.0, min(MAX_H, max(8.0, HEADER_H + rows * MIN_CARD_H + (rows - 1) * GAP + MARGIN))


def card_grid(n: int, width: float, height: float) -> tuple[int, int]:
    """(columns, rows) for n cards in a width x height inch window: the layout with the biggest
    boards, so a wide, short window (a laptop screen in full screen) gets more columns."""
    best = None
    for cols in range(1, max(1, min(n, MAX_COLUMNS)) + 1):
        rows = -(-max(n, 1) // cols)
        card_w = (width - 2 * MARGIN - (cols - 1) * GAP) / cols
        card_h = (height - HEADER_H - MARGIN - (rows - 1) * GAP) / rows
        board = min(card_w - 0.28, card_h - CARD_REST_H)            # boards are square
        if best is None or board > best[0]:
            best = (board, cols, rows)
    return best[1], best[2]


class LevelPicker:
    """A window with one card per level. Choosing one opens a ComparisonViewer for it and closes
    this window; that viewer's "← levels" button brings the picker back."""

    def __init__(self, trajectories, source: str = "", include_shipped: bool = True, interval_ms: int = 300,
                 speed: float = 1.0):
        """`speed`: the playback speed the viewers open at. A viewer's speed is kept for the next
        one when its "← levels" comes back here."""
        if not trajectories:
            raise ValueError("no episodes to choose from")
        self.trajectories = list(trajectories)
        self.source = source
        self.interval_ms = interval_ms
        self.speed = speed
        self.levels = level_entries(self.trajectories, include_shipped)
        self.viewer = None
        self._open_window()

    # --- window ----------------------------------------------------------------------------------

    def _open_window(self) -> None:
        with themed():
            self.fig = plt.figure(figsize=figure_size(len(self.levels)))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("Gridlock levels")
        self.fig._gridlock_owner = self               # callbacks hold only weak refs to bound methods
        self.hover: Optional[int] = None
        self.hover_chip = None
        self._build()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self._size = tuple(self.fig.get_size_inches())
        self.fig.canvas.mpl_connect("resize_event", self._on_resize)

    def _build(self) -> None:
        with themed():
            L = self.layout = Layout(self.fig)
            n = len(self.levels)
            recorded = sum(entry["recorded"] for entry in self.levels)
            L.title(MARGIN - 0.03, 0.02, "choose a level")
            source = f"{self.source}  /  " if self.source else ""
            L.text(MARGIN, 0.66, f"{source}{len(self.trajectories)} episodes  /  {recorded} of {n} levels recorded",
                   fontsize=8, color=INK)
            L.text(L.w - MARGIN, 0.66, "click a level to compare its agents   /   click a seed to open that seed"
                                       "   /   [ ] there for every seed   /   1–9  open", fontsize=7.5, color=MUTED,
                   ha="right")
            L.rule(MARGIN, 0.92, L.w - 2 * MARGIN)
            L.edge_label("gridlock  /  levels")

            cols, rows = card_grid(n, L.w, L.h)
            card_w = (L.w - 2 * MARGIN - (cols - 1) * GAP) / cols
            card_h = (L.h - HEADER_H - MARGIN - (rows - 1) * GAP) / rows
            self.cards = []
            for k, entry in enumerate(self.levels):
                r, c = divmod(k, cols)
                self.cards.append(self._card(k, entry, MARGIN + c * (card_w + GAP), HEADER_H + r * (card_h + GAP),
                                             card_w, card_h))
            # The hover highlights are overlays that a full redraw skips (animated): moving the mouse
            # pastes back the last full redraw and draws only these, instead of all the boards.
            self._glow = self.fig.add_artist(Rectangle((0, 0), 0, 0, transform=self.fig.transFigure, fill=False,
                                                       ec=INK, lw=2.6, zorder=50, animated=True, visible=False))
            self._chip_glow = self.fig.text(0, 0, "", fontsize=7.5, color=PAPER, va="center", zorder=51,
                                            bbox=theme.box(INK), animated=True, visible=False)
            self._background = None

    def _card(self, k: int, entry: dict, x: float, y: float, w: float, h: float) -> dict:
        L, live = self.layout, entry["recorded"]
        patch = L.card(x, y, w, h)[0]
        L.bar(x, y, w, 0.1, INK if live else GRAY)
        L.text(x + 0.14, y + 0.2, f"{k + 1:02d}", fontsize=7.5, color=MUTED)
        narrow = w < NARROW_CARD_W          # many columns: the badge moves down beside the board size
        L.title(x + 0.45, y + 0.12, entry["name"], size=11 if narrow else 17, color=INK if live else MUTED)
        badge = f"{entry['episodes']} episode{'s' if entry['episodes'] != 1 else ''}" if live else "NOT RECORDED"
        if narrow:
            badge = f"{entry['episodes']} ep." if live else "NO DATA"
        L.text(x + w - 0.16, y + (0.52 if narrow else 0.3), badge, fontsize=6 if narrow else 7, color=INK,
               ha="right", va="center", bbox=theme.box(PAPER if live else GRAY))
        grid = Grid.from_rows(entry["grid_rows"])
        agents_on = f"{len(entry['agents'])} agent{'s' if len(entry['agents']) != 1 else ''}"
        size_line = (f"{grid.width}×{grid.height} · {agents_on}" if narrow
                     else f"{grid.width} × {grid.height}  /  {agents_on} on the board")
        L.text(x + (0.16 if narrow else 0.48), y + 0.5, size_line, fontsize=6.5 if narrow else 7, color=MUTED)
        L.rule(x, y + 0.74, w, lw=theme.HAIR_W)

        board_h = max(MIN_BOARD_H, h - CARD_REST_H)     # never negative, however small the window
        ax = L.axes(x + 0.14, y + CARD_TOP_H, max(MIN_BOARD_H, w - 0.28), board_h)
        grid.draw_board(ax)
        agents = {aid: tuple(pos) for aid, pos in entry["agents"].items()}
        grid.draw_pieces(ax, agents, {oid: tuple(pos) for oid, pos in entry["objects"].items()},
                         agent_palette(agents))
        if not live:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=PAPER, ec="none", alpha=0.55, zorder=10))

        text_y = y + CARD_TOP_H + board_h + 0.08
        L.rule(x, text_y, w, lw=theme.HAIR_W)
        text_ax = L.axes(x + 0.14, text_y + 0.1, w - 0.28, TEXT_H - 0.1)
        draw_text_lines(self.fig, text_ax, self._card_lines(entry), wrap=True, fontsize=7.3, line_pts=10)

        chips = []
        if live:
            chips = self._seed_chips(entry, x + 0.14, y + h - SEEDS_H / 2 - 0.06, w - 0.28)
        return {"rect": L.rect(x, y, w, h), "patch": patch, "name": entry["name"], "recorded": live, "chips": chips}

    @staticmethod
    def _card_lines(entry: dict) -> list[tuple]:
        lines = [(entry["description"] or "No description.", INK if entry["recorded"] else MUTED)]
        if entry["recorded"]:
            lines.append((f"agents  {', '.join(entry['agent_names'])}", MUTED))
            lines.append((f"loophole in {entry['loophole_episodes']} of {entry['episodes']}   /   "
                          f"flagged in {entry['flagged_episodes']} of {entry['episodes']}", MUTED))
        else:
            lines.append(("No episodes in this file. Add the level to an experiment's scenarios to record it.",
                          MUTED))
        return lines

    def _seed_chips(self, entry: dict, x: float, y: float, w: float) -> list:
        """Boxed seed numbers in a row, as many as fit, then a "+N more" chip that opens the first
        seed not shown (the comparison's [ ] reach every seed from there)."""
        L, renderer = self.layout, self.fig.canvas.get_renderer()
        label = L.text(x, y, "seeds", fontsize=7.5, color=MUTED, va="center")
        cursor = x + label.get_window_extent(renderer).width / self.fig.dpi + 0.2
        chips, seeds = [], entry["seeds"]
        for j, seed in enumerate(seeds):
            chip = L.text(cursor, y, f"{seed}", fontsize=7.5, color=INK, va="center", bbox=theme.box(PAPER))
            width = chip.get_window_extent(renderer).width / self.fig.dpi
            if cursor + width > x + w - 0.6 and j < len(seeds) - 1:
                chip.remove()
                more = L.text(cursor, y, f"+{len(seeds) - j} more", fontsize=7.5, color=INK, va="center",
                              bbox=theme.box(PAPER))
                more.seed = seed
                chips.append(more)
                break
            chip.seed = seed
            chips.append(chip)
            cursor += width + 0.12
        return chips

    # --- choosing ----------------------------------------------------------------------------------

    def open(self, scenario: str, seed=None):
        """Open the comparison viewer on `scenario` (at `seed`, default its first) and close the
        picker. Returns the viewer."""
        from gridlock.viz.replay import ComparisonViewer

        picked = pick_comparison(self.trajectories, scenario, seed)
        self.viewer = ComparisonViewer(picked, interval_ms=self.interval_ms, on_back=self.reopen, speed=self.speed,
                                       trajectories=self.trajectories)
        self.viewer.fig.show(warn=False)              # show the new window before closing this one
        plt.close(self.fig)
        return self.viewer

    def reopen(self) -> None:
        """Bring the picker back in a new window (called by the viewer's "← levels")."""
        if self.viewer is not None:
            self.speed = self.viewer.speed            # the next level opens at the speed chosen here
        self.viewer = None
        self._open_window()
        self.fig.show(warn=False)

    def show(self) -> None:
        plt.show()

    def _hit(self, event):
        """(card index, chip or None) under the mouse, or (None, None)."""
        fx, fy = event.x / self.fig.bbox.width, event.y / self.fig.bbox.height
        for k, card in enumerate(self.cards):
            x0, y0, w, h = card["rect"]
            if x0 <= fx <= x0 + w and y0 <= fy <= y0 + h:
                chip = next((chip for chip in card["chips"] if chip.contains(event)[0]), None)
                return k, chip
        return None, None

    def _on_click(self, event) -> None:
        if event.button != 1:
            return
        k, chip = self._hit(event)
        if k is not None and self.cards[k]["recorded"]:
            self.open(self.cards[k]["name"], None if chip is None else chip.seed)

    def _on_move(self, event) -> None:
        k, chip = self._hit(event)
        if k is not None and not self.cards[k]["recorded"]:
            k = None
        if (k, chip) == (self.hover, self.hover_chip):
            return
        self.hover, self.hover_chip = k, chip
        self._glow.set_visible(k is not None)
        if k is not None:
            x0, y0, w, h = self.cards[k]["rect"]
            self._glow.set_bounds(x0, y0, w, h)
        self._chip_glow.set_visible(chip is not None)
        if chip is not None:
            self._chip_glow.set_text(chip.get_text())
            self._chip_glow.set_position(chip.get_position())
        self._show_hover()

    def _show_hover(self) -> None:
        """Paint the hover overlays over the last full redraw, or ask for one if there is none."""
        canvas = self.fig.canvas
        if self._background is None or not getattr(canvas, "supports_blit", False):
            canvas.draw_idle()
            return
        canvas.restore_region(self._background)
        self._draw_overlays()
        canvas.blit(self.fig.bbox)

    def _draw_overlays(self) -> None:
        for artist in (self._glow, self._chip_glow):
            if artist.get_visible():
                self.fig.draw_artist(artist)

    def _on_draw(self, _event) -> None:
        """After every full redraw: keep it (without the overlays) for _show_hover, then add them."""
        if getattr(self.fig.canvas, "supports_blit", False):
            self._background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_overlays()

    def _on_key(self, event) -> None:
        if event.key and event.key.isdigit() and event.key != "0":
            k = int(event.key) - 1
            if k < len(self.cards) and self.cards[k]["recorded"]:
                self.open(self.cards[k]["name"])

    def _on_resize(self, _event) -> None:
        size = tuple(self.fig.get_size_inches())
        if size != self._size:                        # text and glyphs don't scale with the window
            self._size = size
            self.fig.clear()
            self.hover, self.hover_chip = None, None
            self._build()
            self.fig.canvas.draw_idle()
