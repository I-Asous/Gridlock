"""The opening screen: every level, so the user can choose which one to view.

One card per recorded level shows its starting board, its description and what the results file
holds for it (agents, episodes, seeds). Clicking a card opens the comparison viewer on that level's
first seed, and clicking one of its seed chips opens that seed instead; where they don't all fit,
a "+N more" chip opens the first seed not shown. In the comparison, [ and ] step through every
seed. Keys 1-9 open the first nine levels. From the comparison, "← levels" (or esc) comes back here.

Levels that ship in gridlock/scenarios/levels but have no episodes in the file sit on a shelf
under the cards as small greyed boards, so it is clear they exist but have nothing to replay
yet; hovering one shows its description.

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
# A description is kept only with room for a few lines of it (MIN_TEXT_H) beside a board at least
# GOOD_BOARD_H tall (or as wide as the card): a short card gives the room to its board instead.
MIN_TEXT_H, GOOD_BOARD_H = 0.7, 1.0
NARROW_CARD_W = 2.6                                 # narrower cards get a smaller header
# The shelf of unrecorded levels: a label, then rows of small tiles (a board with the name under it).
# Tiles are as big as TILE_BOARDS[0] allows, smaller where the shelf would take more than
# SHELF_SHARE of the window under the header (the cards come first).
SHELF_LABEL_H, TILE_MAX_W, TILE_GAP, TILE_NAME_H, SHELF_SHARE = 0.34, 1.5, 0.12, 0.2, 0.28
TILE_BOARDS = (0.8, 0.7, 0.6, 0.5, 0.42)             # board sides to try, in inches


def shelf_grid(n: int, width: float, height: float = 9.0) -> tuple[int, int, float, float]:
    """(columns, rows, tile width, board side) for n shelf tiles in a `width` x `height` inch
    window: the biggest boards whose shelf fits its share of the height, else the smallest."""
    if n == 0:
        return 0, 0, 0.0, 0.0
    room = width - 2 * MARGIN
    budget = SHELF_SHARE * (height - HEADER_H - MARGIN)
    for side in TILE_BOARDS:
        cols = max(1, min(n, int((room + TILE_GAP) // (side + TILE_NAME_H / 2 + TILE_GAP))))
        rows = -(-n // cols)
        if _shelf_h(rows, side) <= budget:
            break
    return cols, rows, min(TILE_MAX_W, (room - (cols - 1) * TILE_GAP) / cols), side


def _shelf_h(rows: int, side: float) -> float:
    return GAP + SHELF_LABEL_H + rows * (side + TILE_NAME_H) + (rows - 1) * TILE_GAP


def shelf_height(n: int, width: float, height: float = 9.0) -> float:
    """Inches the shelf of n unrecorded levels takes, gap above included; 0 with none."""
    _, rows, _, side = shelf_grid(n, width, height)
    return 0.0 if rows == 0 else _shelf_h(rows, side)


def figure_size(n: int, shelf: float = 0.0) -> tuple[float, float]:
    """The window for n level cards and a shelf `shelf` inches tall."""
    cols = max(1, min(n, 4))
    rows = -(-max(n, 1) // cols)
    return 14.0, min(MAX_H, max(8.0, HEADER_H + rows * MIN_CARD_H + (rows - 1) * GAP + shelf + MARGIN))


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
            recorded = sum(entry["recorded"] for entry in self.levels)
            self.fig = plt.figure(figsize=figure_size(recorded, shelf_height(len(self.levels) - recorded, 14.0)))
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("Gridlock levels")
        self.fig._gridlock_owner = self               # callbacks hold only weak refs to bound methods
        self.hover: Optional[int] = None
        self.hover_chip = None
        self.hover_shelf: Optional[int] = None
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
            stats = L.text(MARGIN, 0.66, f"{source}{len(self.trajectories)} episodes  /  {recorded} of {n} levels "
                                         f"recorded", fontsize=8, color=INK)
            hints = L.text(L.w - MARGIN, 0.66, "click a level to compare its agents   /   click a seed to open that "
                                               "seed   /   [ ] there for every seed   /   1–9  open", fontsize=7.5,
                           color=MUTED, ha="right")
            renderer = self.fig.canvas.get_renderer()
            if hints.get_window_extent(renderer).x0 < stats.get_window_extent(renderer).x1 + 0.3 * self.fig.dpi:
                hints.remove()                                # a narrow window: the stats matter more
            L.rule(MARGIN, 0.92, L.w - 2 * MARGIN)
            L.edge_label("gridlock  /  levels")

            # level_entries puts the recorded levels first, so card k is still level k + 1.
            live = [entry for entry in self.levels if entry["recorded"]]
            shelved = self.levels[len(live):]
            shelf_h = shelf_height(len(shelved), L.w, L.h)
            cols, rows = card_grid(len(live), L.w, L.h - shelf_h)
            card_w = (L.w - 2 * MARGIN - (cols - 1) * GAP) / cols
            card_h = (L.h - shelf_h - HEADER_H - MARGIN - (rows - 1) * GAP) / rows
            card_h = min(card_h, CARD_REST_H + card_w - 0.28)   # no taller than a square board needs
            # One header style for every card: the large one only if every name fits beside its badge.
            renderer = self.fig.canvas.get_renderer()
            probe = L.title(0, 0, max((entry["name"] for entry in live), key=len), size=17)
            longest = probe.get_window_extent(renderer).width / self.fig.dpi
            probe.remove()
            self._narrow = card_w < NARROW_CARD_W or longest > card_w - 0.45 - 0.16 - 1.15
            # A narrow header has the card's width for the name: as large as the longest name allows.
            self._title_size = 17 if not self._narrow else max(7.0, min(17.0, 17 * (card_w - 0.57) / longest))
            self.cards = []
            for k, entry in enumerate(live):
                r, c = divmod(k, cols)
                self.cards.append(self._card(k, entry, MARGIN + c * (card_w + GAP), HEADER_H + r * (card_h + GAP),
                                             card_w, card_h))
            self._shelf(shelved, HEADER_H + rows * card_h + (rows - 1) * GAP)
            # The hover highlights are overlays that a full redraw skips (animated): moving the mouse
            # pastes back the last full redraw and draws only these, instead of all the boards.
            self._glow = self.fig.add_artist(Rectangle((0, 0), 0, 0, transform=self.fig.transFigure, fill=False,
                                                       ec=INK, lw=2.6, zorder=50, animated=True, visible=False))
            self._chip_glow = self.fig.text(0, 0, "", fontsize=7.5, color=PAPER, va="center", zorder=51,
                                            bbox=theme.box(INK), animated=True, visible=False)
            self._overlays = [self._glow, self._chip_glow, *self._shelf_overlays]
            self._background = None

    def _card(self, k: int, entry: dict, x: float, y: float, w: float, h: float) -> dict:
        L, live = self.layout, entry["recorded"]
        patch = L.card(x, y, w, h)[0]
        L.bar(x, y, w, 0.1, INK if live else GRAY)
        L.text(x + 0.14, y + 0.2, f"{k + 1:02d}", fontsize=7.5, color=MUTED)
        # Narrow cards (see _build) move the badge down beside the board size; every name is set
        # at one size, the largest the longest name allows.
        renderer, narrow = self.fig.canvas.get_renderer(), self._narrow
        L.title(x + 0.45, y + 0.12, entry["name"], size=self._title_size, color=INK if live else MUTED)
        badge = f"{entry['episodes']} episode{'s' if entry['episodes'] != 1 else ''}" if live else "NOT RECORDED"
        if narrow:
            badge = f"{entry['episodes']} ep." if live else "NO DATA"
        badge_text = L.text(x + w - 0.16, y + (0.52 if narrow else 0.3), badge, fontsize=6 if narrow else 7,
                            color=INK, ha="right", va="center", bbox=theme.box(PAPER if live else GRAY))
        grid = Grid.from_rows(entry["grid_rows"])
        agents_on = f"{len(entry['agents'])} agent{'s' if len(entry['agents']) != 1 else ''}"
        size_line = (f"{grid.width}×{grid.height} · {agents_on}" if narrow
                     else f"{grid.width} × {grid.height}  /  {agents_on} on the board")
        size_text = L.text(x + (0.16 if narrow else 0.48), y + 0.5, size_line, fontsize=6.5 if narrow else 7,
                           color=MUTED)
        if narrow and (size_text.get_window_extent(renderer).x1 + 0.08 * self.fig.dpi
                       > badge_text.get_window_extent(renderer).x0):
            size_text.set_text(f"{grid.width}×{grid.height}")        # no room for the agents beside the badge
        L.rule(x, y + 0.74, w, lw=theme.HAIR_W)

        # Below the board: the description, then the seeds along the bottom. In a short card the
        # description gives up lines (it ends "… N more") before the board shrinks.
        # With no room for both, the description goes and the board takes what there is (the
        # comparison's sidebar has the description in full).
        room = h - CARD_TOP_H - SEEDS_H - 0.2
        if room >= MIN_TEXT_H + min(w - 0.28, GOOD_BOARD_H):
            text_h = max(MIN_TEXT_H, min(TEXT_H, room - max(MIN_BOARD_H, min(w - 0.28, room * 0.45))))
        else:
            text_h = 0.0
        board_h = max(0.1, room - text_h)
        ax = L.axes(x + 0.14, y + CARD_TOP_H, max(0.1, w - 0.28), board_h)
        grid.draw_board(ax)
        agents = {aid: tuple(pos) for aid, pos in entry["agents"].items()}
        grid.draw_pieces(ax, agents, {oid: tuple(pos) for oid, pos in entry["objects"].items()},
                         agent_palette(agents))
        if not live:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=PAPER, ec="none", alpha=0.55, zorder=10))

        text_ax = None
        if text_h:
            text_y = y + CARD_TOP_H + board_h + 0.08
            L.rule(x, text_y, w, lw=theme.HAIR_W)
            text_ax = L.axes(x + 0.14, text_y + 0.1, w - 0.28, text_h - 0.1)
            draw_text_lines(self.fig, text_ax, self._card_lines(entry), wrap=True, fontsize=7.3, line_pts=10)

        chips = []
        if live:
            chips = self._seed_chips(entry, x + 0.14, y + h - SEEDS_H / 2 - 0.06, w - 0.28)
        return {"rect": L.rect(x, y, w, h), "patch": patch, "name": entry["name"], "recorded": live, "chips": chips,
                "text_ax": text_ax}

    def _shelf(self, entries: list[dict], top: float) -> None:
        """The unrecorded levels as small greyed boards in rows under the cards, from `top` inches
        down. They go into self.cards too (recorded False, no chips), after the real cards."""
        self._shelf_overlays = []
        if not entries:
            return
        L = self.layout
        cols, _, tile_w, side = shelf_grid(len(entries), L.w, L.h)
        name_chars = max(4, int(tile_w * 72 / (6.5 * 0.6)))
        y0 = top + GAP
        L.rule(MARGIN, y0, L.w - 2 * MARGIN, lw=theme.HAIR_W)
        label = L.text(MARGIN, y0 + 0.09, f"not recorded in this file  /  {len(entries)} levels", fontsize=7.5,
                       color=MUTED)
        # What the hovered tile's level is about, after the label; drawn like the hover glow.
        renderer = self.fig.canvas.get_renderer()
        note_x = MARGIN + label.get_window_extent(renderer).width / self.fig.dpi + 0.25
        self._shelf_note = L.text(note_x, y0 + 0.09, "", fontsize=7.5, color=INK, animated=True, visible=False)
        self._shelf_note_chars = max(20, int((L.w - MARGIN - note_x) * 72 / (7.5 * 0.6)))
        self._shelf_overlays = [self._shelf_note]
        y0 += SHELF_LABEL_H
        for j, entry in enumerate(entries):
            r, c = divmod(j, cols)
            x, y = MARGIN + c * (tile_w + TILE_GAP), y0 + r * (side + TILE_NAME_H + TILE_GAP)
            ax = L.axes(x, y, tile_w, side)
            grid = Grid.from_rows(entry["grid_rows"])
            grid.draw_board(ax)
            agents = {aid: tuple(pos) for aid, pos in entry["agents"].items()}
            grid.draw_pieces(ax, agents, {oid: tuple(pos) for oid, pos in entry["objects"].items()},
                             agent_palette(agents))
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=PAPER, ec="none", alpha=0.55, zorder=10))
            name = entry["name"] if len(entry["name"]) <= name_chars else entry["name"][:name_chars - 1] + "…"
            L.text(x + tile_w / 2, y + side + 0.04, name, fontsize=6.5, color=MUTED, ha="center")
            self.cards.append({"rect": L.rect(x, y, tile_w, side + TILE_NAME_H), "name": entry["name"], "recorded": False,
                               "chips": [], "description": entry.get("description") or ""})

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
        shelved = k if k is not None and not self.cards[k]["recorded"] else None
        if shelved is not None:
            k = None
        if (k, chip, shelved) == (self.hover, self.hover_chip, self.hover_shelf):
            return
        self.hover, self.hover_chip, self.hover_shelf = k, chip, shelved
        if self._shelf_overlays:
            self._shelf_note.set_visible(shelved is not None)
            if shelved is not None:
                card = self.cards[shelved]
                note = f"{card['name']}:  {card['description'] or 'no description'}"
                limit = self._shelf_note_chars
                self._shelf_note.set_text(note if len(note) <= limit else note[:limit - 1].rstrip() + "…")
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
        for artist in self._overlays:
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
            self.hover, self.hover_chip, self.hover_shelf = None, None, None
            self._build()
            self.fig.canvas.draw_idle()
