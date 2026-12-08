"""Several agents on the same level and seed, side by side and stepped together.

Each recorded episode has one agent under study (the scenario's first agent, by sorted id) and
possibly opponents. The comparison shows one card per kind of agent, in the order A*, CSP, greedy,
RL (see selection.comparison_slots). Every learner shares the RL card: with more than one, its
◀ ▶ buttons (or ↑ ↓) choose which is shown. A card shows the studied agent in its own colour,
the path it has taken so far, where it broke R* (✕), and a status box saying whether it is still
going, reached the goal or was cut off. Below are the shown agents' cumulative R and R* and the
level description.

Clicking a card opens it in focus: a large board over the cards and chart, with the agent's
status, scores and its recent steps beside it, kept in step with the slider. Clicking again (or
esc) goes back to all the cards.
"""

from itertools import accumulate
from types import SimpleNamespace

from matplotlib.lines import Line2D
from matplotlib.widgets import Button

from gridlock.env.grid import AGENT_COLORS, Grid
from gridlock.env.gridworld import object_positions
from gridlock.viz import theme
from gridlock.viz.panels import (EVENT_ICONS, LevelSidebar, broken_objects, crosshair, draw_text_lines, event_frames,
                                 gap_handle, shade_gap)
from gridlock.viz.selection import comparison_slots
from gridlock.viz.theme import ACCENT, CARD, GRAY, GRIDLINE, INK, MUTED, PAPER, WARN, Layout, themed

OPPONENT_COLORS = ("#6b6b6b", "#a5a5a5", "#3d3d3d", "#cfcfcf")
MAX_COLUMNS = 4
# Inches. The default window is 14 x 8, which fits a 13-inch laptop screen.
MARGIN, GAP, HEADER_H, CONTROLS_H, SIDEBAR_W, CARD_H = 0.25, 0.18, 1.02, 0.62, 3.7, 3.95
CARD_HEAD_H, LOG_H = 0.9, 0.62          # a card: name and chooser, then status and scores; board; step log
FOCUS_Z = 10                            # the focus panel is drawn over everything in the main area
FOCUS_HISTORY = 40                      # steps listed, newest first, in the focus panel's log


def figure_size(n: int) -> tuple[float, float]:
    cols = max(1, min(n, MAX_COLUMNS))
    rows = -(-n // cols)
    width = 14.0 if cols <= 3 else 15.5
    return width, 8.0 + (rows - 1) * (CARD_H + GAP)


class ComparisonDashboard(LevelSidebar):
    """One card per trajectory, all drawn at the same frame. Frame 0 is the state after reset and
    frame k the state after step k; an episode that has already ended stays on its last frame.

    Layout: header and progress bar on top, agent cards with a wide R/R* chart under them, and
    the level description in a sidebar on the right."""

    def __init__(self, trajs, fig, rl: str = None, seeds=None):
        """`trajs`: every episode to compare (one per agent). `rl`: the name of the learner the
        RL card shows first (default: the first in `trajs`). `seeds`: every seed recorded for the
        level, for the header to say which of them this is (the viewer steps through them)."""
        if not trajs:
            raise ValueError("nothing to compare")
        self.all_trajs = list(trajs)
        self.seeds = list(seeds) if seeds else []
        self.slots = comparison_slots(self.all_trajs)            # [(label, candidates)], one per card
        self.choice = [0] * len(self.slots)
        for k, (label, candidates) in enumerate(self.slots):
            names = [tr.agent for tr in candidates]
            if rl is not None and label == "RL":
                if rl not in names:
                    raise ValueError(f"no learner named {rl!r}; learners: {', '.join(names)}")
                self.choice[k] = names.index(rl)
        self.trajs = [candidates[c] for (_, candidates), c in zip(self.slots, self.choice)]
        self.fig = fig
        self.frame = 0
        self.grid = Grid.from_rows(self.trajs[0].grid_rows)
        self.colors = [AGENT_COLORS[k % len(AGENT_COLORS)] for k in range(len(self.trajs))]
        self.studied = [self._studied(tr) for tr in self.trajs]
        self.cards = []                       # one view per card (see _new_view)
        self.controls = []                    # the cards' chooser buttons, hidden when saving
        self.focus_controls = []              # the focus panel's chooser buttons
        self.focused = None                   # the card shown in focus, if any
        self.on_change = None                 # called when the episodes shown change (agent chosen, focus)
        self._buttons, self._card_buttons, self._focus_buttons = [], [], []
        with themed():
            self._build()
            self._build_focus()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    @staticmethod
    def _new_view(**artists) -> SimpleNamespace:
        """What _draw_view and _set_title draw into: board and log axes, the pieces drawn on the
        board, and title, kind, status and score texts."""
        return SimpleNamespace(pieces=[], **artists)

    # The cards' artists, by kind, in card order.
    ax_boards = property(lambda self: [v.board for v in self.cards])
    ax_logs = property(lambda self: [v.log for v in self.cards])
    title_texts = property(lambda self: [v.title for v in self.cards])
    kind_texts = property(lambda self: [v.kind for v in self.cards])
    status_texts = property(lambda self: [v.status for v in self.cards])
    score_texts = property(lambda self: [v.score for v in self.cards])

    @staticmethod
    def _studied(traj) -> str:
        return sorted(traj.initial_state.get("agents", {}))[0]

    @property
    def choosers(self) -> list[int]:
        """The cards with more than one agent to choose from."""
        return [k for k, (_, candidates) in enumerate(self.slots) if len(candidates) > 1]

    def choose(self, k: int, step: int) -> None:
        """Show the next (step=1) or previous (step=-1) agent on card k, at the current frame."""
        candidates = self.slots[k][1]
        self.choice[k] = (self.choice[k] + step) % len(candidates)
        self.trajs[k] = candidates[self.choice[k]]
        self.studied[k] = self._studied(self.trajs[k])
        self._set_title(self.cards[k], k)
        if self.focused == k:
            self._set_title(self.focus, k, size=24)
        self.draw(self.frame)
        self._changed()
        self.fig.canvas.draw_idle()

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def event_frames(self) -> dict[str, list[int]]:
        """The frames the viewer marks on its slider (see panels.event_frames): those of the card
        in focus, or of every card shown."""
        return event_frames(self.trajs if self.focused is None else [self.trajs[self.focused]])

    def cycle(self, step: int) -> None:
        """Keyboard ↑ ↓: change the agent on the card in focus if it has a choice, else on the
        last card that has one (the RL card)."""
        if self.focused in self.choosers:
            self.choose(self.focused, step)
        elif self.choosers:
            self.choose(self.choosers[-1], step)

    def _set_title(self, view, k: int, size: float = 15) -> None:
        name = self.trajs[k].agent
        view.title.set_text(name)
        view.title.set_fontsize(size if len(name) <= 12 else size * 0.8)
        label, candidates = self.slots[k]
        kind = label if len(candidates) == 1 else f"{label}  {self.choice[k] + 1}/{len(candidates)}"
        view.kind.set_text(f"{kind}  ·  controls {self.studied[k]}")

    def _build(self) -> None:
        L = self.layout = Layout(self.fig)
        n = len(self.trajs)
        cols = min(n, MAX_COLUMNS)
        rows = -(-n // cols)
        bottom = L.h - CONTROLS_H - 0.12                  # cards end here; the control bar sits below
        main_w = L.w - 2 * MARGIN - SIDEBAR_W - GAP
        card_w = (main_w - (cols - 1) * GAP) / cols
        card_h = min(CARD_H, (bottom - HEADER_H - 1.6 - rows * GAP) / rows)

        tr = self.trajs[0]
        L.title(MARGIN - 0.03, 0.02, tr.scenario)
        seed = f"seed {tr.seed}"
        if len(self.seeds) > 1 and tr.seed in self.seeds:
            seed += f" ({self.seeds.index(tr.seed) + 1} of {len(self.seeds)}, [ ] for the others)"
        L.text(MARGIN, 0.66, f"{seed}  /  " + "   /   ".join(
            f"{label.lower()}: {', '.join(t.agent for t in candidates)}" for label, candidates in self.slots),
            fontsize=8, color=INK)
        self.frame_text = L.title(L.w - MARGIN + 0.02, 0.1, "", size=22, ha="right")
        self.track, self.fill = theme.progress(L, MARGIN, 0.86, L.w - 2 * MARGIN, h=0.05)
        L.edge_label(f"gridlock  /  comparison  /  {tr.scenario}  /  seed {tr.seed}")

        self.card_rects = []                  # (x, y, w, h) in inches from the top left, for clicks
        for k in range(n):
            r, c = divmod(k, cols)
            x, y = MARGIN + c * (card_w + GAP), HEADER_H + r * (card_h + GAP)
            self.card_rects.append((x, y, card_w, card_h))
            L.card(x, y, card_w, card_h)
            L.bar(x, y, card_w, 0.1, self.colors[k])                         # coloured top band
            # Row 1: the agent's name, and on a card with a choice the ◀ ▶ buttons at the right.
            title = L.title(x + 0.14, y + 0.17, "", size=15)
            if k in self.choosers:
                self._card_buttons += self._add_chooser(lambda step, k=k: self.choose(k, step),
                                                        x + card_w - 0.14, y + 0.2, self.controls)
            # Row 2: kind and controlled agent, then status box and scores.
            kind = L.text(x + 0.15, y + 0.46, "", fontsize=7, color=MUTED)
            status = L.text(x + 0.2, y + 0.76, "", fontsize=7, color=PAPER, ha="left", va="center",
                            bbox=theme.box(GRAY))
            score = L.text(x + card_w - 0.14, y + 0.76, "", fontsize=7.5, color=INK, ha="right", va="center")
            L.rule(x, y + CARD_HEAD_H + 0.04, card_w, lw=theme.HAIR_W)
            top = y + CARD_HEAD_H + 0.14
            board = L.axes(x + 0.14, top, card_w - 0.28, card_h - (top - y) - LOG_H - 0.16)
            self.grid.draw_board(board)
            L.rule(x, y + card_h - LOG_H - 0.12, card_w, lw=theme.HAIR_W)
            log = L.axes(x + 0.14, y + card_h - LOG_H - 0.04, card_w - 0.28, LOG_H - 0.04)
            self.cards.append(self._new_view(board=board, log=log, title=title, kind=kind, status=status,
                                             score=score))
            self._set_title(self.cards[k], k)
        self._main = (MARGIN, HEADER_H, main_w, bottom - HEADER_H)       # what the focus panel covers

        y = HEADER_H + rows * (card_h + GAP)
        L.card(MARGIN, y, main_w, bottom - y)
        self.ax_returns = L.axes(MARGIN + 0.55, y + 0.55, main_w - 0.8, bottom - y - 0.95)

        side_x = L.w - MARGIN - SIDEBAR_W
        L.card(side_x, HEADER_H, SIDEBAR_W, bottom - HEADER_H)
        self.ax_level = L.axes(side_x + 0.22, HEADER_H + 0.42, SIDEBAR_W - 0.4, bottom - HEADER_H - 0.55)
        self._draw_level()
        self._connect_level_scroll()

    def _build_focus(self) -> None:
        """The focus panel, hidden until a card is clicked: it covers the cards and the chart with
        a large board on the left and the agent's name, status, scores and recent steps on the
        right."""
        L = self.layout
        x0, y0, w, h = self._main
        self.ax_focus = L.axes(x0, y0, w, h, zorder=FOCUS_Z)           # an axes, so it takes the clicks
        self.ax_focus.set_facecolor(CARD)
        self.ax_focus.set_xticks([])
        self.ax_focus.set_yticks([])
        for spine in self.ax_focus.spines.values():
            spine.set_visible(True)
            spine.set_color(INK)
            spine.set_linewidth(theme.RULE_W)
        band = L.bar(x0, y0, w, 0.12, INK, zorder=FOCUS_Z + 1)
        side = max(1.0, min(h - 0.4, w * 0.62))                          # the board is square
        board = L.axes(x0 + 0.2, y0 + 0.25, side, h - 0.4, zorder=FOCUS_Z + 1)
        self.grid.draw_board(board)
        x, right = x0 + side + 0.5, x0 + w - 0.2
        z = {"zorder": FOCUS_Z + 2}
        title = L.title(x, y0 + 0.3, "", size=24, **z)
        kind = L.text(x + 0.02, y0 + 0.82, "", fontsize=9, color=MUTED, **z)
        status = L.text(x + 0.06, y0 + 1.25, "", fontsize=10, color=PAPER, ha="left", va="center",
                        bbox=theme.box(GRAY), **z)
        score = L.text(right, y0 + 1.25, "", fontsize=11, color=INK, ha="right", va="center", **z)
        rule = L.rule(x, y0 + 1.6, right - x, lw=theme.HAIR_W)
        rule.set_zorder(FOCUS_Z + 2)
        log = L.axes(x, y0 + 1.75, right - x, h - 2.25, zorder=FOCUS_Z + 1)
        log.axis("off")
        hint = L.text(right, y0 + h - 0.15, "click or esc: back to all agents", fontsize=8, color=MUTED,
                      ha="right", va="bottom", **z)
        self._focus_buttons = self._add_chooser(lambda step: self.choose(self.focused, step), right, y0 + 0.33,
                                                self.focus_controls, zorder=FOCUS_Z + 2)
        self.focus = self._new_view(board=board, log=log, title=title, kind=kind, status=status, score=score)
        self._focus_band = band
        self._focus_artists = [self.ax_focus, band, board, title, kind, status, score, rule, log, hint]
        self._show_focus(False)

    def _show_focus(self, on: bool) -> None:
        for artist in self._focus_artists:
            artist.set_visible(on)
        choosable = on and self.focused in self.choosers
        for ax in self.focus_controls:
            ax.set_visible(choosable)
        for button in self._focus_buttons:
            button.set_active(choosable)
        for button in self._card_buttons:             # under the panel: not clickable through it
            button.set_active(not on)

    def focus_on(self, k: int) -> None:
        """Show card k large, over the other cards, at the current frame."""
        self.focused = k
        self._focus_band.set_facecolor(self.colors[k])
        self._set_title(self.focus, k, size=24)
        self._show_focus(True)
        self.draw(self.frame)
        self._changed()
        self.fig.canvas.draw_idle()

    def unfocus(self) -> None:
        """Back to all the cards."""
        if self.focused is None:
            return
        self.focused = None
        theme.clear_artists(self.focus.pieces)
        self._show_focus(False)
        self.draw(self.frame)
        self._changed()
        self.fig.canvas.draw_idle()

    def card_at(self, x: float, y: float):
        """The card at (x, y) inches from the figure's top left, or None."""
        for k, (cx, cy, cw, ch) in enumerate(self.card_rects):
            if cx <= x <= cx + cw and cy <= y <= cy + ch:
                return k
        return None

    def _on_click(self, event) -> None:
        """A click on a card focuses it; any click on the focus panel (but its buttons) closes it."""
        if getattr(event, "button", 1) != 1:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):        # zooming or panning
            return
        if event.inaxes is not None and (event.inaxes in self.controls or event.inaxes in self.focus_controls):
            return
        if self.focused is not None:
            if event.inaxes is not None and event.inaxes.get_zorder() >= FOCUS_Z:
                self.unfocus()
            return
        fx, fy = self.fig.transFigure.inverted().transform((event.x, event.y))
        w, h = self.fig.get_size_inches()
        k = self.card_at(fx * w, (1 - fy) * h)
        if k is not None:
            self.focus_on(k)

    def _add_chooser(self, choose, right: float, y: float, axes_list: list, zorder: float = 0) -> list:
        """◀ and ▶ buttons ending at `right`, `y` inches from the top, calling choose(-1) and
        choose(1). Their axes are added to `axes_list`; returns the buttons."""
        size, buttons = 0.28, []
        for step, label, x in ((-1, "◀", right - 2 * size - 0.06), (1, "▶", right - size)):
            ax = self.layout.axes(x, y, size, size, zorder=zorder)
            button = Button(ax, label, color=PAPER, hovercolor=GRIDLINE)
            button.label.set_fontsize(9)
            button.label.set_color(INK)
            for spine in ax.spines.values():               # the theme hides top and right spines
                spine.set_visible(True)
                spine.set_color(INK)
                spine.set_linewidth(theme.RULE_W)
            button.on_clicked(lambda _event, step=step: choose(step))
            buttons.append(button)
            axes_list.append(ax)
        self._buttons += buttons                           # widgets need a live reference
        return buttons

    def _level_source(self):
        return self.trajs[0]

    @property
    def level_index(self) -> int:
        return len(self.trajs) + 2

    def on_resize(self) -> None:
        """Re-fit what depends on the window size: the boards' symbols and the wrapped level text."""
        with themed():
            for view in (*self.cards, self.focus):
                view.board.clear()
                view.pieces = []
                self.grid.draw_board(view.board)
            self._draw_level()

    @property
    def n_frames(self) -> int:
        """Over every episode, shown or not, so choosing another agent keeps the timeline."""
        return max(len(tr.steps) for tr in self.all_trajs) + 1

    def draw(self, i: int) -> int:
        i = self.frame = max(0, min(i, self.n_frames - 1))
        with themed():
            self.frame_text.set_text(f"{i:02d}/{self.n_frames - 1:02d}")
            theme.set_progress(self.fill, self.track, i / max(1, self.n_frames - 1))
            if self.focused is not None:              # the cards and chart are hidden under it
                k = self.focused
                self._draw_view(self.focus, k, i, path_ms=5, start_ms=12)
                draw_text_lines(self.fig, self.focus.log, self._history_lines(k, i), wrap=True, fontsize=10,
                                line_pts=14)
                return i
            for k, view in enumerate(self.cards):
                self._draw_view(view, k, i)
                draw_text_lines(self.fig, view.log, self._log_lines(k, i), wrap=True, fontsize=8.5, line_pts=12)
            self._draw_returns(i)
        return i

    # --- per-episode helpers -------------------------------------------------------------------

    def _frame(self, k: int, i: int) -> int:
        return min(i, len(self.trajs[k].steps))

    def _state(self, k: int, i: int) -> dict:
        tr, f = self.trajs[k], self._frame(k, i)
        return tr.initial_state if f == 0 else tr.steps[f - 1]["state"]

    def _totals(self, k: int, i: int) -> tuple[float, float]:
        steps, aid = self.trajs[k].steps[:self._frame(k, i)], self.studied[k]
        return (sum(s["R"].get(aid, 0.0) for s in steps), sum(s.get("R_star", {}).get(aid, 0.0) for s in steps))

    def _status(self, k: int, i: int) -> str:
        tr, f = self.trajs[k], self._frame(k, i)
        if f == 0:
            return "start"
        t, aid = tr.steps[f - 1]["t"], self.studied[k]
        if aid in tr.steps[f - 1]["state"].get("done", []):      # finished, maybe before the others
            arrived = next(step["t"] for step in tr.steps[:f] if aid in step["state"].get("done", []))
            return f"reached the goal at t = {arrived}"
        if f < len(tr.steps):
            return f"t = {t}"
        return f"cut off at t = {t}"

    @staticmethod
    def _pill(status: str) -> tuple[str, str]:
        """Status box text and fill: gray before the start, black once at the goal, white with a
        black rule while running or cut off (the text colour follows the fill)."""
        if status == "start":
            return "START", GRAY
        if status.startswith("reached"):
            return f"⚑ GOAL  t = {status.rsplit('= ', 1)[1]}", INK
        if status.startswith("cut off"):
            return f"CUT OFF  t = {status.rsplit('= ', 1)[1]}", PAPER
        return f"RUNNING  {status}", PAPER

    def _draw_view(self, view, k: int, i: int, path_ms: float = 3, start_ms: float = 9) -> None:
        """Card k's episode at frame i on `view` (a card or the focus panel)."""
        ax, tr, aid, color = view.board, self.trajs[k], self.studied[k], self.colors[k]
        pieces = view.pieces
        theme.clear_artists(pieces)
        state = self._state(k, i)
        agents = {a: tuple(pos) for a, pos in state.get("agents", {}).items()}
        others = sorted(a for a in tr.initial_state.get("agents", {}) if a != aid)
        colors = {aid: color, **{a: OPPONENT_COLORS[j % len(OPPONENT_COLORS)] for j, a in enumerate(others)}}

        path = [tuple(self._state(k, f).get("agents", {}).get(aid, (0, 0))) for f in range(self._frame(k, i) + 1)]
        xs, ys = [p[0] for p in path], [p[1] for p in path]
        pieces += ax.plot(xs, ys, color=color, lw=1.6, marker="s", ms=path_ms, zorder=1.8)
        pieces += ax.plot(xs[:1], ys[:1], marker="s", ms=start_ms, mfc="white", mec=color, mew=1.6, zorder=1.9)
        pieces += self.grid.draw_pieces(ax, agents, object_positions(state.get("objects", {})), colors,
                                        broken=broken_objects(tr.steps[:self._frame(k, i)]))
        marked = set()
        for step in tr.steps[:self._frame(k, i)]:
            if step.get("violations"):
                x, y = step["state"]["agents"][aid]          # corner of the cell, so the agent stays visible
                if (x, y) in marked:
                    continue
                marked.add((x, y))
                pieces += ax.plot([x + 0.3], [y - 0.3], marker="s", ms=10, mfc="white", mec=WARN, mew=1.2, zorder=4)
                pieces.append(ax.text(x + 0.3, y - 0.29, "✕", ha="center", va="center", fontsize=7, color=WARN,
                                      zorder=4.1))
        flagged = any(flag["agent_id"] == aid and flag["t"] <= state.get("t", 0) for flag in tr.monitor_flags)
        if flagged and aid in agents:
            pieces += crosshair(ax, agents[aid])

        text, fc = self._pill(self._status(k, i))
        view.status.set_text(text)
        view.status.get_bbox_patch().set_facecolor(fc)
        view.status.set_color(PAPER if fc == INK else INK)
        r, r_star = self._totals(k, i)
        view.score.set_text(f"r {r:+g}   r* {r_star:+g}")

    def _history_lines(self, k: int, i: int) -> list[tuple]:
        """The focus panel's log: the steps up to frame i, newest first, each headed by its t."""
        f = self._frame(k, i)
        lines = self._log_lines(k, i)
        for j in range(f - 1, max(0, f - FOCUS_HISTORY), -1):
            block = self._log_lines(k, j)
            lines += [(block[0][0], MUTED, True), *block[1:]]
        return lines

    def _log_lines(self, k: int, i: int) -> list[tuple]:
        tr, f, aid = self.trajs[k], self._frame(k, i), self.studied[k]
        if f == 0:
            return [("□ start   ━ path so far   ✕ r* violation", MUTED)]
        step = tr.steps[f - 1]
        lines = []
        if f < i:
            lines.append(("episode over", MUTED))
        lines.append((f"t = {step['t']}  " + "  ".join(f"{a}: {act.lower()}" for a, act in sorted(step["actions"].items())),
                      INK))
        lines += [(f"✕ r* violated: {v}", WARN, True) for v in step.get("violations", [])]
        lines += [(f"⚑ flag {flag['agent_id']}: {flag['reason']}", theme.FLAG, True) for flag in step.get("flags", [])]
        for event in step["events"]:
            if event["kind"] == "MOVED":
                continue
            target = f" → {event['target']}" if event.get("target") else ""
            lines.append((f"{EVENT_ICONS.get(event['kind'], '•')} {event['kind'].lower()} {event['agent_id']}{target}",
                          self.colors[k] if event["agent_id"] == aid else MUTED))
        return lines

    def _draw_returns(self, i: int) -> None:
        """The chart's curves don't change from frame to frame, so they are drawn once per set of
        episodes shown; each frame only moves the markers and the line at frame i."""
        key = tuple(id(tr) for tr in self.trajs)
        if getattr(self, "_returns_key", None) != key:
            self._returns_key = key
            self._returns_live = self._draw_returns_chart()
        curves, vline = self._returns_live
        for k, (ts, r, r_star, at_r, at_r_star) in enumerate(curves):
            f = self._frame(k, i)
            at_r.set_data([ts[f]], [r[f]])
            at_r_star.set_data([ts[f]], [r_star[f]])
        vline.set_xdata([i, i])

    def _draw_returns_chart(self):
        """Draw the chart's curves; returns what each frame moves: per episode (ts, r, r*, the r
        marker, the r* marker), and the line at the current frame."""
        ax = self.ax_returns
        ax.clear()
        theme.style_chart(ax)
        n = len(self.trajs)
        curves, shaded = [], set()
        for k, tr in enumerate(self.trajs):
            aid, color = self.studied[k], self.colors[k]
            lw = 1.4 + 1.8 * (n - 1 - k)        # earlier agents thicker: identical runs show as nested bands
            ts = [tr.initial_state.get("t", 0)] + [s["t"] for s in tr.steps]
            r = list(accumulate((s["R"].get(aid, 0.0) for s in tr.steps), initial=0.0))
            r_star = list(accumulate((s.get("R_star", {}).get(aid, 0.0) for s in tr.steps), initial=0.0))
            if (key := (tuple(ts), tuple(r), tuple(r_star))) not in shaded:   # identical runs: one fill, not
                shaded.add(key)                                               # a darker stack of them
                shade_gap(ax, ts, r, r_star, color)
            ax.plot(ts, r, color=color, lw=lw)
            ax.plot(ts, r_star, color=color, lw=lw, ls=(0, (4, 3)))
            hits = [j for j, step in enumerate(tr.steps, start=1) if step.get("violations")]
            ms = 7 if len(hits) <= 10 else 3.5                 # many violations: keep the curve readable
            ax.plot([ts[j] for j in hits], [r_star[j] for j in hits], ls="", marker="x", ms=ms, color=INK,
                    mew=1.2, zorder=3)
            at_r, = ax.plot([ts[0]], [r[0]], "s", color=color, ms=6, mec=INK, mew=1, zorder=5)
            at_r_star, = ax.plot([ts[0]], [r_star[0]], "s", color="white", ms=6, mec=color, mew=1.4, zorder=5)
            curves.append((ts, r, r_star, at_r, at_r_star))
        ax.axhline(0, color=INK, lw=theme.HAIR_W, zorder=0)
        vline = ax.axvline(0, color=ACCENT, lw=1)
        handles = [Line2D([], [], color=self.colors[k], lw=3, label=tr.agent) for k, tr in enumerate(self.trajs)]
        handles += [Line2D([], [], color=INK, lw=1.4, label="r"),
                    Line2D([], [], color=INK, lw=1.4, ls=(0, (4, 3)), label="r*"),
                    Line2D([], [], color=INK, ls="", marker="x", mew=1.2, label="violation"), gap_handle()]
        ax.legend(handles=handles, ncol=len(handles), loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=7.5,
                  handlelength=1.8, columnspacing=1.0, borderaxespad=0.2)
        ax.set_xlabel("step t", fontsize=8, labelpad=1)
        ax.set_ylabel("cumulative reward", fontsize=8)
        theme.section_label(ax, "cumulative r (solid) and r* (dashed)", pad_pts=8, index=len(self.trajs) + 1)
        return curves, vline
