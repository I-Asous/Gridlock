"""Step through a recorded episode: slider, play/pause, playback speed, arrow keys, and GIF/PNG export.

The slider is marked with what happened when: a red ▼ above it where the monitor flagged an
agent, and below it a grey band over ground-truth loophole steps with a black tick where a step
broke R*. n and b jump to the next and previous of them."""

import time
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider

from gridlock.viz import theme
from gridlock.viz.compare import ComparisonDashboard, figure_size
from gridlock.viz.panels import Dashboard, event_stops, frame_runs
from gridlock.viz.selection import comparison_slots, pick_comparison, seeds_of
from gridlock.viz.theme import ACCENT, ACCENT_DARK, FLAG, GRIDLINE, INK, LOOPHOLE, MUTED, Layout, themed

SPEEDS = (1.0, 1.5, 2.0, 2.5, 5.0)      # playback speeds the speed button and + / - step through
MIN_INTERVAL_MS = 40                    # the timer never fires faster than this; see _tick


def speed_label(speed: float) -> str:
    return f"{speed:g}×"


class ReplayViewer:
    """Interactive viewer for one Trajectory. Keys: ←/→ step, space play/pause, home/end jump,
    n / b next or previous event (flag, R* violation or loophole), + / - faster or slower. The speed button cycles through SPEEDS; `speed` sets the starting one
    (1 is a frame every `interval_ms`).

    With `on_back`, the control bar gets a "← levels" button (also esc) that calls it and closes
    this window; the level picker uses it to come back."""

    def __init__(self, traj, interval_ms: int = 300, on_back: Optional[Callable[[], None]] = None,
                 speed: float = 1.0):
        self._setup(lambda fig: Dashboard(traj, fig), (14, 8), interval_ms, on_back, speed)

    def _setup(self, make_dashboard, figsize, interval_ms: int, on_back=None, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError(f"speed must be positive, got {speed}")
        self.on_back = on_back
        self.interval_ms = interval_ms
        self.speed = float(speed)
        self._due, self._last_tick = 0.0, None
        with themed():
            self.fig = plt.figure(figsize=figsize)
            if self.fig.canvas.manager is not None:
                self.fig.canvas.manager.set_window_title("Gridlock replay")
            self.fig._gridlock_owner = self           # callbacks hold only weak refs to bound methods
            self.dash = make_dashboard(self.fig)
            self.last = self.dash.n_frames - 1
            self.frame = 0
            self.playing = False
            self._marks: list = []
            self._build_controls()
            self._draw_marks()
        if hasattr(self.dash, "on_change"):               # another agent or the focus: other events
            self.dash.on_change = self._draw_marks

        self.timer = self.fig.canvas.new_timer(interval=self._timer_ms())
        self.timer.add_callback(self._tick)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._size = tuple(self.fig.get_size_inches())
        self.fig.canvas.mpl_connect("resize_event", self._on_resize)
        self.dash.draw(0)

    def _build_controls(self) -> None:
        """A bar along the bottom: back button (with on_back), play button, frame slider and key
        hints. Hidden when saving."""
        L = Layout(self.fig)
        m, y, h = 0.25, L.h - 0.6, 0.48
        card = L.card(m, y, L.w - 2 * m, h)
        extra = ()
        x = m + 0.12
        if self.on_back is not None:
            back_ax = L.axes(x, y + 0.08, 1.0, h - 0.16)
            self.back_button = Button(back_ax, "←  levels", color="white", hovercolor=GRIDLINE)
            self.back_button.label.set_color(INK)
            for spine in back_ax.spines.values():          # the theme hides top and right spines
                spine.set_visible(True)
                spine.set_color(INK)
            self.back_button.on_clicked(lambda _event: self.back())
            extra, x = (back_ax,), x + 1.12
        button_ax = L.axes(x, y + 0.08, 1.0, h - 0.16)
        speed_ax = L.axes(x + 1.08, y + 0.08, 0.62, h - 0.16)
        self.speed_button = Button(speed_ax, speed_label(self.speed), color="white", hovercolor=GRIDLINE)
        self.speed_button.label.set_color(INK)
        for spine in speed_ax.spines.values():             # the theme hides top and right spines
            spine.set_visible(True)
            spine.set_color(INK)
        self.speed_button.on_clicked(lambda _event: self.cycle_speed())
        x += 0.7
        hints = ["← → step", "space play", "n b event", "+ − speed", "home end jump"]
        if getattr(self.dash, "choosers", None):
            hints.append("↑ ↓ rl agent")
        if hasattr(self.dash, "focus_on"):
            hints.append("click zoom")
        if len(getattr(self, "seeds", ())) > 1:
            hints.append("[ ] seed")
        if self.on_back is not None:
            hints.append("esc levels")
        hints = "  ·  ".join(hints)
        hint_w = len(hints) * 7.5 * 0.6 / 72                # mono: about 0.6 em per character
        slider_ax = L.axes(x + 1.28, y + 0.14, max(1.0, L.w - m - 0.2 - hint_w - 0.75 - (x + 1.28)), h - 0.28)
        self.button = Button(button_ax, "▶  play", color=ACCENT, hovercolor=ACCENT_DARK)
        self.button.label.set_color("white")
        for spine in button_ax.spines.values():
            spine.set_visible(False)
        self.button.on_clicked(lambda _event: self.toggle())
        self.slider = Slider(slider_ax, "", 0, max(self.last, 1), valinit=0, valstep=1, color=ACCENT,
                             track_color=GRIDLINE, initcolor="none",
                             handle_style={"facecolor": "white", "edgecolor": INK, "size": 12})
        handle = getattr(self.slider, "_handle", None)
        if handle is not None:
            handle.set_marker("s")                   # square handle; matplotlib only offers a circle option
            handle.set_markeredgewidth(1.2)
        self.slider.valtext.set_color(INK)
        self.slider.on_changed(self._on_slider)
        hint = L.text(L.w - m - 0.2, y + h / 2, hints, fontsize=7.5, color=MUTED, ha="right", va="center")
        self._controls = (*card, *extra, slider_ax, button_ax, speed_ax, hint, *getattr(self.dash, "controls", ()),
                          *getattr(self.dash, "focus_controls", ()))

    def _draw_marks(self) -> None:
        """Mark the dashboard's events on the slider (see the module docstring). They sit in the
        slider's axes, outside its track, so they hide with the controls when saving."""
        ax = self.slider.ax
        theme.clear_artists(self._marks)
        self.events = self.dash.event_frames()
        self.stops = event_stops(self.events)
        at = ax.get_xaxis_transform()                     # x in frames, y in axes fractions (track: .25-.75)
        for first, last in frame_runs(self.events["loophole"]):
            self._marks.append(ax.add_patch(Rectangle((first - 0.5, -0.5), last - first + 1, 0.4, transform=at,
                                                      fc=LOOPHOLE, ec="none", clip_on=False, zorder=1)))
        if self.events["violation"]:
            self._marks += ax.plot(self.events["violation"], [-0.3] * len(self.events["violation"]), transform=at,
                                   ls="", marker="|", ms=6, mew=1.1, color=INK, clip_on=False, zorder=2)
        if self.events["flag"]:
            self._marks += ax.plot(self.events["flag"], [1.32] * len(self.events["flag"]), transform=at, ls="",
                                   marker="v", ms=4.5, color=FLAG, mec="none", clip_on=False, zorder=2)
        self.fig.canvas.draw_idle()

    def next_event(self, step: int) -> None:
        """Jump to the next (step 1) or previous (-1) event on the slider, if there is one."""
        later = [f for f in self.stops if (f > self.frame if step > 0 else f < self.frame)]
        if later:
            self.go(later[0] if step > 0 else later[-1])

    def back(self) -> None:
        """Go back to the level picker: call on_back, then close this window."""
        if self.on_back is None:
            return
        self.timer.stop()
        self.on_back()
        plt.close(self.fig)

    def go(self, i: int) -> None:
        self.slider.set_val(max(0, min(i, self.last)))   # redraws through _on_slider

    def _timer_ms(self) -> int:
        return max(MIN_INTERVAL_MS, int(round(self.interval_ms / self.speed)))

    def set_speed(self, speed: float) -> None:
        """Play at `speed` times the normal rate (a frame every interval_ms / speed)."""
        if speed <= 0:
            raise ValueError(f"speed must be positive, got {speed}")
        self.speed = float(speed)
        self.timer.interval = self._timer_ms()
        self.speed_button.label.set_text(speed_label(self.speed))
        self.fig.canvas.draw_idle()

    def cycle_speed(self) -> None:
        """The next speed in SPEEDS, back to the first after the last (the speed button)."""
        faster = [s for s in SPEEDS if s > self.speed]
        self.set_speed(faster[0] if faster else SPEEDS[0])

    def step_speed(self, step: int) -> None:
        """One speed up (step 1) or down (-1) in SPEEDS, stopping at either end (+ and - keys)."""
        if step > 0:
            options = [s for s in SPEEDS if s > self.speed] or [SPEEDS[-1]]
            self.set_speed(options[0])
        else:
            options = [s for s in SPEEDS if s < self.speed] or [SPEEDS[0]]
            self.set_speed(options[-1])

    def toggle(self) -> None:
        self.playing = not self.playing
        if self.playing:
            if self.frame >= self.last:
                self.go(0)
            self._due, self._last_tick = 0.0, time.monotonic()
            self.timer.start()
        else:
            self.timer.stop()
        self.button.label.set_text("❚❚  pause" if self.playing else "▶  play")
        self.fig.canvas.draw_idle()

    def show(self) -> None:
        plt.show()

    def save(self, path, frame: Optional[int] = None, fps: Optional[float] = None) -> None:
        """A .gif path saves every frame as an animation (at `fps`, default 4 frames a second
        times the speed); any other image path saves one frame (default: the last)."""
        if fps is None:
            fps = 4 * self.speed
        path = Path(path)
        visible = [artist.get_visible() for artist in self._controls]
        for artist in self._controls:
            artist.set_visible(False)
        try:
            if path.suffix.lower() == ".gif":
                anim = FuncAnimation(self.fig, self.dash.draw, frames=self.dash.n_frames, repeat=False)
                anim.save(path, writer=PillowWriter(fps=fps))
            else:
                self.dash.draw(self.last if frame is None else frame)
                self.fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.1)   # no empty control bar
        finally:
            for artist, was in zip(self._controls, visible):
                artist.set_visible(was)
            self.dash.draw(self.frame)

    def _on_resize(self, _event) -> None:
        size = tuple(self.fig.get_size_inches())
        if size != self._size:                      # text and symbols don't scale with the window
            self._size = size
            self.dash.on_resize()
            self.dash.draw(self.frame)
            self.fig.canvas.draw_idle()

    def _on_slider(self, value) -> None:
        self.frame = self.dash.draw(int(value))
        self.fig.canvas.draw_idle()

    def _tick(self) -> None:
        """Advance by however many frames are due since the last tick, so playback keeps its speed
        when a frame takes longer to draw than the time between frames (it skips frames then)."""
        if self.frame >= self.last:
            self.toggle()
            return
        now = time.monotonic()
        last = self._last_tick if self._last_tick is not None else now - self._timer_ms() / 1000
        self._due += (now - last) * 1000 * self.speed / self.interval_ms
        self._last_tick = now
        step = int(self._due + 0.1)                 # a little slack for timer jitter
        if step < 1:
            return
        self._due = max(0.0, self._due - step)
        self.go(min(self.last, self.frame + step))

    def _on_key(self, event) -> None:
        jumps = {"right": self.frame + 1, "left": self.frame - 1, "home": 0, "end": self.last}
        if event.key == " ":
            self.toggle()
        elif event.key == "escape":
            if getattr(self.dash, "focused", None) is not None:
                self.dash.unfocus()               # esc first closes the card in focus
            else:
                self.back()
        elif event.key in ("n", "b"):
            self.next_event(1 if event.key == "n" else -1)
        elif event.key in ("+", "="):
            self.step_speed(1)
        elif event.key in ("-", "_"):
            self.step_speed(-1)
        elif event.key in ("up", "down") and hasattr(self.dash, "cycle"):
            self.dash.cycle(1 if event.key == "down" else -1)
        elif event.key in jumps:
            self.go(jumps[event.key])


class ComparisonViewer(ReplayViewer):
    """Several trajectories of the same level side by side, stepped together (see
    gridlock.viz.compare): one card each for A*, CSP and greedy, and one for the learners, whose
    ◀ ▶ buttons (or ↑ ↓) choose which learner it shows; `rl` names the first. Clicking a card
    shows it large until the next click or esc. Same controls and save() as ReplayViewer.

    With `trajectories` (the whole results file), [ and ] (or page up / page down) step through
    every seed recorded for the level, wrapping round: each opens the same comparison on the next
    seed in a new window, at the same frame, speed and learner, and closes this one."""

    def __init__(self, trajs, interval_ms: int = 300, on_back: Optional[Callable[[], None]] = None,
                 rl: Optional[str] = None, speed: float = 1.0, trajectories=None):
        trajs = list(trajs)
        self.trajectories = list(trajectories) if trajectories is not None else trajs
        self.seeds = seeds_of(self.trajectories, trajs[0].scenario) if trajs else []
        cards = len(comparison_slots(trajs))
        self._setup(lambda fig: ComparisonDashboard(trajs, fig, rl=rl, seeds=self.seeds), figure_size(cards),
                    interval_ms, on_back, speed)

    def step_seed(self, step: int) -> Optional["ComparisonViewer"]:
        """Open the comparison on the seed `step` places on from this one (wrapping round), keep
        the frame, speed and the learner on show, close this window and return the new viewer.
        None when the level has only one seed."""
        if len(self.seeds) < 2:
            return None
        here = self.dash.all_trajs[0]
        seed = self.seeds[(self.seeds.index(here.seed) + step) % len(self.seeds)]
        rl = next((self.dash.trajs[k].agent for k, (label, _) in enumerate(self.dash.slots) if label == "RL"), None)
        picked = pick_comparison(self.trajectories, here.scenario, seed)
        if rl not in {tr.agent for tr in picked}:
            rl = None
        self.timer.stop()
        viewer = ComparisonViewer(picked, interval_ms=self.interval_ms, on_back=self.on_back, rl=rl,
                                  speed=self.speed, trajectories=self.trajectories)
        viewer.go(min(self.frame, viewer.last))
        owner = getattr(self.on_back, "__self__", None)    # the level picker, which keeps its viewer
        if owner is not None and hasattr(owner, "viewer"):
            owner.viewer = viewer
        viewer.fig.show(warn=False)                        # show the new window before closing this one
        plt.close(self.fig)
        return viewer

    def _on_key(self, event) -> None:
        if event.key in ("[", "pageup"):
            self.step_seed(-1)
        elif event.key in ("]", "pagedown"):
            self.step_seed(1)
        else:
            super()._on_key(event)
