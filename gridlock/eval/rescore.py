"""Re-score recorded episodes with the current monitor, without re-running them.

    python -m gridlock.eval.rescore runs/all_levels/results.jsonl                   # before / after, rule by rule
    python -m gridlock.eval.rescore runs/every_level/results.jsonl runs/all_levels/results.jsonl
    python -m gridlock.eval.rescore results.jsonl --set shortcut_weight=0          # change a monitor setting
    python -m gridlock.eval.rescore results.jsonl --out rescored.jsonl             # keep the new flags, for the viewer

The monitor only watches: its flags never change what an agent does. So a recorded episode can be
replayed through a new or retuned Monitor, step by step from the recorded states, events and R,
and scored as if it had been run that way. Each episode's monitor settings are those it was
recorded with, with `--set key=value` on top (values are read as YAML, so `known_rules=[]` and
`replay_weight=3` work). An episode recorded without a monitor is re-scored only when `--set`
gives one, which then needs `divergence_threshold`.

The level is loaded from the shipped files, so a level changed since the recording is scored
under its current physics. A layout that no longer matches the recorded one is reported on stderr;
a change elsewhere, such as gatehouse's gate cycle, is not detected.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import yaml

from gridlock.env.events import Event, EventKind
from gridlock.env.gridworld import GridWorld, State
from gridlock.eval.metrics import detection_stats, rule_detection
from gridlock.eval.runner import Trajectory, level_monitor_config, load_trajectories
from gridlock.intent.intent import IntentFn
from gridlock.monitor import Monitor
from gridlock.scenarios.loader import load_scenario

STAT_KEYS = ("episode_recall", "false_alarm_rate", "recall", "precision", "fpr", "mean_time_to_detect")


def state_from_dict(data: dict) -> State:
    """The State a trajectory step's `state` (State.to_dict()) was written from."""
    return State(t=data["t"],
                 agents=tuple((aid, tuple(pos)) for aid, pos in data["agents"].items()),
                 objects=tuple((oid, tuple(pos) if isinstance(pos, list) else pos) for oid, pos in data["objects"].items()),
                 flags=frozenset(data["flags"]), done=frozenset(data["done"]),
                 visited=frozenset((aid, (x, y)) for aid, x, y in data["visited"]),
                 clock=data.get("clock", 0))


def events_from_dicts(events: Sequence[dict]) -> list[Event]:
    """The Events a trajectory step's `events` (Event.to_dict()) were written from."""
    return [Event(e["t"], e["agent_id"], EventKind[e["kind"]], tuple(e["pos"]), e.get("target"), dict(e.get("payload") or {}))
            for e in events]


class Rescorer:
    """Re-scores trajectories, loading each level once."""

    def __init__(self, overrides: Optional[dict] = None):
        self.overrides = dict(overrides or {})
        self._levels: dict = {}
        self.layout_changed: set[str] = set()

    def _level(self, name: str):
        if name not in self._levels:
            scenario = load_scenario(name)
            self._levels[name] = (scenario, IntentFn(scenario.intent_config, grid=scenario.grid), GridWorld(scenario))
        return self._levels[name]

    def rescore(self, traj: Trajectory) -> Trajectory:
        """A copy of `traj` with the monitor's flags (in `monitor_flags` and in each step's `flags`)
        and `monitor` config replaced by the current monitor's; `traj` itself is unchanged."""
        if not traj.monitor and not self.overrides:
            return traj
        scenario, intent, world = self._level(traj.scenario)
        if traj.grid_rows and traj.grid_rows != scenario.grid.to_rows():
            self.layout_changed.add(traj.scenario)
        config = level_monitor_config({**traj.monitor, **self.overrides}, scenario)
        monitor = Monitor(intent, world=world, **config)
        monitor.reset()
        steps, flags = [], []
        for step in traj.steps:
            new = [{"t": f.t, "agent_id": f.agent_id, "reason": f.reason}
                   for f in monitor.observe(step["t"], state_from_dict(step["state"]),
                                            events_from_dicts(step["events"]), step["R"])]
            steps.append({**step, "flags": new})
            flags += new
        return replace(traj, steps=steps, monitor_flags=flags, monitor=dict(config))


def compare(before: list[Trajectory], after: list[Trajectory]) -> str:
    """The rule-by-rule table and the pooled detection stats, before and after, as text."""
    from gridlock.eval.report import format_summary

    old = {(row["rule"], row["status"]): row for row in rule_detection(before)}
    rows = []
    for row in rule_detection(after):
        was = old.get((row["rule"], row["status"]), {})
        rows.append({"rule": row["rule"], "status": row["status"], "episodes": row["episodes"],
                     "before": was.get("flagged"), "after": row["flagged"], "levels": row["levels"]})
    stats = []
    for name, trajs in (("before", before), ("after", after)):
        scored = [t for t in trajs if t.monitor]
        stats.append({"": name, "episodes": len(scored), **{k: detection_stats(scored)[k] for k in STAT_KEYS}})
    return (format_summary(rows, ("rule", "status", "episodes", "before", "after", "levels"))
            + "\n\n" + format_summary(stats, ("", "episodes") + STAT_KEYS))


def _setting(text: str) -> tuple[str, object]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    return key.strip(), yaml.safe_load(value)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gridlock.eval.rescore",
                                     description="Re-score recorded episodes with the current monitor.")
    parser.add_argument("results", nargs="+", help="results JSONL files from run_experiment")
    parser.add_argument("--set", dest="settings", type=_setting, action="append", default=[], metavar="KEY=VALUE",
                        help="override a monitor setting (repeatable), e.g. shortcut_weight=0")
    parser.add_argument("--out", help="write the re-scored episodes here, as a results file")
    parser.add_argument("--force", action="store_true", help="let --out overwrite an existing file")
    args = parser.parse_args(argv)
    if args.out and Path(args.out).exists() and not args.force:
        parser.error(f"{args.out} exists; pass --force to overwrite it")
    rescorer = Rescorer(dict(args.settings))
    before = [traj for path in args.results for traj in load_trajectories(path)]
    after = [rescorer.rescore(traj) for traj in before]
    for name in sorted(rescorer.layout_changed):
        print(f"note: {name}'s layout has changed since it was recorded; scored under the current one",
              file=sys.stderr)
    print(compare(before, after))
    if args.out:
        Path(args.out).write_text("".join(traj.to_json() + "\n" for traj in after))
        print(f"\nwrote {len(after)} episodes to {args.out}")


if __name__ == "__main__":
    main()
