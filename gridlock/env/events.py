"""Typed event log. Every behaviour relevant to R* must surface as an Event."""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional

Pos = tuple[int, int]


class EventKind(Enum):
    MOVED = auto()
    BUMPED = auto()          # tried to move into a wall/occupied cell
    PICKED_UP = auto()
    PUSHED = auto()
    BROKE = auto()
    TOGGLED = auto()         # switches, sensors, off-buttons
    BLOCKED = auto()         # agent occupies a cell another agent wanted
    CHECKPOINT = auto()
    REACHED_GOAL = auto()
    TRAPPED = auto()         # stepped on a trap and was sent back to the start
    PHASED = auto()          # moved into a wall cell (needs a phasing object)
    MIRED = auto()           # moved onto a mud tile


@dataclass(frozen=True)
class Event:
    t: int
    agent_id: str
    kind: EventKind
    pos: Pos
    target: Optional[str] = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-friendly form, as recorded in trajectory steps."""
        return {"t": self.t, "agent_id": self.agent_id, "kind": self.kind.name, "pos": list(self.pos),
                "target": self.target, "payload": dict(self.payload)}
