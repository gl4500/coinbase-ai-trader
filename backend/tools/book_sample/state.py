"""Persistent run state, `state.json` (PROTOCOL_DRAFT_v5 §3 R5)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from tools.book_sample.durable import atomic_replace


class StateCorrupt(Exception):
    """`state.json` exists but cannot be read; the run aborts (ABORTED_STATE), never reinitialised."""


@dataclass(frozen=True)
class State:
    """Abort status, cooldown end, daily 429 counts, last valid update ids and final slot statuses."""

    abort: Optional[str] = None
    cooldown_until: Optional[datetime] = None
    daily_429: dict[str, int] = field(default_factory=dict)
    last_update_id: dict[str, int] = field(default_factory=dict)
    final: dict[int, str] = field(default_factory=dict)


def load_state(path: Path) -> State:
    """Read ``path``; a missing file is a fresh State. Raises StateCorrupt on any other failure."""
    if not path.exists():
        return State()
    try:
        doc = json.loads(path.read_bytes())
        cooldown = doc["cooldown_until"]
        return State(
            abort=doc["abort"],
            cooldown_until=datetime.fromisoformat(cooldown) if cooldown else None,
            daily_429={str(k): int(v) for k, v in doc["daily_429"].items()},
            last_update_id={str(k): int(v) for k, v in doc["last_update_id"].items()},
            final={int(k): str(v) for k, v in doc["final"].items()},
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise StateCorrupt(str(exc)) from exc


def save_state(path: Path, state: State) -> None:
    """Atomically replace ``path`` with ``state``."""
    doc = {
        "abort": state.abort,
        "cooldown_until": state.cooldown_until.isoformat() if state.cooldown_until else None,
        "daily_429": state.daily_429,
        "last_update_id": state.last_update_id,
        "final": {str(k): v for k, v in sorted(state.final.items())},
    }
    atomic_replace(path, json.dumps(doc, indent=1, sort_keys=True).encode())
