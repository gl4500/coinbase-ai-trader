"""§3 start rule and slot list, §3a first activation, §3b per-slot admission, §3c voids (v5).

``admit`` decides, before any network call, whether a firing may make requests. It reads the
binding from disk on every call, so a restarted process continues the same run (§3c). It writes
only `activation.json` (on first activation), and `void/<start-record SHA>.json` plus a line in
`void_log.jsonl` (on a missed activation), all fsynced before it returns. The void log is the
independent history that lets a void lost before a replacement activates be detected (Codex R4).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from tools.book_sample import durable
from tools.book_sample.state import State

DAYS = 14
SLOT_MINUTES = (5, 20, 35, 50)
N_SLOTS = DAYS * 24 * len(SLOT_MINUTES)
WINDOW = timedelta(seconds=60)
LEAD = timedelta(hours=24)

ADMIT_FIRST = "ADMIT_FIRST"
ADMIT = "ADMIT"
EARLY = "EARLY"
LATE = "LATE"
VOID = "VOID"
ENDED = "ENDED"
DUPLICATE = "DUPLICATE"
NOT_A_SLOT = "NOT_A_SLOT"
AFTER_ABORT = "AFTER_ABORT"
SKIPPED_COOLDOWN = "SKIPPED_COOLDOWN"
ABORTED_BINDING = "ABORTED_BINDING"
REFUSED_START_RECORD = "REFUSED_START_RECORD"
REFUSED_VOID = "REFUSED_VOID"
REFUSED_VOID_HISTORY = "REFUSED_VOID_HISTORY"
REFUSED_STALE_AUTH = "REFUSED_STALE_AUTH"

ACTIVATION = "activation.json"
VOID_DIR = "void"
VOID_LOG = "void_log.jsonl"


@dataclass(frozen=True)
class StartRecord:
    """A verified, countersigned start record (sequence step 7)."""

    sha256: str
    seal_sha256: str
    authorization_utc: datetime
    start: datetime
    end: datetime
    slots: tuple[datetime, ...]


@dataclass(frozen=True)
class Decision:
    """What a firing may do. Only ADMIT_FIRST and ADMIT allow requests; ``slot`` is then set."""

    kind: str
    slot: Optional[int] = None
    record: Optional[StartRecord] = None


def start_from_authorization(auth: datetime) -> datetime:
    """The first 00:00:00Z at least 24 h after ``auth`` (aware datetime)."""
    earliest = (auth + LEAD).astimezone(timezone.utc)
    midnight = earliest.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight if midnight == earliest else midnight + timedelta(days=1)


def generate_slots(start: datetime) -> list[datetime]:
    """The 1,344 slot times: each UTC day from ``start``, at minutes :05/:20/:35/:50 of every hour."""
    return [
        start + timedelta(days=d, hours=h, minutes=m)
        for d in range(DAYS)
        for h in range(24)
        for m in SLOT_MINUTES
    ]


def verify_start_record(path: Path, seal_sha: str) -> Optional[StartRecord]:
    """The record at ``path`` if every §3a step-1 check passes, else None. Never raises.

    Checks: the countersignature file `<stem>.countersign.json` names the record's SHA-256 and a
    signer; the seal matches; start, end and slot list equal those the §3 rule gives.
    """
    try:
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sign = json.loads(path.with_name(path.stem + ".countersign.json").read_bytes())
        doc = json.loads(raw)
        record = _parse_record(doc, sha)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if sign.get("start_record_sha256") != sha or not sign.get("countersigned_by"):
        return None
    if record.seal_sha256 != seal_sha or not _follows_rule(record):
        return None
    return record


def admit(
    run_dir: Path,
    record_path: Path,
    seal_sha: str,
    scheduled: datetime,
    now: datetime,
    state: State,
) -> Decision:
    """Decide one firing (§3a when no activation exists under this seal, else §3b).

    ``scheduled`` is the firing's scheduled UTC time and ``now`` the wall UTC time, both aware.
    """
    record = verify_start_record(record_path, seal_sha)
    if record is None:
        return Decision(REFUSED_START_RECORD)
    if (run_dir / ACTIVATION).exists():
        return _slot_admission(run_dir, record, seal_sha, scheduled, now, state)
    return _first_activation(run_dir, record, seal_sha, scheduled, now, state)


def _first_activation(
    run_dir: Path,
    record: StartRecord,
    seal_sha: str,
    scheduled: datetime,
    now: datetime,
    state: State,
) -> Decision:
    """§3a steps 2-4 and the §3c missed-activation void.

    Refused (REFUSED_VOID_HISTORY) when a logged void file is missing or changed.
    """
    if not _reconcile_voids(run_dir):
        return Decision(REFUSED_VOID_HISTORY, record=record)
    voids = _void_times(run_dir)
    if voids is None or record.sha256 in voids:
        return Decision(REFUSED_VOID, record=record)
    if any(record.authorization_utc <= voided for voided in voids.values()):
        return Decision(REFUSED_STALE_AUTH, record=record)
    slot_0 = record.slots[0]
    if now > slot_0 + WINDOW:
        _write_void(run_dir, record, now)
        return Decision(VOID, record=record)
    if scheduled != slot_0:
        return Decision(NOT_A_SLOT, record=record)
    if now < slot_0:
        return Decision(EARLY, 0, record)
    try:
        durable.exclusive_write(
            run_dir / ACTIVATION, _activation_bytes(record, now, void_inventory(run_dir))
        )
    except FileExistsError:
        return _slot_admission(run_dir, record, seal_sha, scheduled, now, state)
    return Decision(ADMIT_FIRST, 0, record)


def _slot_admission(
    run_dir: Path,
    record: StartRecord,
    seal_sha: str,
    scheduled: datetime,
    now: datetime,
    state: State,
) -> Decision:
    """§3b steps 1-6 for a firing after activation."""
    if not _bound_to(run_dir / ACTIVATION, record, seal_sha):
        return Decision(ABORTED_BINDING, record=record)
    if now >= record.end:
        return Decision(ENDED, record=record)
    if scheduled not in record.slots[1:]:
        return Decision(NOT_A_SLOT, record=record)
    i = record.slots.index(scheduled)
    if now < scheduled:
        return Decision(EARLY, i, record)
    if now > scheduled + WINDOW:
        return Decision(LATE, i, record)
    if i in state.final:
        return Decision(DUPLICATE, i, record)
    if state.abort:
        return Decision(AFTER_ABORT, i, record)
    if state.cooldown_until is not None and now < state.cooldown_until:
        return Decision(SKIPPED_COOLDOWN, i, record)
    return Decision(ADMIT, i, record)


def _parse_record(doc: dict, sha: str) -> StartRecord:
    """Build a StartRecord from its JSON document. Raises KeyError/ValueError/TypeError if malformed."""
    return StartRecord(
        sha256=sha,
        seal_sha256=str(doc["seal_sha256"]),
        authorization_utc=_aware(doc["authorization_utc"]),
        start=_aware(doc["start_utc"]),
        end=_aware(doc["end_utc"]),
        slots=tuple(_aware(s) for s in doc["slots"]),
    )


def _follows_rule(record: StartRecord) -> bool:
    """Start, end and slots are exactly what the §3 rule gives for the authorisation time."""
    start = start_from_authorization(record.authorization_utc)
    return (
        record.start == start
        and record.end == start + timedelta(days=DAYS)
        and list(record.slots) == generate_slots(start)
    )


def _aware(text: str) -> datetime:
    """Parse an ISO-8601 time that carries a UTC offset. Raises ValueError otherwise."""
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError(f"naive time {text!r}")
    return value


def _void_times(run_dir: Path) -> Optional[dict[str, datetime]]:
    """Start-record SHA -> void time for every void record; None if any is unreadable."""
    found = {}
    for path in sorted((run_dir / VOID_DIR).glob("*.json")):
        try:
            doc = json.loads(path.read_bytes())
            found[doc["start_record_sha256"]] = _aware(doc["voided_utc"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return found


def _write_void(run_dir: Path, record: StartRecord, now: datetime) -> None:
    """Exclusive-create the immutable void record for ``record``, then log its name and hash."""
    doc = {
        "start_record_sha256": record.sha256,
        "seal_sha256": record.seal_sha256,
        "voided_utc": now.isoformat(),
    }
    data = _json(doc)
    path = run_dir / VOID_DIR / f"{record.sha256}.json"
    durable.exclusive_write(path, data)
    _log_void(run_dir, path.name, hashlib.sha256(data).hexdigest())


def _log_void(run_dir: Path, name: str, sha: str) -> None:
    """Append one fsynced ``{"name", "sha256"}`` line to the void log."""
    line = json.dumps({"name": name, "sha256": sha}, sort_keys=True).encode() + b"\n"
    with open(run_dir / VOID_LOG, "ab") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def void_log(run_dir: Path) -> Optional[dict[str, str]]:
    """Void file name -> SHA-256 as logged when each void was written; {} if there is no log.

    None if the log does not decode or names one file with two hashes.
    """
    path = run_dir / VOID_LOG
    if not path.exists():
        return {}
    found: dict[str, str] = {}
    try:
        for line in path.read_bytes().splitlines():
            entry = json.loads(line)
            name, sha = entry["name"], entry["sha256"]
            if not (isinstance(name, str) and isinstance(sha, str)) or found.get(name, sha) != sha:
                return None
            found[name] = sha
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return found


def _reconcile_voids(run_dir: Path) -> bool:
    """Every logged void file is present with its logged hash.

    A void file with no log line (a crash between the two writes) is logged now. False if the log
    does not decode or a logged void is missing or changed.
    """
    logged = void_log(run_dir)
    if logged is None:
        return False
    present = void_inventory(run_dir)
    if any(present.get(name) != sha for name, sha in logged.items()):
        return False
    for name in sorted(present.keys() - logged.keys()):
        _log_void(run_dir, name, present[name])
    return True


def void_inventory(run_dir: Path) -> dict[str, str]:
    """Void file name -> SHA-256 of its bytes, so a later edit or deletion is detectable (§3c)."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((run_dir / VOID_DIR).glob("*.json"))
    }


def _activation_bytes(record: StartRecord, now: datetime, voids: dict[str, str]) -> bytes:
    """The `activation.json` body (§3a), with the void inventory as it stood at activation."""
    return _json(
        {
            "start_record_sha256": record.sha256,
            "seal_sha256": record.seal_sha256,
            "slot_0_utc": record.slots[0].isoformat(),
            "activated_utc": now.isoformat(),
            "voids": voids,
        }
    )


def _bound_to(path: Path, record: StartRecord, seal_sha: str) -> bool:
    """`activation.json` parses and names this start record and seal."""
    try:
        doc = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return (
        isinstance(doc, dict)
        and doc.get("start_record_sha256") == record.sha256
        and doc.get("seal_sha256") == seal_sha
    )


def _json(doc: dict) -> bytes:
    """Stable JSON bytes."""
    return json.dumps(doc, indent=1, sort_keys=True).encode()
