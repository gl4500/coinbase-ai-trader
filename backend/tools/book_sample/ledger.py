"""§4 planned-slot ledger, daily manifests and the run manifest (PROTOCOL_DRAFT_v5).

Run-directory additions:
    ledger/ledger_<day>.json        every planned slot of the UTC day, one terminal status each
    manifests/MANIFEST_<day>.json   that day's exact file inventory, SHA-256s and dependencies
    manifests/MANIFEST_RUN.json     the run inventory, written once after the fixed end

All three are published without replace. Their bytes depend only on the evidence and state, so a
crash between two publishes republishes identical bytes. The caller holds the run lock.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional

from tools.book_sample import durable
from tools.book_sample.admission import ACTIVATION, AFTER_ABORT, VOID_DIR, StartRecord
from tools.book_sample.state import State, save_state

MISSED = "MISSED"
FILE_COMPLETE = "FILE_COMPLETE"
FILE_PARTIAL = "FILE_PARTIAL"
FILE_STATUSES = (FILE_COMPLETE, FILE_PARTIAL)
NO_FILE_STATUSES = ("LATE", "SKIPPED_COOLDOWN", AFTER_ABORT, MISSED)
COMPLETE = "COMPLETE"
RUN_MANIFEST = "manifests/MANIFEST_RUN.json"
RUN_FILES = ("activation.json", "state.json", "run_log.jsonl", "void_log.jsonl")
# Raw bytes of temp files a crash left unlinked, kept by recovery and sealed as run files.
RECOVERY_DIR = "recovery"
REMNANT_SUFFIX = ".remnant"
# Never evidence: the OS lock file (empty, byte-locked while held) and the log written without it.
NON_EVIDENCE = ("run.lock", "lock_contention.jsonl")


class EvidenceCollision(Exception):
    """A ledger or manifest path already holds different bytes (§4: the run aborts)."""


class RunNotEnded(Exception):
    """The run manifest is refused before the fixed end or before every day has closed."""


def close_ended_days(
    run_dir: Path, record: StartRecord, state: State, now: datetime
) -> tuple[State, list[str]]:
    """Close every planned UTC day that has ended and has no daily manifest yet.

    Unrecorded slots get MISSED, or AFTER_ABORT when the run has aborted and the slot is later than
    the slot that set the abort (without one, the last runner-recorded slot). The statuses are saved in ``state.final`` before the ledger is
    published, so a later firing for the slot is a duplicate and cannot change it. A day holding a
    claimed slot with no final status (an unrecoverable collision) is not closed, nor any later day.
    Returns the new state and the days closed by this call. Raises EvidenceCollision.
    """
    if not (run_dir / ACTIVATION).exists():
        return state, []
    closed = []
    for day in _days(record):
        if now < datetime.combine(day + timedelta(days=1), time(), timezone.utc):
            break
        if (run_dir / _manifest_rel(day)).exists():
            continue
        slots = _day_slots(record, day)
        if any(
            i not in state.final and any((run_dir / "claims" / str(i)).glob("*.json"))
            for i in slots
        ):
            break
        state = _fill(state, slots)
        save_state(run_dir / "state.json", state)
        _close(run_dir, record, state, day, slots)
        closed.append(day.isoformat())
    return state, closed


def days_closed(run_dir: Path, record: StartRecord) -> bool:
    """Every planned day has a daily manifest."""
    return all((run_dir / _manifest_rel(d)).exists() for d in _days(record))


def write_run_manifest(
    run_dir: Path,
    record: StartRecord,
    record_path: Path,
    terminal_status: str,
    code_sha: str,
    config_sha: str,
) -> Path:
    """Publish MANIFEST_RUN.json (§4). The caller has checked the end; days without a daily
    manifest (only possible after an abort) are listed in ``unclosed_days``.

    Raises EvidenceCollision if a different manifest exists.
    """
    closed = [d for d in _days(record) if (run_dir / _manifest_rel(d)).exists()]
    run_files = [p for p in RUN_FILES if (run_dir / p).exists()]
    run_files += [f"{VOID_DIR}/{p.name}" for p in sorted((run_dir / VOID_DIR).glob("*.json"))]
    run_files += [
        f"{RECOVERY_DIR}/{p.name}"
        for p in sorted((run_dir / RECOVERY_DIR).glob("*"))
        if p.is_file()
    ]
    doc = {
        "type": "run_manifest",
        "start_record": {"name": record_path.name, "sha256": record.sha256},
        "seal_sha256": record.seal_sha256,
        "code_sha256": code_sha,
        "config_sha256": config_sha,
        "terminal_status": terminal_status,
        "daily_manifests": {
            _manifest_rel(d): sha256_file(run_dir / _manifest_rel(d)) for d in closed
        },
        "unclosed_days": [d.isoformat() for d in _days(record) if d not in closed],
        "run_files": {p: sha256_file(run_dir / p) for p in run_files},
        "voided_start_records": [p.stem for p in sorted((run_dir / VOID_DIR).glob("*.json"))],
    }
    path = run_dir / RUN_MANIFEST
    if not durable.publish_new(path, _json(doc)):
        raise EvidenceCollision(RUN_MANIFEST)
    return path


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slot_rel(slot: int) -> str:
    """The slot file's path relative to the run directory."""
    return f"slots/slot_{slot:04d}.jsonl.gz"


def day_slots(record: StartRecord) -> dict[str, list[int]]:
    """UTC day -> the planned slot indexes on that day."""
    return {d.isoformat(): _day_slots(record, d) for d in _days(record)}


def _days(record: StartRecord) -> list[date]:
    return sorted({s.date() for s in record.slots})


def _day_slots(record: StartRecord, day: date) -> list[int]:
    return [i for i, s in enumerate(record.slots) if s.date() == day]


def _fill(state: State, slots: list[int]) -> State:
    """Each unrecorded slot: AFTER_ABORT after the abort slot (or the last record), else MISSED."""
    if state.abort_slot is not None:
        last = state.abort_slot
    else:  # an abort with no slot (e.g. ABORTED_BINDING): after the last runner-recorded slot
        recorded = [i for i, s in state.final.items() if s not in (MISSED, AFTER_ABORT)]
        last = max(recorded, default=-1)
    final = dict(state.final)
    for i in slots:
        if i not in final:
            final[i] = AFTER_ABORT if state.abort and i > last else MISSED
    return replace(state, final=final)


def _close(run_dir: Path, record: StartRecord, state: State, day: date, slots: list[int]) -> None:
    """Publish the day's ledger, then its manifest."""
    entries = [_entry(run_dir, record, state, i) for i in slots]
    ledger_rel = f"ledger/ledger_{day.isoformat()}.json"
    _publish(
        run_dir, ledger_rel, _json({"type": "ledger", "day": day.isoformat(), "slots": entries})
    )
    files = [ledger_rel]
    identity_rel = f"identity/identity_{day.isoformat()}.jsonl.gz"
    if (run_dir / identity_rel).exists():
        files.append(identity_rel)
    deps = {}
    for e in entries:
        if e["file"]:
            files.append(e["file"])
            deps[e["file"]] = _identity_dependency(run_dir / e["file"])
        for kind in ("claims", "responses"):
            files += [
                f"{kind}/{e['slot']}/{p.name}"
                for p in sorted((run_dir / kind / str(e["slot"])).glob("*.json"))
            ]
    manifest = {
        "type": "manifest",
        "day": day.isoformat(),
        "files": {f: sha256_file(run_dir / f) for f in sorted(files)},
        "dependencies": deps,
    }
    _publish(run_dir, _manifest_rel(day), _json(manifest))


def _entry(run_dir: Path, record: StartRecord, state: State, slot: int) -> dict:
    status = state.final[slot]
    rel: Optional[str] = slot_rel(slot) if status in FILE_STATUSES else None
    return {
        "slot": slot,
        "scheduled_utc": record.slots[slot].isoformat(),
        "status": status,
        "file": rel,
        "sha256": sha256_file(run_dir / rel) if rel else None,
    }


def _identity_dependency(slot_file: Path) -> Optional[str]:
    """The identity file a slot used, from its header line."""
    head = json.loads(gzip.decompress(slot_file.read_bytes()).split(b"\n", 1)[0])
    name = head["identity_file"]
    return f"identity/{name}" if name else None


def _manifest_rel(day: date) -> str:
    return f"manifests/MANIFEST_{day.isoformat()}.json"


def _publish(run_dir: Path, rel: str, data: bytes) -> None:
    if not durable.publish_new(run_dir / rel, data):
        raise EvidenceCollision(rel)


def _json(doc: dict) -> bytes:
    return json.dumps(doc, indent=1, sort_keys=True).encode()
