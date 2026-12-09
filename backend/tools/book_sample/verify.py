"""§4 fail-closed evidence verification (PROTOCOL_DRAFT_v5). Reads only; deletes, rewrites and fetches nothing.

``verify`` returns every problem it finds; an empty list is the only pass. The analysis must not run
on anything else.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Optional

from tools.book_sample.admission import ACTIVATION, VOID_DIR, void_inventory
from tools.book_sample.ledger import (
    COMPLETE,
    FILE_COMPLETE,
    FILE_STATUSES,
    NO_FILE_STATUSES,
    NON_EVIDENCE,
    RUN_MANIFEST,
    sha256_file,
    slot_rel,
)

_ISSUED = ("RESPONSE", "EXCEPTION")
FINAL_MANIFEST = "manifests/MANIFEST_FINAL.json"


def verify(run_dir: Path, record_path: Path) -> list[str]:
    """Every inventory, hash, decoding, ledger, start-record and void problem in ``run_dir``."""
    run = _load_json(run_dir / RUN_MANIFEST)
    if not isinstance(run, dict):
        return [f"{RUN_MANIFEST} absent or undecodable"]
    problems: list[str] = []
    listed = {RUN_MANIFEST: None}
    try:
        listed.update(run["daily_manifests"])
        listed.update(run["run_files"])
        dailies = {rel: _load_json(run_dir / rel) for rel in run["daily_manifests"]}
    except (KeyError, TypeError, AttributeError):
        return [f"{RUN_MANIFEST} malformed"]
    for rel, doc in dailies.items():
        if not isinstance(doc, dict) or not isinstance(doc.get("files"), dict):
            problems.append(f"{rel} absent or undecodable")
            continue
        listed.update(doc["files"])
    problems += _final(run_dir, listed)
    problems += _inventory(run_dir, listed)
    problems += _decoding(run_dir, listed)
    problems += _start_record(run_dir, record_path, run)
    problems += _voids(run_dir, run)
    problems += _terminal(run_dir, run)
    record = _load_json(record_path)
    slots = record.get("slots", []) if isinstance(record, dict) else []
    days = sorted({str(x)[:10] for x in slots})
    if sorted(run["daily_manifests"]) != [f"manifests/MANIFEST_{d}.json" for d in days]:
        problems.append("daily manifests do not cover exactly the planned days")
    for rel, doc in dailies.items():
        if isinstance(doc, dict) and isinstance(doc.get("files"), dict):
            problems += _ledger(run_dir, rel, doc, slots)
    return problems


def _final(run_dir: Path, listed: dict[str, Optional[str]]) -> list[str]:
    """When the final manifest exists, its analysis outputs join the inventory (§4)."""
    path = run_dir / FINAL_MANIFEST
    if not path.exists():
        return []
    final = _load_json(path)
    try:
        analysis = dict(final["analysis"])
        run_sha = final["run_manifest"][RUN_MANIFEST]
    except (KeyError, TypeError, ValueError):
        return [f"{FINAL_MANIFEST} undecodable or malformed"]
    listed[FINAL_MANIFEST] = None
    listed.update(analysis)
    if run_sha != sha256_file(run_dir / RUN_MANIFEST):
        return [f"{FINAL_MANIFEST}: run manifest hash mismatch"]
    return []


def _inventory(run_dir: Path, listed: dict[str, Optional[str]]) -> list[str]:
    """Unlisted extra files, listed-but-absent files and hash mismatches."""
    problems = []
    present = {p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file()} - set(
        NON_EVIDENCE
    )
    problems += [f"unlisted extra file {rel}" for rel in sorted(present - set(listed))]
    for rel, sha in sorted(listed.items()):
        if rel not in present:
            problems.append(f"listed file absent: {rel}")
        elif sha is not None and sha256_file(run_dir / rel) != sha:
            problems.append(f"hash mismatch: {rel}")
    return problems


def _decoding(run_dir: Path, listed: dict[str, Optional[str]]) -> list[str]:
    """Every present listed record decodes (JSON, JSON lines, gzip JSON lines)."""
    problems = []
    for rel in sorted(listed):
        path = run_dir / rel
        if not path.is_file():
            continue
        try:
            _records(path)
        except (OSError, EOFError, ValueError, gzip.BadGzipFile):
            problems.append(f"undecodable record: {rel}")
    return problems


def _records(path: Path) -> list:
    """Parse a file by its suffix. Raises on any decoding failure."""
    data = path.read_bytes()
    if path.name.endswith(".md"):
        return [data.decode("utf-8")]
    if path.name.endswith(".jsonl.gz"):
        data = gzip.decompress(data)
    if path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz"):
        return [json.loads(line) for line in data.splitlines()]
    return [json.loads(data)]


def _start_record(run_dir: Path, record_path: Path, run: dict) -> list[str]:
    """The frozen start record still hashes to the run manifest and the activation binding."""
    if not record_path.is_file():
        return ["start record absent"]
    sha = hashlib.sha256(record_path.read_bytes()).hexdigest()
    activation = _load_json(run_dir / ACTIVATION)
    bound = activation.get("start_record_sha256") if isinstance(activation, dict) else None
    if sha != run.get("start_record", {}).get("sha256") or sha != bound:
        return ["start record hash does not match the run manifest and activation"]
    return []


def _voids(run_dir: Path, run: dict) -> list[str]:
    """Void files exactly as recorded at activation; never edited, deleted or added (§3c)."""
    activation = _load_json(run_dir / ACTIVATION)
    recorded = activation.get("voids") if isinstance(activation, dict) else None
    if not isinstance(recorded, dict):
        return ["void inventory missing from activation.json"]
    problems = []
    if void_inventory(run_dir) != recorded:
        problems.append("void files differ from the inventory recorded at activation")
    if sorted(Path(n).stem for n in recorded) != run.get("voided_start_records"):
        problems.append("voided start records differ from the run manifest")
    if any(not rel.startswith(f"{VOID_DIR}/") for rel in _void_rels(run)) or sorted(
        _void_rels(run)
    ) != sorted(f"{VOID_DIR}/{n}" for n in recorded):
        problems.append("void files listed in the run manifest differ from activation")
    return problems


def _void_rels(run: dict) -> list[str]:
    return [rel for rel in run.get("run_files", {}) if rel.startswith(f"{VOID_DIR}/")]


def _terminal(run_dir: Path, run: dict) -> list[str]:
    """The manifest's terminal status agrees with the persisted state."""
    state = _load_json(run_dir / "state.json")
    if not isinstance(state, dict):
        return []
    if run.get("terminal_status") != (state.get("abort") or COMPLETE):
        return ["terminal status differs from state.json"]
    return []


def _ledger(run_dir: Path, manifest_rel: str, manifest: dict, slots: list) -> list[str]:
    """One status per planned slot; file statuses match their file, non-file statuses have none."""
    day = manifest.get("day")
    ledger_rel = f"ledger/ledger_{day}.json"
    ledger = _load_json(run_dir / ledger_rel)
    if ledger_rel not in manifest["files"] or not isinstance(ledger, dict):
        return [f"{manifest_rel}: ledger {ledger_rel} absent or unlisted"]
    planned = [i for i, s in enumerate(slots) if str(s)[:10] == day]
    entries = ledger.get("slots", [])
    problems = []
    if sorted(e.get("slot") for e in entries) != planned:
        problems.append(f"{ledger_rel}: not exactly one status per planned slot")
    for e in entries:
        problems += _entry(run_dir, ledger_rel, manifest["files"], e)
    return problems


def _entry(run_dir: Path, ledger_rel: str, files: dict, e: dict) -> list[str]:
    slot, status, rel = e.get("slot"), e.get("status"), e.get("file")
    where = f"{ledger_rel} slot {slot}"
    issued = isinstance(slot, int) and (run_dir / "claims" / str(slot)).exists()
    on_disk = isinstance(slot, int) and (run_dir / slot_rel(slot)).exists()
    if status in NO_FILE_STATUSES:
        problems = []
        if rel or on_disk:
            problems.append(f"{where}: has both a file and a non-file status {status}")
        if issued:
            problems.append(f"{where}: issued a request but has non-file status {status}")
        return problems
    if status not in FILE_STATUSES:
        return [f"{where}: unknown status {status!r}"]
    if rel != slot_rel(slot) or files.get(rel) != e.get("sha256"):
        return [f"{where}: file entry does not match the manifest"]
    try:
        records = _records(run_dir / rel)[1:]
    except (OSError, EOFError, ValueError, gzip.BadGzipFile):
        return []  # reported by _decoding
    complete = all(r.get("request_status") in _ISSUED for r in records)
    if (status == FILE_COMPLETE) != complete:
        return [f"{where}: status {status} does not match its records"]
    return []


def _load_json(path: Path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
