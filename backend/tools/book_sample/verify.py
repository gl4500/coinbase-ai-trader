"""§4 fail-closed evidence verification (PROTOCOL_DRAFT_v5). Reads only; deletes, rewrites and fetches nothing.

``verify`` returns every problem it finds; an empty list is the only pass. The analysis must not run
on anything else.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional

from tools.book_sample.admission import (
    ACTIVATION,
    VOID_DIR,
    verify_start_record,
    void_inventory,
    void_log,
)
from tools.book_sample.ledger import (
    COMPLETE,
    FILE_COMPLETE,
    FILE_STATUSES,
    NO_FILE_STATUSES,
    NON_EVIDENCE,
    RECOVERY_DIR,
    REMNANT_SUFFIX,
    RUN_MANIFEST,
    sha256_file,
    slot_rel,
)
from tools.book_sample.runner import request_record_ok

_ISSUED = ("RESPONSE", "EXCEPTION")
FINAL_MANIFEST = "manifests/MANIFEST_FINAL.json"
REPORT_JSON = "analysis/report.json"
REPORT_MD = "analysis/report.md"
# Before the final manifest exists these may be absent, half-published or torn: the analysis
# writes them, so they are not yet evidence and are ignored rather than failing the retry.
_PENDING = tuple(p + s for p in (REPORT_JSON, REPORT_MD, FINAL_MANIFEST) for s in ("", ".tmp"))
# A record of the wrong shape raises one of these when traversed; verification reports it instead.
_SHAPE_ERRORS = (AttributeError, TypeError, KeyError, IndexError, ValueError)


def verify(run_dir: Path, record_path: Path) -> list[str]:
    """Every inventory, hash, decoding, ledger, start-record and void problem in ``run_dir``."""
    run = _load_json(run_dir / RUN_MANIFEST)
    if not isinstance(run, dict):
        return [f"{RUN_MANIFEST} absent or undecodable"]
    if not (_str_map(run.get("daily_manifests")) and _str_map(run.get("run_files"))):
        return [f"{RUN_MANIFEST} malformed"]
    problems: list[str] = []
    listed: dict[str, Optional[str]] = {RUN_MANIFEST: None}
    listed.update(run["daily_manifests"])
    listed.update(run["run_files"])
    dailies = {rel: _load_json(run_dir / rel) for rel in run["daily_manifests"]}
    for rel, doc in dailies.items():
        if not isinstance(doc, dict) or not _str_map(doc.get("files")):
            problems.append(f"{rel} absent or undecodable")
            continue
        listed.update(doc["files"])
    problems += _guarded("final manifest", _final, run_dir, listed)
    problems += _inventory(run_dir, listed)
    problems += _decoding(run_dir, listed)
    problems += _guarded("start record", _start_record, run_dir, record_path, run)
    problems += _guarded("voids", _voids, run_dir, run)
    problems += _guarded("terminal status", _terminal, run_dir, run)
    problems += _guarded("recovery remnants", _remnants, run_dir)
    record = _load_json(record_path)
    slots = record.get("slots", []) if isinstance(record, dict) else []
    days = sorted({str(x)[:10] for x in slots})
    if sorted(run["daily_manifests"]) != [f"manifests/MANIFEST_{d}.json" for d in days]:
        problems.append("daily manifests do not cover exactly the planned days")
    for rel, doc in dailies.items():
        if isinstance(doc, dict) and _str_map(doc.get("files")):
            problems += _guarded(f"{rel} ledger", _ledger, run_dir, rel, doc, slots)
    return problems


def _guarded(what: str, check: Callable[..., list[str]], *args: Any) -> list[str]:
    """Run one check; a record of the wrong shape is a problem, never a crash (fail closed)."""
    try:
        return check(*args)
    except _SHAPE_ERRORS as exc:
        return [f"{what}: malformed evidence ({type(exc).__name__})"]


def _str_map(value: object) -> bool:
    """A JSON object whose keys are all strings."""
    return isinstance(value, dict) and all(isinstance(k, str) for k in value)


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
    if not (run_dir / FINAL_MANIFEST).exists():
        present -= set(_PENDING)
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
    if path.name.endswith(REMNANT_SUFFIX):
        return [data]  # raw bytes of a torn temp file: kept, not decoded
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
    if verify_start_record(record_path, str(run.get("seal_sha256"))) is None:
        return ["start record unverified (countersignature, seal SHA or §3 rule)"]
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
    if void_log(run_dir) != recorded:
        problems.append("void log differs from the inventory recorded at activation")
    if sorted(Path(n).stem for n in recorded) != run.get("voided_start_records"):
        problems.append("voided start records differ from the run manifest")
    if any(not rel.startswith(f"{VOID_DIR}/") for rel in _void_rels(run)) or sorted(
        _void_rels(run)
    ) != sorted(f"{VOID_DIR}/{n}" for n in recorded):
        problems.append("void files listed in the run manifest differ from activation")
    return problems


def _remnants(run_dir: Path) -> list[str]:
    """Every recovery remnant the run log names is present with its logged hash, and every file in
    ``recovery/`` was logged; every redundant temp's committed file holds the logged bytes (R8)."""
    log = run_dir / "run_log.jsonl"
    events = [json.loads(x) for x in log.read_bytes().splitlines()] if log.is_file() else []
    quarantined = {e["to"]: e["sha256"] for e in events if e.get("event") == "TMP_QUARANTINED"}
    present = {
        f"{RECOVERY_DIR}/{p.name}": sha256_file(p)
        for p in sorted((run_dir / RECOVERY_DIR).glob("*"))
        if p.is_file()
    }
    problems = []
    if present != quarantined:
        problems.append("recovery remnants differ from the quarantine events in the run log")
    for e in events:
        if e.get("event") != "TMP_REDUNDANT":
            continue
        target = run_dir / e["path"].removesuffix(".tmp")
        if not target.is_file() or sha256_file(target) != e["sha256"]:
            problems.append(f"redundant temp {e['path']}: committed file differs from its remnant")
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
    entries = ledger.get("slots")
    if not isinstance(entries, list) or not all(_entry_shaped(e) for e in entries):
        return [f"{ledger_rel}: malformed ledger entries"]
    problems = []
    if sorted(e.get("slot") for e in entries) != planned:
        problems.append(f"{ledger_rel}: not exactly one status per planned slot")
    for e in entries:
        problems += _entry(run_dir, ledger_rel, manifest["files"], e)
    if manifest.get("dependencies") != _dependencies(run_dir, entries):
        problems.append(f"{manifest_rel}: dependencies do not match the slot headers")
    return problems


def _entry_shaped(e: object) -> bool:
    """A ledger entry: int slot, str status, and a str (or absent) file and sha256."""
    return (
        isinstance(e, dict)
        and isinstance(e.get("slot"), int)
        and not isinstance(e.get("slot"), bool)
        and isinstance(e.get("status"), str)
        and all(e.get(k) is None or isinstance(e.get(k), str) for k in ("file", "sha256"))
    )


def _dependencies(run_dir: Path, entries: list) -> dict:
    """Slot file -> the identity file its header names, for every file entry that decodes."""
    deps = {}
    for e in entries:
        rel = e.get("file")
        if not rel:
            continue
        try:
            name = _records(run_dir / rel)[0].get("identity_file")
        except (OSError, EOFError, ValueError, gzip.BadGzipFile, IndexError, AttributeError):
            continue
        deps[rel] = f"identity/{name}" if name else None
    return deps


def _entry(run_dir: Path, ledger_rel: str, files: dict, e: dict) -> list[str]:
    slot, status, rel = e.get("slot"), e.get("status"), e.get("file")
    where = f"{ledger_rel} slot {slot}"
    issued = isinstance(slot, int) and any((run_dir / "claims" / str(slot)).glob("*.json"))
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
        head, *records = _records(run_dir / rel)
        identity = _identity_records(run_dir, head, slot)
    except (OSError, EOFError, ValueError, gzip.BadGzipFile, IndexError):
        return []  # reported by _decoding
    if not isinstance(head, dict) or not all(isinstance(r, dict) for r in [*identity, *records]):
        return [f"{where}: malformed slot or identity records"]
    if not all(request_record_ok(r) for r in [*identity, *records]) or any(
        r["scheduled_utc"] != head.get("scheduled_utc") for r in records
    ):
        return [f"{where}: malformed request record"]
    problems = []
    complete = all(r.get("request_status") in _ISSUED for r in records)
    if (status == FILE_COMPLETE) != complete:
        problems.append(f"{where}: status {status} does not match its records")
    if not _claims_match(run_dir, slot, [*identity, *records]):
        problems.append(f"{where}: claims and responses do not match the slot records")
    return problems


def _identity_records(run_dir: Path, head: dict, slot: int) -> list[dict]:
    """The identity request records if the day's identity ran in this slot."""
    name = head.get("identity_file") if isinstance(head, dict) else None
    if not name:
        return []
    path = run_dir / "identity" / name
    if not path.is_file():
        return []
    ident_head, *records = _records(path)
    return records if isinstance(ident_head, dict) and ident_head.get("slot") == slot else []


def _claims_match(run_dir: Path, slot: int, records: list[dict]) -> bool:
    """§3e: a claim for exactly the issued or interrupted requests, and a response file, equal to
    its record, for exactly the issued ones. Catches a deleted claim, response or edited response.
    """
    claimed = {p.stem for p in (run_dir / "claims" / str(slot)).glob("*.json")}
    responses = {p.stem: _load_json(p) for p in (run_dir / "responses" / str(slot)).glob("*.json")}
    want_claims = {
        r.get("name")
        for r in records
        if r.get("request_status") in (*_ISSUED, "INTERRUPTED_UNKNOWN")
    }
    want_responses = {r.get("name"): r for r in records if r.get("request_status") in _ISSUED}
    return claimed == want_claims and responses == want_responses


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
