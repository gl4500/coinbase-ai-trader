"""One scheduled firing: §3 lock and state, §3e claims and crash recovery, §4 evidence, §5 stops (v5).

``run_firing`` takes its transport and clock as arguments; tests pass fakes. ``HttpTransport`` is
the only code that touches the network and is never constructed by the tests.

Run-directory layout:
    activation.json, void/            written by admission
    state.json                        persisted State (atomic replace)
    run.lock                          OS lock held for the firing
    run_log.jsonl                     one line per event, appended and fsynced
    claims/<slot>/<request>.json      exclusive, fsynced before the send (§3e)
    responses/<slot>/<request>.json   the full request record, exclusive, fsynced after the send
    slots/slot_<slot>.jsonl.gz        published without replace (§4)
    identity/identity_<day>.jsonl.gz  published without replace (§4)
    ledger/, manifests/               day close and the run manifest (see ``ledger``)

Once ``manifests/MANIFEST_RUN.json`` exists the run is sealed: a firing writes nothing.
"""

from __future__ import annotations

import base64
import contextlib
import email.utils
import gzip
import hashlib
import http.client
import json
import os
import re
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional, Protocol
from urllib.parse import quote, urlsplit

from tools.book_sample import admission, durable, ledger
from tools.book_sample.book import STRUCTURALLY_VALID, Book, classify_book, parse_depth
from tools.book_sample.identity import ZeroSemantics, check_identity
from tools.book_sample.state import State, StateCorrupt, load_state, save_state

HOST = "api.binance.us"
BASE = f"https://{HOST}"
TIMEOUT = 10
IDENTITY = "exchangeInfo"
SLOT_REQUESTS = ("time", "depth_BTCUSD", "depth_ETHUSD")
URLS = {
    IDENTITY: f"{BASE}/api/v3/exchangeInfo?symbols=" + quote('["BTCUSD","ETHUSD"]', safe=""),
    "time": f"{BASE}/api/v3/time",
    "depth_BTCUSD": f"{BASE}/api/v3/depth?symbol=BTCUSD&limit=500",
    "depth_ETHUSD": f"{BASE}/api/v3/depth?symbol=ETHUSD&limit=500",
}
STOP_LABEL = {
    IDENTITY: "STOPPED_AFTER_IDENTITY",
    "time": "STOPPED_AFTER_TIME",
    "depth_BTCUSD": "STOPPED_AFTER_BTC_DEPTH",
    "depth_ETHUSD": "STOPPED_AFTER_ETH_DEPTH",
}
STOP_CODES = (418, 429)

RESPONSE = "RESPONSE"
EXCEPTION = "EXCEPTION"
INTERRUPTED_UNKNOWN = "INTERRUPTED_UNKNOWN"
NOT_REQUESTED = "NOT_REQUESTED"
INTERRUPTED = "INTERRUPTED"

FILE_COMPLETE = "FILE_COMPLETE"
FILE_PARTIAL = "FILE_PARTIAL"
LOCKED = "LOCKED"
SEALED = "SEALED"
CONTENTION_LOG = "lock_contention.jsonl"  # written without the lock, so never sealed evidence
ABORTED_STATE = "ABORTED_STATE"
ABORTED_EVIDENCE = "ABORTED_EVIDENCE"
ABORTED_BAN = "ABORTED_BAN"
ABORTED_RATE = "ABORTED_RATE"
ABORTED_RATE_UNSPECIFIED = "ABORTED_RATE_UNSPECIFIED"
MAX_DAILY_429 = 3
_NO_FILE_FINAL = (admission.LATE, admission.SKIPPED_COOLDOWN, admission.AFTER_ABORT)


@dataclass(frozen=True)
class Response:
    """One HTTP response exactly as received: status, every header in order, raw body."""

    status: int
    headers: list[tuple[str, str]]
    body: bytes


class Transport(Protocol):
    def fetch(self, url: str, timeout: float) -> Response: ...


class Clock(Protocol):
    def wall(self) -> datetime: ...

    def mono_ns(self) -> int: ...


@dataclass(frozen=True)
class RunConfig:
    """What a firing needs besides its transport and clock; all frozen at the seal."""

    run_dir: Path
    record_path: Path
    seal_sha: str
    zero: ZeroSemantics


@dataclass(frozen=True)
class Outcome:
    """The admission decision (or LOCKED / ABORTED_STATE), the slot, and its final status if set now."""

    kind: str
    slot: Optional[int] = None
    status: Optional[str] = None


class HttpTransport:
    """GET over HTTPS to api.binance.us only. Redirects are returned, never followed (§2)."""

    def fetch(self, url: str, timeout: float) -> Response:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname != HOST:
            raise ValueError(f"refusing non-{HOST} url {url!r}")
        conn = http.client.HTTPSConnection(HOST, timeout=timeout)
        try:
            conn.request("GET", f"{parts.path}?{parts.query}" if parts.query else parts.path)
            resp = conn.getresponse()
            return Response(resp.status, list(resp.getheaders()), resp.read())
        finally:
            conn.close()


@contextlib.contextmanager
def run_lock(run_dir: Path) -> Iterator[bool]:
    """Hold the OS lock on `run.lock` for the block; yields False if another holder has it."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run.lock", "a+b") as fh:
        held = _try_lock(fh)
        try:
            yield held
        finally:
            if held:
                _unlock(fh)


def run_firing(cfg: RunConfig, scheduled: datetime, transport: Transport, clock: Clock) -> Outcome:
    """Run one scheduled firing under the run lock. Never re-sends a claimed request."""
    if _sealed(cfg.run_dir):
        return Outcome(SEALED)
    with run_lock(cfg.run_dir) as held:
        if not held:
            _log(
                cfg.run_dir, clock, LOCKED, scheduled_utc=scheduled.isoformat(), name=CONTENTION_LOG
            )
            return Outcome(LOCKED)
        return _locked_firing(cfg, scheduled, transport, clock)


def _locked_firing(
    cfg: RunConfig, scheduled: datetime, transport: Transport, clock: Clock
) -> Outcome:
    """Load state, finalise crashed slots, admit, then collect or record the non-request status."""
    run_dir = cfg.run_dir
    if _sealed(run_dir):
        return Outcome(SEALED)
    try:
        state = load_state(run_dir / "state.json")
    except StateCorrupt as exc:
        _log(run_dir, clock, ABORTED_STATE, detail=str(exc))
        return Outcome(ABORTED_STATE)
    state = _recover(cfg, state, clock)
    state, _ = _close(cfg, state, clock)
    decision = admission.admit(
        run_dir, cfg.record_path, cfg.seal_sha, scheduled, clock.wall(), state
    )
    status = None
    if decision.kind in (admission.ADMIT_FIRST, admission.ADMIT):
        _collect(run_dir, decision.slot, scheduled, transport, clock)
        status, state = _finalise(cfg, decision.slot, state, clock)
    elif decision.kind in _NO_FILE_FINAL and decision.slot not in state.final:
        state = replace(state, final={**state.final, decision.slot: decision.kind})
        save_state(run_dir / "state.json", state)
    elif decision.kind == admission.ABORTED_BINDING and not state.abort:
        save_state(run_dir / "state.json", replace(state, abort=admission.ABORTED_BINDING))
    _log(run_dir, clock, decision.kind, slot=decision.slot, status=status)
    return Outcome(decision.kind, decision.slot, status)


def close_days(cfg: RunConfig, clock: Clock) -> list[str]:
    """Under the run lock: recover crashed slots, then close every ended UTC day (§4).

    Returns the days closed by this call. Raises StateCorrupt on a corrupt state.
    """
    if _sealed(cfg.run_dir):
        return []
    with run_lock(cfg.run_dir) as held:
        if not held or _sealed(cfg.run_dir):
            return []
        state = _recover(cfg, load_state(cfg.run_dir / "state.json"), clock)
        return _close(cfg, state, clock)[1]


def seal(cfg: RunConfig, clock: Clock, code_sha: str, config_sha: str) -> Path:
    """After the fixed end: recover, close every day, then publish the run manifest (§4).

    A run that aborted (or whose state is corrupt, ABORTED_STATE) is sealed even with days that
    cannot close; the manifest lists them, verification then fails and the report is INDETERMINATE.
    A second call returns the existing manifest and writes nothing. Raises RunNotEnded before the
    end, while the lock is held, or when a run that did not abort has a day that cannot close.
    """
    run_dir = cfg.run_dir
    with run_lock(run_dir) as held:
        if not held:
            raise ledger.RunNotEnded("run lock held")
        if _sealed(run_dir):
            return run_dir / ledger.RUN_MANIFEST
        record = admission.verify_start_record(cfg.record_path, cfg.seal_sha)
        if record is None:
            raise ledger.RunNotEnded("start record does not verify")
        if clock.wall() < record.end:
            raise ledger.RunNotEnded(f"now={clock.wall().isoformat()} end={record.end.isoformat()}")
        try:
            state = _recover(cfg, load_state(run_dir / "state.json"), clock)
        except StateCorrupt:
            _remove_torn(run_dir, clock)
            terminal = ABORTED_STATE
        else:
            state, _ = _close(cfg, state, clock)
            terminal = state.abort or ledger.COMPLETE
        if terminal == ledger.COMPLETE and not ledger.days_closed(run_dir, record):
            raise ledger.RunNotEnded("a day cannot close")
        _log(run_dir, clock, SEALED, terminal_status=terminal)
        return ledger.write_run_manifest(
            run_dir, record, cfg.record_path, terminal, code_sha, config_sha
        )


def _close(cfg: RunConfig, state: State, clock: Clock) -> tuple[State, list[str]]:
    """Close ended days; a ledger or manifest collision aborts the run (ABORTED_EVIDENCE)."""
    record = admission.verify_start_record(cfg.record_path, cfg.seal_sha)
    if record is None:
        return state, []
    try:
        state, days = ledger.close_ended_days(cfg.run_dir, record, state, clock.wall())
    except ledger.EvidenceCollision as exc:
        state = load_state(cfg.run_dir / "state.json")
        return _evidence_abort(cfg.run_dir, state, clock, cfg.run_dir / str(exc)), []
    for day in days:
        _log(cfg.run_dir, clock, "DAY_CLOSED", day=day)
    return state, days


def _sealed(run_dir: Path) -> bool:
    return (run_dir / ledger.RUN_MANIFEST).exists()


def _collect(
    run_dir: Path, slot: int, scheduled: datetime, transport: Transport, clock: Clock
) -> None:
    """Claim, send and persist each request in order; stop the slot at the first 418/429."""
    due = [IDENTITY] if not _identity_claimed(run_dir, scheduled.date().isoformat()) else []
    for name in [*due, *SLOT_REQUESTS]:
        claim = _claim(run_dir, slot, name, URLS[name], scheduled, clock)
        record = _send(transport, claim, clock)
        durable.exclusive_write(_response_path(run_dir, slot, name), _json(record))
        if record["http_status"] in STOP_CODES:
            return


def _claim(
    run_dir: Path, slot: int, name: str, url: str, scheduled: datetime, clock: Clock
) -> dict:
    """Exclusive-create and fsync the claim for one request (§3e). Raises if it already exists."""
    claim = {
        "slot": slot,
        "name": name,
        "url": url,
        "scheduled_utc": scheduled.isoformat(),
        "claimed_wall_utc": clock.wall().isoformat(),
        "claimed_mono_ns": clock.mono_ns(),
    }
    durable.exclusive_write(run_dir / "claims" / str(slot) / f"{name}.json", _json(claim))
    return claim


def _send(transport: Transport, claim: dict, clock: Clock) -> dict:
    """Make the one request for ``claim`` and return its full evidence record."""
    wall_start, mono_start = clock.wall(), clock.mono_ns()
    resp, error = None, None
    try:
        resp = transport.fetch(claim["url"], TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - every failure is evidence, recorded in full
        error = {
            "class": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    body = resp.body if resp is not None else b""
    return {
        "type": "request",
        "name": claim["name"],
        "scheduled_utc": claim["scheduled_utc"],
        "url": claim["url"],
        "request_status": RESPONSE if resp is not None else EXCEPTION,
        "wall_start_utc": wall_start.isoformat(),
        "wall_end_utc": clock.wall().isoformat(),
        "mono_start_ns": mono_start,
        "mono_end_ns": clock.mono_ns(),
        "http_status": resp.status if resp is not None else None,
        "headers": [list(h) for h in resp.headers] if resp is not None else [],
        "body_b64": base64.b64encode(body).decode(),
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "exception": error,
    }


def _recover(cfg: RunConfig, state: State, clock: Clock) -> State:
    """Remove torn temp files, then finalise every claimed slot with no final status (§3c, §3e).

    A temp file was never linked into place, so it is not evidence; its removal is logged with its
    hash. A claim directory with no claim file was never claimed (a kill between mkdir and write).
    """
    _remove_torn(cfg.run_dir, clock)
    claims = cfg.run_dir / "claims"
    pending = sorted(
        int(p.name)
        for p in claims.glob("*")
        if p.is_dir() and int(p.name) not in state.final and has_claims(cfg.run_dir, int(p.name))
    )
    for slot in pending:
        status, state = _finalise(cfg, slot, state, clock)
        _log(cfg.run_dir, clock, "RECOVERED", slot=slot, status=status)
    return state


def has_claims(run_dir: Path, slot: int) -> bool:
    """The slot has at least one claim file (a request may have been sent)."""
    return any((run_dir / "claims" / str(slot)).glob("*.json"))


def _remove_torn(run_dir: Path, clock: Clock) -> None:
    """Delete every unlinked temp file under the run directory, logging path, size and SHA-256."""
    for tmp in sorted(run_dir.rglob("*" + durable.TMP_SUFFIX)):
        data = tmp.read_bytes()
        _log(
            run_dir,
            clock,
            "TMP_REMOVED",
            path=tmp.relative_to(run_dir).as_posix(),
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        tmp.unlink()


def _finalise(cfg: RunConfig, slot: int, state: State, clock: Clock) -> tuple[Optional[str], State]:
    """Rebuild the slot from its claims and responses, publish its files, then persist effects.

    The same path serves a completed firing and crash recovery, so the published bytes are
    identical either way and a file left by a crash before the state save is accepted, not a collision.
    """
    run_dir = cfg.run_dir
    records, scheduled = _build(run_dir, slot)
    day = scheduled.date().isoformat()
    identity = [r for r in records if r["name"] == IDENTITY]
    if identity:
        head = {"type": "identity", "day": day, "slot": slot}
        if not durable.publish_new(_identity_path(run_dir, day), _jsonl([head, *identity])):
            return None, _evidence_abort(run_dir, state, clock, _identity_path(run_dir, day))
    slot_records = [r for r in records if r["name"] != IDENTITY]
    head = {
        "type": "slot",
        "slot": slot,
        "scheduled_utc": scheduled.isoformat(),
        "identity_file": _identity_path(run_dir, day).name
        if _identity_claimed(run_dir, day)
        else None,
    }
    path = run_dir / "slots" / f"slot_{slot:04d}.jsonl.gz"
    if not durable.publish_new(path, _jsonl([head, *slot_records])):
        return None, _evidence_abort(run_dir, state, clock, path)
    issued = all(r["request_status"] in (RESPONSE, EXCEPTION) for r in slot_records)
    status = FILE_COMPLETE if issued else FILE_PARTIAL
    aborted_before = state.abort
    state = _apply_effects(state, records, _tick_sizes(run_dir, day, cfg.zero))
    if state.abort and not aborted_before:
        state = replace(state, abort_slot=slot)
    state = replace(state, final={**state.final, slot: status})
    save_state(run_dir / "state.json", state)
    return status, state


def _build(run_dir: Path, slot: int) -> tuple[list[dict], datetime]:
    """The slot's records in request order, from disk only (§3e recovery rules)."""
    claims = {
        p.stem: json.loads(p.read_bytes()) for p in (run_dir / "claims" / str(slot)).glob("*.json")
    }
    scheduled = next(iter(claims.values()))["scheduled_utc"]
    names = [IDENTITY] if IDENTITY in claims else []
    records, cut = [], None
    for name in [*names, *SLOT_REQUESTS]:
        claim = claims.get(name)
        response = _response_path(run_dir, slot, name)
        if cut or claim is None:
            cut = cut or INTERRUPTED
            records.append(_not_requested(name, scheduled, cut))
        elif not response.exists():
            cut = INTERRUPTED
            records.append(_interrupted(claim))
        else:
            record = json.loads(response.read_bytes())
            records.append(record)
            if record["http_status"] in STOP_CODES:
                cut = f"{STOP_LABEL[name]}_{record['http_status']}"
    return records, datetime.fromisoformat(scheduled)


def _not_requested(name: str, scheduled: str, reason: str) -> dict:
    """A request never issued in this slot, with the reason (B3, §3e)."""
    return {
        "type": "request",
        "name": name,
        "scheduled_utc": scheduled,
        "request_status": NOT_REQUESTED,
        "reason": reason,
    }


def _interrupted(claim: dict) -> dict:
    """A claimed request with no recorded response: it may or may not have reached the venue."""
    return {
        "type": "request",
        "name": claim["name"],
        "scheduled_utc": claim["scheduled_utc"],
        "request_status": INTERRUPTED_UNKNOWN,
        "url": claim["url"],
        "claimed_wall_utc": claim["claimed_wall_utc"],
        "claimed_mono_ns": claim["claimed_mono_ns"],
    }


def _apply_effects(state: State, records: list[dict], ticks: dict) -> State:
    """§5 stops (418, 429 and Retry-After) and the last valid ``lastUpdateId`` per pair."""
    abort, cooldown = state.abort, state.cooldown_until
    daily, last_ids = dict(state.daily_429), dict(state.last_update_id)
    for r in records:
        if r["request_status"] != RESPONSE:
            continue
        code, end = r["http_status"], datetime.fromisoformat(r["wall_end_utc"])
        if code == 418:
            abort = abort or ABORTED_BAN
        elif code == 429:
            day = end.date().isoformat()
            daily[day] = daily.get(day, 0) + 1
            until = retry_until(r["headers"], end)
            if until is None:
                abort = abort or ABORTED_RATE_UNSPECIFIED
            elif daily[day] >= MAX_DAILY_429:
                abort = abort or ABORTED_RATE
            else:
                cooldown = until if cooldown is None else max(cooldown, until)
        elif code == 200 and r["name"].startswith("depth_"):
            pair = r["name"].removeprefix("depth_")
            uid = _valid_update_id(r, ticks.get(pair), last_ids.get(pair))
            if uid is not None:
                last_ids[pair] = uid
    return replace(
        state, abort=abort, cooldown_until=cooldown, daily_429=daily, last_update_id=last_ids
    )


def retry_until(headers: list, now: datetime) -> Optional[datetime]:
    """Cooldown end from one `Retry-After` (delta-seconds or HTTP-date); None if unusable (Q1)."""
    values = [v for k, v in headers if k.lower() == "retry-after"]
    if len(values) != 1:
        return None
    text = values[0].strip()
    if re.fullmatch(r"[0-9]+", text):
        return now + timedelta(seconds=int(text))
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None or when <= now:
        return None
    return when


def _valid_update_id(record: dict, tick, last_id: Optional[int]) -> Optional[int]:
    """The book's ``lastUpdateId`` if it is structurally valid under the day's identity, else None."""
    if tick is None:
        return None
    book = parse_depth(base64.b64decode(record["body_b64"]))
    if not isinstance(book, Book) or classify_book(book, tick, last_id) != STRUCTURALLY_VALID:
        return None
    return book.last_update_id


def _tick_sizes(run_dir: Path, day: str, zero: ZeroSemantics) -> dict:
    """Pair -> tickSize for pairs whose identity that day passed; empty if none recorded."""
    for claim_path in (run_dir / "claims").glob(f"*/{IDENTITY}.json"):
        claim = json.loads(claim_path.read_bytes())
        if datetime.fromisoformat(claim["scheduled_utc"]).date().isoformat() != day:
            continue
        response = _response_path(run_dir, claim["slot"], IDENTITY)
        if not response.exists():
            return {}
        record = json.loads(response.read_bytes())
        if record["http_status"] != 200:
            return {}
        checked = check_identity(base64.b64decode(record["body_b64"]), zero)
        return {pair: ident.tick_size for pair, ident in checked.items() if ident.status == "OK"}
    return {}


def _identity_claimed(run_dir: Path, day: str) -> bool:
    """Whether that UTC day's identity request has a claim (it is then never sent again)."""
    for claim_path in (run_dir / "claims").glob(f"*/{IDENTITY}.json"):
        claim = json.loads(claim_path.read_bytes())
        if datetime.fromisoformat(claim["scheduled_utc"]).date().isoformat() == day:
            return True
    return False


def _evidence_abort(run_dir: Path, state: State, clock: Clock, path: Path) -> State:
    """An evidence file collision: log it and persist ABORTED_EVIDENCE (§4)."""
    _log(run_dir, clock, ABORTED_EVIDENCE, path=path.name)
    state = replace(state, abort=state.abort or ABORTED_EVIDENCE)
    save_state(run_dir / "state.json", state)
    return state


def _log(run_dir: Path, clock: Clock, event: str, name: str = "run_log.jsonl", **fields) -> None:
    """Append one fsynced line to the run log (or, without the lock, the contention log)."""
    line = json.dumps({"wall_utc": clock.wall().isoformat(), "event": event, **fields})
    with open(run_dir / name, "ab") as fh:
        fh.write(line.encode() + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


def _response_path(run_dir: Path, slot: int, name: str) -> Path:
    return run_dir / "responses" / str(slot) / f"{name}.json"


def _identity_path(run_dir: Path, day: str) -> Path:
    return run_dir / "identity" / f"identity_{day}.jsonl.gz"


def _json(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True).encode()


def _jsonl(docs: list[dict]) -> bytes:
    """Deterministic gzip JSONL: the same records always give the same bytes."""
    return gzip.compress(b"".join(_json(d) + b"\n" for d in docs), mtime=0)


if os.name == "nt":
    import msvcrt

    def _try_lock(fh) -> bool:
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fh) -> bool:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _unlock(fh) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
