"""§5 book class and flags, and §6 costs, for every planned (slot, pair) of a sealed run (v5).

Reads only the published evidence: the daily ledgers, slot files and identity files. Run it only on a
run that ``verify`` passed. Classes are checked in the §5 table order; the first match wins.
"""

from __future__ import annotations

import base64
import gzip
import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Optional

from tools.book_sample.book import (
    INVALID_BOOK,
    PARSE_ERROR,
    STRUCTURALLY_VALID,
    Book,
    classify_book,
    parse_depth,
    parse_server_time,
)
from tools.book_sample.cost import CostResult, book_cost, effective_filters
from tools.book_sample.identity import (
    IDENTITY_FAIL,
    PAIRS,
    PairIdentity,
    ZeroSemantics,
    check_identity,
    failed,
)

SIZES = (100, 500, 1500)
NO_RECORD = "NO_RECORD"
NOT_REQUESTED = "NOT_REQUESTED"
INTERRUPTED = "INTERRUPTED"
RATE_LIMITED = "RATE_LIMITED"
HTTP_ERROR = "HTTP_ERROR"
CLASSES = (
    NO_RECORD,
    NOT_REQUESTED,
    INTERRUPTED,
    RATE_LIMITED,
    HTTP_ERROR,
    PARSE_ERROR,
    IDENTITY_FAIL,
    INVALID_BOOK,
    STRUCTURALLY_VALID,
)
SLOW, CLOCK_SKEW, TIME_UNAVAILABLE, CLOCK_JUMP, UNPAIRED = (
    "SLOW",
    "CLOCK_SKEW",
    "TIME_UNAVAILABLE",
    "CLOCK_JUMP",
    "UNPAIRED",
)
FLAGS = (SLOW, CLOCK_SKEW, TIME_UNAVAILABLE, CLOCK_JUMP, UNPAIRED)
_LIMIT_S = Decimal(2)
_PAIR_GAP_S = Decimal(5)
_NS = Decimal(10**9)
_STOP = (418, 429)


@dataclass(frozen=True)
class Observation:
    """One planned (slot, pair): its class, flags, costs by size and the report-only measurements."""

    slot: int
    pair: str
    scheduled_utc: str
    status: str
    book_class: str
    reason: Optional[str] = None
    flags: tuple[str, ...] = ()
    costs: dict[int, CostResult] = field(default_factory=dict)
    depth_seconds: Optional[Decimal] = None
    depth_mono_start_ns: Optional[int] = None
    skew_seconds: Optional[Decimal] = None
    used_weight: Optional[int] = None


def classify_run(run_dir: Path, record_path: Path, zero: ZeroSemantics) -> list[Observation]:
    """Every planned (slot, pair) in slot order, BTCUSD before ETHUSD."""
    slots = json.loads(record_path.read_bytes())["slots"]
    statuses = _ledger_statuses(run_dir)
    identities: dict[str, dict[str, PairIdentity]] = {}
    last_valid: dict[str, int] = {}
    out = []
    for i, scheduled in enumerate(slots):
        status = statuses[i]
        if status not in ("FILE_COMPLETE", "FILE_PARTIAL"):
            out += [Observation(i, p, scheduled, status, NO_RECORD, status) for p in PAIRS]
            continue
        head, *records = _lines(run_dir / "slots" / f"slot_{i:04d}.jsonl.gz")
        by_name = {r["name"]: r for r in records}
        ident = _identity(run_dir, head["identity_file"], identities, zero)
        jump = _clock_jump([*_identity_in_slot(run_dir, head, i), *records])
        time_flags, skew = _time(by_name.get("time"))
        pair_obs = []
        for pair in PAIRS:
            o = _observe(i, pair, scheduled, status, by_name[f"depth_{pair}"], ident[pair])
            o = _book(o, by_name[f"depth_{pair}"], ident[pair], last_valid)
            if o.book_class == STRUCTURALLY_VALID:
                flags = [*time_flags, *([CLOCK_JUMP] if jump else [])]
                if o.depth_seconds is not None and o.depth_seconds > _LIMIT_S:
                    flags.append(SLOW)
                o = replace(o, flags=tuple(flags), skew_seconds=skew)
            pair_obs.append(o)
        out += _pair(pair_obs)
    return out


def _observe(
    slot: int, pair: str, scheduled: str, status: str, r: dict, ident: PairIdentity
) -> Observation:
    """The classes decided by the request outcome and the pair-day identity (§5 rows 2-7)."""
    base = Observation(slot, pair, scheduled, status, "")
    rs = r["request_status"]
    if rs == "NOT_REQUESTED":
        return replace(base, book_class=NOT_REQUESTED, reason=r["reason"])
    if rs == "INTERRUPTED_UNKNOWN":
        return replace(base, book_class=INTERRUPTED)
    base = replace(
        base,
        depth_seconds=Decimal(r["mono_end_ns"] - r["mono_start_ns"]) / _NS,
        depth_mono_start_ns=r["mono_start_ns"],
        used_weight=_used_weight(r["headers"]),
    )
    if rs == "RESPONSE" and r["http_status"] in _STOP:
        return replace(base, book_class=RATE_LIMITED, reason=str(r["http_status"]))
    if rs != "RESPONSE" or r["http_status"] != 200:
        error = r.get("exception") or {}
        reason = error.get("class") if rs == "EXCEPTION" else str(r["http_status"])
        return replace(base, book_class=HTTP_ERROR, reason=reason)
    if not isinstance(parse_depth(base64.b64decode(r["body_b64"])), Book):
        return replace(base, book_class=PARSE_ERROR)
    if ident.status != "OK":
        return replace(base, book_class=IDENTITY_FAIL, reason=ident.reason)
    return base


def _book(o: Observation, r: dict, ident: PairIdentity, last_valid: dict[str, int]) -> Observation:
    """§5 single-book checks, then §6 costs at every size for a structurally valid book."""
    if o.book_class:
        return o
    book = parse_depth(base64.b64decode(r["body_b64"]))
    cls = classify_book(book, ident.tick_size, last_valid.get(o.pair))
    if cls != STRUCTURALLY_VALID:
        return replace(o, book_class=cls)
    last_valid[o.pair] = book.last_update_id
    filters = effective_filters(ident.lot, ident.market_lot if ident.market_lot_present else None)
    costs = {
        s: book_cost(book.asks, book.bids, Decimal(s), filters, ident.notional_filters)
        for s in SIZES
    }
    return replace(o, book_class=STRUCTURALLY_VALID, costs=costs)


def _pair(obs: list[Observation]) -> list[Observation]:
    """Second pass: UNPAIRED from the other pair's class, or depth starts > 5 s apart."""
    out = []
    for o in obs:
        other = next(x for x in obs if x.pair != o.pair)
        if o.book_class == STRUCTURALLY_VALID and (
            other.book_class != STRUCTURALLY_VALID
            or abs(Decimal(o.depth_mono_start_ns - other.depth_mono_start_ns)) / _NS > _PAIR_GAP_S
        ):
            o = replace(o, flags=(*o.flags, UNPAIRED))
        out.append(o)
    return out


def _time(r: Optional[dict]) -> tuple[list[str], Optional[Decimal]]:
    """TIME_UNAVAILABLE, or CLOCK_SKEW against that `/time` request's own wall midpoint."""
    ok = r is not None and r["request_status"] == "RESPONSE" and r["http_status"] == 200
    server_ms = parse_server_time(base64.b64decode(r["body_b64"])) if ok else None
    if server_ms is None:
        return [TIME_UNAVAILABLE], None
    start = datetime.fromisoformat(r["wall_start_utc"])
    end = datetime.fromisoformat(r["wall_end_utc"])
    mid_ms = (Decimal(str(start.timestamp())) + Decimal(str(end.timestamp()))) * 500
    skew = (Decimal(server_ms) - mid_ms) / 1000
    return ([CLOCK_SKEW] if abs(skew) > _LIMIT_S else []), skew


def _clock_jump(records: list[dict]) -> bool:
    """The wall clock moved > 2 s against the monotonic clock within the slot's issued requests."""
    points = []
    for r in records:
        if "mono_start_ns" in r:
            points.append((r["wall_start_utc"], r["mono_start_ns"]))
            points.append((r["wall_end_utc"], r["mono_end_ns"]))
    if not points:
        return False
    w0, m0 = datetime.fromisoformat(points[0][0]), points[0][1]
    for w, m in points[1:]:
        wall = Decimal(str((datetime.fromisoformat(w) - w0).total_seconds()))
        if abs(wall - Decimal(m - m0) / _NS) > _LIMIT_S:
            return True
    return False


def _identity(
    run_dir: Path,
    name: Optional[str],
    cache: dict[str, dict[str, PairIdentity]],
    zero: ZeroSemantics,
) -> dict[str, PairIdentity]:
    """The pair-day identity from the slot's identity file (§2, §3e)."""
    if name is None:
        return {p: failed("MISSING") for p in PAIRS}
    if name not in cache:
        r = _lines(run_dir / "identity" / name)[1]
        if r["request_status"] == "INTERRUPTED_UNKNOWN":
            cache[name] = {p: failed(INTERRUPTED) for p in PAIRS}
        elif r["request_status"] == "RESPONSE" and r["http_status"] in _STOP:
            cache[name] = {p: failed(RATE_LIMITED) for p in PAIRS}
        elif r["request_status"] != "RESPONSE" or r["http_status"] != 200:
            cache[name] = {p: failed(HTTP_ERROR) for p in PAIRS}
        else:
            cache[name] = check_identity(base64.b64decode(r["body_b64"]), zero)
    return cache[name]


def _identity_in_slot(run_dir: Path, head: dict, slot: int) -> list[dict]:
    """The identity request records when the day's identity ran in this slot's firing."""
    name = head.get("identity_file")
    if not name:
        return []
    ident_head, *records = _lines(run_dir / "identity" / name)
    return records if ident_head.get("slot") == slot else []


def _ledger_statuses(run_dir: Path) -> dict[int, str]:
    statuses = {}
    for path in sorted((run_dir / "ledger").glob("ledger_*.json")):
        for e in json.loads(path.read_bytes())["slots"]:
            statuses[e["slot"]] = e["status"]
    return statuses


def _used_weight(headers: list) -> Optional[int]:
    values = [v for k, v in headers if k.lower() == "x-mbx-used-weight-1m"]
    return int(values[0]) if len(values) == 1 and values[0].strip().isdigit() else None


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
