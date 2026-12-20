"""Read-only trade snapshot, strict UTC eligibility and outcome validity (plan §2.2-§2.3).

Order is fixed: backup -> Q1 metadata (no outcome columns) -> eligibility and cohort -> (caller
fixes N_M) -> Q2 outcomes for eligible ids only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Optional, Sequence

import pandas as pd

M_START: Final[datetime] = datetime.fromisoformat("2026-04-12T00:00:00+00:00")
Q1: Final[str] = (
    "SELECT id, product_id, trigger_open, model_provenance, opened_at, closed_at "
    "FROM trades WHERE closed_at IS NOT NULL ORDER BY id"
)
Q2: Final[str] = (
    "SELECT t.id, t.usd_open, t.pnl_net, t.fee_rate "
    "FROM trades t JOIN eligible e ON e.id = t.id ORDER BY t.id"
)
Q2G: Final[str] = (
    "SELECT t.id, t.usd_open, t.usd_close, t.pnl "
    "FROM trades t JOIN eligible e ON e.id = t.id ORDER BY t.id"
)
FALLBACK_TRIGGER: Final[str] = "UNKNOWN"
SNAPSHOT_NAME: Final[str] = "trades_snapshot.db"
_PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parents[3]


class SnapshotError(Exception):
    """The snapshot could not be taken or verified safely."""


@dataclass(frozen=True)
class Metadata:
    cohort: pd.DataFrame
    exclusions: dict[str, int]
    q1_rows: int
    digest: str


@dataclass(frozen=True)
class Outcomes:
    frame: pd.DataFrame
    exclusions: dict[str, int]
    digest: str


@dataclass(frozen=True)
class FallbackSplit:
    cohort: pd.DataFrame
    fallback_ids: list[int]
    partial: int


def parse_utc(text: object) -> Optional[datetime]:
    """Tz-aware datetime for a str ISO-8601 value with a zero UTC offset, else None."""
    if not isinstance(text, str):
        return None
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        return None
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        return None
    return value


def eligibility(
    opened: Optional[datetime], closed: Optional[datetime], m_start: datetime, t_end: datetime
) -> str:
    """'eligible' or one exclusion reason, comparing parsed instants only."""
    if opened is None or closed is None:
        return "bad_timestamp"
    if opened < m_start:
        return "before_window"
    if opened >= t_end or closed > t_end:
        return "after_cutoff"
    if closed < opened:
        return "closed_before_open"
    return "eligible"


def outcome_return(usd_open: object, pnl_net: object) -> tuple[Optional[float], Optional[str]]:
    """(pnl_net / usd_open, None) when both are finite numbers and usd_open > 0, else (None, reason)."""
    if usd_open is None or pnl_net is None:
        return None, "null_outcome"
    if not _is_number(usd_open) or not _is_number(pnl_net):
        return None, "nonfinite_outcome"
    u, p = float(usd_open), float(pnl_net)
    if not (math.isfinite(u) and math.isfinite(p)):
        return None, "nonfinite_outcome"
    if u <= 0:
        return None, "nonpositive_denominator"
    return p / u, None


def gross_outcome_return(
    usd_open: object, usd_close: object, pnl: object, cost_per_side: float
) -> tuple[Optional[float], Optional[str]]:
    """((pnl - c * (usd_open + usd_close)) / usd_open, None) if valid, else (None, reason).

    Valid when all three are finite non-bool numbers, usd_open > 0 and usd_close >= 0 (amendment A1
    §3.4). The fee is the app's round_trip_fee formula at ``cost_per_side``.
    """
    values = (usd_open, usd_close, pnl)
    if any(v is None for v in values):
        return None, "null_outcome"
    if not all(_is_number(v) and math.isfinite(float(v)) for v in values):
        return None, "nonfinite_outcome"
    u, c, p = (float(v) for v in values)
    if u <= 0:
        return None, "nonpositive_denominator"
    if c < 0:
        return None, "negative_close"
    return (p - cost_per_side * (u + c)) / u, None


def is_fallback_entry(trigger_open: object, opened_at: object, closed_at: object) -> bool:
    """True for a row close_trade inserted without an open row: trigger 'UNKNOWN' and the same
    timestamp text in opened_at and closed_at (amendment A1 §3.2). Uses Q1 columns only."""
    return (
        trigger_open == FALLBACK_TRIGGER and isinstance(opened_at, str) and opened_at == closed_at
    )


def copy_verified_snapshot(src_dir: Path, out_dir: Path, expected_sha256: str) -> Path:
    """Copy pass 1's snapshot into ``out_dir`` and verify its SHA-256; the source is only read.

    Raises SnapshotError (removing a bad copy) if ``out_dir`` is inside the repository or equal to or
    inside ``src_dir`` (checked before anything is created), the copy already exists, the hash
    differs or the integrity check fails.
    """
    out_dir = Path(out_dir).resolve()
    if inside_repo(out_dir):
        raise SnapshotError(f"output inside the repository: {out_dir}")
    if is_within(out_dir, Path(src_dir)):
        raise SnapshotError(f"output at or inside the source archive: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / SNAPSHOT_NAME
    if copy.exists():
        raise SnapshotError(f"snapshot already exists: {copy}")
    shutil.copyfile(Path(src_dir) / SNAPSHOT_NAME, copy)
    if hashlib.sha256(copy.read_bytes()).hexdigest() != expected_sha256:
        copy.unlink()
        raise SnapshotError("snapshot SHA-256 differs from pass 1's manifest")
    con = sqlite3.connect(f"file:{copy.as_posix()}?mode=ro", uri=True)
    try:
        status = con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()
    if status != "ok":
        copy.unlink()
        raise SnapshotError(f"integrity check failed: {status}")
    return copy


def backup_db(db: Path, out_dir: Path) -> Path:
    """Online-backup ``db`` through a mode=ro connection into ``out_dir``; integrity-check the copy.

    The backup is transaction-consistent, so committed WAL content is included; the copy is switched
    to rollback-journal mode so it is one self-contained file. Raises SnapshotError
    if ``out_dir`` lies inside this repository (or a checkout containing it), the copy already
    exists, or the integrity check fails.
    """
    out_dir = Path(out_dir).resolve()
    if inside_repo(out_dir):
        raise SnapshotError(f"output inside the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / SNAPSHOT_NAME
    if copy.exists():
        raise SnapshotError(f"snapshot already exists: {copy}")
    src = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(copy)
    try:
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        status = dst.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        dst.close()
        src.close()
    if status != "ok":
        raise SnapshotError(f"integrity check failed: {status}")
    return copy


def load_metadata(copy: Path, m_start: datetime, t_end: datetime) -> Metadata:
    """Run Q1 on the snapshot copy and keep eligible rows; outcome columns are never selected."""
    con = sqlite3.connect(copy)
    try:
        rows = con.execute(Q1).fetchall()
    finally:
        con.close()
    keep, reasons = [], {}
    for row in rows:
        verdict = eligibility(parse_utc(row[4]), parse_utc(row[5]), m_start, t_end)
        if verdict == "eligible":
            keep.append(row)
        else:
            reasons[verdict] = reasons.get(verdict, 0) + 1
    cohort = pd.DataFrame(
        keep,
        columns=["id", "product_id", "trigger_open", "model_provenance", "opened_at", "closed_at"],
    )
    cohort["opened_at"] = pd.to_datetime([parse_utc(t) for t in cohort["opened_at"]], utc=True)
    cohort["closed_at"] = pd.to_datetime([parse_utc(t) for t in cohort["closed_at"]], utc=True)
    return Metadata(cohort, reasons, len(rows), _digest(rows))


def load_outcomes(copy: Path, ids: Sequence[int]) -> Outcomes:
    """Run Q2 for ``ids`` via a temporary table in the copy; validate each outcome."""
    con = sqlite3.connect(copy)
    try:
        con.execute("CREATE TEMP TABLE eligible (id INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO eligible VALUES (?)", [(int(i),) for i in ids])
        rows = con.execute(Q2).fetchall()
    finally:
        con.close()
    recs, reasons = [], {}
    for rid, usd_open, pnl_net, _fee in rows:
        ret, reason = outcome_return(usd_open, pnl_net)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        recs.append((rid, math.nan if ret is None else ret, reason))
    frame = pd.DataFrame(recs, columns=["id", "ret", "reason"])
    return Outcomes(frame, reasons, _digest(rows))


def split_fallback(copy: Path, meta: Metadata) -> FallbackSplit:
    """Remove fallback-entry rows from ``meta.cohort`` using raw Q1 text; count partial matches."""
    con = sqlite3.connect(copy)
    try:
        raw = {r[0]: r for r in con.execute(Q1).fetchall()}
    finally:
        con.close()
    fallback, partial = [], 0
    for rid in meta.cohort["id"]:
        _, _, trigger, _, opened, closed = raw[int(rid)]
        if is_fallback_entry(trigger, opened, closed):
            fallback.append(int(rid))
        elif trigger == FALLBACK_TRIGGER or (isinstance(opened, str) and opened == closed):
            partial += 1
    keep = meta.cohort[~meta.cohort["id"].isin(fallback)].reset_index(drop=True)
    return FallbackSplit(keep, fallback, partial)


def load_gross_outcomes(copy: Path, ids: Sequence[int], cost_per_side: float) -> Outcomes:
    """Run Q2G for ``ids`` via a temporary table in the copy; derive each net outcome."""
    con = sqlite3.connect(copy)
    try:
        con.execute("CREATE TEMP TABLE eligible (id INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO eligible VALUES (?)", [(int(i),) for i in ids])
        rows = con.execute(Q2G).fetchall()
    finally:
        con.close()
    recs, reasons = [], {}
    for rid, usd_open, usd_close, pnl in rows:
        ret, reason = gross_outcome_return(usd_open, usd_close, pnl, cost_per_side)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        recs.append((rid, math.nan if ret is None else ret, reason))
    frame = pd.DataFrame(recs, columns=["id", "ret", "reason"])
    return Outcomes(frame, reasons, _digest(rows))


def pass2_query_digests() -> dict[str, str]:
    """SHA-256 of the frozen query texts used by the family-M second pass."""
    return {name: hashlib.sha256(q.encode()).hexdigest() for name, q in (("Q1", Q1), ("Q2G", Q2G))}


def query_digests() -> dict[str, str]:
    """SHA-256 of the frozen query texts."""
    return {name: hashlib.sha256(q.encode()).hexdigest() for name, q in (("Q1", Q1), ("Q2", Q2))}


def _digest(rows: Sequence[tuple]) -> str:
    """SHA-256 of the canonical JSON of result rows."""
    text = json.dumps(
        [list(r) for r in rows], sort_keys=True, separators=(",", ":"), allow_nan=True
    )
    return hashlib.sha256(text.encode()).hexdigest()


def _is_number(value: object) -> bool:
    """True for int/float values that are not bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_within(path: Path, root: Path) -> bool:
    """True if ``path`` equals ``root`` or lies beneath it, after resolving and case-folding."""
    p = Path(os.path.normcase(Path(path).resolve()))
    r = Path(os.path.normcase(Path(root).resolve()))
    return p == r or r in p.parents


def inside_repo(path: Path) -> bool:
    """True if ``path`` is inside this checkout or any ancestor checkout holding AGENTS.md."""
    roots = [p for p in (_PACKAGE_ROOT, *_PACKAGE_ROOT.parents) if (p / "AGENTS.md").is_file()]
    return any(path == r or r in path.parents for r in roots)
