"""Trade snapshot, strict UTC eligibility and outcome validity (plan §2.2-§2.3, C1/C6)."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tools.stat_combos.clock import T_END
from tools.stat_combos.snapshot import (
    M_START,
    SnapshotError,
    backup_db,
    eligibility,
    load_metadata,
    load_outcomes,
    outcome_return,
    parse_utc,
)

UTC = timezone.utc


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-10-03T00:00:00+00:00", datetime(2026, 10, 3, tzinfo=UTC)),
        ("2026-10-03T00:00:00Z", datetime(2026, 10, 3, tzinfo=UTC)),
        ("2026-10-02T23:59:59.999999+00:00", datetime(2026, 10, 2, 23, 59, 59, 999999, tzinfo=UTC)),
    ],
)
def test_parse_utc_accepts_zero_offset_forms(text: str, expected: datetime) -> None:
    assert parse_utc(text) == expected


@pytest.mark.parametrize(
    "bad", ["2026-10-03T00:00:00", "2026-10-03T05:00:00+05:00", "nope", 5, None, b"x"]
)
def test_parse_utc_rejects_naive_offset_and_non_strings(bad: object) -> None:
    assert parse_utc(bad) is None


def _t(text: str) -> datetime:
    value = parse_utc(text)
    assert value is not None
    return value


@pytest.mark.parametrize(
    "opened,closed,expected",
    [
        ("2026-04-12T00:00:00+00:00", "2026-04-12T01:00:00+00:00", "eligible"),
        ("2026-04-11T23:59:59+00:00", "2026-04-12T01:00:00+00:00", "before_window"),
        ("2026-10-02T22:00:00+00:00", "2026-10-03T00:00:00+00:00", "eligible"),
        ("2026-10-02T22:00:00+00:00", "2026-10-03T00:00:01+00:00", "after_cutoff"),
        ("2026-10-03T00:00:00+00:00", "2026-10-03T00:00:00+00:00", "after_cutoff"),
        ("2026-06-01T02:00:00+00:00", "2026-06-01T01:00:00+00:00", "closed_before_open"),
    ],
)
def test_eligibility_on_parsed_instants(opened: str, closed: str, expected: str) -> None:
    assert eligibility(_t(opened), _t(closed), M_START, T_END) == expected


def test_eligibility_bad_timestamp() -> None:
    assert eligibility(None, _t("2026-06-01T00:00:00Z"), M_START, T_END) == "bad_timestamp"


@pytest.mark.parametrize(
    "usd_open,pnl,reason",
    [
        (100.0, None, "null_outcome"),
        (None, 1.0, "null_outcome"),
        (100.0, float("nan"), "nonfinite_outcome"),
        (float("inf"), 1.0, "nonfinite_outcome"),
        (0.0, 1.0, "nonpositive_denominator"),
        (-5.0, 1.0, "nonpositive_denominator"),
        (100.0, "x", "nonfinite_outcome"),
    ],
)
def test_outcome_validity_reasons(usd_open: object, pnl: object, reason: str) -> None:
    assert outcome_return(usd_open, pnl) == (None, reason)


def test_outcome_return_valid() -> None:
    assert outcome_return(200.0, -3.0) == (-0.015, None)


_ROWS = [
    (
        1,
        "BTC-USD",
        "SCAN",
        "xgb",
        "2026-05-01T10:00:00+00:00",
        "2026-05-02T10:00:00+00:00",
        100.0,
        2.0,
        0.006,
    ),
    (
        2,
        "ETH-USD",
        "SCAN",
        None,
        "2026-10-02T22:00:00+00:00",
        "2026-10-03T00:00:01+00:00",
        100.0,
        99.0,
        0.006,
    ),
    (
        3,
        "BTC-USD",
        "WS",
        "xgb",
        "2026-03-01T10:00:00+00:00",
        "2026-03-02T10:00:00+00:00",
        100.0,
        5.0,
        0.006,
    ),
    (
        4,
        "SOL-USD",
        "SCAN",
        "xgb",
        "2026-06-01T10:00:00",
        "2026-06-02T10:00:00+00:00",
        100.0,
        1.0,
        0.006,
    ),
    (5, "SOL-USD", "WS", "xgb", "2026-06-01T10:00:00Z", "2026-06-03T10:00:00Z", 0.0, 1.0, 0.006),
    (6, "BTC-USD", "SCAN", "xgb", "2026-07-01T10:00:00+00:00", None, 100.0, None, 0.006),
]


def _db(tmp_path: Path) -> Path:
    path = tmp_path / "app.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        "CREATE TABLE trades (id INTEGER PRIMARY KEY, product_id TEXT, trigger_open TEXT,"
        " model_provenance TEXT, opened_at TEXT, closed_at TEXT, usd_open REAL, pnl_net REAL,"
        " fee_rate REAL)"
    )
    con.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?)", _ROWS)
    con.commit()
    return path


def test_backup_includes_committed_wal_rows_and_refuses_repo_outputs(tmp_path: Path) -> None:
    src = _db(tmp_path)
    keep_open = sqlite3.connect(src)  # holds the WAL so rows are not checkpointed
    keep_open.execute("PRAGMA wal_autocheckpoint=0")
    keep_open.execute(
        "INSERT INTO trades VALUES (7,'BTC-USD','SCAN','xgb','2026-08-01T00:00:00Z','2026-08-02T00:00:00Z',100,1,0.006)"
    )
    keep_open.commit()
    copy = backup_db(src, tmp_path / "out")
    n = sqlite3.connect(copy).execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    keep_open.close()
    assert n == 7
    repo_out = Path(__file__).resolve().parents[1] / "stat_combos_out"
    with pytest.raises(SnapshotError):
        backup_db(src, repo_out)


def test_metadata_then_outcomes_for_eligible_ids_only(tmp_path: Path) -> None:
    copy = backup_db(_db(tmp_path), tmp_path / "out")
    meta = load_metadata(copy, M_START, T_END)
    assert meta.cohort["id"].tolist() == [1, 5]
    assert meta.exclusions == {"after_cutoff": 1, "before_window": 1, "bad_timestamp": 1}
    assert "pnl_net" not in meta.cohort.columns and "usd_open" not in meta.cohort.columns
    assert len(meta.digest) == 64
    out = load_outcomes(copy, meta.cohort["id"].tolist())
    assert out.frame["id"].tolist() == [1, 5]
    assert out.frame.loc[0, "ret"] == pytest.approx(0.02)
    assert math.isnan(out.frame.loc[1, "ret"])
    assert out.frame.loc[1, "reason"] == "nonpositive_denominator"
    assert out.exclusions == {"nonpositive_denominator": 1}
    assert len(out.digest) == 64


def test_snapshot_is_a_single_self_contained_file(tmp_path: Path) -> None:
    copy = backup_db(_db(tmp_path), tmp_path / "out")
    mode = sqlite3.connect(copy).execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "delete"
    assert not copy.with_name(copy.name + "-wal").exists()
