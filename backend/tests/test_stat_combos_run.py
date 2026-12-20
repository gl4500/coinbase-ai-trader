"""End-to-end orchestration on synthetic inputs (plan §6-§7)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.clock import T_END
from tools.stat_combos.run import RunConfig, _load_grids, execute
from tools.stat_combos.snapshot import SnapshotError

DIMS = {"ret_24": 3, "mvrv": 3, "mvrv_lt1": 1}


def _history(dirpath: Path, product: str, seed: int, extra_after_cutoff: bool = True) -> None:
    rng = np.random.default_rng(seed)
    start = pd.date_range("2025-04-14T00:00Z", "2026-10-04T00:00Z", freq="h")
    close = 100 * np.exp(rng.normal(0, 0.005, len(start)).cumsum())
    df = pd.DataFrame(
        {
            "start": (start.as_unit("s").asi8).astype("int64"),
            "open": close,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": rng.uniform(1, 2, len(start)),
        }
    )
    if extra_after_cutoff:
        df.loc[df["start"] >= int(T_END.timestamp()), ["open", "close"]] = 1e9
    df.to_parquet(dirpath / f"{product}.parquet", index=False)


def _macro(path: Path) -> None:
    idx = pd.date_range("2025-01-01", "2026-09-25", freq="D")
    rng = np.random.default_rng(9)
    spx = 5000 * np.exp(rng.normal(0, 0.01, len(idx)).cumsum())
    spx[idx.dayofweek >= 5] = np.nan
    pd.DataFrame(
        {
            "btc": 80000 * np.exp(rng.normal(0, 0.02, len(idx)).cumsum()),
            "spx": spx,
            "dxy": 100 + rng.normal(0, 1, len(idx)),
            "real_yield": 2 + rng.normal(0, 0.1, len(idx)),
            "mvrv": 0.9 + 0.5 * np.sin(np.arange(len(idx)) / 40),
        },
        index=idx,
    ).to_parquet(path)


def _db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE trades (id INTEGER PRIMARY KEY, product_id TEXT, trigger_open TEXT,"
        " model_provenance TEXT, opened_at TEXT, closed_at TEXT, usd_open REAL, pnl_net REAL, fee_rate REAL)"
    )
    opened = pd.date_range("2026-04-12T05:00Z", "2026-09-30T00:00Z", freq="7h")
    rows = [
        (
            i,
            "BTC-USD",
            "SCAN",
            "xgb",
            t.isoformat(),
            (t + pd.Timedelta(hours=5)).isoformat(),
            100.0,
            (i % 5) - 2.0,
            0.006,
        )
        for i, t in enumerate(opened, start=1)
    ]
    con.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


@pytest.fixture()
def inputs(tmp_path: Path) -> RunConfig:
    hist = tmp_path / "history"
    hist.mkdir()
    for i, p in enumerate(["BTC-USD", "ETH-USD", "X-USD"]):
        _history(hist, p, i)
    _macro(tmp_path / "macro.parquet")
    _db(tmp_path / "app.db")
    return RunConfig(
        hist,
        tmp_path / "macro.parquet",
        tmp_path / "app.db",
        tmp_path / "out",
        "deadbeef",
        dims=DIMS,
        horizons=(24,),
        max_size=2,
    )


def test_loader_never_keeps_a_bar_closing_after_the_cutoff(inputs: RunConfig) -> None:
    grids = _load_grids(inputs.history_dir)
    for g in grids.values():
        assert g["start"].max() == pd.Timestamp("2026-10-02T23:00Z")
        assert g["close"].max() < 1e9


def test_execute_writes_manifest_before_outcomes_and_all_trials(inputs: RunConfig) -> None:
    run_dir = execute(inputs)
    events = [json.loads(x)["event"] for x in (run_dir / "run_log.jsonl").read_text().splitlines()]
    assert events == ["MANIFEST_WRITTEN", "OUTCOMES_LOADED", "P_SCORED", "M_SCORED", "DONE"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["family_p"]["n"] == (3 + 3 + 1) + (9 + 3 + 3)
    assert manifest["family_p"]["cohort"] == ["BTC-USD", "ETH-USD", "X-USD"]
    assert manifest["n_total"] == manifest["family_p"]["n"] + manifest["family_m"]["n"]
    trials = pd.read_parquet(run_dir / "trials.parquet")
    assert len(trials) == manifest["n_total"]
    assert set(trials["label"]) <= {"INSUFFICIENT_SUPPORT", "CANDIDATE", "NOT_SELECTED"}
    results = json.loads((run_dir / "results.json").read_text())
    assert results["n"]["total"] == manifest["n_total"]
    assert "No result here is evidence" in (run_dir / "summary.md").read_text()


def test_execute_refuses_an_output_root_inside_the_repo(inputs: RunConfig) -> None:
    bad = RunConfig(
        inputs.history_dir,
        inputs.macro_path,
        inputs.db_path,
        Path(__file__).resolve().parents[1] / "out",
        "x",
        dims=DIMS,
        horizons=(24,),
        max_size=2,
    )
    with pytest.raises(SnapshotError):
        execute(bad)


def test_descriptive_table_skips_a_family_m_proposal(inputs: RunConfig) -> None:
    from tools.stat_combos.run import _descriptive
    from tools.stat_combos.scoring import RuleScore

    frames = {"BTC-USD": pd.DataFrame({"start": [], "open": []})}
    p = pd.DataFrame({"rule": [], "label": [], "score": []})
    m_prop = RuleScore("dxy_chg20=1", 1, 0, "M", "CANDIDATE", 9.0)
    assert _descriptive(frames, inputs, p, m_prop) == []
