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
    grids = _load_grids(inputs.history_dir).grids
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


def _write_bars(path: Path, starts_s: list[int], close: list[float]) -> None:
    pd.DataFrame(
        {
            "start": starts_s,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1.0] * len(close),
        }
    ).to_parquet(path, index=False)


@pytest.mark.parametrize("order", ["unsorted", "duplicate"])
def test_loader_rejects_bad_source_order_instead_of_repairing_it(
    tmp_path: Path, order: str
) -> None:
    from tools.stat_combos.run import _load_grids

    t0 = int(pd.Timestamp("2026-01-01T00:00Z").timestamp())
    t1 = t0 + 3600
    starts = [t1, t0] if order == "unsorted" else [t0, t1, t1]
    _write_bars(tmp_path / "BAD-USD.parquet", starts, [1.0, 2.0, 999.0][: len(starts)])
    _write_bars(tmp_path / "OK-USD.parquet", [t0, t1], [1.0, 2.0])
    loaded = _load_grids(tmp_path)
    assert "BAD-USD" not in loaded.grids
    assert loaded.rejected == {"BAD-USD": "invalid_source_order"}
    assert "OK-USD" in loaded.grids
    assert {Path(k).name for k in loaded.digests} == {"BAD-USD.parquet", "OK-USD.parquet"}


def test_run_refuses_when_btc_history_is_invalid(inputs: RunConfig) -> None:
    t0 = int(pd.Timestamp("2026-01-01T00:00Z").timestamp())
    _write_bars(inputs.history_dir / "BTC-USD.parquet", [t0 + 3600, t0], [1.0, 2.0])
    with pytest.raises(ValueError):
        execute(inputs)


def test_manifest_hashes_every_history_file_read(inputs: RunConfig) -> None:
    t0 = int(pd.Timestamp("2026-09-01T00:00Z").timestamp())
    _write_bars(inputs.history_dir / "LATE-USD.parquet", [t0, t0 + 3600], [1.0, 2.0])
    run_dir = execute(inputs)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    keys = {Path(k).name for k in manifest["inputs"]}
    assert {
        "BTC-USD.parquet",
        "ETH-USD.parquet",
        "X-USD.parquet",
        "LATE-USD.parquet",
        "macro.parquet",
    } <= keys
    assert "LATE-USD" not in manifest["family_p"]["cohort"]


def test_macro_only_rule_cannot_enter_before_a_late_listing_warms_up(inputs: RunConfig) -> None:
    from tools.stat_combos.clock import P_START
    from tools.stat_combos.run import family_p_panel
    from tools.stat_combos.search import score_rules

    start = pd.date_range(P_START, "2026-10-02T23:00Z", freq="h")
    frame = pd.DataFrame({"start": start, "open": np.linspace(100, 110, len(start))})
    for d in DIMS:
        frame[d] = np.int8(0)  # every condition true: macro-only rules would fire at once
    panel = family_p_panel({"LATE-USD": frame}, inputs)
    assert not panel.eligible[:2160].any()
    assert panel.eligible[2160:].any()
    rows = score_rules(panel, [(("mvrv", 0),)], (24,), 10, 1, 1)
    first_entry_slot = 2160
    assert rows[0]["attempts"] <= (len(start) - first_entry_slot) // 24 + 1


def test_manifest_records_the_macro_bytes_actually_parsed(
    inputs: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from tools.stat_combos import run as run_mod

    original = hashlib.sha256(inputs.macro_path.read_bytes()).hexdigest()
    real = run_mod.macro_statistics

    def swap_then_compute(src: pd.DataFrame) -> pd.DataFrame:
        replaced = pd.read_parquet(inputs.macro_path)
        replaced["mvrv"] = replaced["mvrv"] + 100
        replaced.to_parquet(inputs.macro_path)
        return real(src)

    monkeypatch.setattr(run_mod, "macro_statistics", swap_then_compute)
    run_dir = execute(inputs)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["inputs"][str(inputs.macro_path)] == original
