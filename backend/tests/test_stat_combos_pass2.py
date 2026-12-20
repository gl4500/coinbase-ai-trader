"""Family-M second pass on outcome derived from gross pnl (amendment A1 rev 2, plan 99fab5a)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Callable, NoReturn

import pandas as pd
import pytest

from tests.test_stat_combos_run import DIMS, _history, _macro
from tools.stat_combos.conditions import trial_count
from tools.stat_combos.family_m import M_MAX_SIZE
from tools.stat_combos.pass2 import Pass2Config
from tools.stat_combos.run import RunConfig, execute
from tools.stat_combos.snapshot import Outcomes, SnapshotError

FALLBACK_EVERY = 40


def _db(path: Path) -> list[int]:
    """Trades with gross pnl, NULL pnl_net (as in the real table before November), and fallback rows."""
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE trades (id INTEGER PRIMARY KEY, product_id TEXT, trigger_open TEXT,"
        " model_provenance TEXT, opened_at TEXT, closed_at TEXT, usd_open REAL, usd_close REAL,"
        " pnl REAL, pnl_net REAL, fee_rate REAL)"
    )
    opened = pd.date_range("2026-04-12T05:00Z", "2026-09-30T00:00Z", freq="7h")
    rows, fallback = [], []
    for i, t in enumerate(opened, start=1):
        pnl = (i % 5) - 2.0
        if i % FALLBACK_EVERY == 0:
            ts = t.isoformat()
            rows.append(
                (i, "BTC-USD", "UNKNOWN", None, ts, ts, 100.0 + pnl, 100.0 + pnl, pnl, None, None)
            )
            fallback.append(i)
        else:
            close = (t + pd.Timedelta(hours=5)).isoformat()
            rows.append(
                (
                    i,
                    "BTC-USD",
                    "SCAN",
                    "xgb",
                    t.isoformat(),
                    close,
                    100.0,
                    100.0 + pnl,
                    pnl,
                    None,
                    None,
                )
            )
    con.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return fallback


@pytest.fixture()
def world(tmp_path: Path) -> dict:
    hist = tmp_path / "history"
    hist.mkdir()
    for i, p in enumerate(["BTC-USD", "ETH-USD", "X-USD"]):
        _history(hist, p, i)
    _macro(tmp_path / "macro.parquet")
    fallback = _db(tmp_path / "app.db")
    cfg1 = RunConfig(
        hist,
        tmp_path / "macro.parquet",
        tmp_path / "app.db",
        tmp_path / "out1",
        "p1",
        dims=DIMS,
        horizons=(24,),
        max_size=2,
    )
    pass1 = execute(cfg1)
    return {
        "tmp": tmp_path,
        "hist": hist,
        "macro": tmp_path / "macro.parquet",
        "pass1": pass1,
        "fallback": fallback,
    }


def _cfg(world: dict, pass1: Path | None = None, out: str = "out2") -> Pass2Config:
    return Pass2Config(
        pass1 or world["pass1"], world["hist"], world["macro"], world["tmp"] / out, "p2"
    )


def _tree_hash(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def _events(run_dir: Path) -> list[str]:
    return [json.loads(x)["event"] for x in (run_dir / "run_log.jsonl").read_text().splitlines()]


def test_pass2_runs_family_m_only_and_leaves_the_pass1_archive_unchanged(world: dict) -> None:
    from tools.stat_combos.pass2 import execute_family_m_pass2

    before = _tree_hash(world["pass1"])
    run_dir = execute_family_m_pass2(_cfg(world))
    assert _tree_hash(world["pass1"]) == before
    assert _events(run_dir) == ["MANIFEST_WRITTEN", "OUTCOMES_LOADED", "M_SCORED", "DONE"]
    man = json.loads((run_dir / "manifest.json").read_text())
    p1 = json.loads((world["pass1"] / "manifest.json").read_text())
    assert man["type"] == "stat_combos_family_m_pass2"
    assert man["pass1"]["run_id"] == world["pass1"].name
    assert man["pass1"]["snapshot_sha256"] == p1["snapshot"]["file_sha256"]
    assert man["fallback_excluded"] == len(world["fallback"])
    assert man["cohort_rows"] == p1["snapshot"]["eligible"] - len(world["fallback"])
    assert man["family_m"]["n"] == trial_count(man["family_m"]["dims"], M_MAX_SIZE, (0,))
    assert len(man["design_digest"]) == 64
    assert man["cost_per_side"] == 0.006
    trials = pd.read_parquet(run_dir / "trials.parquet")
    assert set(trials["family"]) == {"M"}
    assert len(trials) == man["family_m"]["n"]
    for c in (0.009, 0.004, 0.002):
        assert f"m_cost_{c}" in trials.columns
    scored = trials[trials["m"].notna()]
    assert (scored["m_cost_0.009"] < scored["m"]).all()
    assert (scored["m_cost_0.002"] > scored["m"]).all()
    results = json.loads((run_dir / "results.json").read_text())
    assert results["n"] == {"M": man["family_m"]["n"]}
    summary = (run_dir / "summary.md").read_text()
    assert "No result here is evidence" in summary and "hypothetical" in summary


def test_outcomes_are_read_only_for_the_reduced_cohort_after_the_manifest(
    world: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.stat_combos import pass2

    seen: list[list[int]] = []
    real = pass2.load_gross_outcomes

    def spy(copy: Path, ids: list[int], cost: float) -> Outcomes:
        assert (copy.parent / "manifest.json").exists()
        seen.append(list(ids))
        return real(copy, ids, cost)

    monkeypatch.setattr(pass2, "load_gross_outcomes", spy)
    pass2.execute_family_m_pass2(_cfg(world))
    assert seen and all(not set(ids) & set(world["fallback"]) for ids in seen)


def _tampered(world: dict, edit: Callable[[dict], None]) -> Path:
    dst = world["tmp"] / "pass1_copy"
    shutil.copytree(world["pass1"], dst)
    man = json.loads((dst / "manifest.json").read_text())
    edit(man)
    (dst / "manifest.json").write_text(json.dumps(man))
    return dst


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m["snapshot"].__setitem__("file_sha256", "0" * 64),
        lambda m: m["snapshot"].__setitem__("q1_digest", "0" * 64),
        lambda m: m["snapshot"].__setitem__("eligible", m["snapshot"]["eligible"] + 1),
        lambda m: m.__setitem__("type", "something_else"),
    ],
    ids=["snapshot_sha", "q1_digest", "eligible_count", "manifest_type"],
)
def test_pass2_refuses_before_any_outcome_when_pass1_identity_fails(
    world: dict, monkeypatch: pytest.MonkeyPatch, edit: Callable[[dict], None]
) -> None:
    from tools.stat_combos import pass2

    def never(*_a: object, **_k: object) -> NoReturn:
        raise AssertionError("outcomes read despite failed identity check")

    monkeypatch.setattr(pass2, "load_gross_outcomes", never)
    with pytest.raises(SnapshotError):
        pass2.execute_family_m_pass2(_cfg(world, _tampered(world, edit)))


def test_pass2_refuses_an_output_root_inside_the_repo(world: dict) -> None:
    from tools.stat_combos.pass2 import Pass2Config, execute_family_m_pass2

    bad = Pass2Config(
        world["pass1"],
        world["hist"],
        world["macro"],
        Path(__file__).resolve().parents[1] / "out",
        "p2",
    )
    with pytest.raises(SnapshotError):
        execute_family_m_pass2(bad)


def test_design_digest_changes_with_any_feature_code_fold_or_n() -> None:
    from tools.stat_combos.pass2 import design_digest

    cohort = pd.DataFrame(
        {
            "id": [1, 2],
            "opened_at": pd.to_datetime(["2026-05-01T00:00Z", "2026-08-01T00:00Z"], utc=True),
        }
    )
    feats = pd.DataFrame({"a": [0, 1], "b": [2, -1]})
    edges = pd.date_range("2026-04-12T00:00Z", "2026-10-03T00:00Z", periods=5)
    dims, codes = {"a": 2, "b": 3}, {"a": ["x", "y"]}
    base = design_digest(cohort, feats, edges, dims, codes, 7)
    assert len(base) == 64 and base == design_digest(cohort, feats, edges, dims, codes, 7)
    changed = feats.copy()
    changed.loc[1, "b"] = 0
    assert design_digest(cohort, changed, edges, dims, codes, 7) != base
    moved = cohort.assign(
        opened_at=pd.to_datetime(["2026-05-01T00:00Z", "2026-05-02T00:00Z"], utc=True)
    )
    assert design_digest(moved, feats, edges, dims, codes, 7) != base
    assert design_digest(cohort, feats, edges, dims, codes, 8) != base


@pytest.mark.parametrize("where", ["equal", "nested", "deeply_nested"])
def test_pass2_refuses_an_output_root_at_or_inside_the_pass1_archive(
    world: dict, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    from tools.stat_combos import pass2

    def never(*_a: object, **_k: object) -> NoReturn:
        raise AssertionError("outcomes read despite an overlapping output root")

    monkeypatch.setattr(pass2, "load_gross_outcomes", never)
    root = {
        "equal": world["pass1"],
        "nested": world["pass1"] / "nested_output",
        "deeply_nested": world["pass1"] / "a" / ".." / "b" / "c",
    }[where]
    before = sorted(p.relative_to(world["pass1"]) for p in world["pass1"].rglob("*"))
    hashes = _tree_hash(world["pass1"])
    cfg = pass2.Pass2Config(world["pass1"], world["hist"], world["macro"], root, "p2")
    with pytest.raises(SnapshotError):
        pass2.execute_family_m_pass2(cfg)
    assert sorted(p.relative_to(world["pass1"]) for p in world["pass1"].rglob("*")) == before
    assert _tree_hash(world["pass1"]) == hashes


def test_pass2_accepts_a_sibling_output_root(world: dict) -> None:
    from tools.stat_combos.pass2 import execute_family_m_pass2

    run_dir = execute_family_m_pass2(_cfg(world, out="out_sibling"))
    assert world["pass1"] not in run_dir.parents


def test_copy_verified_snapshot_refuses_a_destination_inside_the_source(world: dict) -> None:
    from tools.stat_combos.snapshot import copy_verified_snapshot

    man = json.loads((world["pass1"] / "manifest.json").read_text())
    sha = man["snapshot"]["file_sha256"]
    for dst in (world["pass1"], world["pass1"] / "inner"):
        with pytest.raises(SnapshotError):
            copy_verified_snapshot(world["pass1"], dst, sha)
    assert not (world["pass1"] / "inner").exists()
