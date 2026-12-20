"""Fast panel search agrees with the reference per-product path (plan §4.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.clock import HOUR
from tools.stat_combos.conditions import Rule
from tools.stat_combos.scoring import score_trial
from tools.stat_combos.search import build_panel, score_rules
from tools.stat_combos.trades import assign_folds, attempts, trade_outcomes

EDGES = pd.date_range("2026-01-01T00:00Z", periods=4, freq="100h")


def _frame(seed: int, n: int, gap_at: int | None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.date_range("2025-12-31T20:00Z", periods=n, freq="h")
    open_ = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    f = pd.DataFrame(
        {
            "start": start,
            "open": open_,
            "a": rng.integers(-1, 3, n).astype("int8"),
            "b": rng.integers(-1, 1, n).astype("int8"),
        }
    )
    if gap_at is not None:
        f.loc[gap_at, "open"] = np.nan
        f.loc[gap_at, ["a", "b"]] = -1
    return f


def _reference(
    frames: dict[str, pd.DataFrame], rule: Rule, h: int, cost: float
) -> tuple[np.ndarray, np.ndarray]:
    edges_ns = EDGES.as_unit("ns").asi8
    outs, folds = [], []
    for f in frames.values():
        entry_t = f["start"] + HOUR
        ok = f["open"].notna() & (entry_t >= EDGES[0]) & (entry_t < EDGES[-1])
        mask = ok.to_numpy().copy()
        for dim, level in rule:
            mask &= f[dim].to_numpy() == level
        slots = attempts(mask, h)
        o = trade_outcomes(f["open"].to_numpy(), slots, h, cost)
        e = (f["start"].iloc[slots] + HOUR).dt.as_unit("ns").astype("int64").to_numpy()
        x = e + h * 3_600_000_000_000
        outs.append(o)
        folds.append(assign_folds(e, x, edges_ns))
    return np.concatenate(outs), np.concatenate(folds)


@pytest.mark.parametrize("h", [1, 5, 24])
def test_panel_scores_match_reference(h: int) -> None:
    frames = {"X": _frame(1, 420, 50), "Y": _frame(2, 300, None), "Z": _frame(3, 5, None)}
    panel = build_panel(frames, ("a", "b"), (h,), EDGES, 0.006, warmup=0)
    rules = [(("a", 1),), (("a", 0), ("b", 0)), (("b", 0),)]
    rows = score_rules(panel, rules, (h,), n_family=10, min_total=5, min_per_fold=1)
    assert len(rows) == len(rules)
    for rule, row in zip(rules, rows):
        o, f = _reference(frames, rule, h, 0.006)
        ref = score_trial(o, f, 3, 10, 5, 1)
        assert row["label"] == ref.label
        assert row["fold_counts"] == list(ref.fold_counts)
        assert row["attempts"] == len(o)
        assert row["unscorable"] == int(np.isnan(o).sum())
        if ref.label != "INSUFFICIENT_SUPPORT":
            assert row["m"] == pytest.approx(ref.m)
            assert row["score"] == pytest.approx(ref.score)


def test_universal_warmup_blocks_early_slots_for_any_rule() -> None:
    f = _frame(4, 420, None)
    f["a"] = np.int8(1)  # a condition true everywhere, like a macro-only rule
    panel = build_panel({"X": f}, ("a", "b"), (1,), EDGES, 0.0, warmup=200)
    rows = score_rules(panel, [(("a", 1),)], (1,), n_family=10, min_total=1, min_per_fold=1)
    no_warm = build_panel({"X": f}, ("a", "b"), (1,), EDGES, 0.0, warmup=0)
    rows0 = score_rules(no_warm, [(("a", 1),)], (1,), n_family=10, min_total=1, min_per_fold=1)
    assert rows[0]["attempts"] < rows0[0]["attempts"]
    assert not panel.eligible[:200].any()
    assert panel.eligible[200:].any()
