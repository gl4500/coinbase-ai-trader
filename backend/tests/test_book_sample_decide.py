"""§6 series, nearest-rank quantiles, coverage and the decision table (PROTOCOL_DRAFT_v5). Pure; no I/O."""

from dataclasses import replace
from decimal import Decimal as D
from typing import Container, Optional

import pytest

from tests.test_book_sample_runner import SLOTS
from tools.book_sample.classify import Observation
from tools.book_sample.cost import CostResult
from tools.book_sample.decide import (
    INF,
    coverage,
    decide,
    nearest_rank,
    observed_series,
    sensitivity_series,
)

PAIRS = ("BTCUSD", "ETHUSD")


def _valid(i: int, pair: str, bp: str = "5", status: str = "COST") -> Observation:
    cost = CostResult(status, book_bp=D(bp) if status == "COST" else None)
    return Observation(
        i, pair, SLOTS[i].isoformat(), "FILE_COMPLETE", "STRUCTURALLY_VALID", costs={500: cost}
    )


def _missing(i: int, pair: str) -> Observation:
    return Observation(i, pair, SLOTS[i].isoformat(), "MISSED", "NO_RECORD", "MISSED")


def _run(
    bp: str = "5", missing: Container[int] = (), bps: Optional[dict[tuple[int, str], str]] = None
) -> list[Observation]:
    """All 1,344 slots for both pairs; ``missing`` slot indexes have no record."""
    out = []
    for i in range(len(SLOTS)):
        for p in PAIRS:
            if i in missing:
                out.append(_missing(i, p))
            else:
                out.append(_valid(i, p, (bps or {}).get((i, p), bp)))
    return out


def test_nearest_rank_examples() -> None:
    v = [D(x) for x in (5, 1, 4, 2, 3)]
    assert nearest_rank(v, D("0.5")) == 3
    assert nearest_rank(v, D("0.9")) == 5
    assert nearest_rank(v, D("0.01")) == 1
    assert nearest_rank([D(1), D(2)], D("0.5")) == 1
    assert nearest_rank([D(1), INF, D(2), INF], D("0.5")) == 2
    assert nearest_rank([D(1), INF, INF], D("0.5")) == INF
    assert nearest_rank([], D("0.5")) is None


def test_observed_series_is_valid_books_with_failures_as_infinity() -> None:
    obs = [
        _valid(0, "BTCUSD", "7"),
        _valid(1, "BTCUSD", status="DEPTH_EXHAUSTED"),
        _missing(2, "BTCUSD"),
        _valid(0, "ETHUSD", "9"),
    ]
    assert observed_series(obs, "BTCUSD", 500) == [D(7), INF]


@pytest.mark.parametrize(
    "status",
    [
        "DEPTH_EXHAUSTED",
        "QTY_ZERO",
        "QTY_FILTER_FAIL",
        "FILTER_UNRESOLVED",
        "NOTIONAL_PROXY_FAIL",
        "NOTIONAL_PROXY_UNRESOLVED",
    ],
)
def test_each_non_cost_status_is_infinity(status: str) -> None:
    assert observed_series([_valid(0, "BTCUSD", status=status)], "BTCUSD", 500) == [INF]


def test_a_non_cost_status_is_infinity_even_with_a_bp_value() -> None:
    o = replace(_valid(0, "BTCUSD"), costs={500: CostResult("NOTIONAL_PROXY_FAIL", book_bp=D(1))})
    assert observed_series([o], "BTCUSD", 500) == [INF]


def test_sensitivity_series_covers_every_planned_slot() -> None:
    obs = _run(missing={3, 4})
    s = sensitivity_series(obs, "BTCUSD", 500)
    assert len(s) == 1344
    assert s.count(INF) == 2


def test_coverage_counts_structurally_valid_over_exact_denominators() -> None:
    obs = _run(missing=set(range(96)))  # the whole first day
    total, by_weekday = coverage(obs, "BTCUSD")
    assert total == (1344 - 96, 1344)
    weekday = SLOTS[0].strftime("%A")
    assert by_weekday[weekday] == (96, 192)
    assert all(d == 192 for _, d in by_weekday.values())
    assert len(by_weekday) == 7


def _decide(obs: list[Observation], verified: bool = True, terminal: str = "COMPLETE") -> str:
    return decide(obs, verified=verified, terminal_status=terminal).outcome


def test_pass_needs_both_series_at_or_below_11bp() -> None:
    assert _decide(_run("11")) == "PASS"


def test_fail_when_either_observed_median_is_above_46bp() -> None:
    bps = {(i, "ETHUSD"): "46.0001" for i in range(len(SLOTS))}
    assert _decide(_run("5", bps=bps)) == "FAIL"


def test_exactly_46bp_is_not_fail() -> None:
    assert _decide(_run("46")) == "INCONCLUSIVE"


def test_between_thresholds_is_inconclusive() -> None:
    assert _decide(_run("20")) == "INCONCLUSIVE"


def test_sensitivity_above_11_with_observed_pass_is_indeterminate() -> None:
    # 126 of 1,344 slots missing (90.6% coverage). Per 100 slots: 9 missing, 41 at 30 bp, 50 at 5 bp.
    # Observed median 5 (650 of 1,218 at 5 bp); sensitivity median 30 (only 650 of 1,344 at 5 bp).
    missing = {i for i in range(1344) if i % 100 < 9}
    bps = {(i, p): "30" for i in range(1344) if 9 <= i % 100 < 50 for p in PAIRS}
    assert _decide(_run("5", missing=missing, bps=bps)) == "INDETERMINATE"


@pytest.mark.parametrize("terminal", ["ABORTED_BAN", "ABORTED_RATE", "ABORTED_EVIDENCE"])
def test_aborted_run_is_indeterminate(terminal: str) -> None:
    assert _decide(_run("5"), terminal=terminal) == "INDETERMINATE"


def test_failed_verification_is_indeterminate() -> None:
    assert _decide(_run("5"), verified=False) == "INDETERMINATE"


def test_empty_observed_series_is_indeterminate() -> None:
    obs = [o if o.pair == "BTCUSD" else _missing(o.slot, o.pair) for o in _run("5")]
    d = decide(obs, verified=True, terminal_status="COMPLETE")
    assert d.outcome == "INDETERMINATE"
    assert "ETHUSD: observed series empty" in d.reasons


def test_overall_coverage_below_90_percent_is_indeterminate() -> None:
    missing = {i for i in range(1344) if i % 10 == 0}  # 135 of 1344 = 10.04% missing
    assert _decide(_run("5", missing=missing)) == "INDETERMINATE"


def test_overall_coverage_at_90_percent_is_not_indeterminate() -> None:
    missing = {i * 10 for i in range(134)}  # 1,210 of 1,344 = 90.03%
    assert _decide(_run("5", missing=missing)) == "PASS"


def test_one_weekday_below_75_percent_is_indeterminate() -> None:
    # Day 0 plus one slot of day 7 (the same weekday): 95 of 192 = 49%; overall 1,247 = 92.8%.
    missing = set(range(96)) | {7 * 96}
    d = decide(_run("5", missing=missing), verified=True, terminal_status="COMPLETE")
    assert d.outcome == "INDETERMINATE"
    assert any("weekday" in r for r in d.reasons)


def test_decision_reports_medians_and_reasons() -> None:
    d = decide(_run("5"), verified=True, terminal_status="COMPLETE")
    assert d.outcome == "PASS"
    assert d.medians == {
        ("BTCUSD", "observed"): D(5),
        ("BTCUSD", "sensitivity"): D(5),
        ("ETHUSD", "observed"): D(5),
        ("ETHUSD", "sensitivity"): D(5),
    }
