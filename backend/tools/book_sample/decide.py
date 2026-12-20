"""§6 series, nearest-rank quantiles, coverage and the decision table (PROTOCOL_DRAFT_v5). Pure.

The decision is computed at S = $500 on both pairs. Rows are checked in table order; the first
match wins. Thresholds are compared on unrounded Decimal medians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Sequence

from tools.book_sample.book import STRUCTURALLY_VALID
from tools.book_sample.classify import Observation
from tools.book_sample.cost import COST
from tools.book_sample.identity import PAIRS

INF = Decimal("Infinity")
PRIMARY = 500
FAIL_BP = Decimal(46)
PASS_BP = Decimal(11)
MEDIAN = Decimal("0.5")
COVERAGE_PCT = 90
WEEKDAY_PCT = 75
COMPLETE = "COMPLETE"
PASS, FAIL, INCONCLUSIVE, INDETERMINATE = "PASS", "FAIL", "INCONCLUSIVE", "INDETERMINATE"


@dataclass(frozen=True)
class Decision:
    """The outcome, why, and the four medians it was decided on (None for an empty series)."""

    outcome: str
    reasons: tuple[str, ...] = ()
    medians: dict[tuple[str, str], Optional[Decimal]] = field(default_factory=dict)


def nearest_rank(values: Sequence[Decimal], q: Decimal) -> Optional[Decimal]:
    """The value at rank ceil(q * n) (minimum 1) of the ascending values; None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


def cost_or_inf(o: Observation, size: int) -> Decimal:
    """The book cost in bp, or +inf when no cost was computed."""
    c = o.costs.get(size)
    return c.book_bp if c is not None and c.status == COST else INF


def observed_series(obs: Sequence[Observation], pair: str, size: int) -> list[Decimal]:
    """Every structurally valid book of ``pair``: its cost, or +inf for a non-cost status."""
    return [
        cost_or_inf(o, size) for o in obs if o.pair == pair and o.book_class == STRUCTURALLY_VALID
    ]


def sensitivity_series(obs: Sequence[Observation], pair: str, size: int) -> list[Decimal]:
    """Every planned slot of ``pair``: its cost, or +inf from any class or status."""
    return [cost_or_inf(o, size) for o in obs if o.pair == pair]


def coverage(
    obs: Sequence[Observation], pair: str
) -> tuple[tuple[int, int], dict[str, tuple[int, int]]]:
    """(structurally valid, planned) overall and per UTC weekday name."""
    mine = [o for o in obs if o.pair == pair]
    by_day: dict[str, list[int]] = {}
    for o in mine:
        day = datetime.fromisoformat(o.scheduled_utc).strftime("%A")
        cell = by_day.setdefault(day, [0, 0])
        cell[0] += o.book_class == STRUCTURALLY_VALID
        cell[1] += 1
    valid = sum(o.book_class == STRUCTURALLY_VALID for o in mine)
    return (valid, len(mine)), {d: (v, n) for d, (v, n) in by_day.items()}


def decide(obs: Sequence[Observation], verified: bool, terminal_status: str) -> Decision:
    """The §6 decision table at S = $500 on both pairs."""
    medians = {
        (p, kind): nearest_rank(series(obs, p, PRIMARY), MEDIAN)
        for p in PAIRS
        for kind, series in (("observed", observed_series), ("sensitivity", sensitivity_series))
    }
    reasons = _indeterminate(obs, verified, terminal_status, medians)
    if reasons:
        return Decision(INDETERMINATE, tuple(reasons), medians)
    observed = [medians[(p, "observed")] for p in PAIRS]
    sensitivity = [medians[(p, "sensitivity")] for p in PAIRS]
    if any(m > FAIL_BP for m in observed):
        return Decision(FAIL, ("an observed median > 46 bp",), medians)
    if all(m <= PASS_BP for m in observed):
        if all(m <= PASS_BP for m in sensitivity):
            return Decision(PASS, (), medians)
        return Decision(
            INDETERMINATE, ("observed medians <= 11 bp but a sensitivity median > 11 bp",), medians
        )
    return Decision(INCONCLUSIVE, (), medians)


def _indeterminate(
    obs: Sequence[Observation],
    verified: bool,
    terminal_status: str,
    medians: dict[tuple[str, str], Optional[Decimal]],
) -> list[str]:
    """The first decision row: abort, failed verification, empty series or low coverage."""
    reasons = []
    if terminal_status != COMPLETE:
        reasons.append(f"run aborted: {terminal_status}")
    if not verified:
        reasons.append("evidence verification failed")
    for p in PAIRS:
        if medians[(p, "observed")] is None:
            reasons.append(f"{p}: observed series empty")
        (valid, planned), weekdays = coverage(obs, p)
        if valid * 100 < COVERAGE_PCT * planned:
            reasons.append(f"{p}: coverage {valid}/{planned} < 90%")
        for day, (v, n) in sorted(weekdays.items()):
            if v * 100 < WEEKDAY_PCT * n:
                reasons.append(f"{p}: {day} weekday coverage {v}/{n} < 75%")
    return reasons
