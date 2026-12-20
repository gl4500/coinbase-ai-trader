"""§6 quantity rule and book cost (PROTOCOL_DRAFT_v5 §6 steps 1-7). All arithmetic is Decimal."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Mapping, Optional, Sequence

Level = tuple[Decimal, Decimal]  # (price, quantity), both finite and > 0
BP = Decimal(10000)

COST = "COST"
DEPTH_EXHAUSTED = "DEPTH_EXHAUSTED"
QTY_ZERO = "QTY_ZERO"
QTY_FILTER_FAIL = "QTY_FILTER_FAIL"
FILTER_UNRESOLVED = "FILTER_UNRESOLVED"
NOTIONAL_PROXY_FAIL = "NOTIONAL_PROXY_FAIL"
NOTIONAL_PROXY_UNRESOLVED = "NOTIONAL_PROXY_UNRESOLVED"
NOTIONAL_PROXY_PASS = "NOTIONAL_PROXY_PASS"
NOTIONAL_ABSENT = "NOTIONAL_ABSENT"


@dataclass(frozen=True)
class LotFilter:
    """One of LOT_SIZE / MARKET_LOT_SIZE, already type-checked by the identity check (§2)."""

    min_qty: Decimal
    max_qty: Decimal
    step: Decimal
    max_zero_disables: bool = False  # sealed source says maxQty 0 = no upper limit (§2 R4)
    step_zero_disables: bool = False  # sealed source says stepSize 0 = no increment


@dataclass(frozen=True)
class Filters:
    """Effective quantity limits (§6 step 1). ``step``/``max_qty`` None means no limit."""

    status: str  # "OK" or FILTER_UNRESOLVED
    step: Optional[Decimal] = None
    min_qty: Decimal = Decimal(0)
    max_qty: Optional[Decimal] = None


@dataclass(frozen=True)
class CostResult:
    """Outcome for one (book, size). Cost fields are None unless ``status == COST``."""

    status: str
    q: Optional[Decimal] = None
    buy_vwap: Optional[Decimal] = None
    sell_vwap: Optional[Decimal] = None
    spend: Optional[Decimal] = None
    residual: Optional[Decimal] = None
    book_bp: Optional[Decimal] = None
    spread_bp: Optional[Decimal] = None
    impact_bp: Optional[Decimal] = None
    notional: Optional[str] = None


def effective_filters(lot: LotFilter, market_lot: Optional[LotFilter]) -> Filters:
    """Combine LOT_SIZE and an optional MARKET_LOT_SIZE (§6 step 1).

    A zero ``maxQty``/``stepSize`` disables that limit only if the filter's own flag says the sealed
    official source substantiates it (§2 R4, per filter and per field); otherwise FILTER_UNRESOLVED.
    The larger enabled step is used only if the smaller divides it exactly; else FILTER_UNRESOLVED.
    """
    lots = [f for f in (lot, market_lot) if f is not None]
    if any(_unresolved_zero(f) for f in lots):
        return Filters(FILTER_UNRESOLVED)
    steps = sorted(f.step for f in lots if f.step != 0)
    if len(steps) == 2 and steps[1] % steps[0] != 0:
        return Filters(FILTER_UNRESOLVED)
    maxes = [f.max_qty for f in lots if f.max_qty != 0]
    return Filters(
        "OK",
        step=steps[-1] if steps else None,
        min_qty=max(f.min_qty for f in lots),
        max_qty=min(maxes) if maxes else None,
    )


def book_cost(
    asks: Sequence[Level],
    bids: Sequence[Level],
    budget: Decimal,
    filters: Filters,
    notional_filters: Sequence[Mapping[str, object]],
) -> CostResult:
    """Round-trip book cost for spending ``budget`` USD (§6 steps 2-7).

    ``asks`` ascending and ``bids`` descending, as validated by the book checks (§5). Never raises
    for a structurally valid book; every non-cost outcome is a status.
    """
    if filters.status != "OK":
        return CostResult(filters.status)
    q_max = _affordable_qty(asks, budget)
    if q_max is None:
        return CostResult(DEPTH_EXHAUSTED)
    q = _round_down(q_max, filters.step)
    if q <= 0:
        return CostResult(QTY_ZERO)
    if q < filters.min_qty or (filters.max_qty is not None and q > filters.max_qty):
        return CostResult(QTY_FILTER_FAIL, q=q)
    spend = _walk_cost(asks, q)
    proceeds = _walk_cost(bids, q)
    if spend is None or proceeds is None:
        return CostResult(DEPTH_EXHAUSTED, q=q)
    notional = _notional_proxy(notional_filters, spend, proceeds)
    if notional not in (NOTIONAL_PROXY_PASS, NOTIONAL_ABSENT):
        return CostResult(notional, q=q)
    return _cost(asks[0][0], bids[0][0], q, spend, proceeds, budget, notional)


def _unresolved_zero(lot: LotFilter) -> bool:
    """A zero maxQty or stepSize whose 'disabled' reading is not substantiated."""
    return (lot.max_qty == 0 and not lot.max_zero_disables) or (
        lot.step == 0 and not lot.step_zero_disables
    )


def _affordable_qty(asks: Sequence[Level], budget: Decimal) -> Optional[Decimal]:
    """Max quantity ``budget`` buys from ``asks``; None if the asks cost less than ``budget`` (B1)."""
    remaining, qty = budget, Decimal(0)
    for price, size in asks:
        level_cost = price * size
        if level_cost >= remaining:
            return qty + remaining / price
        remaining -= level_cost
        qty += size
    return None


def _round_down(q: Decimal, step: Optional[Decimal]) -> Decimal:
    """floor(q / step) * step, or q unchanged when there is no step."""
    if step is None:
        return q
    return (q / step).to_integral_value(rounding=ROUND_FLOOR) * step


def _walk_cost(levels: Sequence[Level], q: Decimal) -> Optional[Decimal]:
    """Total price of exactly ``q`` taken from ``levels`` in order; None if they hold less than ``q``."""
    remaining, total = q, Decimal(0)
    for price, size in levels:
        take = min(size, remaining)
        total += take * price
        remaining -= take
        if remaining == 0:
            return total
    return None


def _notional_proxy(filters: Sequence[Mapping[str, object]], buy: Decimal, sell: Decimal) -> str:
    """Apply each market-applicable notional filter to both legs (§6 step 6)."""
    if not filters:
        return NOTIONAL_ABSENT
    for flt in filters:
        outcome = _one_notional(flt, (buy, sell))
        if outcome != NOTIONAL_PROXY_PASS:
            return outcome
    return NOTIONAL_PROXY_PASS


def _one_notional(flt: Mapping[str, object], legs: tuple[Decimal, Decimal]) -> str:
    """MIN_NOTIONAL uses ``applyToMarket`` for its min; NOTIONAL has separate min/max flags."""
    if flt["filterType"] == "MIN_NOTIONAL":
        checks = [("applyToMarket", "minNotional", "min")]
    else:
        checks = [
            ("applyMinToMarket", "minNotional", "min"),
            ("applyMaxToMarket", "maxNotional", "max"),
        ]
    for flag, field, kind in checks:
        if flag not in flt:
            return NOTIONAL_PROXY_UNRESOLVED
        if flt[flag] is not True:
            continue
        if field not in flt:
            return NOTIONAL_PROXY_UNRESOLVED
        bound = Decimal(str(flt[field]))
        if any((leg < bound) if kind == "min" else (leg > bound) for leg in legs):
            return NOTIONAL_PROXY_FAIL
    return NOTIONAL_PROXY_PASS


def _cost(
    best_ask: Decimal,
    best_bid: Decimal,
    q: Decimal,
    spend: Decimal,
    proceeds: Decimal,
    budget: Decimal,
    notional: str,
) -> CostResult:
    """Assemble the cost record (§6 step 7); bp values are unrounded."""
    mid = (best_bid + best_ask) / 2
    buy_vwap, sell_vwap = spend / q, proceeds / q
    book_bp = (buy_vwap - sell_vwap) / mid * BP
    spread_bp = (best_ask - best_bid) / mid * BP
    return CostResult(
        COST,
        q=q,
        buy_vwap=buy_vwap,
        sell_vwap=sell_vwap,
        spend=spend,
        residual=budget - spend,
        book_bp=book_bp,
        spread_bp=spread_bp,
        impact_bp=book_bp - spread_bp,
        notional=notional,
    )
