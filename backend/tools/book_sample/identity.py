"""§2 daily identity checks on an `/api/v3/exchangeInfo` body (PROTOCOL_DRAFT_v5)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Mapping, Optional

from tools.book_sample.cost import LotFilter

PAIRS = {"BTCUSD": "BTC", "ETHUSD": "ETH"}
IDENTITY_FAIL = "IDENTITY_FAIL"
INVALID = "INVALID"
_LOT_FIELDS = ("minQty", "maxQty", "stepSize")
_NOTIONAL_TYPES = ("MIN_NOTIONAL", "NOTIONAL")
_NOTIONAL_AMOUNTS = ("minNotional", "maxNotional")
_NOTIONAL_FLAGS = ("applyToMarket", "applyMinToMarket", "applyMaxToMarket")


@dataclass(frozen=True)
class ZeroSemantics:
    """Which zero readings the sealed official documentation substantiates (§2 R4, Q2)."""

    lot_max: bool
    lot_step: bool
    market_max: bool
    market_step: bool


@dataclass(frozen=True)
class PairIdentity:
    """One pair-day's identity. Filter fields are set only when ``status == "OK"``."""

    status: str  # "OK" or IDENTITY_FAIL
    reason: Optional[str] = None
    tick_size: Optional[Decimal] = None
    lot: Optional[LotFilter] = None
    market_lot: Optional[LotFilter] = None
    market_lot_present: bool = False
    notional_filters: list[Mapping[str, object]] = field(default_factory=list)


def check_identity(body: bytes, zero: ZeroSemantics) -> dict[str, PairIdentity]:
    """Validate both pairs from one exchangeInfo body. Never raises.

    A body that is not a JSON object with a ``symbols`` list fails both pairs; a missing or invalid
    symbol fails only that pair. Nothing carries over from another day.
    """
    try:
        doc = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        doc = None
    symbols = doc.get("symbols") if isinstance(doc, dict) else None
    if not isinstance(symbols, list):
        return {pair: failed(INVALID) for pair in PAIRS}
    by_name = {s.get("symbol"): s for s in symbols if isinstance(s, dict)}
    return {pair: _check_pair(by_name.get(pair), base, zero) for pair, base in PAIRS.items()}


def failed(reason: str) -> PairIdentity:
    """An IDENTITY_FAIL with its reason (INVALID, RATE_LIMITED, INTERRUPTED, HTTP_ERROR, ...)."""
    return PairIdentity(IDENTITY_FAIL, reason=reason)


def _check_pair(
    sym: Optional[Mapping[str, object]], base: str, zero: ZeroSemantics
) -> PairIdentity:
    """All §2 rules for one symbol entry."""
    if sym is None or (sym.get("status"), sym.get("baseAsset"), sym.get("quoteAsset")) != (
        "TRADING",
        base,
        "USD",
    ):
        return failed(INVALID)
    filters = sym.get("filters")
    if not isinstance(filters, list):
        return failed(INVALID)
    by_type = {f.get("filterType"): f for f in filters if isinstance(f, dict)}
    tick = _decimal(by_type.get("PRICE_FILTER", {}).get("tickSize"))
    lot = _lot(by_type.get("LOT_SIZE"), zero.lot_max, zero.lot_step)
    market_present = "MARKET_LOT_SIZE" in by_type
    market = _lot(by_type.get("MARKET_LOT_SIZE"), zero.market_max, zero.market_step)
    notional = [by_type[t] for t in _NOTIONAL_TYPES if t in by_type]
    if tick is None or tick <= 0 or lot is None or (market_present and market is None):
        return failed(INVALID)
    if not all(_notional_typed(f) for f in notional):
        return failed(INVALID)
    return PairIdentity("OK", None, tick, lot, market, market_present, notional)


def _lot(
    raw: Optional[Mapping[str, object]], max_zero: bool, step_zero: bool
) -> Optional[LotFilter]:
    """A LotFilter if all three fields are finite decimal strings >= 0, else None."""
    if raw is None:
        return None
    values = [_decimal(raw.get(name)) for name in _LOT_FIELDS]
    if any(v is None or v < 0 for v in values):
        return None
    min_qty, max_qty, step = values
    return LotFilter(min_qty, max_qty, step, max_zero, step_zero)


def _notional_typed(flt: Mapping[str, object]) -> bool:
    """Present notional fields have the §2 types: amounts >= 0, flags bool, avgPriceMins int >= 0."""
    for name in _NOTIONAL_AMOUNTS:
        if name in flt and (_decimal(flt[name]) is None or _decimal(flt[name]) < 0):
            return False
    if any(name in flt and not isinstance(flt[name], bool) for name in _NOTIONAL_FLAGS):
        return False
    mins = flt.get("avgPriceMins", 0)
    return isinstance(mins, int) and not isinstance(mins, bool) and mins >= 0


def _decimal(raw: object) -> Optional[Decimal]:
    """A finite Decimal from a JSON string, else None (numbers are rejected: the venue sends strings)."""
    if not isinstance(raw, str):
        return None
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None
