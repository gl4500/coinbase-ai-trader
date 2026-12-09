"""§5 parsing and single-book checks for `/api/v3/depth` and `/api/v3/time` bodies (PROTOCOL_DRAFT_v5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional, Sequence, Union

from tools.book_sample.cost import Level

PARSE_ERROR = "PARSE_ERROR"
INVALID_BOOK = "INVALID_BOOK"
STRUCTURALLY_VALID = "STRUCTURALLY_VALID"


@dataclass(frozen=True)
class Book:
    """A depth response that passed every §5 parsing rule. Bids and asks keep the venue's order."""

    last_update_id: int
    bids: list[Level]
    asks: list[Level]


def parse_depth(body: bytes) -> Union[Book, str]:
    """Parse a depth body, or return PARSE_ERROR (never raises).

    Requires a JSON object with ``lastUpdateId`` a non-bool integer >= 0, and ``bids``/``asks`` lists
    of exactly two strings, each a finite Decimal > 0. Empty sides parse; they fail classification.
    """
    try:
        doc = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return PARSE_ERROR
    if not isinstance(doc, dict) or not _is_count(doc.get("lastUpdateId")):
        return PARSE_ERROR
    bids, asks = _side(doc.get("bids")), _side(doc.get("asks"))
    if bids is None or asks is None:
        return PARSE_ERROR
    return Book(doc["lastUpdateId"], bids, asks)


def classify_book(book: Book, tick_size: Decimal, last_valid_update_id: Optional[int]) -> str:
    """INVALID_BOOK or STRUCTURALLY_VALID by the §5 single-book checks.

    ``last_valid_update_id`` is this pair's last structurally valid ``lastUpdateId`` (None if none yet).
    """
    if not book.bids or not book.asks:
        return INVALID_BOOK
    if not _strictly_ordered(book.bids, descending=True) or not _strictly_ordered(
        book.asks, descending=False
    ):
        return INVALID_BOOK
    if book.bids[0][0] >= book.asks[0][0]:
        return INVALID_BOOK
    if any(price % tick_size != 0 for price, _ in [*book.bids, *book.asks]):
        return INVALID_BOOK
    if last_valid_update_id is not None and book.last_update_id < last_valid_update_id:
        return INVALID_BOOK
    return STRUCTURALLY_VALID


def parse_server_time(body: bytes) -> Optional[int]:
    """``serverTime`` in ms from a `/time` body, or None if malformed (sets TIME_UNAVAILABLE)."""
    try:
        doc = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    value = doc.get("serverTime") if isinstance(doc, dict) else None
    return value if _is_count(value) else None


def _is_count(value: object) -> bool:
    """A JSON integer >= 0; bools are rejected."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _side(raw: object) -> Optional[list[Level]]:
    """A list of [price, qty] string pairs as Decimals, or None if any rule fails."""
    if not isinstance(raw, list):
        return None
    levels = []
    for entry in raw:
        if not (
            isinstance(entry, list) and len(entry) == 2 and all(isinstance(x, str) for x in entry)
        ):
            return None
        price, qty = _positive(entry[0]), _positive(entry[1])
        if price is None or qty is None:
            return None
        levels.append((price, qty))
    return levels


def _positive(text: str) -> Optional[Decimal]:
    """Finite Decimal > 0, else None."""
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() and value > 0 else None


def _strictly_ordered(levels: Sequence[Level], descending: bool) -> bool:
    """Strict ordering by price; a duplicate price fails."""
    prices = [p for p, _ in levels]
    pairs = zip(prices, prices[1:], strict=False)
    return all(a > b for a, b in pairs) if descending else all(a < b for a, b in pairs)
