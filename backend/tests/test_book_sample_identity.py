"""§2 daily identity checks on an exchangeInfo body (PROTOCOL_DRAFT_v5)."""

import copy
import json
from decimal import Decimal as D
from typing import Callable

import pytest

from tools.book_sample.cost import FILTER_UNRESOLVED, LotFilter, effective_filters
from tools.book_sample.identity import (
    IDENTITY_FAIL,
    PairIdentity,
    ZeroSemantics,
    check_identity,
)

ALL_ZERO_OK = ZeroSemantics(lot_max=True, lot_step=True, market_max=True, market_step=True)


def _symbol(sym: str, base: str, **over: object) -> dict:
    s = {
        "symbol": sym,
        "status": "TRADING",
        "baseAsset": base,
        "quoteAsset": "USD",
        "filters": [
            {"filterType": "PRICE_FILTER", "minPrice": "0.01", "maxPrice": "0", "tickSize": "0.01"},
            {
                "filterType": "LOT_SIZE",
                "minQty": "0.00001",
                "maxQty": "9000",
                "stepSize": "0.00001",
            },
            {"filterType": "MARKET_LOT_SIZE", "minQty": "0", "maxQty": "100", "stepSize": "0"},
            {
                "filterType": "NOTIONAL",
                "minNotional": "1.0",
                "applyMinToMarket": True,
                "maxNotional": "9000000",
                "applyMaxToMarket": False,
                "avgPriceMins": 5,
            },
        ],
    }
    s.update(over)
    return s


def _info(*symbols: dict) -> dict:
    return {"symbols": list(symbols or (_symbol("BTCUSD", "BTC"), _symbol("ETHUSD", "ETH")))}


def _check(doc: dict, zero: ZeroSemantics = ALL_ZERO_OK) -> dict[str, PairIdentity]:
    return check_identity(json.dumps(doc).encode(), zero)


def _filters(doc: dict, sym: int = 0) -> list[dict]:
    return doc["symbols"][sym]["filters"]


def test_valid_identity_records_filters() -> None:
    out = _check(_info())
    btc = out["BTCUSD"]
    assert btc.status == "OK"
    assert btc.tick_size == D("0.01")
    assert btc.lot == LotFilter(D("0.00001"), D("9000"), D("0.00001"), True, True)
    assert btc.market_lot == LotFilter(D("0"), D("100"), D("0"), True, True)
    assert btc.market_lot_present is True
    assert [f["filterType"] for f in btc.notional_filters] == ["NOTIONAL"]
    assert out["ETHUSD"].status == "OK"


def test_missing_symbol_fails_that_pair_only() -> None:
    out = _check(_info(_symbol("BTCUSD", "BTC")))
    assert out["BTCUSD"].status == "OK"
    assert out["ETHUSD"].status == IDENTITY_FAIL


@pytest.mark.parametrize(
    "over",
    [{"status": "BREAK"}, {"baseAsset": "ETH"}, {"quoteAsset": "USDT"}],
)
def test_status_and_assets(over: dict) -> None:
    assert (
        _check(_info(_symbol("BTCUSD", "BTC", **over), _symbol("ETHUSD", "ETH")))["BTCUSD"].status
        == IDENTITY_FAIL
    )


def _mutated(fn: Callable[[list[dict]], object]) -> str:
    doc = _info()
    fn(_filters(doc))
    return _check(doc)["BTCUSD"].status


@pytest.mark.parametrize(
    "fn",
    [
        lambda f: f.pop(0),  # no PRICE_FILTER
        lambda f: f[0].update(tickSize="0"),
        lambda f: f[0].update(tickSize="NaN"),
        lambda f: f.pop(1),  # no LOT_SIZE
        lambda f: f[1].pop("stepSize"),
        lambda f: f[1].update(minQty="-1"),
        lambda f: f[1].update(maxQty="x"),
        lambda f: f[1].update(maxQty=9000),
        lambda f: f[2].pop("minQty"),
        lambda f: f[3].update(minNotional="-1"),
        lambda f: f[3].update(applyMinToMarket="true"),
        lambda f: f[3].update(avgPriceMins=True),
        lambda f: f[3].update(avgPriceMins=-1),
        lambda f: f[3].update(avgPriceMins=5.0),
    ],
)
def test_identity_failures(fn: Callable[[list[dict]], object]) -> None:
    assert _mutated(fn) == IDENTITY_FAIL


def test_market_lot_absent_and_no_notional_are_valid_and_recorded() -> None:
    doc = _info()
    del _filters(doc)[2:]
    btc = _check(doc)["BTCUSD"]
    assert btc.status == "OK"
    assert btc.market_lot is None and btc.market_lot_present is False
    assert btc.notional_filters == []


def test_missing_apply_flag_is_not_an_identity_failure() -> None:
    assert _mutated(lambda f: f[3].pop("applyMaxToMarket")) == "OK"


def test_unparseable_body_fails_both_pairs() -> None:
    out = check_identity(b"nope", ALL_ZERO_OK)
    assert out["BTCUSD"].status == out["ETHUSD"].status == IDENTITY_FAIL


def test_zero_semantics_are_per_filter_and_per_field() -> None:
    # MARKET_LOT_SIZE stepSize is 0 in the fixture; only market_step governs it.
    doc = _info()
    zero = ZeroSemantics(lot_max=True, lot_step=True, market_max=True, market_step=False)
    btc = _check(doc, zero)["BTCUSD"]
    assert effective_filters(btc.lot, btc.market_lot).status == FILTER_UNRESOLVED
    zero = ZeroSemantics(lot_max=False, lot_step=False, market_max=False, market_step=True)
    btc = _check(doc, zero)["BTCUSD"]
    f = effective_filters(btc.lot, btc.market_lot)
    assert (f.status, f.step, f.max_qty) == ("OK", D("0.00001"), D("100"))


def test_input_not_mutated() -> None:
    doc = _info()
    before = copy.deepcopy(doc)
    _check(doc)
    assert doc == before
