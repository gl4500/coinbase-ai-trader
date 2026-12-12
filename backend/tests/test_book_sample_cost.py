"""§6 quantity rule and book cost for the Binance.US book sample (PROTOCOL_DRAFT_v5, c9854365)."""

from decimal import Decimal as D

import pytest

from tools.book_sample.cost import LotFilter, book_cost, effective_filters


def _lot(min_qty: str, max_qty: str, step: str, zero_disables: bool = True) -> LotFilter:
    """A lot filter whose zero maxQty/stepSize readings are (or are not) substantiated."""
    return LotFilter(D(min_qty), D(max_qty), D(step), zero_disables, zero_disables)


NO_LIMITS = effective_filters(_lot("0", "0", "1"), None)


def _levels(*pairs: tuple[object, object]) -> list[tuple[D, D]]:
    return [(D(str(p)), D(str(q))) for p, q in pairs]


def test_r1_regression_uses_the_rounded_quantity_on_both_legs() -> None:
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [])
    assert r.status == "COST"
    assert r.q == D("1")
    assert r.buy_vwap == D("100")
    assert r.spend == D("100")
    assert r.residual == D("20")
    assert r.sell_vwap == D("99")
    # v1 error: 120 / 1.1 as the buy price; it must not be what we compute.
    assert r.buy_vwap != D("120") / D("1.1")


def test_r1_cost_split_into_spread_and_impact() -> None:
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [])
    mid = D("99.5")
    assert r.book_bp == (D("100") - D("99")) / mid * 10000
    assert r.spread_bp == (D("100") - D("99")) / mid * 10000
    assert r.impact_bp == r.book_bp - r.spread_bp


def test_b1_budget_beyond_returned_asks_is_depth_exhausted_not_a_smaller_cost() -> None:
    f = effective_filters(_lot("0", "0", "0.01"), None)
    r = book_cost(_levels((100, 1)), _levels(("99.99", 1)), D("500"), f, [])
    assert r.status == "DEPTH_EXHAUSTED"
    assert r.book_bp is None


def test_b2_zero_quantity_after_rounding_is_qty_zero_without_division() -> None:
    r = book_cost(_levels((1000, 5)), _levels((999, 5)), D("100"), NO_LIMITS, [])
    assert r.status == "QTY_ZERO"
    assert r.buy_vwap is None


def test_bid_side_running_out_is_depth_exhausted() -> None:
    r = book_cost(_levels((100, 10)), _levels((99, "0.5")), D("100"), NO_LIMITS, [])
    assert r.status == "DEPTH_EXHAUSTED"


@pytest.mark.parametrize(
    "min_qty, max_qty, status",
    [("2", "0", "QTY_FILTER_FAIL"), ("0", "0.5", "QTY_FILTER_FAIL"), ("1", "1", "COST")],
)
def test_quantity_filters(min_qty: str, max_qty: str, status: str) -> None:
    f = effective_filters(_lot(min_qty, max_qty, "1"), None)
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), f, [])
    assert r.status == status


def test_effective_step_is_the_larger_when_the_smaller_divides_it() -> None:
    f = effective_filters(
        _lot("0.1", "10", "0.01"),
        _lot("0.2", "5", "0.05"),
    )
    assert (f.status, f.step, f.min_qty, f.max_qty) == ("OK", D("0.05"), D("0.2"), D("5"))


def test_effective_step_that_does_not_divide_is_filter_unresolved() -> None:
    f = effective_filters(
        _lot("0", "0", "0.03"),
        _lot("0", "0", "0.02"),
    )
    assert f.status == "FILTER_UNRESOLVED"
    r = book_cost(_levels((100, 1)), _levels((99, 1)), D("50"), f, [])
    assert r.status == "FILTER_UNRESOLVED"


def test_zero_max_or_step_is_unresolved_unless_zero_semantics_substantiated() -> None:
    f = effective_filters(_lot("0", "0", "1", zero_disables=False), None)
    assert f.status == "FILTER_UNRESOLVED"
    f = effective_filters(_lot("0", "0", "0"), None)
    assert (f.status, f.step, f.max_qty) == ("OK", None, None)


def test_no_step_uses_q_max_unrounded() -> None:
    f = effective_filters(_lot("0", "0", "0"), None)
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), f, [])
    assert r.status == "COST"
    assert r.q == D("1.1")
    assert r.residual == 0


def _notional(**kw: object) -> dict:
    return {"filterType": "NOTIONAL", "avgPriceMins": 5, **kw}


def test_notional_proxy_checks_both_legs_separately() -> None:
    # buy leg 100, sell leg 99: a min of 99.5 passes the buy leg and fails the sell leg.
    flt = _notional(
        minNotional="99.5", applyMinToMarket=True, maxNotional="1000", applyMaxToMarket=True
    )
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert r.status == "NOTIONAL_PROXY_FAIL"


def test_notional_proxy_pass_is_labelled_and_not_applied_when_flags_say_not_market() -> None:
    flt = _notional(
        minNotional="99.5", applyMinToMarket=False, maxNotional="1", applyMaxToMarket=False
    )
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert (r.status, r.notional) == ("COST", "NOTIONAL_PROXY_PASS")
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [])
    assert (r.status, r.notional) == ("COST", "NOTIONAL_ABSENT")


def test_max_notional_applies_to_the_buy_leg() -> None:
    flt = _notional(
        minNotional="0", applyMinToMarket=True, maxNotional="99.9", applyMaxToMarket=True
    )
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert r.status == "NOTIONAL_PROXY_FAIL"


def test_min_notional_filter_uses_apply_to_market() -> None:
    flt = {
        "filterType": "MIN_NOTIONAL",
        "minNotional": "99.5",
        "applyToMarket": True,
        "avgPriceMins": 5,
    }
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert r.status == "NOTIONAL_PROXY_FAIL"


def test_missing_applicability_flag_is_unresolved() -> None:
    flt = _notional(minNotional="1", maxNotional="1000", applyMaxToMarket=True)
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert r.status == "NOTIONAL_PROXY_UNRESOLVED"


@pytest.mark.parametrize(
    "flt",
    [
        {"filterType": "MIN_NOTIONAL", "applyToMarket": True, "avgPriceMins": 5},
        _notional(applyMinToMarket=True, applyMaxToMarket=True),
        _notional(minNotional="1", applyMinToMarket=True, applyMaxToMarket=True),
        _notional(maxNotional="1000", applyMinToMarket=True, applyMaxToMarket=True),
    ],
    ids=["min_notional_no_min", "notional_no_amounts", "notional_no_max", "notional_no_min"],
)
def test_applicable_bound_missing_is_unresolved_never_a_cost(flt: dict) -> None:
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert r.status == "NOTIONAL_PROXY_UNRESOLVED"
    assert r.book_bp is None


@pytest.mark.parametrize(
    "flt",
    [
        {"filterType": "MIN_NOTIONAL", "applyToMarket": False, "avgPriceMins": 5},
        _notional(applyMinToMarket=False, applyMaxToMarket=False),
    ],
    ids=["min_notional_disabled", "notional_disabled"],
)
def test_disabled_bound_missing_is_not_applied(flt: dict) -> None:
    r = book_cost(_levels((100, 1), (200, 1)), _levels((99, 2)), D("120"), NO_LIMITS, [flt])
    assert (r.status, r.notional) == ("COST", "NOTIONAL_PROXY_PASS")
