"""Per-product condition frames: coverage, BTC alignment, macro lag on the grid (plan §3, §4.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.clock import to_dense_grid
from tools.stat_combos.conditions import FLAG, MACRO_STATS, P_DIMS
from tools.stat_combos.panel import btc_ret24_on, coverage, macro_on_grid, product_frame


def _grid(n: int, missing: tuple[int, ...] = (), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.date_range("2026-01-01T00:00Z", periods=n, freq="h")
    c = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    df = pd.DataFrame(
        {
            "start": start,
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": 1 + rng.random(n),
        }
    )
    return to_dense_grid(df.drop(index=list(missing)).reset_index(drop=True))


def test_coverage_counts_present_bars_and_slots_before_the_first_bar() -> None:
    g = _grid(100, missing=(10,))
    s, e = g["start"].iloc[0], g["start"].iloc[0] + pd.Timedelta(hours=100)
    assert coverage(g, s, e) == pytest.approx(0.99)
    assert coverage(g, s - pd.Timedelta(hours=100), e) == pytest.approx(0.495)


def test_btc_ret24_is_nan_where_the_btc_bar_is_absent() -> None:
    prod = _grid(60)
    btc = _grid(60, missing=(40,), seed=1)
    r = btc_ret24_on(prod, btc)
    assert np.isnan(r[40]) and np.isnan(r[50])
    assert np.isfinite(r[30])


def _macro_bins(days: int = 20) -> pd.DataFrame:
    idx = pd.date_range("2025-12-20", periods=days, freq="D")
    df = pd.DataFrame({s: np.arange(days) % 3 for s in MACRO_STATS}, index=idx).astype(float)
    df[FLAG] = np.where(np.arange(days) % 2 == 0, 1.0, 0.0)
    return df


def test_macro_on_grid_uses_d_plus_2_and_maps_the_flag() -> None:
    g = _grid(48)
    m = _macro_bins()
    out = macro_on_grid(m, g)
    # decision time of slot 0 is 2026-01-01T01:00Z -> day 2025-12-30
    day = pd.Timestamp("2025-12-30")
    assert out.loc[0, MACRO_STATS[0]] == int(m.loc[day, MACRO_STATS[0]])
    assert out.loc[0, FLAG] == (0 if m.loc[day, FLAG] == 1.0 else -1)
    # slot 23 decides at 2026-01-02T00:00Z -> day 2025-12-31
    assert out.loc[23, MACRO_STATS[0]] == int(m.loc[pd.Timestamp("2025-12-31"), MACRO_STATS[0]])


def test_product_frame_bins_every_dimension_and_missing_slots_are_minus_one() -> None:
    g = _grid(2500, missing=(2300,))
    frame = product_frame(g, _grid(2500, seed=3), _macro_bins(200))
    assert list(frame.columns[2:]) == list(P_DIMS)
    assert (frame.loc[2300, list(P_DIMS)] == -1).all()
    assert (frame["ret_24"].iloc[:2160] == -1).all()  # tercile warm-up
    assert (frame["ret_24"].iloc[2400:] >= 0).any()
