"""Macro statistics, fill and the D+2 lag (plan §3.3)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.stats_macro import lag_to_hourly, macro_statistics


def _src(days: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days, freq="D")
    btc = 100 * np.exp(rng.normal(0, 0.02, days).cumsum())
    spx = 50 * np.exp(rng.normal(0, 0.01, days).cumsum())
    spx[idx.dayofweek >= 5] = np.nan
    return pd.DataFrame(
        {
            "btc": btc,
            "spx": spx,
            "dxy": np.where(idx.dayofweek >= 5, np.nan, 100 + rng.normal(0, 1, days)),
            "real_yield": np.where(idx.dayofweek >= 5, np.nan, 2 + rng.normal(0, 0.1, days)),
            "mvrv": 0.8 + np.linspace(0, 0.6, days),
        },
        index=idx,
    )


def test_lag_uses_value_of_day_d_from_d_plus_2_midnight() -> None:
    daily = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.date_range("2025-01-01", periods=4, freq="D"))
    times = pd.DatetimeIndex(
        ["2025-01-02T23:59Z", "2025-01-03T00:00Z", "2025-01-03T23:00Z", "2025-01-06T00:00Z"]
    )
    assert lag_to_hourly(daily, times).tolist()[1:3] == [1.0, 1.0]
    assert math.isnan(lag_to_hourly(daily, times)[0])
    assert lag_to_hourly(daily, times)[3] == 4.0


def test_fill_lasts_at_most_three_days() -> None:
    src = _src(60)
    src.loc["2025-01-20":"2025-01-29", "mvrv"] = np.nan
    m = macro_statistics(src)
    assert np.isfinite(m.loc["2025-01-22", "mvrv"])
    assert math.isnan(m.loc["2025-01-23", "mvrv"])


def test_mvrv_change_flag_and_changes_on_observed_values() -> None:
    src = _src(120)
    m = macro_statistics(src)
    d = pd.Timestamp("2025-03-31")
    assert m.loc[d, "mvrv_chg30"] == pytest.approx(
        src.loc[d, "mvrv"] - src.loc[d - pd.Timedelta(days=30), "mvrv"]
    )
    assert m["mvrv_lt1"].iloc[0] == 1.0
    assert m["mvrv_lt1"].iloc[-1] == 0.0
    obs = src["dxy"].dropna()
    day = obs.index[40]
    assert m.loc[day, "dxy_chg20"] == pytest.approx(math.log(obs.iloc[40] / obs.iloc[20]))
    ry = src["real_yield"].dropna()
    assert m.loc[day, "ry_chg20"] == pytest.approx(ry.iloc[40] - ry.iloc[20])


def test_correlation_needs_60_paired_returns_in_90_days() -> None:
    m = macro_statistics(_src(200))
    corr = m["corr_btc_spx90"]
    assert corr.iloc[:80].isna().all()
    assert corr.iloc[-1] == corr.iloc[-1]  # finite
    assert -1.0 <= corr.iloc[-1] <= 1.0
