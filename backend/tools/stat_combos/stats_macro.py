"""Daily macro/on-chain statistics and the D+2 lag (plan §3.3).

These are lagged historical proxies: point-in-time vendor publication and vintage availability are
unverified, and the source may hold revised values.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

LAG_DAYS: Final[int] = 2
MAX_FILL_DAYS: Final[int] = 3
CORR_DAYS: Final[str] = "90D"
CORR_MIN_PAIRS: Final[int] = 60
CHANGE_OBS: Final[int] = 20
MVRV_CHANGE_DAYS: Final[int] = 30


def macro_statistics(src: pd.DataFrame) -> pd.DataFrame:
    """Daily mvrv, mvrv_chg30, corr_btc_spx90, dxy_chg20, ry_chg20 and mvrv_lt1 on a calendar index.

    ``src`` has a daily DatetimeIndex and columns btc, spx, dxy, real_yield, mvrv (NaN = no value).
    Each output is forward-filled over at most 3 calendar days, then missing. mvrv_lt1 is 1.0/0.0,
    NaN when mvrv is missing. Changes on dxy and real_yield use observed values only (the 20th prior
    observation). The correlation pairs each spx observation's log return since the previous spx
    observation with btc's log return over the same interval, over a 90-calendar-day window, and
    needs at least 60 pairs.
    """
    cal = pd.date_range(src.index.min(), src.index.max(), freq="D")
    raw = src.reindex(cal)
    mvrv = _fill(raw["mvrv"])
    out = pd.DataFrame(index=cal)
    out["mvrv"] = mvrv
    out["mvrv_chg30"] = mvrv - mvrv.shift(MVRV_CHANGE_DAYS)
    out["corr_btc_spx90"] = _fill(_btc_spx_corr(raw).reindex(cal))
    dxy = raw["dxy"].dropna()
    out["dxy_chg20"] = _fill(np.log(dxy / dxy.shift(CHANGE_OBS)).reindex(cal))
    ry = raw["real_yield"].dropna()
    out["ry_chg20"] = _fill((ry - ry.shift(CHANGE_OBS)).reindex(cal))
    out["mvrv_lt1"] = np.where(mvrv.isna(), np.nan, (mvrv < 1).astype(float))
    return out


def lag_to_hourly(
    daily: pd.Series, decision_times: pd.DatetimeIndex, lag_days: int = LAG_DAYS
) -> pd.Series:
    """Value for each decision time: the daily value labelled floor_day(time) - lag_days.

    A value labelled D is therefore used only from D + lag_days at 00:00 UTC. Times whose source day
    is absent from ``daily`` get NaN. Returns a Series aligned to ``decision_times`` positions.
    """
    times = pd.DatetimeIndex(decision_times)
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    day = times.floor("D") - pd.Timedelta(days=lag_days)
    idx = (
        daily.index.tz_convert("UTC").tz_localize(None)
        if daily.index.tz is not None
        else daily.index
    )
    values = pd.Series(daily.to_numpy(), index=idx).reindex(day).to_numpy()
    return pd.Series(values)


def _fill(series: pd.Series) -> pd.Series:
    """Forward-fill across missing calendar days for at most MAX_FILL_DAYS."""
    return series.ffill(limit=MAX_FILL_DAYS)


def _btc_spx_corr(raw: pd.DataFrame) -> pd.Series:
    """Rolling 90-calendar-day correlation of interval-matched btc and spx log returns."""
    spx = raw["spx"].dropna()
    btc = raw["btc"].reindex(spx.index)
    r_spx = np.log(spx / spx.shift(1))
    r_btc = np.log(btc / btc.shift(1))
    pairs = pd.DataFrame({"s": r_spx, "b": r_btc}).dropna()
    return pairs["s"].rolling(CORR_DAYS, min_periods=CORR_MIN_PAIRS).corr(pairs["b"])
