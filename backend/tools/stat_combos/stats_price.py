"""Price/volume statistics on a dense hourly grid (plan §3.1).

Every function takes Series aligned to grid slots (NaN = missing bar) and returns a float Series on
the same index, NaN where the statistic is missing. A value is missing whenever its lookback touches
a missing slot. Wilder smoothers run per contiguous run and reseed after every gap.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def log_return(close: pd.Series, k: int) -> pd.Series:
    """ln(C_t / C_{t-k}); missing unless all k+1 slots are present."""
    r = np.log(close / close.shift(k))
    return r.where(_complete(close, k + 1))


def realised_vol(close: pd.Series, k: int) -> pd.Series:
    """Sample std (ddof=1) of the last k one-bar log returns; needs k+1 present closes."""
    r1 = np.log(close / close.shift(1))
    return r1.rolling(k, min_periods=k).std(ddof=1)


def wilder_by_run(x: pd.Series, n: int, seed: Callable[[np.ndarray], float] = np.mean) -> pd.Series:
    """Wilder EWM (alpha = 1/n) computed separately on each contiguous non-NaN run of ``x``.

    Within a run the first n values give the seed ``seed(first n)`` at the n-th value; after that
    v_i = v_{i-1} + (x_i - v_{i-1}) / n. Values before the seed, and at NaN slots, are NaN. State is
    discarded at every NaN, so no output mixes values across a gap.
    """
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    run_len, prev = 0, np.nan
    for i, v in enumerate(vals):
        if np.isnan(v):
            run_len, prev = 0, np.nan
            continue
        run_len += 1
        if run_len == n:
            prev = float(seed(vals[i - n + 1 : i + 1]))
            out[i] = prev
        elif run_len > n:
            prev = prev + (v - prev) / n
            out[i] = prev
    return pd.Series(out, index=x.index)


def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI; 100 when the average loss is 0, missing when both averages are 0."""
    delta = close.diff()
    gain = wilder_by_run(delta.clip(lower=0), n)
    loss = wilder_by_run((-delta).clip(lower=0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + gain / loss)
    rsi = rsi.where(loss != 0, 100.0).where(gain.notna())
    return rsi.where(~((gain == 0) & (loss == 0)))


def atr_pct_wilder(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder ATR(n) of the true range, divided by the close."""
    return wilder_by_run(_true_range(high, low, close), n) / close


def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder ADX(n): smoothed +DM/-DM over smoothed TR gives DI, DX, then ADX = Wilder(DX).

    Defined from the (2n)-th bar of a contiguous run; reseeds after every gap.
    """
    up = high - high.shift(1)
    down = low.shift(1) - low
    valid = up.notna() & down.notna()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index).where(valid)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index).where(
        valid
    )
    tr = _true_range(high, low, close)
    s_tr = wilder_by_run(tr, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100 * wilder_by_run(plus_dm, n) / s_tr
        minus_di = 100 * wilder_by_run(minus_dm, n) / s_tr
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    dx = dx.replace([np.inf, -np.inf], np.nan)
    return wilder_by_run(dx, n)


def volume_z(volume: pd.Series, n: int = 168) -> pd.Series:
    """(V_t - mean of last n) / std(ddof=1) of last n, the window including t; missing if std is 0."""
    mean = volume.rolling(n, min_periods=n).mean()
    std = volume.rolling(n, min_periods=n).std(ddof=1)
    return ((volume - mean) / std).where(std > 0)


def dist_ma(close: pd.Series, n: int) -> pd.Series:
    """C_t / SMA_n(C) - 1; missing unless all n slots are present."""
    return close / close.rolling(n, min_periods=n).mean() - 1


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """max(H-L, |H-C_prev|, |L-C_prev|); NaN when the previous close is missing."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(
        axis=1, skipna=False
    )
    return tr


def _complete(series: pd.Series, window: int) -> pd.Series:
    """True where the last ``window`` slots up to and including t are all present."""
    return series.notna().astype(float).rolling(window, min_periods=window).sum() == window
