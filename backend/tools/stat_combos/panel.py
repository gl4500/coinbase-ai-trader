"""Per-product condition frames for family P: price terciles plus lagged macro terciles (plan §3)."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from tools.stat_combos.clock import HOUR
from tools.stat_combos.conditions import (
    FLAG,
    MACRO_STATS,
    MACRO_TERCILE_MIN,
    MACRO_TERCILE_WINDOW,
    MISSING,
    PRICE_STATS,
    PRICE_TERCILE_MIN,
    PRICE_TERCILE_WINDOW,
    tercile_bins,
)
from tools.stat_combos.stats_macro import lag_to_hourly
from tools.stat_combos.stats_price import (
    adx_wilder,
    atr_pct_wilder,
    dist_ma,
    log_return,
    realised_vol,
    rsi_wilder,
    volume_z,
)

COVERAGE_MIN: Final[float] = 0.99


def price_statistics(grid: pd.DataFrame, btc_ret24: pd.Series) -> pd.DataFrame:
    """The 14 price statistics on a dense grid; ``btc_ret24`` is aligned to the grid's rows."""
    c, h, lo, v = grid["close"], grid["high"], grid["low"], grid["volume"]
    stats = pd.DataFrame(index=grid.index)
    for k in (4, 24, 72, 168):
        stats[f"ret_{k}"] = log_return(c, k)
    stats["rvol_24"] = realised_vol(c, 24)
    stats["rvol_168"] = realised_vol(c, 168)
    stats["rsi14"] = rsi_wilder(c, 14)
    stats["adx14"] = adx_wilder(h, lo, c, 14)
    stats["atr14_pct"] = atr_pct_wilder(h, lo, c, 14)
    stats["volz168"] = volume_z(v, 168)
    stats["dma50"] = dist_ma(c, 50)
    stats["dma200"] = dist_ma(c, 200)
    stats["btc_ret24"] = btc_ret24.to_numpy()
    stats["rel_ret24"] = stats["ret_24"] - stats["btc_ret24"]
    return stats.loc[:, list(PRICE_STATS)]


def btc_ret24_on(grid: pd.DataFrame, btc_grid: pd.DataFrame) -> pd.Series:
    """BTC-USD ret_24 computed on BTC's own grid, aligned to ``grid`` starts (NaN if absent)."""
    r = log_return(btc_grid["close"], 24)
    return (
        pd.Series(r.to_numpy(), index=btc_grid["start"])
        .reindex(grid["start"])
        .reset_index(drop=True)
    )


def price_condition_bins(stats: pd.DataFrame) -> pd.DataFrame:
    """Causal tercile bins (prior 2160 slots, >= 2000 values) for every price statistic."""
    return pd.DataFrame(
        {s: tercile_bins(stats[s], PRICE_TERCILE_WINDOW, PRICE_TERCILE_MIN) for s in stats.columns}
    )


def macro_condition_bins(macro: pd.DataFrame) -> pd.DataFrame:
    """Daily tercile bins (prior 90 days, >= 60 values) for each macro statistic, plus the flag."""
    out = pd.DataFrame(
        {s: tercile_bins(macro[s], MACRO_TERCILE_WINDOW, MACRO_TERCILE_MIN) for s in MACRO_STATS},
        index=macro.index,
    )
    out[FLAG] = macro[FLAG]
    return out


def macro_on_grid(macro_bins: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Lagged daily macro bins at each decision time (start + 1h); the flag true maps to level 0."""
    times = pd.DatetimeIndex(grid["start"] + HOUR)
    out = pd.DataFrame(index=grid.index)
    for s in MACRO_STATS:
        vals = lag_to_hourly(macro_bins[s].astype(float), times).to_numpy()
        out[s] = np.where(np.isnan(vals), MISSING, vals).astype("int8")
    flag = lag_to_hourly(macro_bins[FLAG], times).to_numpy()
    out[FLAG] = np.where(flag == 1.0, 0, MISSING).astype("int8")
    return out


def product_frame(
    grid: pd.DataFrame, btc_grid: pd.DataFrame, macro_bins: pd.DataFrame
) -> pd.DataFrame:
    """start, open and one int8 bin column per family-P dimension; missing slots bin to -1."""
    stats = price_statistics(grid, btc_ret24_on(grid, btc_grid))
    frame = pd.concat(
        [
            grid.loc[:, ["start", "open"]],
            price_condition_bins(stats),
            macro_on_grid(macro_bins, grid),
        ],
        axis=1,
    )
    present = grid["close"].notna().to_numpy()
    for col in frame.columns[2:]:
        frame[col] = np.where(present, frame[col], MISSING).astype("int8")
    return frame


def coverage(grid: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Share of hourly slots in [start, end) holding a present bar (slots before the first bar count
    as absent). Uses bar presence only."""
    total = int((end - start) / HOUR)
    present = grid.loc[(grid["start"] >= start) & (grid["start"] < end), "close"].notna().sum()
    return float(present) / total if total else 0.0
