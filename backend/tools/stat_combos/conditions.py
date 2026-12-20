"""Causal tercile conditions, rule grammar and trial counts (plan §3.4, §4)."""

from __future__ import annotations

from itertools import combinations, product
from math import prod
from typing import Final, Mapping, Sequence

import numpy as np
import pandas as pd

Rule = tuple[tuple[str, int], ...]

PRICE_STATS: Final[tuple[str, ...]] = (
    "ret_4",
    "ret_24",
    "ret_72",
    "ret_168",
    "rvol_24",
    "rvol_168",
    "rsi14",
    "adx14",
    "atr14_pct",
    "volz168",
    "dma50",
    "dma200",
    "btc_ret24",
    "rel_ret24",
)
MACRO_STATS: Final[tuple[str, ...]] = (
    "mvrv",
    "mvrv_chg30",
    "corr_btc_spx90",
    "dxy_chg20",
    "ry_chg20",
)
FLAG: Final[str] = "mvrv_lt1"
P_DIMS: Final[dict[str, int]] = {**{s: 3 for s in PRICE_STATS + MACRO_STATS}, FLAG: 1}
P_HORIZONS: Final[tuple[int, ...]] = (24, 72, 168)
P_MAX_SIZE: Final[int] = 3
PRICE_TERCILE_WINDOW: Final[int] = 2160
PRICE_TERCILE_MIN: Final[int] = 2000
MACRO_TERCILE_WINDOW: Final[int] = 90
MACRO_TERCILE_MIN: Final[int] = 60
MISSING: Final[int] = -1


def tercile_bins(stat: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Int8 bin per value: 0 low (x <= q1), 1 mid (q1 < x <= q2), 2 high, -1 missing.

    q1 and q2 are the 1/3 and 2/3 linear-interpolated quantiles of the previous ``window`` slots
    (the current value excluded). The window must be full length (at least ``window`` earlier
    slots exist) and hold at least ``min_periods`` non-missing values. A missing current value or
    insufficient history gives -1. Ties go to the lower bin.
    """
    prior = stat.shift(1).rolling(window, min_periods=min_periods)
    q1 = prior.quantile(1 / 3, interpolation="linear")
    q2 = prior.quantile(2 / 3, interpolation="linear")
    bins = np.where(stat <= q1, 0, np.where(stat <= q2, 1, 2))
    short = np.arange(len(stat)) < window
    bad = stat.isna().to_numpy() | q1.isna().to_numpy() | q2.isna().to_numpy() | short
    return pd.Series(np.where(bad, MISSING, bins).astype("int8"), index=stat.index)


def enumerate_rules(dims: Mapping[str, int], max_size: int) -> list[Rule]:
    """All conjunctions of 1..max_size conditions on distinct dimensions, levels 0..n-1.

    Dimensions are taken in the mapping's order and each rule lists them in that order. Raises
    ValueError if any dimension has fewer than one level or max_size < 1.
    """
    _check_dims(dims, max_size)
    names = list(dims)
    rules: list[Rule] = []
    for size in range(1, max_size + 1):
        for combo in combinations(names, size):
            for levels in product(*(range(dims[d]) for d in combo)):
                rules.append(tuple(zip(combo, levels, strict=False)))
    return rules


def trial_count(dims: Mapping[str, int], max_size: int, horizons: Sequence[int]) -> int:
    """Number of trials: rules of ``enumerate_rules`` times horizons, computed arithmetically."""
    _check_dims(dims, max_size)
    names = list(dims)
    n_rules = sum(
        prod(dims[d] for d in combo)
        for size in range(1, max_size + 1)
        for combo in combinations(names, size)
    )
    return n_rules * len(horizons)


def rule_id(rule: Rule) -> str:
    """Stable text id, e.g. ``ret_24=0&mvrv=2``."""
    return "&".join(f"{d}={lvl}" for d, lvl in rule)


def _check_dims(dims: Mapping[str, int], max_size: int) -> None:
    """Raise ValueError on an empty level set or a non-positive max size."""
    if max_size < 1:
        raise ValueError("max_size must be at least 1")
    if any(n < 1 for n in dims.values()):
        raise ValueError("every dimension needs at least one level")
