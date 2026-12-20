"""Family M: selection among paper trades actually taken, by entry-time features (plan §3.2, §4.2).

This measures whether a subset of taken trades had a higher mean recorded net return. It is not an
exit-policy or treatment effect and says nothing about trades not taken.
"""

from __future__ import annotations

from typing import Final, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from tools.stat_combos.clock import HOUR
from tools.stat_combos.conditions import FLAG, MACRO_STATS, MISSING, Rule, rule_id
from tools.stat_combos.scoring import score_trial
from tools.stat_combos.stats_macro import lag_to_hourly

M_MIN_PRODUCT: Final[int] = 15
M_MAX_SIZE: Final[int] = 2
M_K: Final[int] = 4
M_MIN_TOTAL: Final[int] = 100
M_MIN_PER_FOLD: Final[int] = 15
NULL_LEVEL: Final[str] = "<null>"
OTHER_LEVEL: Final[str] = "other"
CATEGORICAL: Final[tuple[str, ...]] = ("trigger_open", "model_provenance", "product")


def entry_bar_start(opened_at: pd.Series) -> pd.Series:
    """Start of the last hourly bar closed by each entry time (start + 1h <= opened_at)."""
    return (opened_at - HOUR).dt.floor("h")


def encode_features(
    cohort: pd.DataFrame,
    vol_bins: Mapping[str, pd.Series],
    macro_bins: Optional[pd.DataFrame],
    min_product: int = M_MIN_PRODUCT,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, list[str]]]:
    """Integer-coded entry features (-1 = missing), level counts per dimension, categorical labels.

    ``vol_bins`` maps product to an int8 rvol_24 tercile Series indexed by tz-aware bar start.
    ``macro_bins`` is a daily frame of macro tercile bins plus the flag column (1.0 when true), or
    None (all macro features missing). Products with fewer than ``min_product`` trades pool into
    'other'. Uses entry fields only; no outcome is read.
    """
    opened = cohort["opened_at"]
    feats = pd.DataFrame(index=cohort.index)
    feats["hour_block"] = (opened.dt.hour // 6).astype("int64")
    feats["weekday"] = (opened.dt.dayofweek >= 5).astype("int64")
    codes: dict[str, list[str]] = {}
    for name, values in (
        ("trigger_open", cohort["trigger_open"]),
        ("model_provenance", cohort["model_provenance"]),
        ("product", _pool_products(cohort["product_id"], min_product)),
    ):
        labels = values.map(lambda v: NULL_LEVEL if v is None or v != v else str(v))
        codes[name] = sorted(labels.unique(), key=lambda s: (s == OTHER_LEVEL, s))
        feats[name] = labels.map({lab: i for i, lab in enumerate(codes[name])}).astype("int64")
    feats["entry_vol"] = _entry_vol(cohort, vol_bins)
    for col, n_levels in _macro_dims().items():
        feats[col] = _macro_feature(macro_bins, col, opened, n_levels)
    dims = {
        "hour_block": 4,
        "weekday": 2,
        **{c: len(codes[c]) for c in CATEGORICAL},
        "entry_vol": 3,
    }
    dims.update(_macro_dims())
    return feats, dims, codes


def score_family_m(
    feats: pd.DataFrame,
    opened_at: pd.Series,
    ret: np.ndarray,
    rules: Sequence[Rule],
    edges: pd.DatetimeIndex,
    n_family: int,
    min_total: int = M_MIN_TOTAL,
    min_per_fold: int = M_MIN_PER_FOLD,
) -> list[dict]:
    """One row per rule: trades matching every condition, folded by opened_at into ``edges`` blocks.

    ``ret`` is aligned with ``feats``; NaN outcomes (invalid) are ignored by scoring.
    """
    fold = m_folds(opened_at, edges)
    k = len(edges) - 1
    rows = []
    for rule in rules:
        mask = np.ones(len(feats), dtype=bool)
        for dim, level in rule:
            mask &= feats[dim].to_numpy() == level
        ts = score_trial(ret[mask], fold[mask], k, n_family, min_total, min_per_fold)
        rows.append(
            {
                "rule": rule_id(rule),
                "n_conditions": len(rule),
                "h": 0,
                "label": ts.label,
                "m": ts.m,
                "s": ts.s,
                "score": ts.score,
                "fold_means": list(ts.fold_means),
                "fold_counts": list(ts.fold_counts),
                "attempts": int(mask.sum()),
                "unscorable": int((~np.isfinite(ret[mask])).sum()),
                "purged": 0,
            }
        )
    return rows


def m_folds(opened_at: pd.Series, edges: pd.DatetimeIndex) -> np.ndarray:
    """Fold index of each entry time in the ``edges`` blocks; -1 outside [edges[0], edges[-1])."""
    edges_ns = pd.DatetimeIndex(edges).as_unit("ns").asi8
    t = opened_at.dt.as_unit("ns").astype("int64").to_numpy()
    fold = np.searchsorted(edges_ns, t, side="right") - 1
    k = len(edges_ns) - 1
    return np.where((fold >= 0) & (fold < k), fold, -1)


def _macro_dims() -> dict[str, int]:
    """Macro tercile dimensions (3 levels) and the flag (1 level), in fixed order."""
    return {**{s: 3 for s in MACRO_STATS}, FLAG: 1}


def _pool_products(product: pd.Series, min_count: int) -> pd.Series:
    """Products with fewer than ``min_count`` trades become 'other' (counts from product_id only)."""
    counts = product.value_counts()
    rare = set(counts[counts < min_count].index)
    return product.map(lambda p: OTHER_LEVEL if p in rare else p)


def _entry_vol(cohort: pd.DataFrame, vol_bins: Mapping[str, pd.Series]) -> pd.Series:
    """rvol_24 tercile at the last closed bar before entry; -1 when unavailable."""
    bar = entry_bar_start(cohort["opened_at"])
    out = []
    for product, start in zip(cohort["product_id"], bar, strict=False):
        series = vol_bins.get(product)
        value = series.get(start, MISSING) if series is not None else MISSING
        out.append(int(value))
    return pd.Series(out, index=cohort.index, dtype="int64")


def _macro_feature(
    macro_bins: Optional[pd.DataFrame], col: str, opened: pd.Series, n_levels: int
) -> pd.Series:
    """Lagged macro bin at entry; the flag maps true to level 0; -1 when missing."""
    if macro_bins is None or col not in macro_bins:
        return pd.Series(MISSING, index=opened.index, dtype="int64")
    vals = lag_to_hourly(macro_bins[col], pd.DatetimeIndex(opened)).to_numpy()
    if n_levels == 1:
        coded = np.where(vals == 1.0, 0, MISSING)
    else:
        coded = np.where(np.isnan(vals.astype(float)), MISSING, vals)
    return pd.Series(coded.astype("int64"), index=opened.index)
