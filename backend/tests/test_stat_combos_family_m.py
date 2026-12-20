"""Family M entry features, frozen N and selection scoring (plan §3.2, §4.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.stat_combos.conditions import enumerate_rules, trial_count
from tools.stat_combos.family_m import encode_features, entry_bar_start, score_family_m


def _cohort(n: int = 40) -> pd.DataFrame:
    opened = pd.date_range("2026-04-12T03:30Z", periods=n, freq="101h")
    return pd.DataFrame(
        {
            "id": range(1, n + 1),
            "product_id": ["BTC-USD"] * (n - 3) + ["RARE-USD"] * 3,
            "trigger_open": ["SCAN", "WS"] * (n // 2),
            "model_provenance": [None, "xgb"] * (n // 2),
            "opened_at": opened,
        }
    )


def test_entry_bar_is_last_bar_closed_by_opened_at() -> None:
    t = pd.Series(pd.to_datetime(["2026-05-01T10:30Z", "2026-05-01T10:00Z"]))
    assert entry_bar_start(t).tolist() == [
        pd.Timestamp("2026-05-01T09:00Z"),
        pd.Timestamp("2026-05-01T09:00Z"),
    ]


def test_features_levels_and_rare_products_pool_to_other() -> None:
    feats, dims, codes = encode_features(_cohort(), vol_bins={}, macro_bins=None, min_product=15)
    assert codes["product"] == ["BTC-USD", "other"]
    assert codes["model_provenance"] == ["<null>", "xgb"]
    assert dims["hour_block"] == 4 and dims["weekday"] == 2
    assert (feats["entry_vol"] == -1).all()  # no price bins supplied: missing
    assert feats.loc[0, "hour_block"] == 0  # 03:30 UTC


def test_n_m_is_fixed_by_levels_not_outcomes() -> None:
    feats, dims, _ = encode_features(_cohort(), vol_bins={}, macro_bins=None, min_product=15)
    n = trial_count(dims, 2, (0,))
    assert n == len(enumerate_rules(dims, 2))


def test_family_m_scores_only_valid_outcomes() -> None:
    cohort = _cohort()
    feats, dims, _ = encode_features(cohort, vol_bins={}, macro_bins=None, min_product=15)
    ret = pd.Series(np.where(np.arange(40) % 2 == 0, 0.02, -0.01), index=cohort["id"])
    ret.iloc[0] = np.nan
    edges = pd.date_range("2026-04-12T00:00Z", "2026-10-03T00:00Z", periods=5)
    rows = score_family_m(
        feats,
        cohort["opened_at"],
        ret.to_numpy(),
        [(("trigger_open", 0),)],
        edges,
        n_family=10,
        min_total=5,
        min_per_fold=1,
    )
    assert rows[0]["fold_counts"] and sum(rows[0]["fold_counts"]) == 19
