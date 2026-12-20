"""Price statistic formulas, gap masking and Wilder resets (plan §3.1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.stats_price import (
    adx_wilder,
    atr_pct_wilder,
    dist_ma,
    log_return,
    realised_vol,
    rsi_wilder,
    volume_z,
    wilder_by_run,
)


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_log_return_and_missing_inside_lookback() -> None:
    close = _s([1.0, 2.0, np.nan, 4.0, 8.0])
    r = log_return(close, 1)
    assert r[1] == pytest.approx(math.log(2))
    assert math.isnan(r[2]) and math.isnan(r[3])
    assert r[4] == pytest.approx(math.log(2))
    r2 = log_return(close, 3)
    assert math.isnan(r2[3]) and math.isnan(r2[4])


def test_realised_vol_is_sample_std_of_one_bar_log_returns() -> None:
    close = _s([1.0, 2.0, 1.0, 2.0])
    rets = np.log([2.0, 0.5, 2.0])
    assert realised_vol(close, 3)[3] == pytest.approx(np.std(rets, ddof=1))
    assert math.isnan(realised_vol(close, 3)[2])


def test_wilder_seed_is_mean_of_first_n_then_recursive() -> None:
    x = _s([1.0, 2.0, 3.0, 6.0])
    w = wilder_by_run(x, 3)
    assert math.isnan(w[1])
    assert w[2] == pytest.approx(2.0)
    assert w[3] == pytest.approx(2.0 + (6.0 - 2.0) / 3)


def test_wilder_state_resets_and_reseeds_after_a_gap() -> None:
    x = _s([1.0, 2.0, 3.0, np.nan, 10.0, 20.0, 30.0])
    w = wilder_by_run(x, 3)
    assert math.isnan(w[3]) and math.isnan(w[4]) and math.isnan(w[5])
    assert w[6] == pytest.approx(20.0)


def test_rsi_matches_hand_computation_and_reseeds_across_a_gap() -> None:
    close = _s([10, 11, 10, 12, 11, 13])
    r = rsi_wilder(close, 3)
    gains, losses = [1, 0, 2], [0, 1, 0]
    g, lo = np.mean(gains), np.mean(losses)
    assert r[3] == pytest.approx(100 - 100 / (1 + g / lo))
    g, lo = g + (0 - g) / 3, lo + (1 - lo) / 3
    assert r[4] == pytest.approx(100 - 100 / (1 + g / lo))
    gapped = close.copy()
    gapped[2] = np.nan
    rg = rsi_wilder(gapped, 3)
    assert rg[3:].isna().all()


def test_rsi_is_100_without_losses_and_missing_when_flat() -> None:
    assert rsi_wilder(_s([1, 2, 3, 4]), 3)[3] == 100.0
    assert math.isnan(rsi_wilder(_s([1, 1, 1, 1]), 3)[3])


def test_atr_pct_uses_true_range_wilder_over_close() -> None:
    high = _s([10, 12, 13, 14])
    low = _s([9, 10, 11, 12])
    close = _s([9.5, 11, 12, 13])
    tr = [max(12 - 10, abs(12 - 9.5), abs(10 - 9.5)), max(2, abs(13 - 11), abs(11 - 11)), 2.0]
    a = atr_pct_wilder(high, low, close, 3)
    assert a[3] == pytest.approx(np.mean(tr) / 13)
    assert a[:3].isna().all()


def test_adx_needs_2n_bars_and_reseeds_after_gap() -> None:
    rng = np.random.default_rng(1)
    c = pd.Series(100 + rng.normal(0, 1, 60).cumsum())
    h, lo = c + 1, c - 1
    adx = adx_wilder(h, lo, c, 5)
    first = int(adx.first_valid_index())
    assert first == 9  # 2n-1 changes after the first bar: bar index 2n-1
    hg = h.copy()
    hg[30] = np.nan
    adg = adx_wilder(hg, lo.where(hg.notna()), c.where(hg.notna()), 5)
    assert adg[30:40].isna().all()
    assert np.isfinite(adg[40])
    assert adg[40] != pytest.approx(adx[40])


def test_volume_z_and_flat_volume_missing() -> None:
    v = _s([1, 2, 3, 4])
    z = volume_z(v, 3)
    assert z[3] == pytest.approx((4 - 3) / np.std([2, 3, 4], ddof=1))
    assert math.isnan(volume_z(_s([2, 2, 2]), 3)[2])


def test_dist_ma() -> None:
    assert dist_ma(_s([1, 2, 3]), 3)[2] == pytest.approx(3 / 2 - 1)
    assert math.isnan(dist_ma(_s([1, np.nan, 3]), 2)[2])
