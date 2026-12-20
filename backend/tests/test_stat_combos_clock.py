"""Clock, cutoff and dense-grid contracts (plan §2.1-§2.2)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.clock import HOUR, T_END, available_bars, to_dense_grid, trade_window


def _bars(hours: list[int], base: str = "2026-10-02T00:00:00Z") -> pd.DataFrame:
    start = pd.Timestamp(base) + pd.to_timedelta(hours, unit="h")
    n = len(hours)
    return pd.DataFrame(
        {
            "start": start,
            "open": np.arange(n, dtype=float) + 1,
            "high": np.arange(n, dtype=float) + 2,
            "low": np.arange(n, dtype=float) + 0.5,
            "close": np.arange(n, dtype=float) + 1.5,
            "volume": np.ones(n),
        }
    )


def test_t_end_is_the_availability_cutoff() -> None:
    assert T_END == pd.Timestamp("2026-10-03T00:00:00Z")


def test_available_bars_keeps_only_bars_closed_by_the_cutoff() -> None:
    df = _bars([22, 23, 24, 25])
    out = available_bars(df, T_END)
    assert list(out["start"]) == [
        pd.Timestamp("2026-10-02T22:00Z"),
        pd.Timestamp("2026-10-02T23:00Z"),
    ]
    assert (out["start"] + HOUR <= T_END).all()


def test_available_bars_refuses_naive_or_unsorted_starts() -> None:
    df = _bars([0, 1])
    naive = df.assign(start=df["start"].dt.tz_localize(None))
    with pytest.raises(ValueError):
        available_bars(naive, T_END)
    with pytest.raises(ValueError):
        available_bars(df.iloc[::-1].reset_index(drop=True), T_END)


def test_dense_grid_keeps_missing_hours_as_nan_slots() -> None:
    grid = to_dense_grid(_bars([0, 1, 3, 4, 5]))
    assert len(grid) == 6
    assert (grid["start"].diff().dropna() == HOUR).all()
    assert grid.loc[2, ["open", "high", "low", "close", "volume"]].isna().all()
    assert grid.loc[3, "open"] == 3.0


@pytest.mark.parametrize(
    "bad",
    [
        lambda d: d.assign(start=d["start"] + pd.Timedelta(minutes=30)),
        lambda d: pd.concat([d, d.iloc[[1]]]).sort_values("start").reset_index(drop=True),
        lambda d: d.iloc[::-1].reset_index(drop=True),
    ],
    ids=["off_hour", "duplicate", "decreasing"],
)
def test_dense_grid_refuses_bad_starts(bad: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    with pytest.raises(ValueError):
        to_dense_grid(bad(_bars([0, 1, 2])))


def test_trade_window_is_next_open_to_open_after_h_hours() -> None:
    b = pd.Timestamp("2026-01-01T10:00Z")
    assert trade_window(b, 24) == (b + HOUR, b + HOUR + 24 * HOUR)
    with pytest.raises(ValueError):
        trade_window(b, 0)
