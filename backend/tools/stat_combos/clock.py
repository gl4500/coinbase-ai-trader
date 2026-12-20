"""Availability clock, cutoff and the dense hourly grid (plan §2.1-§2.2)."""

from __future__ import annotations

from typing import Final

import pandas as pd

T_END: Final[pd.Timestamp] = pd.Timestamp("2026-10-03T00:00:00Z")
P_START: Final[pd.Timestamp] = pd.Timestamp("2025-07-13T00:00:00Z")
HOUR: Final[pd.Timedelta] = pd.Timedelta(hours=1)
BAR_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")


def available_bars(df: pd.DataFrame, t_end: pd.Timestamp) -> pd.DataFrame:
    """Rows whose bar is closed by ``t_end`` (``start + 1h <= t_end``).

    Raises ValueError if ``start`` is not tz-aware UTC or not strictly increasing. Returns an empty
    frame when no bar qualifies.
    """
    _check_starts(df["start"])
    return df.loc[df["start"] + HOUR <= t_end].reset_index(drop=True)


def to_dense_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex bars to a complete hourly UTC grid from the first to the last bar.

    Missing hours become rows whose bar columns are all NaN, so every row offset is one elapsed hour.
    Raises ValueError on an off-hour, duplicate or non-increasing ``start``. Columns other than
    ``start`` and BAR_COLUMNS are dropped.
    """
    start = df["start"]
    _check_starts(start)
    if (start != start.dt.floor("h")).any():
        raise ValueError("bar start not on the hour")
    if df.empty:
        return df.loc[:, ["start", *BAR_COLUMNS]].reset_index(drop=True)
    full = pd.date_range(start.iloc[0], start.iloc[-1], freq="h")
    grid = df.set_index("start").loc[:, list(BAR_COLUMNS)].reindex(full)
    grid.index.name = "start"
    return grid.reset_index()


def trade_window(decision_start: pd.Timestamp, h: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(entry_open_time, exit_open_time) for a decision bar start and an h-hour hold.

    Raises ValueError if ``h <= 0``.
    """
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
    entry = decision_start + HOUR
    return entry, entry + h * HOUR


def _check_starts(start: pd.Series) -> None:
    """Raise ValueError unless ``start`` is tz-aware UTC and strictly increasing."""
    tz = getattr(start.dt, "tz", None)
    if tz is None or str(tz) != "UTC":
        raise ValueError("start must be tz-aware UTC")
    if len(start) > 1 and not (start.diff().iloc[1:] > pd.Timedelta(0)).all():
        raise ValueError("start must be strictly increasing")
