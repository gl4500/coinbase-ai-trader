"""Fast family-P evaluation over a concatenated multi-product panel (plan §4.1).

Equivalent to running ``trades.attempts`` per product (verified by tests), but shares one
``next_true`` array per rule across horizons and follows all product chains at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from tools.stat_combos.clock import HOUR
from tools.stat_combos.conditions import Rule, rule_id
from tools.stat_combos.scoring import score_trial
from tools.stat_combos.trades import admitted_chains, assign_folds, next_true, trade_outcomes

_HOUR_NS = 3_600_000_000_000


@dataclass(frozen=True)
class Panel:
    bins: dict[str, np.ndarray]
    eligible: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    outcomes: dict[int, np.ndarray]
    folds: dict[int, np.ndarray]
    k: int


def build_panel(
    frames: Mapping[str, pd.DataFrame],
    dims: Sequence[str],
    horizons: Sequence[int],
    edges: pd.DatetimeIndex,
    cost_per_side: float,
    warmup: int,
) -> Panel:
    """Concatenate dense-grid product frames (columns start, open and one int8 column per dim).

    A decision slot is eligible when it is at least ``warmup`` slots after the product's first bar
    (a universal warm-up that applies to every rule, macro-only rules included), its bar is present
    (finite open) and its entry time start + 1h lies in [edges[0], edges[-1]). Outcomes and folds are precomputed per horizon for
    every slot; unscorable slots hold NaN, purged or out-of-window slots hold fold -1.
    """
    edges_ns = pd.DatetimeIndex(edges).as_unit("ns").asi8
    bins = {d: [] for d in dims}
    elig, starts, ends = [], [], []
    outs = {h: [] for h in horizons}
    folds = {h: [] for h in horizons}
    offset = 0
    for frame in frames.values():
        n = len(frame)
        open_ = frame["open"].to_numpy(dtype=float)
        entry_ns = (frame["start"] + HOUR).dt.as_unit("ns").astype("int64").to_numpy()
        warm = np.arange(n) >= warmup
        elig.append(
            warm & np.isfinite(open_) & (entry_ns >= edges_ns[0]) & (entry_ns < edges_ns[-1])
        )
        for d in dims:
            bins[d].append(frame[d].to_numpy(dtype=np.int8))
        slots = np.arange(n, dtype=np.int64)
        for h in horizons:
            outs[h].append(trade_outcomes(open_, slots, h, cost_per_side))
            folds[h].append(assign_folds(entry_ns, entry_ns + h * _HOUR_NS, edges_ns))
        starts.append(offset)
        ends.append(offset + n)
        offset += n
    return Panel(
        bins={d: _cat(v, np.int8) for d, v in bins.items()},
        eligible=_cat(elig, bool),
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        outcomes={h: _cat(v, float) for h, v in outs.items()},
        folds={h: _cat(v, np.int64) for h, v in folds.items()},
        k=len(edges_ns) - 1,
    )


def score_rules(
    panel: Panel,
    rules: Sequence[Rule],
    horizons: Sequence[int],
    n_family: int,
    min_total: int,
    min_per_fold: int,
) -> list[dict]:
    """One result row per (rule, horizon), rule-major in the given order."""
    cache: dict[tuple[str, int], np.ndarray] = {}
    rows: list[dict] = []
    for rule in rules:
        mask = panel.eligible.copy()
        for cond in rule:
            if cond not in cache:
                cache[cond] = panel.bins[cond[0]] == cond[1]
            mask &= cache[cond]
        nxt = next_true(mask)
        for h in horizons:
            slots = admitted_chains(nxt, panel.starts, panel.ends, h)
            rows.append(_row(panel, rule, h, slots, n_family, min_total, min_per_fold))
    return rows


def _row(
    panel: Panel,
    rule: Rule,
    h: int,
    slots: np.ndarray,
    n_family: int,
    min_total: int,
    min_per_fold: int,
) -> dict:
    """Score one admitted attempt set."""
    out = panel.outcomes[h][slots]
    fold = panel.folds[h][slots]
    ts = score_trial(out, fold, panel.k, n_family, min_total, min_per_fold)
    finite = np.isfinite(out)
    return {
        "rule": rule_id(rule),
        "n_conditions": len(rule),
        "h": h,
        "label": ts.label,
        "m": ts.m,
        "s": ts.s,
        "score": ts.score,
        "fold_means": list(ts.fold_means),
        "fold_counts": list(ts.fold_counts),
        "attempts": int(len(slots)),
        "unscorable": int((~finite).sum()),
        "purged": int((finite & (fold < 0)).sum()),
    }


def _cat(parts: list[np.ndarray], dtype: type) -> np.ndarray:
    """Concatenate, allowing an empty list."""
    return np.concatenate(parts).astype(dtype) if parts else np.empty(0, dtype=dtype)
