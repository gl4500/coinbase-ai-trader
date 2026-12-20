"""Attempt admission, endpoint-only scorability, outcomes and fold purge on a dense grid (plan §2.1)."""

from __future__ import annotations

import numpy as np


def attempts(rule_mask: np.ndarray, h: int) -> np.ndarray:
    """Decision slots of admitted attempts for one product on a dense hourly grid.

    An attempt at slot b blocks admission until slot b + h, whatever its later scorability or
    purge. ``rule_mask`` must already be False at missing slots. Raises ValueError if h <= 0.
    Reference implementation; ``admitted_chains`` is the fast equivalent.
    """
    _check_h(h)
    out: list[int] = []
    b, n = 0, len(rule_mask)
    while b < n:
        if rule_mask[b]:
            out.append(b)
            b += h
        else:
            b += 1
    return np.asarray(out, dtype=np.int64)


def next_true(mask: np.ndarray) -> np.ndarray:
    """Array of length len(mask)+1: index of the first True at or after each slot, else len(mask)."""
    n = len(mask)
    idx = np.where(mask, np.arange(n, dtype=np.int64), n)
    out = np.minimum.accumulate(idx[::-1])[::-1] if n else idx
    return np.append(out, n).astype(np.int64)


def admitted_chains(nxt: np.ndarray, starts: np.ndarray, ends: np.ndarray, h: int) -> np.ndarray:
    """Admitted decision slots of every product segment [starts[i], ends[i]) of a concatenated mask.

    ``nxt`` is ``next_true`` of the concatenated mask. Equivalent to running ``attempts`` on each
    segment and offsetting. Returns sorted global slot indices. Raises ValueError if h <= 0.
    """
    _check_h(h)
    last = len(nxt) - 1
    pos = np.asarray(starts, dtype=np.int64)
    end = np.asarray(ends, dtype=np.int64)
    found: list[np.ndarray] = []
    while pos.size:
        cur = nxt[np.minimum(pos, last)]
        keep = cur < end
        cur, end = cur[keep], end[keep]
        found.append(cur)
        pos = cur + h
    return np.sort(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)


def trade_outcomes(
    open_: np.ndarray, decision_slots: np.ndarray, h: int, cost_per_side: float
) -> np.ndarray:
    """Net log outcome per attempt: ln(open[b+1+h] / open[b+1]) + 2 ln(1 - cost_per_side).

    NaN (unscorable) when either endpoint open is missing, non-finite, non-positive or beyond the
    array. Bars missing inside the hold are irrelevant. Raises ValueError if h <= 0.
    """
    _check_h(h)
    slots = np.asarray(decision_slots, dtype=np.int64)
    entry, exit_ = slots + 1, slots + 1 + h
    n = len(open_)
    inside = exit_ < n
    out = np.full(len(slots), np.nan)
    e = open_[entry[inside]]
    x = open_[exit_[inside]]
    with np.errstate(divide="ignore", invalid="ignore"):
        good = np.isfinite(e) & np.isfinite(x) & (e > 0) & (x > 0)
        vals = np.where(good, np.log(np.where(good, x, 1.0) / np.where(good, e, 1.0)), np.nan)
    out[inside] = vals + 2 * np.log1p(-cost_per_side)
    return out


def assign_folds(entry_times: np.ndarray, exit_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Fold id per trade from contiguous blocks [edges[j], edges[j+1]).

    -1 when the entry is outside the blocks or the exit falls in a different block (purged). An exit
    exactly on the next edge belongs to the next block and is purged.
    """
    k = len(edges) - 1
    fe = np.searchsorted(edges, entry_times, side="right") - 1
    fx = np.searchsorted(edges, exit_times, side="right") - 1
    ok = (fe >= 0) & (fe < k) & (fx == fe)
    return np.where(ok, fe, -1).astype(np.int64)


def _check_h(h: int) -> None:
    """Raise ValueError unless h is a positive hold in hours."""
    if h <= 0:
        raise ValueError(f"h must be positive, got {h}")
