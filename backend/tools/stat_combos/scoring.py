"""Trial labels, the frozen heuristic hurdle and the one-candidate proposal (plan §4, §5).

The hurdle sqrt(2 ln N) is a heuristic with no calibrated error rate; labels carry no statistical
claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Optional, Sequence

import numpy as np

INSUFFICIENT: Final[str] = "INSUFFICIENT_SUPPORT"
CANDIDATE: Final[str] = "CANDIDATE"
NOT_SELECTED: Final[str] = "NOT_SELECTED"


@dataclass(frozen=True)
class TrialScore:
    fold_means: tuple[float, ...]
    fold_counts: tuple[int, ...]
    m: float
    s: float
    score: float
    label: str


@dataclass(frozen=True)
class RuleScore:
    rule: str
    n_conditions: int
    h: int
    family: str
    label: str
    score: float


def hurdle(n_family: int) -> float:
    """sqrt(2 ln N). Raises ValueError for N < 2."""
    if n_family < 2:
        raise ValueError(f"family size must be at least 2, got {n_family}")
    return math.sqrt(2 * math.log(n_family))


def score_trial(
    outcomes: np.ndarray,
    folds: np.ndarray,
    k: int,
    n_family: int,
    min_total: int,
    min_per_fold: int,
) -> TrialScore:
    """Label one trial, in order: INSUFFICIENT_SUPPORT, CANDIDATE, NOT_SELECTED.

    Only trades with a finite outcome and a fold in 0..k-1 count. Support fails when the total is
    below ``min_total``, any fold has fewer than ``max(min_per_fold, 1)`` trades, or the std (ddof=1)
    of the k fold means is 0 or non-finite. CANDIDATE needs at least k-1 positive fold means and
    sqrt(k) * m / s above ``hurdle(n_family)``. Never raises on empty input.
    """
    ok = np.isfinite(outcomes) & (folds >= 0) & (folds < k)
    o, f = outcomes[ok], folds[ok]
    counts = np.bincount(f, minlength=k)[:k]
    sums = np.bincount(f, weights=o, minlength=k)[:k]
    floor = max(min_per_fold, 1)
    if counts.sum() < min_total or (counts < floor).any():
        return _insufficient(counts, sums)
    means = sums / counts
    m, s = float(means.mean()), float(means.std(ddof=1))
    if not math.isfinite(s) or s == 0:
        return _insufficient(counts, sums)
    score = math.sqrt(k) * m / s
    passed = int((means > 0).sum()) >= k - 1 and score > hurdle(n_family)
    return TrialScore(
        tuple(float(x) for x in means),
        tuple(int(c) for c in counts),
        m,
        s,
        score,
        CANDIDATE if passed else NOT_SELECTED,
    )


def propose(p_scores: Sequence[RuleScore], m_scores: Sequence[RuleScore]) -> Optional[RuleScore]:
    """At most one candidate: family P first, else family M; None if neither has a CANDIDATE.

    Within a family: largest score, then fewer conditions, then shorter h, then rule id.
    """
    for scores in (p_scores, m_scores):
        cands = [r for r in scores if r.label == CANDIDATE]
        if cands:
            return min(cands, key=lambda r: (-r.score, r.n_conditions, r.h, r.rule))
    return None


def _insufficient(counts: np.ndarray, sums: np.ndarray) -> TrialScore:
    """INSUFFICIENT_SUPPORT score keeping the counts and any defined fold means."""
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return TrialScore(
        tuple(float(x) for x in means),
        tuple(int(c) for c in counts),
        math.nan,
        math.nan,
        math.nan,
        INSUFFICIENT,
    )
