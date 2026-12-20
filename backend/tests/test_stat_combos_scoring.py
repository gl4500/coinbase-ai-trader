"""Labels, heuristic hurdle and proposal policy (plan §4, §5)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tools.stat_combos.scoring import RuleScore, hurdle, propose, score_trial


def _trades(
    means: list[float], per_fold: int, spread: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    out, folds = [], []
    for f, m in enumerate(means):
        vals = m + spread * np.array([1.0 if i % 2 else -1.0 for i in range(per_fold)])
        out.append(vals)
        folds.append(np.full(per_fold, f))
    return np.concatenate(out), np.concatenate(folds)


def test_hurdle_is_sqrt_two_log_n() -> None:
    assert hurdle(88_068) == pytest.approx(4.771973, abs=1e-6)
    with pytest.raises(ValueError):
        hurdle(1)


def test_insufficient_support_is_checked_first() -> None:
    out, folds = _trades([0.1] * 6, 10)
    s = score_trial(out, folds, 6, 100, min_total=300, min_per_fold=30)
    assert s.label == "INSUFFICIENT_SUPPORT"


def test_empty_fold_is_insufficient_even_with_zero_floor() -> None:
    out, folds = _trades([0.1] * 5, 50)
    s = score_trial(out, folds, 6, 100, min_total=1, min_per_fold=0)
    assert s.label == "INSUFFICIENT_SUPPORT"


def test_zero_spread_across_folds_is_insufficient() -> None:
    out, folds = _trades([0.05] * 6, 60)
    assert score_trial(out, folds, 6, 100, 300, 30).label == "INSUFFICIENT_SUPPORT"


def test_candidate_needs_k_minus_1_positive_fold_means_and_the_hurdle() -> None:
    good = [0.05, 0.06, 0.05, 0.07, 0.05, 0.06]
    out, folds = _trades(good, 60)
    s = score_trial(out, folds, 6, 100, 300, 30)
    assert s.label == "CANDIDATE"
    assert s.m == pytest.approx(np.mean(good))
    assert s.s == pytest.approx(np.std(good, ddof=1))
    assert s.score == pytest.approx(math.sqrt(6) * s.m / s.s)
    two_neg = [0.05, -0.001, 0.05, -0.001, 0.3, 0.3]
    out, folds = _trades(two_neg, 60)
    assert score_trial(out, folds, 6, 2, 300, 30).label == "NOT_SELECTED"


def test_nonfinite_and_unfolded_trades_are_ignored() -> None:
    out, folds = _trades([0.05, 0.06, 0.05, 0.07, 0.05, 0.06], 60)
    out = np.concatenate([out, [np.nan, 5.0]])
    folds = np.concatenate([folds, [0, -1]])
    s = score_trial(out, folds, 6, 100, 300, 30)
    assert sum(s.fold_counts) == 360


def _rs(rid: str, n: int, h: int, score: float, label: str = "CANDIDATE") -> RuleScore:
    return RuleScore(rule=rid, n_conditions=n, h=h, family="P", label=label, score=score)


def test_propose_prefers_family_p_then_score_then_ties() -> None:
    p = [
        _rs("b", 2, 24, 6.0),
        _rs("a", 2, 24, 6.0),
        _rs("c", 1, 72, 6.0),
        _rs("z", 1, 24, 9.0, "NOT_SELECTED"),
    ]
    assert propose(p, []).rule == "c"
    p2 = [_rs("b", 2, 24, 6.0), _rs("a", 2, 24, 6.0)]
    assert propose(p2, []).rule == "a"
    m = [_rs("m1", 1, 0, 9.0)]
    assert propose(p2, m).rule == "a"
    assert propose([], m).rule == "m1"
    assert propose([_rs("x", 1, 24, 1.0, "NOT_SELECTED")], []) is None
