"""Causal terciles, rule grammar and trial counts (plan §3.4, §4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools.stat_combos.conditions import (
    P_DIMS,
    enumerate_rules,
    rule_id,
    tercile_bins,
    trial_count,
)


def test_family_p_has_58_conditions_and_88068_trials() -> None:
    assert sum(P_DIMS.values()) == 58
    assert len(enumerate_rules(P_DIMS, 3)) == 29_356
    assert trial_count(P_DIMS, 3, (24, 72, 168)) == 88_068


def test_rules_use_distinct_dimensions_and_the_flag_pairs_with_mvrv() -> None:
    rules = enumerate_rules({"a": 3, "b": 1}, 2)
    assert len(rules) == 3 + 1 + 3
    assert (("a", 0), ("b", 0)) in rules
    assert all(len({d for d, _ in r}) == len(r) for r in rules)
    assert rule_id((("a", 2), ("b", 0))) == "a=2&b=0"


def test_tercile_excludes_the_current_value_and_ties_go_low() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 1.0, 3.0, 100.0])
    bins = tercile_bins(s, window=3, min_periods=3)
    assert bins[:3].tolist() == [-1, -1, -1]
    q1, q2 = np.quantile([1, 2, 3], [1 / 3, 2 / 3])
    assert bins[3] == 0  # 1.0 <= q1
    assert bins[4] == 2  # 3.0 > q2 of [2,3,1]
    tie = tercile_bins(pd.Series([1.0, 2.0, 3.0, q1]), window=3, min_periods=3)
    assert tie[3] == 0


def test_tercile_is_unchanged_by_later_values() -> None:
    rng = np.random.default_rng(3)
    s = pd.Series(rng.normal(size=200))
    a = tercile_bins(s, window=50, min_periods=40)
    s2 = s.copy()
    s2[150:] = 1e9
    b = tercile_bins(s2, window=50, min_periods=40)
    assert a[:150].tolist() == b[:150].tolist()


def test_tercile_min_periods_and_missing_value() -> None:
    s = pd.Series([1.0, np.nan, 3.0, 2.0, np.nan])
    bins = tercile_bins(s, window=3, min_periods=2)
    assert bins[2] == -1  # one prior value only
    assert bins[3] != -1
    assert bins[4] == -1  # missing current value


@pytest.mark.parametrize("bad", [{"a": 0}, {"a": -1}])
def test_enumerate_refuses_dimensions_without_levels(bad: dict) -> None:
    with pytest.raises(ValueError):
        enumerate_rules(bad, 2)


def test_tercile_needs_a_full_window_of_earlier_slots() -> None:
    s = pd.Series(np.arange(10, dtype=float))
    bins = tercile_bins(s, window=5, min_periods=2)
    assert (bins[:5] == -1).all()
    assert (bins[5:] != -1).all()
