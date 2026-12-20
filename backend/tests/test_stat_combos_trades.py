"""Attempt admission, endpoint scorability, outcomes and fold purge (plan §2.1, §4.1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tools.stat_combos.trades import (
    admitted_chains,
    assign_folds,
    attempts,
    next_true,
    trade_outcomes,
)


def test_attempt_blocks_admission_for_h_slots() -> None:
    mask = np.ones(10, dtype=bool)
    assert attempts(mask, 3).tolist() == [0, 3, 6, 9]


def test_attempts_skip_false_slots_and_restart_at_next_true() -> None:
    mask = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1], dtype=bool)
    assert attempts(mask, 2).tolist() == [1, 5, 8]


def test_unscorable_attempt_still_blocks_admission() -> None:
    mask = np.ones(6, dtype=bool)
    open_ = np.array([1.0, np.nan, 1.0, 1.0, 1.0, 1.0])
    slots = attempts(mask, 2)
    assert slots.tolist() == [0, 2, 4]
    out = trade_outcomes(open_, slots, 2, 0.0)
    assert math.isnan(out[0])
    assert np.isfinite(out[1])


def test_attempts_refuse_nonpositive_h() -> None:
    with pytest.raises(ValueError):
        attempts(np.ones(3, dtype=bool), 0)


def test_outcome_is_open_to_open_log_return_less_costs() -> None:
    open_ = np.array([1.0, 2.0, 3.0, 4.0, 8.0])
    out = trade_outcomes(open_, np.array([0]), 3, 0.006)
    assert out[0] == pytest.approx(math.log(8.0 / 2.0) + 2 * math.log(1 - 0.006))


def test_outcome_on_dense_grid_uses_elapsed_hours_and_ignores_inner_gaps() -> None:
    # grid hours 0..5 with hour 2 missing (starts 0,1,3,4,5 on a dense grid)
    open_ = np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0])
    out = trade_outcomes(open_, np.array([0]), 2, 0.0)
    assert out[0] == pytest.approx(math.log(13.0 / 11.0))


@pytest.mark.parametrize("exit_value", [np.nan, np.inf, 0.0, -1.0])
def test_bad_endpoint_is_unscorable(exit_value: float) -> None:
    open_ = np.array([1.0, 1.0, exit_value])
    assert math.isnan(trade_outcomes(open_, np.array([0]), 1, 0.0)[0])


def test_exit_beyond_the_array_is_unscorable() -> None:
    assert math.isnan(trade_outcomes(np.ones(3), np.array([1]), 5, 0.0)[0])


def test_next_true_points_at_the_first_true_at_or_after_each_slot() -> None:
    nxt = next_true(np.array([0, 1, 0, 0, 1], dtype=bool))
    assert nxt.tolist() == [1, 1, 4, 4, 4, 5]


def test_fast_chains_match_reference_attempts_per_product() -> None:
    rng = np.random.default_rng(7)
    lengths = [50, 1, 0, 37, 80]
    masks = [rng.random(n) < 0.3 for n in lengths]
    starts = np.cumsum([0] + lengths[:-1])
    ends = starts + np.array(lengths)
    nxt = next_true(np.concatenate(masks))
    for h in (1, 2, 5, 24):
        fast = admitted_chains(nxt, starts, ends, h)
        ref = np.concatenate([attempts(m, h) + s for m, s in zip(masks, starts)])
        assert fast.tolist() == sorted(ref.tolist())


def test_folds_purge_trades_that_exit_in_a_later_block() -> None:
    edges = np.array([0, 10, 20], dtype=np.int64)
    entry = np.array([0, 5, 9, 10, 19, 20, -1], dtype=np.int64)
    exit_ = np.array([3, 9, 10, 15, 19, 21, 2], dtype=np.int64)
    assert assign_folds(entry, exit_, edges).tolist() == [0, 0, -1, 1, 1, -1, -1]
