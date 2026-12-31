"""Equation and boundary checks for an offline synthetic risk example."""

import random
from math import inf, nan
from random import Random

import pytest

from tools.quant_risk import (
    empirical_expected_shortfall,
    gaussian_expected_shortfall,
    scenario_losses,
    simulate_returns,
)


def test_expected_shortfall_uses_fractional_boundary_mass() -> None:
    assert empirical_expected_shortfall([10, 20, 30, 40], 0.625) == pytest.approx(110 / 3)
    assert empirical_expected_shortfall(list(range(40)), 0.975) == pytest.approx(39)


def test_tail_sign_ties_and_small_samples() -> None:
    assert empirical_expected_shortfall([-4, -3, -2, -1], 0.5) == pytest.approx(-1.5)
    assert empirical_expected_shortfall([7, 7, 7], 0.975) == pytest.approx(7)
    assert empirical_expected_shortfall([10, 20], 0.975) == pytest.approx(20)


def test_tail_weights_avoid_overflow_and_underflow() -> None:
    assert empirical_expected_shortfall([1e308] * 4, 0.25) == pytest.approx(1e308)
    assert empirical_expected_shortfall([1e-320], 0.9999) == 1e-320


def test_tail_translation_scaling_and_input_immutability() -> None:
    original = [2.0, -1.0, 9.0, 4.0]
    copy = original.copy()
    base = empirical_expected_shortfall(original, 0.8)
    assert empirical_expected_shortfall([x + 5 for x in original], 0.8) == pytest.approx(base + 5)
    assert empirical_expected_shortfall([x * 3 for x in original], 0.8) == pytest.approx(base * 3)
    assert original == copy


def test_es_exceeds_quantile_var_and_is_not_sign_symmetric() -> None:
    losses = [0, 1, 10]
    assert empirical_expected_shortfall(losses, 0.5) >= sorted(losses)[1]
    assert empirical_expected_shortfall(losses, 0.5) == pytest.approx(7)
    assert empirical_expected_shortfall([-x for x in losses], 0.5) == pytest.approx(-1 / 3)


@pytest.mark.parametrize("losses", [[], [nan], [inf], [-inf], [True]])
def test_tail_rejects_empty_or_nonfinite_losses(losses: list[float]) -> None:
    with pytest.raises(ValueError):
        empirical_expected_shortfall(losses)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, nan, inf, True])
def test_confidence_requires_finite_open_unit_interval(confidence: float) -> None:
    with pytest.raises(ValueError):
        empirical_expected_shortfall([1, 2], confidence)
    with pytest.raises(ValueError):
        gaussian_expected_shortfall(0, 1, confidence)


def test_gaussian_formula_against_independent_standard_value() -> None:
    assert gaussian_expected_shortfall(0, 1, 0.975) == pytest.approx(2.3378027922)
    assert gaussian_expected_shortfall(3, 2, 0.975) == pytest.approx(7.6756055844)
    assert gaussian_expected_shortfall(-5, 0) == -5


@pytest.mark.parametrize("mean, sigma", [(nan, 1), (1, inf), (1, -1), (True, 1)])
def test_gaussian_rejects_invalid_parameters(mean: float, sigma: float) -> None:
    with pytest.raises(ValueError):
        gaussian_expected_shortfall(mean, sigma)


def test_scenario_units_costs_and_fill_accounting() -> None:
    assert scenario_losses([0.02, -0.03], 10_000, fee_bps=60, slippage_bps=10) == (-130, 370)
    assert scenario_losses(
        [0.02], 10_000, fee_bps=60, fill_fraction=0.5, unfilled_penalty_bps=20
    ) == pytest.approx((-60,))
    assert scenario_losses([-0.1], 10_000, fill_fraction=0) == (0,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"notional_usd": -1},
        {"fee_bps": -1},
        {"slippage_bps": nan},
        {"fill_fraction": 1.1},
        {"fill_fraction": -0.1},
        {"unfilled_penalty_bps": inf},
    ],
)
def test_scenario_rejects_invalid_units_and_assumptions(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        scenario_losses([0.01], **{"notional_usd": 100, **kwargs})


def test_reproducible_local_rng_and_zero_volatility() -> None:
    assert simulate_returns(10, 42, 0.02) == simulate_returns(10, 42, 0.02)
    assert simulate_returns(10, 42, 0) == (0,) * 10
    rng = Random(5)
    expected = rng.getstate()
    global_state = random.getstate()
    simulate_returns(10, 1, 0.02)
    assert rng.getstate() == expected
    assert random.getstate() == global_state


def test_gap_and_volatility_stresses_have_exact_pathwise_effects() -> None:
    assert simulate_returns(10, 2, 0, gap_probability=1, gap_size=0.1) == (-0.1,) * 10
    base = simulate_returns(10, 2, 0.02)
    stressed = simulate_returns(10, 2, 0.02, vol_multiplier=2)
    assert stressed == pytest.approx(tuple(2 * x for x in base))


def test_gaussian_monte_carlo_agrees_with_analytic_baseline() -> None:
    returns = simulate_returns(50_000, 42, 0.02)
    actual = empirical_expected_shortfall(scenario_losses(returns, 10_000))
    assert actual == pytest.approx(gaussian_expected_shortfall(0, 200), rel=0.025)


def test_student_t_is_standardized_to_declared_variance() -> None:
    values = simulate_returns(50_000, 7, 0.02, distribution="student_t")
    variance = sum((x / 0.02) ** 2 for x in values) / len(values)
    assert variance == pytest.approx(1, abs=0.08)


def test_student_t_formula_and_simple_return_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    class FixedRandom:
        def gauss(self, mean: float, sigma: float) -> float:
            return 2

        def gammavariate(self, shape: float, scale: float) -> float:
            assert (shape, scale) == (2.5, 2)
            return 5

        def random(self) -> float:
            return 0.5

    monkeypatch.setattr("tools.quant_risk.Random", lambda seed: FixedRandom())
    assert simulate_returns(1, 1, 0.02, distribution="student_t") == pytest.approx(
        (0.02 * 2 * (3 / 5) ** 0.5,)
    )
    with pytest.raises(ValueError, match="-100%"):
        simulate_returns(1, 1, 0, gap_probability=1, gap_size=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 0},
        {"count": True},
        {"count": 1.5},
        {"seed": True},
        {"daily_sigma": -1},
        {"distribution": "unknown"},
        {"degrees_of_freedom": 2},
        {"gap_probability": 1.1},
        {"gap_size": -1},
        {"vol_multiplier": 0.5},
    ],
)
def test_simulator_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        simulate_returns(**{"count": 10, "seed": 1, "daily_sigma": 0.02, **kwargs})
