"""Offline synthetic one-day risk arithmetic; no market data or trading integration.

Losses are USD and positive for costs. Returns and probabilities are fractions;
basis points are total scenario costs on filled notional, applied once. These
functions calculate under supplied assumptions and establish no market validity.
"""

from __future__ import annotations

from math import exp, floor, fsum, isfinite, pi, sqrt
from numbers import Real
from random import Random
from statistics import NormalDist
from typing import Sequence


def empirical_expected_shortfall(losses: Sequence[float], confidence: float = 0.975) -> float:
    """Average the worst 1-confidence empirical mass, including a fractional boundary.

    Require nonempty finite USD losses and confidence strictly between zero and
    one. Negative losses are gains. Raise ValueError for invalid inputs/overflow.
    Never modify the input or round the tail up to a whole observation.
    """
    alpha = _confidence(confidence)
    ordered = sorted(_values(losses), reverse=True)
    mass = len(ordered) * (1 - alpha)
    whole = floor(mass)
    weights = [value * (1 / mass) for value in ordered[:whole]]
    if whole < len(ordered):
        weights.append(ordered[whole] * ((mass - whole) / mass))
    return _finite(fsum(weights), "ES")


def gaussian_expected_shortfall(
    mean_loss: float, std_loss: float, confidence: float = 0.975
) -> float:
    """Return analytic normal-loss ES in USD, not an empirical market guarantee.

    Require finite mean and nonnegative finite standard deviation. Zero standard
    deviation returns the mean. Raise ValueError for invalid inputs/overflow.
    """
    alpha = _confidence(confidence)
    mean = _finite(mean_loss, "mean_loss")
    sigma = _nonnegative(std_loss, "std_loss")
    z = NormalDist().inv_cdf(alpha)
    return _finite(mean + sigma * exp(-z * z / 2) / sqrt(2 * pi) / (1 - alpha), "ES")


def simulate_returns(
    count: int,
    seed: int,
    daily_sigma: float,
    distribution: str = "gaussian",
    degrees_of_freedom: float = 5,
    gap_probability: float = 0,
    gap_size: float = 0,
    vol_multiplier: float = 1,
) -> tuple[float, ...]:
    """Draw independent synthetic arithmetic returns with a local seeded RNG.

    Sigma is fractional one-day diffusion standard deviation, not annualized.
    Student-t uses Z*sqrt((df-2)/G), G~Gamma(df/2,2), giving unit variance for
    df>2 before scaling. An adverse gap is ADDED to the diffusion draw, so the
    mixture no longer has the stated diffusion mean/variance. Multiplier>=1 is
    a volatility stress, never a measured latency model. Reject any whole batch
    containing a simple return<=-1; do not clip, resample or hide it. Unbounded
    Gaussian/t tails are toy models, not bounded-price processes. Require positive
    integer count, nonnegative integer seed and finite admissible parameters;
    raise ValueError for invalid parameters or outputs.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    sigma = _nonnegative(daily_sigma, "daily_sigma")
    df = _finite(degrees_of_freedom, "degrees_of_freedom")
    probability = _finite(gap_probability, "gap_probability")
    gap = _nonnegative(gap_size, "gap_size")
    multiplier = _finite(vol_multiplier, "vol_multiplier")
    if distribution not in ("gaussian", "student_t") or df <= 2:
        raise ValueError("choose gaussian or student_t, with df>2")
    if not 0 <= probability <= 1 or gap > 1 or multiplier < 1:
        raise ValueError("probability/gap must be in [0,1]; vol_multiplier must be >=1")
    rng = Random(seed)
    values = []
    for _ in range(count):
        shock = rng.gauss(0, 1)
        if distribution == "student_t":
            shock *= sqrt((df - 2) / rng.gammavariate(df / 2, 2))
        value = _finite(sigma * multiplier * shock - gap * (rng.random() < probability), "return")
        if value <= -1:
            raise ValueError("simple return at or below -100%; batch rejected without resampling")
        values.append(value)
    return tuple(values)


def scenario_losses(
    returns: Sequence[float],
    notional_usd: float,
    fee_bps: float = 0,
    slippage_bps: float = 0,
    fill_fraction: float = 1,
    unfilled_penalty_bps: float = 0,
) -> tuple[float, ...]:
    """Map returns to fixed-exposure USD losses plus explicitly hypothetical costs.

    Loss=-notional*fill*return + notional*fill*(fee+slippage)/10000
         + notional*(1-fill)*unfilled_penalty/10000.
    Require finite returns>-1, nonnegative notional/costs and fill in[0,1]. Raise
    ValueError otherwise or on overflow. A deterministic fill fraction omits queue
    priority, selection/adverse selection, funding, margin, compounding and market
    impact. This is not a funded ledger, execution simulator or paper-trading run.
    """
    observations = _values(returns)
    notional = _nonnegative(notional_usd, "notional_usd")
    fee = _nonnegative(fee_bps, "fee_bps")
    slip = _nonnegative(slippage_bps, "slippage_bps")
    penalty = _nonnegative(unfilled_penalty_bps, "unfilled_penalty_bps")
    fill = _finite(fill_fraction, "fill_fraction")
    if not 0 <= fill <= 1 or any(value <= -1 for value in observations):
        raise ValueError("fill must be in[0,1] and simple returns above -100%")
    cost = notional * (fill * (fee + slip) + (1 - fill) * penalty) / 10_000
    return tuple(_finite(-notional * fill * value + cost, "loss") for value in observations)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number, not bool")
    return float(value)


def _confidence(value: float) -> float:
    value = _finite(value, "confidence")
    if not 0 < value < 1:
        raise ValueError("confidence must be strictly between zero and one")
    return value


def _nonnegative(value: float, name: str) -> float:
    value = _finite(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _values(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(_finite(value, "observation") for value in values)
    if not result:
        raise ValueError("observations must be nonempty")
    return result
