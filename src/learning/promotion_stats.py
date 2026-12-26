"""The Deflated Sharpe Ratio (Bailey and López de Prado 2014, SSRN 2460551).

It corrects a Sharpe ratio for the number of variants that were tried before
this one was picked, and for the shape of the returns.  The investor report
uses it.  The functions are pure: no database and no files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence


# Euler-Mascheroni constant — used in the expected-max-Sharpe formula.
_EULER_GAMMA = 0.5772156649015329


# ── Helpers ────────────────────────────────────────────────────────────


def _to_list(xs: Iterable[float]) -> List[float]:
    return [float(x) for x in xs]


def _mean(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / len(xs)


def _variance(xs: Sequence[float], mean: Optional[float] = None) -> float:
    if len(xs) <= 1:
        return 0.0
    m = mean if mean is not None else _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _stddev(xs: Sequence[float], mean: Optional[float] = None) -> float:
    return math.sqrt(_variance(xs, mean=mean))


def _skewness(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    m = _mean(xs)
    s = _stddev(xs, mean=m)
    if s <= 0:
        return 0.0
    return sum((x - m) ** 3 for x in xs) / (n * s**3)


def _kurtosis(xs: Sequence[float]) -> float:
    """Excess-kurtosis NOT used here; we return the *raw* kurtosis used
    in the Bailey-LdP DSR formula (normal-distribution baseline = 3).
    """
    n = len(xs)
    if n < 4:
        return 3.0
    m = _mean(xs)
    s2 = _variance(xs, mean=m)
    if s2 <= 0:
        return 3.0
    return sum((x - m) ** 4 for x in xs) / (n * s2**2)


def _standard_normal_cdf(x: float) -> float:
    """Φ(x) using the error function — math.erf is available in stdlib."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _standard_normal_inv_cdf(p: float) -> float:
    """Inverse Φ⁻¹(p) via the rational Beasley-Springer-Moro algorithm.

    Sufficient for promotion-gate use (we need z at α = 0.05/0.01-level
    typical tail-probability lookups, not high-precision tail
    integration). Clamps p to (0, 1) to avoid math domain errors.
    """
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    # Coefficients from Acklam (2000); accuracy ~ 1e-9 over the central
    # region. Good enough for promotion thresholds.
    a = [
        -39.69683028665376, 220.9460984245205, -275.9285104469687,
        138.3577518672690, -30.66479806614716, 2.506628277459239,
    ]
    b = [
        -54.47609879822406, 161.5858368580409, -155.6989798598866,
        66.80131188771972, -13.28068155288572,
    ]
    c = [
        -0.007784894002430293, -0.3223964580411365, -2.400758277161838,
        -2.549732539343734, 4.374664141464968, 2.938163982698783,
    ]
    d = [
        0.007784695709041462, 0.3224671290700398, 2.445134137142996,
        3.754408661907416,
    ]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    ) / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )


# ── Deflated Sharpe Ratio ─────────────────────────────────────────────


@dataclass
class DSRResult:
    sharpe: float
    deflated_sharpe: float
    p_value: float
    significant_at_95: bool
    num_observations: int
    num_trials: int


def sharpe_ratio(returns: Sequence[float]) -> float:
    """Annualisation-agnostic raw Sharpe ratio: mean / stddev.

    Caller multiplies by sqrt(periods_per_year) externally if they want
    an annualised number. DSR uses the same scaling consistently so
    significance is independent of annualisation choice.
    """
    if len(returns) <= 1:
        return 0.0
    mu = _mean(returns)
    sigma = _stddev(returns, mean=mu)
    if sigma <= 0:
        return 0.0
    return mu / sigma


def deflated_sharpe(
    returns: Sequence[float],
    *,
    num_trials: int,
    skew: Optional[float] = None,
    kurt: Optional[float] = None,
) -> DSRResult:
    """Compute the Deflated Sharpe Ratio and its significance.

    Parameters
    ----------
    returns
        Per-period returns of the candidate strategy.
    num_trials
        Total number of strategies / hyperparameter configurations
        tried during candidate discovery. THE PARAMETER. If you ran
        the backtest harness 50 times before picking this candidate,
        num_trials=50 — even if 49 of those runs were on previous
        days. Promotion code must track this.
    skew, kurt
        Sample skewness and (raw, non-excess) kurtosis. Computed from
        ``returns`` if not provided. Pass explicitly when you have a
        better estimate from a longer history.

    Returns
    -------
    DSRResult with the raw Sharpe, deflated Sharpe (under the null
    hypothesis the Sharpe is approximately standard-normal), and a
    convenience boolean for significance at 95% confidence.

    Notes
    -----
    Implementation follows Bailey & López de Prado eq. (4)–(6) in
    "The Deflated Sharpe Ratio" (SSRN 2460551). The expected max
    Sharpe across N trials is approximated as:

        SR0 ≈ sqrt(Var[SR_n]) * ((1 - γ) * Φ⁻¹(1 - 1/N) + γ * Φ⁻¹(1 - 1/(N*e)))

    where γ is the Euler-Mascheroni constant. The deflated Sharpe is
    then:

        DSR = ((SR - SR0) * sqrt(T-1))
              / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2)

    and is approximately N(0, 1) under the null.
    """
    rs = _to_list(returns)
    n_obs = len(rs)
    if n_obs <= 1:
        return DSRResult(
            sharpe=0.0, deflated_sharpe=0.0, p_value=1.0,
            significant_at_95=False, num_observations=n_obs,
            num_trials=int(num_trials),
        )
    num_trials = max(1, int(num_trials))

    sr = sharpe_ratio(rs)
    s = float(skew if skew is not None else _skewness(rs))
    k = float(kurt if kurt is not None else _kurtosis(rs))

    # Expected max Sharpe under the null across N trials. Bailey-LdP
    # eq. (5): the extreme-value factor scales the standard deviation
    # of the single-trial Sharpe-estimator, which for T observations
    # under the null is approximately 1/sqrt(T-1). So SR0 in
    # sample-Sharpe units (matching `sr`) is the factor divided by
    # sqrt(T-1).
    sqrt_t_minus_one = math.sqrt(max(n_obs - 1, 1))
    if num_trials == 1:
        sr0 = 0.0
    else:
        z_a = _standard_normal_inv_cdf(1.0 - 1.0 / num_trials)
        z_b = _standard_normal_inv_cdf(1.0 - 1.0 / (num_trials * math.e))
        extreme_value_factor = (1.0 - _EULER_GAMMA) * z_a + _EULER_GAMMA * z_b
        sr0 = extreme_value_factor / sqrt_t_minus_one

    # Variance of Sharpe estimate accounting for higher moments
    var_term = 1.0 - s * sr + ((k - 1.0) / 4.0) * sr**2
    if var_term <= 0:
        # Pathological distribution — return a non-significant result
        # rather than crash the promotion loop.
        return DSRResult(
            sharpe=sr, deflated_sharpe=0.0, p_value=1.0,
            significant_at_95=False, num_observations=n_obs,
            num_trials=num_trials,
        )

    dsr_z = (sr - sr0) * sqrt_t_minus_one / math.sqrt(var_term)
    p_value = 1.0 - _standard_normal_cdf(dsr_z)
    return DSRResult(
        sharpe=sr,
        deflated_sharpe=dsr_z,
        p_value=p_value,
        significant_at_95=(p_value < 0.05),
        num_observations=n_obs,
        num_trials=num_trials,
    )
