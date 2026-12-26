"""A2: Thompson-sampling allocator tests.

Properties under test:
- Beta(1,1) prior on fresh arms (no opinion).
- Outcome updates move the posterior in the right direction.
- Exponential decay reverts an idle arm toward the prior.
- Wilson lower-bound is more conservative than the posterior mean,
  especially for small N.
- Reproducible with a fixed-seed RNG.
"""
from __future__ import annotations

import random

import pytest

from src.signals.bandit_allocator import (
    DEFAULT_PRIOR_ALPHA,
    DEFAULT_PRIOR_BETA,
    ArmState,
    ThompsonAllocator,
)


def _fixed_rng(seed: int = 42) -> random.Random:
    return random.Random(seed)


# ── ArmState ─────────────────────────────────────────────────────────


def test_fresh_arm_uses_uniform_prior():
    arm = ArmState(source="copy_trade:0xabc")
    assert arm.alpha == DEFAULT_PRIOR_ALPHA == 1.0
    assert arm.beta == DEFAULT_PRIOR_BETA == 1.0
    assert arm.posterior_mean() == pytest.approx(0.5)
    assert arm.n_observed == 0


def test_win_loss_updates_move_posterior_correctly():
    # Freeze time so wall-clock decay doesn't perturb the float math.
    arm = ArmState(source="src")
    arm.update(won=True, now_ts=0.0)
    assert arm.alpha == pytest.approx(2.0)
    assert arm.beta == pytest.approx(1.0)
    arm.update(won=False, now_ts=0.0)
    arm.update(won=False, now_ts=0.0)
    assert arm.alpha == pytest.approx(2.0)
    assert arm.beta == pytest.approx(3.0)
    assert arm.posterior_mean() == pytest.approx(2 / 5)


def test_wilson_lower_bound_more_conservative_than_mean():
    """For small N, Wilson lower bound must be strictly less than the
    posterior mean — that's the whole point: it punishes uncertainty."""
    arm = ArmState(source="src")
    for _ in range(3):
        arm.update(won=True, now_ts=0.0)
    # 3 wins, 0 losses: mean = 4/5 = 0.8; Wilson lower must be << 0.8
    assert arm.posterior_mean() > arm.wilson_lower_95()
    assert arm.wilson_lower_95() < 0.7


def test_decay_reverts_idle_arm_toward_prior():
    """After many half-lives of idleness, an arm's posterior must shrink
    back to ~the prior."""
    arm = ArmState(source="src", half_life_days=1.0, last_update_ts=0.0)
    # Bank 50 wins at t=0
    for _ in range(50):
        arm.update(won=True, now_ts=0.0)
    assert arm.alpha == pytest.approx(51.0)
    # Jump 100 half-lives forward in time
    arm._decay_to(now_ts=100 * 86400.0)
    # Informative mass decays to ~0; prior remains
    assert arm.alpha == pytest.approx(DEFAULT_PRIOR_ALPHA, abs=1e-6)
    assert arm.beta == pytest.approx(DEFAULT_PRIOR_BETA, abs=1e-6)


def test_decay_preserves_recent_updates():
    """Half-life of 30 days — an update from one day ago should retain
    most of its weight."""
    arm = ArmState(source="src", half_life_days=30.0, last_update_ts=0.0)
    for _ in range(10):
        arm.update(won=True, now_ts=0.0)
    initial_alpha = arm.alpha
    arm._decay_to(now_ts=86400.0)  # +1 day
    # alpha decays by factor 0.5^(1/30) ≈ 0.977 on the info mass only
    expected_info = (initial_alpha - DEFAULT_PRIOR_ALPHA) * (0.5 ** (1 / 30))
    expected_alpha = DEFAULT_PRIOR_ALPHA + expected_info
    assert arm.alpha == pytest.approx(expected_alpha, rel=1e-4)


# ── ThompsonAllocator ───────────────────────────────────────────────


def test_allocator_creates_arm_on_first_sample():
    alloc = ThompsonAllocator(rng=_fixed_rng())
    s = alloc.sample("copy_trade:0xnew")
    assert 0.0 <= s <= 1.0
    snap = alloc.arm_snapshot("copy_trade:0xnew")
    assert snap is not None
    assert snap["alpha"] == DEFAULT_PRIOR_ALPHA
    assert snap["beta"] == DEFAULT_PRIOR_BETA


def test_sample_is_deterministic_with_fixed_seed():
    """Same seed + same updates -> identical samples."""
    rng1 = random.Random(123)
    rng2 = random.Random(123)
    a1 = ThompsonAllocator(rng=rng1)
    a2 = ThompsonAllocator(rng=rng2)
    for w in [True, True, False, True]:
        a1.update("s", won=w, now_ts=1.0)
        a2.update("s", won=w, now_ts=1.0)
    assert a1.sample("s", now_ts=2.0) == a2.sample("s", now_ts=2.0)


def test_arm_snapshot_unknown_source_returns_none():
    alloc = ThompsonAllocator(rng=_fixed_rng())
    assert alloc.arm_snapshot("never_seen") is None
