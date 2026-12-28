"""The size of a trade follows its chance to win (META_LABEL_ENABLED, off by default)."""
from __future__ import annotations

from src.signals.meta_label import (
    meta_size_multiplier,
)


def test_size_multiplier_floor_and_ramp():
    assert meta_size_multiplier(0.50) == 0.25           # at neutral -> floor
    assert meta_size_multiplier(0.40) == 0.25           # below neutral -> floor
    assert meta_size_multiplier(0.65) == 1.5            # at full -> cap
    assert meta_size_multiplier(0.80) == 1.5            # above full -> clamped
    mid = meta_size_multiplier(0.575)                   # halfway -> 0.25 + 0.5*(1.25)=0.875
    assert abs(mid - 0.875) < 1e-9


def test_size_multiplier_monotonic():
    xs = [0.5, 0.55, 0.6, 0.65, 0.7]
    mults = [meta_size_multiplier(x) for x in xs]
    assert mults == sorted(mults)
