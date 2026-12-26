"""Size a trade by its chance to win (``META_LABEL_ENABLED``, off by default)."""
from __future__ import annotations


def meta_size_multiplier(p_win, *, neutral: float = 0.5, full: float = 0.65,
                         min_mult: float = 0.25, max_mult: float = 1.5) -> float:
    """Position-size multiplier scaling with edge above breakeven: at or below
    ``neutral`` -> ``min_mult``; ramps linearly to ``max_mult`` as ``p_win``
    reaches ``full``. Monotonic non-decreasing, clamped to [min_mult, max_mult].
    """
    try:
        p = float(p_win)
    except (TypeError, ValueError):
        return float(min_mult)
    if full <= neutral or p <= neutral:
        return float(min_mult)
    frac = min(1.0, (p - neutral) / (full - neutral))
    return float(min_mult + frac * (max_mult - min_mult))
