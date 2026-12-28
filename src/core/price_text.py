"""A price with enough digits, for a coin at $100,000 and for one at $0.00005."""
from __future__ import annotations

import math
from typing import Optional


def price_text(value: Optional[float]) -> str:
    """``50230.28`` -> ``50,230.3``, ``0.0216`` -> ``0.0216``; two decimals would make the second one ``0.02``."""
    if value is None or not math.isfinite(value):
        return "—"
    digits = max(0, min(12, 5 - math.floor(math.log10(abs(value))))) if value else 0
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if digits else text
