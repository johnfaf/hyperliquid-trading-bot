"""Which balance a trade is sized with: the wallet when real trading is on, else the paper account."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

LIVE = "live"
PAPER = "paper"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class AccountBasis:
    """Resolved basis: the USD figure and where it came from."""

    usd: float
    source: str  # LIVE | PAPER | UNKNOWN


def _coerce(value: Optional[float]) -> float:
    try:
        if value is None:
            return 0.0
        out = float(value)
        return out if out == out else 0.0  # NaN guard
    except (TypeError, ValueError):
        return 0.0


def resolve_account_basis(
    *,
    live_active: bool,
    live_value: Optional[float],
    paper_value: Optional[float],
) -> AccountBasis:
    """Resolve the canonical account basis.

    Precedence (identical to the logic already in use across paths):
      1. live trading active AND a positive live wallet value -> LIVE
      2. otherwise a positive paper balance                   -> PAPER
      3. otherwise                                            -> UNKNOWN (0.0)
    """
    lv = _coerce(live_value)
    if live_active and lv > 0:
        return AccountBasis(usd=lv, source=LIVE)
    pv = _coerce(paper_value)
    if pv > 0:
        return AccountBasis(usd=pv, source=PAPER)
    return AccountBasis(usd=0.0, source=UNKNOWN)
