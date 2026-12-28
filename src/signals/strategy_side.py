"""Which way a strategy trades.

The clean-up, the ranking and the paper account each decided this for themselves, and not the same way: a funding
strategy was neutral for the first, followed the whole market for the second and was always short for the third.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Mapping

from src.core.coin_names import strategy_coins

ONE_WAY = {"momentum_long": "long", "momentum_short": "short", "contrarian": "short"}
# These hold the side that was found with them.  Turned round to follow a trend they would be another idea.
KEEPS_ITS_SIDE = frozenset({"mean_reversion", "fade", "counter_trend", "concentrated_bet"})
# One position cannot copy these: they earn on two opposite ones.
TWO_SIDED = frozenset({"funding_arb", "delta_neutral", "diversified_portfolio"})


def strategy_type(strategy: Mapping[str, Any]) -> str:
    return str(strategy.get("strategy_type") or strategy.get("type") or "").strip().lower()


def strategy_parameters(strategy: Mapping[str, Any]) -> Dict[str, Any]:
    """The parameters of a strategy, which the database keeps as text."""
    stored = strategy.get("parameters") or {}
    if isinstance(stored, str):
        try:
            stored = json.loads(stored)
        except ValueError:
            return {}
    return stored if isinstance(stored, dict) else {}


def side_of(value: object) -> str:
    """``buy``/``long`` -> ``long``, ``sell``/``short`` -> ``short``, anything else ``neutral``."""
    text = str(getattr(value, "value", value) or "").strip().lower()
    return {"buy": "long", "long": "long", "sell": "short", "short": "short"}.get(text, "neutral")


def strategy_side(strategy: Mapping[str, Any], trend_of: Callable[[str], str]) -> str:
    """``long``, ``short`` or ``neutral`` when nothing says which.

    A signal that names its side keeps it.  A strategy that follows trends takes the coin's own trend
    (``trend_of(coin)``), not the market's: coins without a trend of their own did not follow the others
    (docs/entry-rules.md).  The side that was stored when it was found only counts while the coin has no trend.
    """
    named = side_of(strategy.get("side") or strategy.get("direction"))
    if named != "neutral":
        return named
    kind = strategy_type(strategy)
    if kind in ONE_WAY:
        return ONE_WAY[kind]
    if kind in TWO_SIDED:
        return "neutral"
    parameters = strategy_parameters(strategy)
    stored = side_of(parameters.get("direction") or parameters.get("bias"))
    if kind in KEEPS_ITS_SIDE:
        return stored
    coins = strategy_coins(parameters)
    trend = side_of(trend_of(coins[0])) if coins else "neutral"
    return stored if trend == "neutral" else trend
