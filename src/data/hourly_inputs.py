"""Hourly candles and the numbers the entry checks need, straight from the exchange."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.core import clock_provider
from src.core.coin_names import exchange_coin

logger = logging.getLogger(__name__)

HOUR_MS = 3_600_000
NUMBER_HOURS = 100          # the numbers about the market come from these
WEEK_HOURS = 168
LOOKBACK_HOURS = WEEK_HOURS + 2   # one request for both: the price a week before the last finished hour is in it
MIN_CANDLES = 20            # FeatureEngine returns nothing useful with fewer
MAX_AGE_MS = 2 * HOUR_MS    # the newest candle starts with the running hour, or with the one before it

# The numbers trade memory compares and the readiness check asks for, and a few that people read.
_FEATURES = ("overall_score", "rsi", "trend_strength", "volatility", "volume_ratio", "momentum_score",
             "bollinger_position", "funding_rate", "rsi_signal", "volume_trend", "funding_signal", "average_price")


def is_recent(start_ms: object) -> bool:
    """Is this the start of the running hour or of the one before it?"""
    try:
        return clock_provider.unix_ms() - int(start_ms) <= MAX_AGE_MS  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return False


def newest_is_recent(candles: Optional[List[Dict[str, Any]]]) -> bool:
    return bool(candles) and is_recent(candles[-1]["t"] if "t" in candles[-1] else None)


def exchange_candles(coin: str, hours: int = LOOKBACK_HOURS) -> List[Dict[str, Any]]:
    """The last hourly candles, oldest first; the newest one is usually still running.

    The times are full hours, so everyone who asks for the same coin within a minute shares one request.
    """
    from src.core.api_manager import Priority, get_manager

    hour = clock_provider.unix_ms() // HOUR_MS
    rows = get_manager().post(
        payload={"type": "candleSnapshot", "req": {
            "coin": exchange_coin(coin), "interval": "1h",
            "startTime": (hour - hours) * HOUR_MS, "endTime": (hour + 1) * HOUR_MS,
        }},
        priority=Priority.NORMAL, timeout=10,
    )
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def finished(candles: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    """The candles whose hour is over, as numbers: a few minutes of volume say nothing next to full hours."""
    now = clock_provider.unix_ms()
    return [
        {"time": int(row["t"]), "open": float(row["o"]), "high": float(row["h"]), "low": float(row["l"]),
         "close": float(row["c"]), "volume": float(row.get("v") or 0)}
        for row in candles if int(row["t"]) + HOUR_MS <= now
    ]


def _week_ago(hours: List[Dict[str, float]]) -> Optional[float]:
    """The closing price a week before that of the last finished hour; None for a coin that is younger."""
    then = hours[-1]["time"] - WEEK_HOURS * HOUR_MS
    return next((hour["close"] for hour in hours if hour["time"] == then), None)


def funding_per_8h(coin: str) -> Optional[float]:
    """The current rate over eight hours, the unit every threshold in the bot is written in; paid by longs when positive."""
    from src.data.hyperliquid_client import get_asset_contexts

    context = (get_asset_contexts() or {}).get(exchange_coin(coin)) or {}
    try:
        return float(context["funding"]) * 8
    except (KeyError, TypeError, ValueError):
        return None


def entry_features(coin: str, engine: Any = None) -> Dict[str, Any]:
    """What the market of this coin looks like now; empty when the exchange has no recent candles for it."""
    try:
        candles = exchange_candles(coin)
        if not newest_is_recent(candles):
            return {}
        hours = finished(candles)
        if len(hours) < MIN_CANDLES:
            return {}
        if engine is None:
            from src.analysis.features import FeatureEngine

            engine = FeatureEngine()
        found = engine.compute(coin, hours[-NUMBER_HOURS:], funding_rate=funding_per_8h(coin) or 0.0)
        return {**{name: getattr(found, name) for name in _FEATURES}, "week_ago_price": _week_ago(hours)}
    except Exception as exc:
        logger.debug("Entry features for %s: %s", coin, exc)
        return {}
