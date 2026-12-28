"""What a trade costs, in hundredths of a percent (bps) of the position.

Fees and the spread are paid twice, to get in and to get out.  Funding is paid for the hours the trade may stay open.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import config
from src.core.coin_names import exchange_coin

logger = logging.getLogger(__name__)


def _market(coin: str) -> Dict[str, Any]:
    from src.data.hyperliquid_client import get_asset_contexts

    try:
        return (get_asset_contexts() or {}).get(exchange_coin(coin)) or {}
    except Exception as exc:
        logger.debug("No market numbers for %s: %s", coin, exc)
        return {}


def half_spread(coin: str, market: Optional[Dict[str, Any]] = None) -> float:
    """How much worse than the middle an order at once is filled, as a share of the price; 0 if the exchange does not say.

    The exchange itself works out at which prices a few thousand dollars would be bought and sold right now.  That is
    0.01% from the middle in Bitcoin, about 0.1% in half of its coins, and more than 1% in the thinnest ones.
    """
    try:
        bid, ask = map(float, (_market(coin) if market is None else market)["impactPxs"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    return (ask - bid) / (ask + bid) if 0 < bid <= ask < float("inf") else 0.0


def estimate_signal_costs_bps(signal: Any, *, holding_hours: Optional[float] = None) -> Dict[str, float]:
    """The parts of the cost and their total.  Funding the trade would receive is shown, but not counted on."""
    if holding_hours is None:
        holding_hours = float(getattr(getattr(signal, "risk", None), "time_limit_hours", 0) or 0)
        holding_hours = holding_hours or config.TRADE_COSTS_DEFAULT_HOLDING_HOURS
    market = _market(signal.coin)
    taker = max(config.PAPER_TRADING_TAKER_FEE_BPS, 0.0)
    maker = max(config.PAPER_TRADING_MAKER_FEE_BPS, 0.0)
    fees = (maker if config.PAPER_TRADING_DEFAULT_EXECUTION_ROLE == "maker" else taker) + taker
    slippage = 2 * max(config.TRADE_QUALITY_EXPECTED_SLIPPAGE_BPS, half_spread(signal.coin, market) * 10_000)
    try:
        funding = float(market.get("funding") or 0.0) * holding_hours * 10_000      # Per hour, paid by longs.
    except (TypeError, ValueError):
        funding = 0.0
    if str(getattr(signal.side, "value", signal.side)).strip().lower() in {"sell", "short"}:
        funding = -funding
    return {
        "fees_bps": round(fees, 3), "slippage_bps": round(slippage, 3), "funding_bps": round(funding, 3),
        "total_bps": round(fees + slippage + max(funding, 0.0), 3), "holding_hours": float(holding_hours),
    }
