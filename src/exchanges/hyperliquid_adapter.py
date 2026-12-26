"""
Hyperliquid Exchange Adapter
=============================
Wraps the existing hyperliquid_client.py into the BaseExchangeAdapter interface.
This is the primary venue — has the richest trader discovery via leaderboard.
"""
import time
import logging
from typing import Dict, List, Optional

from .base_adapter import (
    BaseExchangeAdapter,
    NormalizedPosition,
    NormalizedMarketData,
)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.core.coin_names import exchange_coin
from src.data import hyperliquid_client as hl

logger = logging.getLogger(__name__)


def _coerce_optional_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_present_float(payload: Dict, *keys: str) -> float:
    for key in keys:
        if key not in payload:
            continue
        parsed = _coerce_optional_float(payload.get(key))
        if parsed is not None:
            return parsed
    return 0.0


class HyperliquidAdapter(BaseExchangeAdapter):
    """
    Adapter for Hyperliquid's public Info API.

    This wraps the existing hyperliquid_client module so the multi-exchange
    pipeline can consume HL data through the same interface as other venues.

    Key endpoints:
      - POST https://api.hyperliquid.xyz/info
      - GET  https://stats-data.hyperliquid.xyz/Mainnet/leaderboard
    """

    # ★ H34 FIX: HL pays funding hourly.  Used by cross_venue.scan_funding_arb
    # to normalize rates across venues with different cadences before
    # computing spreads.  See base_adapter for the canonical default (8h).
    funding_period_hours: float = 1.0

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(
            name="hyperliquid",
            base_url="https://api.hyperliquid.xyz/info",
            config=config or {},
        )
        self._coin_cache: List[str] = []
        self._cache_time: float = 0
        self._CACHE_TTL = 300  # 5 min

    # ─── Required: Positions ───────────────────────────────

    def get_trader_positions(self, address: str) -> List[NormalizedPosition]:
        """Fetch current positions via clearinghouseState endpoint."""
        self._request_count += 1
        try:
            state = hl.get_user_state(address)
            if not state or "positions" not in state:
                return []

            positions = []
            for p in state["positions"]:
                if p.get("size", 0) == 0:
                    continue
                positions.append(NormalizedPosition(
                    exchange="hyperliquid",
                    trader_address=address,
                    coin=self.normalize_coin_symbol(p.get("coin", "")),
                    side=p.get("side", "long"),
                    size=abs(p.get("size", 0)),
                    entry_price=p.get("entry_price", 0),
                    mark_price=0,  # Not in clearinghouse response
                    unrealized_pnl=p.get("unrealized_pnl", 0),
                    leverage=p.get("leverage", 1),
                    margin_used=p.get("margin_used", 0),
                    liquidation_price=float(p.get("liquidation_price", 0) or 0),
                ))

            return positions

        except Exception as e:
            self._error_count += 1
            logger.error(f"Hyperliquid get_trader_positions failed for {address[:10]}...: {e}")
            return []

    # ─── Required: Market Data ─────────────────────────────

    def get_market_data(self, coins: Optional[List[str]] = None) -> List[NormalizedMarketData]:
        """Fetch market data from metaAndAssetCtxs + allMids."""
        self._request_count += 1
        try:
            contexts = hl.get_asset_contexts()
            mids = hl.get_all_mids() or {}

            if not contexts:
                return []

            results = []
            for coin, ctx in contexts.items():
                if coins and coin not in coins:
                    continue

                mid = hl._safe_float(mids.get(coin, 0))
                funding = _first_present_float(ctx, "funding")
                oi = _first_present_float(ctx, "open_interest", "openInterest")
                vol = _first_present_float(ctx, "day_volume", "dayNtlVlm")
                mark = _first_present_float(ctx, "mark_price", "markPx")
                index = _first_present_float(ctx, "oracle_price", "oraclePx")

                results.append(NormalizedMarketData(
                    exchange="hyperliquid",
                    coin=coin,
                    mid_price=mid,
                    funding_rate=funding,
                    open_interest=oi,
                    volume_24h=vol,
                    mark_price=mark,
                    index_price=index,
                ))

            return results

        except Exception as e:
            self._error_count += 1
            logger.error(f"Hyperliquid get_market_data failed: {e}")
            return []

    # ─── Required: Markets ─────────────────────────────────

    def get_available_markets(self) -> List[str]:
        """Get all available perpetual symbols."""
        now = time.time()
        if self._coin_cache and (now - self._cache_time) < self._CACHE_TTL:
            return self._coin_cache

        self._request_count += 1
        try:
            coins = hl.get_all_coins()
            if coins:
                self._coin_cache = coins
                self._cache_time = now
            return coins or []
        except Exception as e:
            self._error_count += 1
            logger.error(f"Hyperliquid get_available_markets failed: {e}")
            return self._coin_cache  # Return stale cache if available

    # ─── Required: Symbol Normalization ────────────────────

    def normalize_coin_symbol(self, raw_symbol: str) -> str:
        """Hyperliquid's own spelling: BTC, but kPEPE."""
        return exchange_coin(raw_symbol)

    # ─── Optional: Funding Rates ───────────────────────────

    # ─── Optional: PnL History ─────────────────────────────
