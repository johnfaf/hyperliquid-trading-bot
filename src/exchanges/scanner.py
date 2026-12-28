"""Compare Hyperliquid with the exchange Lighter.

Once per trading cycle it checks whether both can be reached, lists the coins
that trade on both, looks for a difference in funding, and asks whether Lighter
agrees with an idea.  With ``LIGHTER_STRATEGY_INJECTION_ENABLED`` the top
traders of Lighter also become strategies (off by default).
"""
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime, timezone

from .base_adapter import BaseExchangeAdapter
from .hyperliquid_adapter import HyperliquidAdapter
from .lighter_adapter import LighterAdapter, VenueState
from .cross_venue import CrossVenueConfirmation, CrossVenueSignal, FundingArbitrageOpportunity

logger = logging.getLogger(__name__)


class MultiExchangeScanner:
    """The two exchanges and the comparison between them."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        # Initialize adapters
        self.adapters: Dict[str, BaseExchangeAdapter] = {}
        self._init_adapters()

        # Cross-venue confirmation engine — only with healthy venues
        adapter_list = list(self.adapters.values())
        self.cross_venue = CrossVenueConfirmation(adapter_list) if len(adapter_list) > 1 else None

        # State
        self._health_check_count = 0
        self._common_markets_checks = 0
        self._funding_scan_count = 0
        self._injected_strategy_count = 0

        logger.info(f"MultiExchangeScanner initialized with {len(self.adapters)} venues: "
                    f"{list(self.adapters.keys())}")

    def _init_adapters(self):
        """Initialize exchange adapters based on config."""
        # Hyperliquid — always enabled (primary venue)
        try:
            hl = HyperliquidAdapter(self.config.get("hyperliquid", {}))
            self.adapters["hyperliquid"] = hl
            logger.info("Initialized Hyperliquid adapter (primary)")
        except Exception as e:
            logger.error(f"Failed to init Hyperliquid adapter: {e}")

        # Lighter — enabled by default, can be disabled via config
        if self.config.get("lighter_enabled", True):
            try:
                lighter = LighterAdapter(self.config.get("lighter", {}))
                self.adapters["lighter"] = lighter
                logger.info("Initialized Lighter adapter (secondary)")
            except Exception as e:
                logger.warning(f"Failed to init Lighter adapter: {e}")

    def _get_healthy_adapters(self) -> Dict[str, BaseExchangeAdapter]:
        """Return adapters that are usable (healthy or degraded).

        DEGRADED venues still have API connectivity — they may just have
        incomplete market data. They can still provide useful cross-venue
        signals (funding rates, volume, etc.) even with partial data.
        Only DOWN venues are excluded entirely.
        """
        healthy = {}
        for name, adapter in self.adapters.items():
            # Check if adapter has state tracking (Lighter does, HL doesn't yet)
            state = getattr(adapter, "state", None)
            if state is None or state == VenueState.HEALTHY:
                healthy[name] = adapter
            elif state == VenueState.INITIALIZED:
                # Not yet checked — include it, health check will update
                healthy[name] = adapter
            elif state == VenueState.DEGRADED:
                # Degraded = API is reachable but incomplete data
                # Still include for cross-venue confirmation (partial is better than none)
                healthy[name] = adapter
                logger.debug(f"Including {name} (degraded) for cross-venue -- partial data available")
            else:
                logger.debug(f"Skipping {name} -- state={state.value}")
        return healthy

    # ─── Health Check ──────────────────────────────────────

    def check_health(self) -> Dict[str, str]:
        """
        Check all venue APIs. Returns {venue: state_string}.
        Three states: 'healthy', 'degraded', 'down' (plus 'initialized' before first check).
        Only healthy venues count toward confirmation scoring.
        """
        self._health_check_count += 1
        health = {}
        for name, adapter in self.adapters.items():
            try:
                is_healthy = adapter.health_check()
                # Get the detailed state if available
                state = getattr(adapter, "state", None)
                if state:
                    health[name] = state.value
                else:
                    health[name] = "healthy" if is_healthy else "down"
            except Exception as e:
                health[name] = "down"
                logger.warning(f"Health check exception for {name}: {e}")
        return health

    def inject_lighter_strategies(
        self,
        *,
        limit: int = 25,
        min_volume_usd: float = 10_000.0,
    ) -> Dict[str, int]:
        """Persist Lighter volume leaders as strategy candidates.

        This is intentionally explicit and config-gated.  Lighter does not
        expose a Hyperliquid-style leaderboard, so these rows are tagged as
        ``lighter_volume_leader`` strategies and should pass the normal
        firewall/scoring path before they can trade.
        """
        if "lighter" not in self.adapters:
            return {"scanned": 0, "inserted": 0, "updated": 0, "skipped": 0}

        try:
            from src.data import database as db
        except Exception as exc:
            logger.warning("Lighter strategy injection unavailable: %s", exc)
            return {"scanned": 0, "inserted": 0, "updated": 0, "skipped": 0}

        traders = self.adapters["lighter"].get_top_traders(limit=limit)
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        updated = 0
        skipped = 0

        left_out = {row["address"].lower() for row in db.traders_left_out()}
        with db.get_connection() as conn:
            for trader in traders:
                raw = dict(trader.raw_data or {})
                volume = float(raw.get("volume_30d_usd") or raw.get("total_volume") or 0.0)
                if volume < float(min_volume_usd or 0.0) or str(trader.address).lower() in left_out:
                    skipped += 1
                    continue

                if getattr(db, "is_valid_trader_address", lambda _a: False)(trader.address):
                    meta_json = json.dumps({
                        "venue": "lighter",
                        "strategy_injected": True,
                        "discovery_method": raw.get("discovery_method", "volume_scan"),
                    })
                    conn.execute(
                        """
                        INSERT INTO traders (address, first_seen, last_updated, total_pnl,
                                             roi_pct, account_value, win_rate, trade_count,
                                             metadata, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(address) DO UPDATE SET
                            last_updated = ?,
                            total_pnl = ?,
                            account_value = ?,
                            win_rate = ?,
                            trade_count = ?,
                            metadata = ?,
                            active = ?
                        """,
                        (
                            trader.address,
                            now,
                            now,
                            float(trader.pnl_total or 0.0),
                            0.0,
                            volume,
                            float(trader.win_rate or 0.0),
                            int(trader.trade_count_30d or 0),
                            meta_json,
                            True,
                            now,
                            float(trader.pnl_total or 0.0),
                            volume,
                            float(trader.win_rate or 0.0),
                            int(trader.trade_count_30d or 0),
                            meta_json,
                            True,
                        ),
                    )

                coins = raw.get("coins_traded") or []
                if isinstance(coins, set):
                    coins = sorted(coins)
                elif isinstance(coins, str):
                    coins = [coins]
                name = f"lighter_volume_{str(trader.address).lower()[:18]}"
                params = {
                    "venue": "lighter",
                    "source_trader": trader.address,
                    "coins": coins,
                    "coins_traded": coins,
                    "volume_30d_usd": volume,
                    "trade_count_30d": int(trader.trade_count_30d or 0),
                    "discovery_method": raw.get("discovery_method", "volume_scan"),
                    "injected_at": now,
                }
                row = conn.execute(
                    "SELECT id FROM strategies WHERE name = ? AND strategy_type = ?",
                    (name, "lighter_volume_leader"),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE strategies SET description = ?, parameters = ?, "
                        "last_scored = ?, current_score = ?, total_pnl = ?, "
                        "trade_count = ?, win_rate = ?, active = ? WHERE id = ?",
                        (
                            "Lighter volume-leader strategy candidate",
                            json.dumps(params),
                            now,
                            min(1.0, max(0.0, volume / max(float(min_volume_usd or 1.0) * 10.0, 1.0))),
                            float(trader.pnl_total or 0.0),
                            int(trader.trade_count_30d or 0),
                            float(trader.win_rate or 0.0),
                            True,
                            row["id"] if hasattr(row, "keys") else row[0],
                        ),
                    )
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO strategies
                        (name, description, strategy_type, parameters, discovered_at,
                         last_scored, current_score, total_pnl, trade_count, win_rate,
                         sharpe_ratio, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            name,
                            "Lighter volume-leader strategy candidate",
                            "lighter_volume_leader",
                            json.dumps(params),
                            now,
                            now,
                            min(1.0, max(0.0, volume / max(float(min_volume_usd or 1.0) * 10.0, 1.0))),
                            float(trader.pnl_total or 0.0),
                            int(trader.trade_count_30d or 0),
                            float(trader.win_rate or 0.0),
                            0.0,
                            True,
                        ),
                    )
                    inserted += 1

        self._injected_strategy_count += inserted + updated
        if inserted or updated:
            logger.info(
                "Lighter injected strategy candidates: inserted=%d updated=%d skipped=%d",
                inserted, updated, skipped,
            )
        return {"scanned": len(traders), "inserted": inserted, "updated": updated, "skipped": skipped}

    # ─── Signal Confirmation ───────────────────────────────

    def confirm_signals(
        self,
        signals: List[Dict],
        primary_exchange: str = "hyperliquid",
    ) -> List[CrossVenueSignal]:
        """
        Run cross-venue confirmation on a batch of signals.
        Logs detailed observability: checked, boosted, downgraded counts.
        """
        # Default-to-long fallbacks removed. Signals without a usable
        # direction are dropped from the pass-through result rather than
        # being silently confirmed as a long.
        def _norm_direction(s) -> str:
            d = str(s.get("direction", "") or "").strip().lower()
            if d in {"buy", "long"}:
                return "long"
            if d in {"sell", "short"}:
                return "short"
            return ""

        if not self.cross_venue:
            logger.info("CrossVenue: single venue mode -- no confirmation possible")
            out = []
            for s in signals:
                d = _norm_direction(s)
                if not d:
                    continue
                out.append(CrossVenueSignal(
                    coin=s.get("coin", ""),
                    direction=d,
                    primary_exchange=primary_exchange,
                    primary_score=s.get("score", 0.5),
                ))
            return out

        # Check if any secondary venue is actually healthy
        healthy = self._get_healthy_adapters()
        secondary_healthy = [n for n in healthy if n != primary_exchange]
        if not secondary_healthy:
            logger.info(f"CrossVenue: no healthy secondary venues "
                       f"(states: {self.check_health()}) -- skipping confirmation")
            out = []
            for s in signals:
                d = _norm_direction(s)
                if not d:
                    continue
                out.append(CrossVenueSignal(
                    coin=s.get("coin", ""),
                    direction=d,
                    primary_exchange=primary_exchange,
                    primary_score=s.get("score", 0.5),
                ))
            return out

        confirmed = self.cross_venue.confirm_batch(signals, primary_exchange)

        # Observability: count results
        checked = len(confirmed)
        boosted = sum(1 for c in confirmed if c.confirmation_score > 0.15)
        no_data = sum(1 for c in confirmed if c.venue_count <= 1)
        avg_score = (sum(c.confirmation_score for c in confirmed) / max(checked, 1))

        logger.info(
            f"CrossVenue confirmation: {checked} signals checked, "
            f"{boosted} boosted (score>0.15), "
            f"{no_data} no secondary data, "
            f"avg_score={avg_score:.3f}, "
            f"secondary_venues={secondary_healthy}"
        )

        return confirmed

    # ─── Funding Arb ───────────────────────────────────────

    def scan_funding_arb(self) -> List[FundingArbitrageOpportunity]:
        """Scan for funding rate arbitrage across healthy venues."""
        self._funding_scan_count += 1
        if not self.cross_venue:
            return []

        healthy = self._get_healthy_adapters()
        if len(healthy) < 2:
            logger.debug("Funding arb: need 2+ healthy venues, skipping")
            return []

        return self.cross_venue.scan_funding_arb()

    # ─── Market Data Aggregation ───────────────────────────

    def get_common_markets(self) -> List[str]:
        """Get coins listed on ALL connected HEALTHY venues."""
        self._common_markets_checks += 1
        healthy = self._get_healthy_adapters()
        if len(healthy) < 2:
            return []

        market_sets = []
        for adapter in healthy.values():
            try:
                markets = set(adapter.get_available_markets())
                if markets:
                    market_sets.append(markets)
            except Exception:
                continue

        if len(market_sets) < 2:
            return []

        common = market_sets[0]
        for s in market_sets[1:]:
            common = common.intersection(s)

        return sorted(common)

    # ─── Stats ─────────────────────────────────────────────

    def get_stats(self) -> Dict:
        """Get scanner stats for dashboard."""
        stats = {
            "venues": list(self.adapters.keys()),
            "venue_count": len(self.adapters),
            "health_check_count": self._health_check_count,
            "common_markets_checks": self._common_markets_checks,
            "funding_scan_count": self._funding_scan_count,
            "lighter_injected_strategy_count": self._injected_strategy_count,
            "lighter_strategy_injection_enabled": bool(
                self.config.get("lighter_strategy_injection_enabled", False)
            ),
        }

        # Per-venue stats with health state
        for name, adapter in self.adapters.items():
            venue_stats = adapter.get_stats()
            state = getattr(adapter, "state", None)
            if state:
                venue_stats["state"] = state.value
            stats[f"venue_{name}"] = venue_stats

        # Cross-venue stats
        if self.cross_venue:
            stats["cross_venue"] = self.cross_venue.get_stats()

        # Last scan result
        if self._last_scan:
            stats["last_scan"] = {
                "timestamp": self._last_scan.timestamp,
                "duration": self._last_scan.cycle_duration_s,
                "traders": self._last_scan.total_unique_traders,
                "multi_venue": self._last_scan.multi_venue_traders,
                "venue_health": self._last_scan.venue_health,
                "arbs": self._last_scan.funding_arb_opportunities,
                "errors": len(self._last_scan.errors),
            }

        return stats
