"""
Strategy Identifier & Classifier
Analyzes trader behavior patterns to identify and classify trading strategies.
Detects patterns like: momentum, mean-reversion, funding arbitrage, breakout, etc.
"""
import logging
from typing import List, Dict, Optional
from datetime import datetime, timezone

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.data import database as db
from src.data import hyperliquid_client as hl

logger = logging.getLogger(__name__)


def _profit_factor_confidence_value(value) -> float:
    """Return a bounded PF contribution for confidence formulas."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if parsed <= 0:
        return 0.0
    return min(parsed, 5.0)


# ─── Strategy Types ────────────────────────────────────────────

STRATEGY_TYPES = {
    "momentum_long": "Rides upward trends with leveraged long positions",
    "momentum_short": "Rides downward trends with leveraged short positions",
    "mean_reversion": "Buys dips and sells rips, expecting price to revert to mean",
    "breakout": "Enters positions on price breakouts from consolidation ranges",
    "scalping": "High-frequency small-profit trades with tight stops",
    "swing_trading": "Medium-term directional bets held for days",
    "trend_following": "Follows established trends across multiple timeframes",
    "concentrated_bet": "Large single-asset positions with high conviction",
}


def main_side(positions: List[Dict]) -> Dict:
    """The side that most of the money in these positions is on, and its coins, the biggest position first.

    The bot trades the first coin.  A strategy without one can never be traded, and a coin that the wallet holds the
    other way round would be traded against the wallet.
    """
    def value(position: Dict) -> float:
        return abs(position["size"] * position["entry_price"])

    longs, shorts = ([p for p in positions if p["side"] == side] for side in ("long", "short"))
    side, held = ("long", longs) if sum(map(value, longs)) >= sum(map(value, shorts)) else ("short", shorts)
    coins = [p["coin"] for p in sorted(held, key=value, reverse=True)]
    return {"direction": side, "coins": list(dict.fromkeys(coins))}


class StrategyIdentifier:
    """Identifies trading strategies from trader behavior data."""

    def __init__(self):
        self.market_context = {}

    def refresh_market_context(self):
        """Fetches the present prices, which a wallet's entry prices are compared with.  Each search needs new ones."""
        try:
            contexts = hl.get_asset_contexts()
            if contexts:
                self.market_context = contexts
        except Exception as e:
            logger.warning(f"Could not refresh market context: {e}")

    def identify_strategies(self, trader_profile: Dict) -> List[Dict]:
        """
        Analyze a trader profile and identify the strategies being used.
        Returns list of identified strategy dicts.
        """
        strategies = []

        positions = trader_profile.get("positions", [])
        pos_analysis = trader_profile.get("position_analysis", {})
        trade_analysis = trader_profile.get("trade_analysis", {})
        address = trader_profile.get("address", "unknown")

        active_positions = [p for p in positions if p["size"] > 0]

        if not active_positions and not trade_analysis.get("total_trades"):
            return strategies

        # Run each detection method
        detectors = [
            self._detect_momentum,
            self._detect_mean_reversion,
            self._detect_scalping,
            self._detect_swing_trading,
            self._detect_concentrated_bet,
            self._detect_trend_following,
            self._detect_breakout,
        ]

        for detector in detectors:
            try:
                result = detector(active_positions, pos_analysis, trade_analysis, address)
                if result:
                    strategies.append(result)
            except Exception as e:
                logger.debug(f"Strategy detection error in {detector.__name__}: {e}")

        # Score and rank the identified strategies
        for strategy in strategies:
            strategy["bot_score"] = trader_profile.get("bot_score", 0)
            strategy["sharpe_ratio"] = trader_profile.get("sharpe_ratio", 0)
        strategies.sort(key=lambda s: s.get("confidence", 0), reverse=True)

        # ★ AUDIT FIX (May 2026): cap to top-N strategies per trader.
        #
        # The detectors are NOT mutually
        # exclusive -- a single trader can trigger multiple detectors
        # at once.  A momentum trader who also concentrates positions
        # at high leverage routinely trips 3-5 detectors.
        #
        # The 2026-05-24 discovery cycle saved 1817 strategies for ~775
        # human traders (2.3 strategies per trader).  That bloat caused
        # the boot-time DB safe-repair AND db_audit to hang on the
        # next 5 deploys (see PR #23 mitigation).
        #
        # Capping at the highest-confidence N strategies keeps the
        # trader's DOMINANT trading patterns while pruning lower-
        # confidence overlapping classifications.  Default N=2 keeps
        # primary + secondary pattern; N=1 collapses to a single
        # strategy per trader; N=0 means no cap.
        try:
            per_trader_cap = int(
                getattr(config, "STRATEGY_PER_TRADER_CAP", 2) or 0
            )
        except (TypeError, ValueError):
            per_trader_cap = 2
        if per_trader_cap > 0 and len(strategies) > per_trader_cap:
            dropped = len(strategies) - per_trader_cap
            logger.debug(
                "Capping %s... to top %d/%d strategies (dropped %d lower-"
                "confidence overlapping classifications)",
                address[:10], per_trader_cap, len(strategies), dropped,
            )
            strategies = strategies[:per_trader_cap]

        if strategies:
            logger.debug(f"Identified {len(strategies)} strategies for trader {address[:10]}")
        return strategies

    def _detect_momentum(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect momentum trading (strong directional bias + leverage)."""
        bias = pos_analysis.get("bias", "neutral")
        avg_lev = pos_analysis.get("avg_leverage", 1)
        win_rate = trade_analysis.get("win_rate", 0)

        if bias in ("strongly_long", "strongly_short") and avg_lev > 2:
            direction = "long" if "long" in bias else "short"
            confidence = min(0.9, 0.4 + (avg_lev / 20) + (win_rate * 0.3))

            return {
                "type": f"momentum_{direction}",
                "description": STRATEGY_TYPES[f"momentum_{direction}"],
                "confidence": confidence,
                "parameters": {
                    "direction": direction,
                    "avg_leverage": avg_lev,
                    "coins": main_side([p for p in positions if p["side"] == direction])["coins"],
                    "win_rate": win_rate,
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": win_rate,
                    "profit_factor": trade_analysis.get("profit_factor", 0),
                },
            }
        return None

    def _detect_mean_reversion(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect mean reversion strategy (buying dips / selling rips).

        ★ M13 FIX: bands scale by realized volatility (ATR%) instead of
        fixed 2% thresholds. Low-vol days no longer produce zero signals
        and high-vol days no longer classify every entry as mean reversion.
        """
        if not positions:
            return None

        # Look for positions entered against recent price moves
        reverted = []
        total_checked = 0

        for pos in positions:
            coin = pos["coin"]
            if coin in self.market_context:
                ctx = self.market_context[coin]
                mark = ctx.get("mark_price", 0)
                oracle = ctx.get("oracle_price", 0)

                if mark and oracle and pos["entry_price"]:
                    # ★ M13: scale threshold by coin volatility (ATR%)
                    # Fall back to 2% if ATR unavailable.
                    atr_pct = float(ctx.get("atr_pct", 0.02) or 0.02)
                    # Mean reversion implies entry displaced by ~1-2× typical move
                    band = max(0.005, min(atr_pct * 1.5, 0.05))  # clamp [0.5%, 5%]

                    # If long and entry is below current mark (bought the dip)
                    if pos["side"] == "long" and pos["entry_price"] < mark * (1 - band):
                        reverted.append(pos)
                    # If short and entry is above current mark (sold the rip)
                    elif pos["side"] == "short" and pos["entry_price"] > mark * (1 + band):
                        reverted.append(pos)
                    total_checked += 1

        if total_checked > 0 and len(reverted) / total_checked > 0.5:
            confidence = min(0.85, 0.3 + (len(reverted) / total_checked) * 0.4 +
                           trade_analysis.get("win_rate", 0) * 0.2)

            return {
                "type": "mean_reversion",
                "description": STRATEGY_TYPES["mean_reversion"],
                "confidence": confidence,
                "parameters": {
                    **main_side(reverted),
                    "reversion_pct": len(reverted) / total_checked,
                    "avg_leverage": pos_analysis.get("avg_leverage", 1),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                    "profit_factor": trade_analysis.get("profit_factor", 0),
                },
            }
        return None

    def _detect_scalping(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect scalping (high frequency, small profits)."""
        frequency = trade_analysis.get("trading_frequency", "")
        if frequency == "scalper" and trade_analysis.get("total_trades", 0) > 20:
            confidence = min(0.9, 0.5 + trade_analysis.get("win_rate", 0) * 0.3 +
                           min(trade_analysis.get("total_trades", 0) / 200, 0.2))
            return {
                "type": "scalping",
                "description": STRATEGY_TYPES["scalping"],
                "confidence": confidence,
                "parameters": {
                    "trades_per_day_est": trade_analysis.get("total_trades", 0),
                    "avg_trade_size": trade_analysis.get("avg_trade_size", 0),
                    "coins": trade_analysis.get("coins_traded", []),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                    "profit_factor": trade_analysis.get("profit_factor", 0),
                },
            }
        return None

    def _detect_swing_trading(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect swing trading (medium-term holds with moderate leverage)."""
        frequency = trade_analysis.get("trading_frequency", "")
        avg_lev = pos_analysis.get("avg_leverage", 1)

        if positions and frequency in ("swing_trader", "position_trader") and 1 < avg_lev < 10:
            pf = _profit_factor_confidence_value(trade_analysis.get("profit_factor"))
            confidence = min(0.85, 0.4 + trade_analysis.get("win_rate", 0) * 0.3 +
                           (pf / 5) * 0.2)
            return {
                "type": "swing_trading",
                "description": STRATEGY_TYPES["swing_trading"],
                "confidence": confidence,
                "parameters": {
                    **main_side(positions),
                    "avg_leverage": avg_lev,
                    "frequency": frequency,
                    "num_positions": pos_analysis.get("num_positions", 0),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                    "profit_factor": trade_analysis.get("profit_factor", 0),
                },
            }
        return None

    def _detect_concentrated_bet(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect concentrated high-conviction bets."""
        concentration = pos_analysis.get("concentration", "")
        num_pos = pos_analysis.get("num_positions", 0)
        avg_lev = pos_analysis.get("avg_leverage", 1)

        if positions and concentration == "concentrated" and num_pos <= 2 and avg_lev > 3:
            confidence = min(0.85, 0.4 + (avg_lev / 20) * 0.3)
            return {
                "type": "concentrated_bet",
                "description": STRATEGY_TYPES["concentrated_bet"],
                "confidence": confidence,
                "parameters": {
                    **main_side(positions),
                    "avg_leverage": avg_lev,
                    "total_notional": pos_analysis.get("total_notional", 0),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                },
            }
        return None

    def _detect_trend_following(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect trend-following strategies."""
        if not positions:
            return None

        # Check if positions align with recent price trends
        trend_aligned = []
        for pos in positions:
            coin = pos["coin"]
            if coin in self.market_context:
                mark = self.market_context[coin].get("mark_price", 0)
                entry = pos["entry_price"]
                if mark and entry:
                    price_change = (mark - entry) / entry
                    # Long and price went up, or short and price went down
                    if (pos["side"] == "long" and price_change > 0.01) or \
                       (pos["side"] == "short" and price_change < -0.01):
                        trend_aligned.append(pos)

        if len(trend_aligned) / len(positions) > 0.6:
            pf = _profit_factor_confidence_value(trade_analysis.get("profit_factor"))
            confidence = min(0.8, 0.3 + (len(trend_aligned) / len(positions)) * 0.3 +
                           min(pf / 5, 0.2))
            return {
                "type": "trend_following",
                "description": STRATEGY_TYPES["trend_following"],
                "confidence": confidence,
                "parameters": {
                    **main_side(trend_aligned),
                    "trend_alignment": len(trend_aligned) / len(positions),
                    "avg_leverage": pos_analysis.get("avg_leverage", 1),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                    "profit_factor": trade_analysis.get("profit_factor", 0),
                },
            }
        return None

    def _detect_breakout(self, positions, pos_analysis, trade_analysis, address) -> Optional[Dict]:
        """Detect breakout trading."""
        # Breakout traders typically have recent entries near current price with good PnL
        if not positions:
            return None

        recent_entries = []
        for pos in positions:
            coin = pos["coin"]
            if coin in self.market_context:
                mark = self.market_context[coin].get("mark_price", 0)
                entry = pos["entry_price"]
                if mark and entry:
                    distance = abs(mark - entry) / mark
                    if distance < 0.03 and pos["unrealized_pnl"] > 0:
                        recent_entries.append(pos)

        if len(recent_entries) / len(positions) > 0.5:
            confidence = min(0.7, 0.3 + (len(recent_entries) / len(positions)) * 0.3)
            return {
                "type": "breakout",
                "description": STRATEGY_TYPES["breakout"],
                "confidence": confidence,
                "parameters": {
                    **main_side(recent_entries),
                    "recent_entry_pct": len(recent_entries) / len(positions),
                },
                "trader_address": address,
                "metrics": {
                    "pnl": trade_analysis.get("total_closed_pnl", 0),
                    "trade_count": trade_analysis.get("total_trades", 0),
                    "win_rate": trade_analysis.get("win_rate", 0),
                },
            }
        return None

    # Minimum confidence to save a strategy to DB (prevents strategy bloat)
    MIN_SAVE_CONFIDENCE = 0.60

    def save_identified_strategies(self, strategies: List[Dict]) -> List[int]:
        """Stores the sure ones among the strategies that a search found.  They replace those of earlier searches."""
        now, rows = datetime.now(timezone.utc).isoformat(), []
        for strategy in strategies:
            wallet, metrics = str(strategy.get("trader_address") or "").strip().lower(), strategy.get("metrics", {})
            bot_score = float(strategy.get("bot_score") or 0)
            if (strategy.get("confidence", 0) < self.MIN_SAVE_CONFIDENCE or bot_score >= config.BOT_THRESHOLD
                    or not db.is_valid_trader_address(wallet)):
                continue
            rows.append({
                "name": f"{strategy['type']}_{wallet[:8]}", "description": strategy.get("description", ""),
                "strategy_type": strategy["type"],
                "parameters": {**(strategy.get("parameters") or {}), "source_wallet": wallet,
                               "source_wallet_validated_at": now, "source_wallet_bot_score": bot_score},
                "total_pnl": metrics.get("pnl", 0), "trade_count": metrics.get("trade_count", 0),
                "win_rate": metrics.get("win_rate", 0), "sharpe_ratio": strategy.get("sharpe_ratio", 0),
            })
        ids = db.replace_found_strategies(rows)
        logger.info("%d strategies in use, found in %d wallets. %d were too unsure", len(ids),
                    len({row["parameters"]["source_wallet"] for row in rows}), len(strategies) - len(rows))
        return ids
