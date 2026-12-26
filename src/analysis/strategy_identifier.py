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


def _estimate_sharpe(metrics: Dict) -> float:
    """
    Estimate Sharpe ratio from aggregate strategy metrics.

    ★ H25 NOTE: this is the one Sharpe path that does NOT route through
    ``src.analysis.sharpe`` because we don't have a per-trade or per-day
    return series here — only aggregates (trade_count, win_rate,
    profit_factor).  The output is therefore a heuristic estimate, NOT a
    direct calculation, and should not be compared 1:1 with values
    produced by the canonical helpers in src.analysis.sharpe.  We clamp
    to [-3, +5] to keep the heuristic from outranging real measurements
    in downstream scoring.

    Without daily return series, we approximate using:
    - profit_factor: measures reward/risk (PF > 1 = profitable)
    - win_rate: higher WR = more consistent
    - trade_count: more trades = more statistical confidence

    Formula: Sharpe ≈ (2 * WR - 1) * sqrt(trades_per_year) * log(PF) / volatility_estimate

    This gives reasonable estimates:
    - WR=55%, PF=1.5, 200 trades → Sharpe ≈ 1.2
    - WR=60%, PF=2.0, 500 trades → Sharpe ≈ 2.5
    - WR=45%, PF=0.8, 100 trades → Sharpe ≈ -0.5
    """
    trade_count = metrics.get("trade_count", 0) or 0
    win_rate = (metrics.get("win_rate", 0) or 0) / 100.0  # convert from pct
    # ★ H27 propagation: research_cycle now passes None when PF is unknown.
    # Treat None / non-numeric as "no edge" so the heuristic returns 0.0
    # rather than crashing on a None comparison.
    raw_pf = metrics.get("profit_factor", 0)
    try:
        profit_factor = float(raw_pf) if raw_pf is not None else 0.0
    except (TypeError, ValueError):
        profit_factor = 0.0

    if trade_count < 5 or profit_factor <= 0:
        return 0.0

    # Edge: Kelly-like approximation
    # Sharpe ≈ (mean_return / std_return) * sqrt(N)
    # Using: mean_return ∝ (2*WR - 1) and profit_factor as reward/risk proxy
    edge = 2 * win_rate - 1  # ranges from -1 to +1

    # Annualize: assume trades span ~90 days, scale to yearly
    import math
    trades_per_year = trade_count * (365 / 90)
    if trades_per_year <= 0:
        return 0.0

    # Use log(PF) as a signal strength measure (PF=1 → 0, PF=2 → 0.69, PF=3 → 1.1)
    pf_signal = math.log(max(profit_factor, 0.01))

    # Combine edge and PF signal, scaled by sqrt of annual trade count
    # This mimics: Sharpe = mean/std * sqrt(N)
    raw_sharpe = (edge * 0.5 + pf_signal * 0.5) * math.sqrt(min(trades_per_year, 2000)) / 10

    return round(max(-3.0, min(5.0, raw_sharpe)), 3)  # clamp to [-3, 5]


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
        self._refresh_market_context()

    def _refresh_market_context(self):
        """Get current market conditions for context."""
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
        """
        Save identified strategies to the database with pre-save filtering
        and batch inserts for performance.

        Fixes applied:
        - Pre-save confidence filter: discard strategies below MIN_SAVE_CONFIDENCE
        - Trader address in logs: trace every strategy to its source wallet
        - Batch DB insert: single transaction instead of one-by-one
        """
        # Step 1: Pre-save filter — reject low-confidence garbage before DB
        qualified = []
        discarded = 0
        for strat in strategies:
            conf = strat.get("confidence", 0)
            addr = strat.get("trader_address", "unknown")[:10]
            stype = strat.get("type", "unknown")

            if conf < self.MIN_SAVE_CONFIDENCE:
                logger.debug(f"Discarded {stype} from {addr}... -- "
                           f"confidence too low ({conf:.2f} < {self.MIN_SAVE_CONFIDENCE})")
                discarded += 1
                continue
            qualified.append(strat)

        if discarded > 0:
            logger.info(f"Pre-save filter: discarded {discarded}/{len(strategies)} "
                       f"low-confidence strategies (< {self.MIN_SAVE_CONFIDENCE})")

        if not qualified:
            return []

        # Step 2: Prepare batch data
        batch_data = []
        source_validated = []
        for strat in qualified:
            metrics = strat.get("metrics", {})
            source_wallet = str(strat.get("trader_address") or "").strip().lower()
            if not db.is_valid_trader_address(source_wallet):
                logger.warning(
                    "Discarded %s strategy with invalid source wallet %s",
                    strat.get("type", "unknown"),
                    source_wallet[:18] if source_wallet else "<missing>",
                )
                continue
            try:
                bot_score = float(
                    strat.get("bot_score", metrics.get("bot_score", 0)) or 0
                )
            except (TypeError, ValueError):
                bot_score = 0.0
            if bot_score >= float(getattr(config, "BOT_THRESHOLD", 3)):
                logger.info(
                    "Discarded %s strategy from bot-like source %s (bot_score=%.2f)",
                    strat.get("type", "unknown"),
                    source_wallet[:10],
                    bot_score,
                )
                continue
            addr = source_wallet[:8]
            params = dict(strat.get("parameters") or {})
            params.update({
                "source_wallet": source_wallet,
                "source_wallet_validated_at": datetime.now(timezone.utc).isoformat(),
                "source_wallet_bot_score": bot_score,
            })
            batch_data.append({
                "name": f"{strat['type']}_{addr}",
                "description": strat.get("description", ""),
                "strategy_type": strat["type"],
                "parameters": params,
                "total_pnl": metrics.get("pnl", 0),
                "trade_count": metrics.get("trade_count", 0),
                "win_rate": metrics.get("win_rate", 0),
                "sharpe_ratio": _estimate_sharpe(metrics),
            })
            source_validated.append(strat)

        if not batch_data:
            logger.info("No strategies passed source-wallet validation")
            return []

        # Step 3: Batch insert (single transaction)
        try:
            saved_ids = db.save_strategies_batch(batch_data)

            # Log with trader address for traceability
            for strat, sid in zip(source_validated, saved_ids):
                addr = strat.get("trader_address", "unknown")[:10]
                logger.debug(f"Saved strategy for {addr}...: {strat['type']} "
                            f"(confidence: {strat['confidence']:.2f})")

            logger.info(f"Batch saved {len(saved_ids)} strategies "
                       f"({discarded} discarded, {len(strategies)} total input)")
            return saved_ids

        except Exception as e:
            logger.error(f"Batch save error: {e} -- falling back to individual inserts")
            # Fallback to one-by-one if batch fails
            saved_ids = []
            for strat in qualified:
                try:
                    metrics = strat.get("metrics", {})
                    source_wallet = str(strat.get("trader_address") or "").strip().lower()
                    if not db.is_valid_trader_address(source_wallet):
                        continue
                    try:
                        bot_score = float(
                            strat.get("bot_score", metrics.get("bot_score", 0)) or 0
                        )
                    except (TypeError, ValueError):
                        bot_score = 0.0
                    if bot_score >= float(getattr(config, "BOT_THRESHOLD", 3)):
                        continue
                    addr = source_wallet[:8]
                    params = dict(strat.get("parameters") or {})
                    params.update({
                        "source_wallet": source_wallet,
                        "source_wallet_validated_at": datetime.now(timezone.utc).isoformat(),
                        "source_wallet_bot_score": bot_score,
                    })
                    strategy_id = db.save_strategy(
                        name=f"{strat['type']}_{addr}",
                        description=strat.get("description", ""),
                        strategy_type=strat["type"],
                        parameters=params,
                        total_pnl=metrics.get("pnl", 0),
                        trade_count=metrics.get("trade_count", 0),
                        win_rate=metrics.get("win_rate", 0),
                        sharpe_ratio=_estimate_sharpe(metrics),
                    )
                    saved_ids.append(strategy_id)
                except Exception as inner_e:
                    logger.error(f"Error saving strategy {strat.get('type')}: {inner_e}")
            return saved_ids


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    identifier = StrategyIdentifier()
    print(f"Market context loaded for {len(identifier.market_context)} coins")
    print("Strategy identifier ready.")
