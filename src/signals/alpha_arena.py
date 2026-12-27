"""The built-in rules of the former Arena, kept for tests and studies.  The bot does not trade them.

Until December 2026 ten agents, one for each rule, competed on the last 30 days of prices, and the best were allowed to
trade on paper.  On 14 coins from 2020 to 2026 every rule lost money after costs in every year, and rules that had
lately made money lost more on the next day than the others (docs/strategy-check.md).

``scripts.strategy_check`` judges the rules as "agent:breakout", and the studies of Bitcoin entries
(``src.backtest.candle_exit_replay``) take their entries from "trend_following".  Three names promise more than there
is: "contrarian" is the same rule as "mean_reversion", "funding_arb" compares two averages and never looked at funding,
and "lstm_direction" is what that agent did while its neural network had no opinion.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.backtest.simulator import HOUR_MS, Exits, Market, Order
from src.core.coin_names import exchange_coin
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal

logger = logging.getLogger(__name__)

RULES = (
    "momentum_long", "momentum_short", "mean_reversion", "breakout", "scalping", "swing_trading", "funding_arb",
    "trend_following", "contrarian", "lstm_direction",
)
PARAMS = {"confidence_threshold": 0.50, "position_pct": 0.05, "stop_loss_pct": 0.05, "take_profit_pct": 0.10,
          "max_leverage": 2.0}


def candle_market(candles: List[Dict]) -> Market:
    """Execution bars for a candle series.  Bars without timestamps are taken as hourly."""
    times = [int(c.get("timestamp") or 0) for c in candles]
    if any(b - a < 60_000 for a, b in zip(times, times[1:])):
        times = [i * HOUR_MS for i in range(len(candles))]
    return Market(times, *([c[k] for c in candles] for k in ("open", "high", "low", "close")))


@dataclass
class ArenaAgent:
    """One rule with its settings."""
    agent_id: str
    name: str
    strategy_type: str                   # One of RULES
    params: Dict[str, Any] = field(default_factory=lambda: dict(PARAMS))


class Backtester:
    """Turns a rule and past candles into orders for the shared simulator (``src.backtest.simulator``)."""

    def __init__(self, risk_policy_engine: Optional[object] = None):
        self.risk_policy_engine = risk_policy_engine

    def agent_orders(self, agent: ArenaAgent, coin: str, candles: List[Dict], market: Market) -> List[Order]:
        """The agent's signal at each candle close, seeing only candles up to that one."""
        orders = []
        for i in range(20, len(candles)):   # A rule looks at the last 21 candles.
            with np.errstate(divide="ignore", invalid="ignore"):   # RSI of a run without losses is 100.
                signal = self._agent_generate_signal(agent, candles[i - 20:i + 1], candles[i], coin=coin)
            if signal:
                orders.append(self._signal_order(agent, coin, signal, int(market.time[i]) + market.step))
        return orders

    def _signal_order(self, agent: ArenaAgent, coin: str, signal: Dict, known_at: int) -> Order:
        """Size and exits for one signal, using the same risk policy as the bot's trades."""
        price = float(signal["price"])
        trade_signal = self._resolve_trade_signal(agent, signal, price)
        risk = trade_signal.risk
        leverage = max(float(trade_signal.leverage or 1.0), 1.0)
        # A1: atr_pct lets config.ATR_STOP_FLOOR_ENABLED widen tight stops here too.
        stop, target = risk.resolve_trigger_prices(
            price, signal["side"], leverage, atr_pct=(trade_signal.context or {}).get("atr_pct"),
        )
        one_r = max(risk.resolve_roe_stop_loss_pct(leverage), 1e-9) / leverage   # As a price move
        trails = bool(risk.trailing_stop) and float(risk.trail_activate_at_r or 0.0) > 0
        return Order(
            coin, 1 if signal["side"] == "long" else -1, known_at,
            fraction=float(agent.params.get("position_pct", 0.05) or 0.05) * leverage,
            exits=Exits(
                stop_pct=abs(price - stop) / price,
                target_pct=abs(target - price) / price,
                trail_pct=risk.resolve_price_trailing_pct(leverage) if trails else 0.0,
                trail_after_pct=float(risk.trail_activate_at_r or 0.0) * one_r,
                breakeven_after_pct=float(risk.break_even_at_r or 0.0) * one_r,
                breakeven_buffer_pct=risk.resolve_price_break_even_buffer_pct(leverage),
                max_hold_ms=max(HOUR_MS, int(float(risk.time_limit_hours or 1.0) * HOUR_MS)),
                # The bot's trades run to their own exits, not to the rule's next signal.
                on_reverse_signal=False,
            ),
            leverage=leverage, priority=float(signal.get("confidence", 0.0) or 0.0), tag=agent.strategy_type,
        )

    def _agent_generate_signal(self, agent: ArenaAgent, bars: List[Dict], current_bar: Dict,
                               coin: str = "BTC") -> Optional[Dict]:
        """What the agent's rule says at the last of the bars that it may see."""
        if len(bars) < 21:
            return None

        closes = np.array([b["close"] for b in bars[-21:]])
        current_price = current_bar["close"]
        sma_fast, sma_slow = np.mean(closes[-5:]), np.mean(closes[-20:])
        returns = np.diff(closes) / (closes[:-1] + 1e-10)
        # RSI of 14 hours
        avg_gain = np.mean([max(r, 0) for r in returns[-14:]])
        avg_loss = np.mean([-min(r, 0) for r in returns[-14:]])
        rsi = 100 - 100 / (1 + avg_gain / avg_loss)

        atr_pct = np.std(returns[-14:])
        rising, falling = sma_fast > sma_slow, sma_fast < sma_slow
        apart = abs(sma_fast - sma_slow) / sma_slow
        rule = agent.strategy_type
        side = None
        confidence = 0.0

        if rule in ("momentum_long", "momentum_short", "trend_following"):
            if rising and 50 < rsi < 80 and rule != "momentum_short":
                side, confidence = "long", min(0.5 + apart * 10, 0.95)
            elif falling and 20 < rsi < 50 and rule != "momentum_long":
                side, confidence = "short", min(0.5 + apart * 10, 0.95)

        elif rule in ("mean_reversion", "contrarian"):
            if rsi < 30:
                side, confidence = "long", 0.5 + (30 - rsi) / 60
            elif rsi > 70:
                side, confidence = "short", 0.5 + (rsi - 70) / 60

        elif rule == "breakout":
            if current_price > max(b["high"] for b in bars[-20:]) * 0.99:
                side, confidence = "long", 0.6
            elif current_price < min(b["low"] for b in bars[-20:]) * 1.01:
                side, confidence = "short", 0.6

        elif rule == "scalping":   # Back to the average of five hours
            if current_price < sma_fast * 0.99:
                side, confidence = "long", 0.55
            elif current_price > sma_fast * 1.01:
                side, confidence = "short", 0.55

        elif rule == "swing_trading":
            if rising and rsi < 60:
                side, confidence = "long", 0.55 + (60 - rsi) / 100
            elif falling and rsi > 40:
                side, confidence = "short", 0.55 + (rsi - 40) / 100

        elif rule == "lstm_direction":   # Two or three of: the averages, the RSI, moves that grow
            up, down = int(rising), int(not rising)
            up += int(rsi > 55)
            down += int(rsi < 45)
            if np.std(returns[-5:]) > np.std(returns[-10:-5]) * 1.2:
                up, down = up + int(rising), down + int(not rising)
            if up >= 2 and down == 0:
                side, confidence = "long", 0.5 + up * 0.1
            elif down >= 2 and up == 0:
                side, confidence = "short", 0.5 + down * 0.1

        elif rising or falling:   # "funding_arb"
            side, confidence = "long" if rising else "short", 0.5

        if side is None or confidence < agent.params.get("confidence_threshold", 0.5):
            return None
        return {"coin": coin, "side": side, "confidence": confidence, "price": current_price, "atr_pct": atr_pct}

    def _resolve_trade_signal(self, agent: ArenaAgent, signal: Dict, entry_price: float) -> TradeSignal:
        params = agent.params
        atr_pct = float(signal.get("atr_pct", 0.02) or 0.02)
        trade_signal = TradeSignal(
            coin=exchange_coin(signal.get("coin") or "BTC"),
            side=SignalSide(signal["side"]),
            confidence=float(signal.get("confidence", 0.5) or 0.5),
            source=SignalSource.ARENA_CHAMPION,
            reason=f"Rule: {agent.strategy_type}",
            strategy_type=agent.strategy_type,
            entry_price=entry_price,
            leverage=float(params.get("max_leverage", 2.0) or 2.0),
            position_pct=float(params.get("position_pct", 0.05) or 0.05),
            risk=RiskParams(
                stop_loss_pct=float(params.get("stop_loss_pct", 0.05) or 0.05),
                take_profit_pct=float(params.get("take_profit_pct", 0.10) or 0.10),
                trailing_stop=True,
                risk_basis=str(params.get("risk_basis", "price") or "price"),
            ),
            context={"features": {}, "atr_pct": atr_pct, "volatility": atr_pct},
        )
        if self.risk_policy_engine:
            try:
                trade_signal = self.risk_policy_engine.apply(trade_signal) or trade_signal
            except Exception as exc:
                logger.debug("The risk policy could not be applied: %s", exc)
        return trade_signal
