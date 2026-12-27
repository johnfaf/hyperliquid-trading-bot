"""Were the refusals right?  Plays each refused signal to its end on the prices that followed it.

Only the dashboard reads the result.  It tells a rule that keeps losses away from one that is too strict.
"""
import logging
import math
from collections import defaultdict
from datetime import datetime, timezone

import config
from src.analysis.trade_analytics import trade_return
from src.backtest.simulator import DAY_MS, HOUR_MS, Costs, Exits, Market, Order, simulate
from src.core import clock_provider
from src.data import database as db
from src.data import decision_journal, hyperliquid_client, refusals
from src.signals.signal_schema import RiskParams
from src.signals.trade_costs import half_spread
from src.trading.paper_reporting import fields, timestamp

logger = logging.getLogger(__name__)

STATE = "refused_signals"
EVERY_S = 3_600
LONGEST_HOLD_H = 24
LOOK_BACK_MS = 10 * DAY_MS
COINS_A_RUN = 15          # one price request each
KEEP = 3_000
ENOUGH_TRADES, ENOUGH_DAYS = 30, 5
SIDES = {"long": 1, "buy": 1, "short": -1, "sell": -1}


def _iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


def _refused(since_ms, until_ms):
    with db.get_connection(for_read=True) as conn:
        rows = conn.execute("""
            SELECT created_at, coin, side, source, source_key, final_status, firewall_decision, rejection_reason,
                   paper_trade_id, proposed_leverage, raw_signal
            FROM decision_snapshots WHERE created_at > ? AND created_at <= ? ORDER BY created_at LIMIT 20000
        """, (_iso(since_ms), _iso(until_ms))).fetchall()
    for row in map(dict, rows):
        reason, seen, side = decision_journal.refusal_reason(row), timestamp(str(row["created_at"])), SIDES.get(row["side"])
        if reason and seen and side:
            yield {**row, "time": int(seen.timestamp() * 1000), "side": side, "rule": refusals.name(reason)}


def _order(signal):
    """The trade the signal asked for, with the exits it brought along."""
    risk = fields(fields(signal["raw_signal"]).get("risk"))
    risk = RiskParams(**{key: value for key, value in risk.items() if key in RiskParams.__dataclass_fields__})
    leverage = max(float(signal["proposed_leverage"] or 1), 1.0)
    stop = risk.resolve_price_stop_loss_pct(leverage)
    return Order(signal["coin"], signal["side"], signal["time"], 1.0, Exits(
        stop_pct=stop, target_pct=risk.resolve_price_take_profit_pct(leverage) or math.inf,
        trail_pct=risk.resolve_price_trailing_pct(leverage) if risk.trailing_stop else 0.0,
        trail_after_pct=risk.trail_activate_at_r * stop, breakeven_after_pct=risk.break_even_at_r * stop,
        breakeven_buffer_pct=risk.resolve_price_break_even_buffer_pct(leverage),
        max_hold_ms=int(min(risk.time_limit_hours or LONGEST_HOLD_H, LONGEST_HOLD_H) * HOUR_MS),
    ), leverage=leverage)


def _market(coin, start_ms, end_ms):
    bars = hyperliquid_client.get_candles(coin, "5m", start_ms, end_ms)
    return Market(*([float(bar[key]) for bar in bars] for key in "tohlc")) if bars else None


def update():
    """Play the refused signals whose time is over.  Returns how many trades that gave.

    A rule that refuses the same idea every few minutes refused one trade, so the next one
    counts only after the first has ended.
    """
    now, state = clock_provider.unix_ms(), db.get_bot_state(STATE) or {}
    until = now - (LONGEST_HOLD_H + 1) * HOUR_MS
    trades, busy, by_coin = state.get("trades", []), state.get("busy", {}), {}
    for signal in _refused(max(state.get("done_ms", 0), now - LOOK_BACK_MS), until):
        if signal["coin"] not in by_coin and len(by_coin) == COINS_A_RUN:
            until = signal["time"] - 1    # the rest waits for the next run
            break
        by_coin.setdefault(signal["coin"], []).append(signal)
    usual = (config.PAPER_TRADING_SLIPPAGE_MIN_BPS + config.PAPER_TRADING_SLIPPAGE_MAX_BPS) / 2
    added = []
    for coin, signals in by_coin.items():
        try:
            market = _market(coin, signals[0]["time"], now)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Refused signals in %s not played: %s", coin, exc)
            continue
        costs = Costs(fee_bps=config.PAPER_TRADING_TAKER_FEE_BPS, slippage_bps=max(usual, half_spread(coin) * 10_000))
        for signal in signals if market else ():
            idea = "|".join(str(signal[key]) for key in ("rule", "source_key", "coin", "side"))
            order = _order(signal)
            if signal["time"] < busy.get(idea, 0) or not order.exits.stop_pct > 0:
                continue
            for trade in simulate({coin: market}, [order], costs=costs, curve_time=()).trades:
                busy[idea] = trade["exit_time"]
                added.append([signal["time"], signal["rule"], signal["source"], coin, signal["side"],
                              round(trade["net"] / trade["notional"] * 100, 3)])
    db.set_bot_state(STATE, {"done_ms": until, "trades": (trades + added)[-KEEP:],
                             "busy": {idea: end for idea, end in busy.items() if end > until}})
    return len(added)


def measure(trades):
    """Average result in percent, how many won, and how many standard errors the average is away from zero.

    ``trades`` are (time in ms, result in percent).  What happens on one day rises and falls together,
    so a day counts as one observation however many trades it has.
    """
    count = len(trades)
    average = sum(result for _, result in trades) / count
    days = defaultdict(float)
    for time, result in trades:
        days[time // DAY_MS] += result - average
    spread = math.sqrt(sum(day * day for day in days.values()) * len(days) / max(len(days) - 1, 1)) / count
    sure = average / spread if spread and len(days) > 1 else 0.0
    enough = count >= ENOUGH_TRADES and len(days) >= ENOUGH_DAYS
    return {"trades": count, "days": len(days), "average": average, "won": sum(result > 0 for _, result in trades) / count,
            "sure": sure, "verdict": "too early" if not enough else "loses" if sure <= -2 else "wins" if sure >= 2 else "unclear"}


def summary(days=30):
    """What the refused trades would have made, by rule and by source, and what the allowed ones made."""
    state, since = db.get_bot_state(STATE) or {}, clock_provider.unix_ms() - days * DAY_MS
    trades, allowed = [trade for trade in state.get("trades", []) if trade[0] >= since], []
    with db.get_connection(for_read=True) as conn:
        for row in conn.execute("SELECT opened_at, entry_price, size, leverage, pnl FROM paper_trades "
                                "WHERE status = 'closed' AND opened_at >= ?", (_iso(since),)).fetchall():
            opened, result = timestamp(str(row["opened_at"])), trade_return(dict(row))
            if opened and result is not None:
                allowed.append((int(opened.timestamp() * 1000), result * 100))

    def by(place):
        groups = defaultdict(list)
        for trade in trades:
            groups[trade[place]].append((trade[0], trade[-1]))
        return {name: measure(group) for name, group in groups.items()}

    return {"rules": by(1), "sources": by(2), "allowed": measure(allowed) if allowed else None,
            "played_until": state.get("done_ms")}
