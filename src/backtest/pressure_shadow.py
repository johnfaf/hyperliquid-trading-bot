"""Isolated 1x, compounding BTC pressure/post-only simulation. No order interfaces."""
from collections import Counter
from datetime import UTC, datetime
from math import fsum

from src.backtest.momentum_short_costs import (
    CASH_STATES, DELAY, HORIZON, HOUR, MINUTE, SLIPPAGE_BPS, after, available_at,
    classify, market_signal, passive_price, passive_qty, post,
)

CAPITAL = 10_000.
MINUTES = (10, 35)
OBSERVED = CASH_STATES | {"no_decline", "priced"}


def utc(at):
    return datetime.fromtimestamp(at / 1000, UTC).isoformat()


def grid(start, end):
    for hour in range(start // HOUR * HOUR, end, HOUR):
        for minute in MINUTES:
            t = hour + minute * MINUTE
            if start <= t < end:
                yield t


def decide(book, t):
    signal = market_signal(book, t)
    if signal is None:
        return {"state": "missing_signal"}
    if not signal:
        return {"state": "no_decline"}
    features = classify(book, t)
    if features is None:
        return {"state": "missing_filter"}
    if not features["sell_pressure"]:
        return {"state": "skip", "features": features}
    return {"state": "post", "features": features, "limit": book(available_at(t + DELAY)).ask}


def settle(book, t, decision, equity, mode):
    if decision["state"] != "post":
        return {"state": decision["state"]}
    target = t + DELAY
    ref = book(available_at(target))
    if not ref or ref.ask != decision["limit"]:
        raise ValueError("committed ask mismatch")
    if equity <= 0:
        return {"state": "insufficient_equity"}
    order = post(book, target, equity=equity)
    exit_ = after(book, t + HORIZON)
    # The two UTC slots and the fixed 15-minute exit never straddle hourly funding.
    result = passive_price(order, exit_, {}, equity=equity)
    if result["state"] != "priced":
        return result
    return {"state": "priced", "limit": ref.ask, "quantity": passive_qty(ref.ask, equity),
            "entry_ms": result["entry_ms"], "exit_ms": result["exit_ms"], "exit_ask": exit_.ask,
            **result[mode]}


def balances():
    return dict.fromkeys(SLIPPAGE_BPS, CAPITAL)


def account(ledger):
    """Report measured paths separately from missing evidence, not a zero P&L imputation."""
    equity = peak = CAPITAL
    drawdown = fraction = 0.
    states = Counter()
    trades, months = [], {}
    previous = None
    for t, item in ledger:
        if previous is not None and t <= previous:
            raise ValueError("non-chronological ledger")
        previous = t
        state = item["state"]
        states[state] += 1
        month = months.setdefault(utc(t)[:7], {"trades": 0, "wins": 0, "net": 0., "unknown": 0})
        if state == "priced":
            equity += item["net"]
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
            fraction = max(fraction, (peak - equity) / peak)
            month["trades"] += 1
            month["wins"] += item["net"] > 0
            month["net"] += item["net"]
            trades.append({"signal": utc(t), **item, "balance": equity})
        elif state not in OBSERVED:
            month["unknown"] += 1
        month["balance"] = equity
    net = [trade["net"] for trade in trades]
    losses = -fsum(v for v in net if v < 0)
    unknown = sum(v for k, v in states.items() if k not in OBSERVED)
    return {"states": dict(states), "unknown": unknown, "complete": bool(states) and not unknown,
            "initial": CAPITAL, "measured_balance": equity, "net": fsum(net),
            "return_pct": (equity / CAPITAL - 1) * 100, "closed_drawdown": drawdown,
            "closed_drawdown_pct": fraction * 100, "trades": len(net),
            "wins": sum(n > 0 for n in net), "win_pct": 100 * sum(n > 0 for n in net) / len(net) if net else None,
            "profit_factor": fsum(n for n in net if n > 0) / losses if losses else None,
            "fees": fsum(row["fees"] for row in trades), "slippage": fsum(row["slippage"] for row in trades),
            "best": max(net, default=None), "worst": min(net, default=None),
            "months": months, "fills": trades}
