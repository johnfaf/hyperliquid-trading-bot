"""The stop and the target of a trade are orders: they are filled even while the bot is down or sees no price."""
from datetime import datetime, timedelta, timezone

from src.trading.paper_reporting import fields

UNWATCHED = timedelta(minutes=2)


def _time(text):
    try:
        when = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def first_fill(trade, bars):
    """Which of the two orders these candles fill first; if one candle reaches both, it is the stop."""
    long = trade["side"] == "long"
    stop, target = (float(trade.get(name) or 0) for name in ("stop_loss", "take_profit"))
    for bar in bars:
        start, high, low = (float(bar[name]) for name in "ohl")
        at = datetime.fromtimestamp(bar["t"] / 1000, timezone.utc)
        if stop > 0 and (low <= stop if long else high >= stop):
            moved = stop != float(fields(trade.get("metadata")).get("initial_stop_loss") or stop)
            return {"price": min(start, stop) if long else max(start, stop), "stop": stop, "at": at,
                    "reason": "trailing_stop" if moved else "stop_loss"}
        if target > 0 and (high >= target if long else low <= target):
            return {"price": target, "stop": None, "at": at, "reason": "take_profit"}
    return None


def catch_up(trades, marks, state, now, candles):
    """Look at the minutes that nobody watched.

    ``state`` is what the last check left behind.  Returns the fills by trade id, and when each coin was last seen.
    A coin keeps its old time while the exchange has no answer or a fill is not booked yet: the next check asks again.
    """
    state = state if isinstance(state, dict) else {}
    before = state.get("seen") or dict.fromkeys(state.get("mids") or {}, state.get("observed_at"))
    fills, seen = {}, {}
    for trade in trades:
        coin = trade["coin"]
        last = before.get(coin)
        if coin not in marks:
            if last:
                seen[coin] = last
            continue
        seen.setdefault(coin, now.isoformat())
        looked, opened = _time(last), _time(trade["opened_at"])
        since = looked and opened and max(looked, opened)
        if not since or now - since <= UNWATCHED:
            continue
        start = since.replace(second=0, microsecond=0) + timedelta(minutes=1)
        bars = candles(coin, "1m" if now - start < timedelta(days=3) else "1h",       # The exchange sends 5,000 at most.
                       int(start.timestamp() * 1000), int(now.timestamp() * 1000))
        fill = first_fill(trade, [bar for bar in bars if bar["t"] >= start.timestamp() * 1000])
        if fill:
            fills[trade["id"]] = fill
        if fill or not bars:
            seen[coin] = last
    return fills, seen
