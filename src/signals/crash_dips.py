"""When to buy a market-wide crash.

Forced selling in a crash pushes coins below where they trade a few hours later.  The
rule buys only while the whole market is falling, because a coin that crashes alone
often keeps falling:

* Bitcoin is at least 2 normal hourly moves below its average price of the last hour, and
* one of the 20 most traded coins is at least 6 of its own normal moves below its average.

A normal move is the standard deviation of hourly returns over the 30 days up to
midnight UTC.  Each coin is sold a day later.  The running bot and the historical check
use the same functions, so a result in one describes the other.  See docs/crash-buyer.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

import numpy as np

from src.backtest.simulator import DAY_MS, HOUR_MS, Exits, Order

LOOKBACK_DAYS = 30
MIN_DAYS = 14                              # A coin needs this many traded days before it is bought
MIN_MOVES = 200                            # Hourly returns needed to know a normal move
NOT_CRYPTO = frozenset({"PAXG", "XAUT"})   # Tokenised gold does not crash with Bitcoin
_NO_STOP = 0.95                            # Every stop tested sold into the crash and lowered the return


@dataclass(frozen=True)
class Rule:
    btc_moves: float = 2.0
    coin_moves: float = 6.0
    coins: int = 20
    hold_ms: int = DAY_MS
    fraction: float = 0.025    # Share of the account per coin, so at most half of it in all


def normal_move(hourly_closes: Sequence[float]) -> float:
    """Standard deviation of hourly returns, or NaN when there is too little history."""
    moves = np.diff(np.log(np.asarray(hourly_closes, dtype=np.float64)[-LOOKBACK_DAYS * 24:]))
    moves = moves[np.isfinite(moves)]
    return float(moves.std()) if len(moves) > MIN_MOVES else float("nan")


def dips(closes: Sequence[float], per_hour: int) -> np.ndarray:
    """Distance of each close from the average of the hour ending with it: -0.05 is 5% below.

    Missing closes are NaN.  Without 11/12 of an hour the answer is NaN, which never buys.
    """
    closes = np.asarray(closes, dtype=np.float64)
    out = np.full(len(closes), np.nan)
    if len(closes) < per_hour:
        return out
    known = np.isfinite(closes)
    total = np.cumsum(np.r_[0.0, np.where(known, closes, 0.0)])
    count = np.cumsum(np.r_[0, known])
    count = count[per_hour:] - count[:-per_hour]
    average = (total[per_hour:] - total[:-per_hour]) / np.maximum(count, 1)
    enough = count * 12 >= 11 * per_hour
    out[per_hour - 1:][enough] = closes[per_hour - 1:][enough] / average[enough] - 1
    return out


def most_traded(daily_volume: Mapping[str, Sequence[float]], count: int) -> List[str]:
    """Coins with the highest median dollar volume a day.  Days without trading are NaN."""
    medians = {}
    for coin, volume in daily_volume.items():
        volume = np.asarray(volume, dtype=np.float64)[-LOOKBACK_DAYS:]
        volume = volume[np.isfinite(volume)]
        if coin not in NOT_CRYPTO and len(volume) >= MIN_DAYS:
            medians[coin] = float(np.median(volume))
    return sorted(medians, key=lambda coin: (-medians[coin], coin))[:count]


def orders(histories: Mapping[str, "History"], rule: Rule = Rule()) -> List[Order]:   # noqa: F821
    """Every buy the rule signals in 5-minute history, for the strategy check.

    Coins are ranked day by day on what was known then.  Include coins that no longer
    trade, or the result will look better than it was.
    """
    if "BTC" not in histories:
        raise ValueError("the crash buyer needs BTC history to know when the market is falling")
    first = min(int(h.time[0]) for h in histories.values()) // DAY_MS
    days = max(int(h.time[-1]) for h in histories.values()) // DAY_MS + 2 - first
    volume, move, dip = {}, {}, {}
    for coin, history in histories.items():
        bar = 5 * 60_000
        start = int(history.time[0]) // DAY_MS                       # Only this coin's own dates, to save memory
        span = int(history.time[-1]) // DAY_MS + 1 - start
        closes = np.full(span * DAY_MS // bar, np.nan)
        closes[(history.time - start * DAY_MS) // bar] = history.close
        traded = np.bincount((history.time // DAY_MS - start).astype(int), history.volume * history.close, span)
        volume[coin] = np.full(days, np.nan)
        volume[coin][start - first:start - first + span] = np.where(traded > 0, traded, np.nan)
        hourly = closes.reshape(-1, HOUR_MS // bar)[:, -1]
        move[coin] = np.full(days, np.nan)
        for day in range(1, span + 1):
            move[coin][start - first + day] = normal_move(hourly[max(0, day - LOOKBACK_DAYS) * 24:day * 24])
        dip[coin] = (np.arange(1, len(closes) + 1) * bar + start * DAY_MS, dips(closes, HOUR_MS // bar))

    chosen: Dict[str, np.ndarray] = {coin: np.zeros(days, dtype=bool) for coin in histories}
    for day in range(1, days):
        for coin in most_traded({c: v[max(0, day - LOOKBACK_DAYS):day] for c, v in volume.items()}, rule.coins):
            chosen[coin][day] = True

    def low_enough(coin: str, moves: float):
        """Times at which a close was far enough below average, using that day's normal move."""
        when, depth = dip[coin]
        day = when // DAY_MS - first
        return when[depth <= -moves * move[coin][day]], day

    falling = low_enough("BTC", rule.btc_moves)[0]
    exits = Exits(stop_pct=_NO_STOP, max_hold_ms=rule.hold_ms, on_reverse_signal=False)
    out = []
    for coin in histories:
        when = low_enough(coin, rule.coin_moves)[0]
        when = when[np.isin(when, falling) & chosen[coin][when // DAY_MS - first]]
        out += [Order(coin, 1, int(t), rule.fraction, exits, tag="crash_buyer") for t in when]
    return sorted(out, key=lambda o: (o.time, o.coin))
