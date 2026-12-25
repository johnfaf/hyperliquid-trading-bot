"""Turn recorded signals into orders, so the strategy check can judge them like any strategy.

Every signal becomes an order at the time it was first known.  A copied position is held
until the source wallet was seen to close or halve it, or until ``max_hold_ms``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.backtest.simulator import Exits, Order

HOUR_MS = 3_600_000
MAX_UNSEEN_S = 900   # After a longer gap we no longer know when the wallet really moved.


def signal_orders(signals: Sequence[Mapping[str, Any]], coins: Sequence[str], exits: Exits, *,
                  fraction: float, max_hold_ms: int = 24 * HOUR_MS) -> Tuple[List[Order], Dict[str, int]]:
    """Orders for one source, in time order, plus how many signals were left out and why."""
    orders, skipped = [], Counter()
    open_copies: Dict[Tuple[str, str], List[int]] = defaultdict(list)   # (wallet, coin) -> orders still waiting for an exit
    wanted = set(coins)
    for signal in sorted(signals, key=lambda s: (s["observed_ms"], s["id"])):
        now, coin, change = signal["observed_ms"], signal["coin"], signal["details"].get("change")
        copied = (signal["actor"], coin) if change else None
        if change in ("close", "reduce", "flip"):
            for index in open_copies.pop(copied, []):
                held = min(max(1, now - orders[index].time), max_hold_ms)
                orders[index] = replace(orders[index], exits=replace(orders[index].exits, max_hold_ms=held))
        if signal["side"] == "flat":
            continue
        if change == "already_open":
            skipped["position was open before recording started"] += 1
        elif change and signal["details"].get("unseen_s", 0) > MAX_UNSEEN_S:
            skipped["wallet had not been seen for over 15 minutes"] += 1
        elif coin not in wanted:
            skipped[f"no price history for {coin}"] += 1
        else:
            orders.append(Order(
                coin, 1 if signal["side"] == "long" else -1, now, fraction,
                replace(exits, max_hold_ms=max_hold_ms, on_reverse_signal=not change),
                priority=float(signal["confidence"] or 0.0), tag=signal["source"],
            ))
            if copied:
                open_copies[copied].append(len(orders) - 1)
    return orders, dict(skipped)
