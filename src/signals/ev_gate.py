"""Refuses a trade whose costs are out of proportion to what it can win and lose.

Costs are certain, the win is not.  An idea that knows nothing reaches its target before its stop in
stop / (stop + target) of all cases, wherever the two are, and so loses just its costs.  To earn them back it has to be
right more often than that, by costs / (stop + target).  An idea that needs too many of these points is refused.

Until December 2026 this gate asked for a gain after costs and took the share of trades a source had won so far as its
chance to win.  With the bot's stops and targets only 34% to 40% of all trades win, so once a source had 30 finished
trades the gate refused about half of its ideas, and nine of ten while the market ranged.  On 873,829 entries since 2020
the refused ones did just as well as the others: docs/entry-rules.md.  Whether a source earns money is judged by its
finished trades, in one place: src/analysis/trade_analytics.py.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import config
from src.signals.trade_costs import estimate_signal_costs_bps


def check_costs(signal: Any, costs: Optional[Dict[str, float]] = None) -> Tuple[bool, str, Dict[str, Any]]:
    """(may it trade, why not, the numbers).  Stop, target and costs are moves of the price in bps, without leverage."""
    if not config.EV_GATE_ENABLED:
        return True, "", {}
    costs = costs or estimate_signal_costs_bps(signal)
    stop = signal.risk.resolve_price_stop_loss_pct(signal.leverage) * 10_000
    target = signal.risk.resolve_price_take_profit_pct(signal.leverage) * 10_000
    if not (stop > 0 and target > 0):
        return True, "", {}         # Nothing to compare the costs with; the schema check asks for a stop.
    total, reach = costs["total_bps"], stop + target
    numbers = {
        "cost_bps": round(total, 3), "stop_bps": round(stop, 3), "target_bps": round(target, 3), "costs": costs,
        "by_chance": round(stop / reach, 4), "must_win": round((stop + total) / reach, 4),
    }
    if total / reach > config.EV_GATE_MAX_COST_SHARE:
        return False, (f"Costs too high: {total / 100:.2f}% for a stop at {stop / 100:.2f}% and a target at "
                       f"{target / 100:.2f}%, so {numbers['must_win']:.0%} must win instead of {numbers['by_chance']:.0%}"), numbers
    return True, "", numbers
