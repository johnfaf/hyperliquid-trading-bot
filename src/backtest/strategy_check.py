"""Pass or fail: does a strategy have an edge that survives costs, luck and unseen data?

A strategy passes only if

1. it makes money after costs in the selection period *and* in the holdout, with
   enough trades in each to mean something, and
2. in the holdout it beats two kinds of random copies of itself:

   * *flipped*: whole blocks of days have their direction reversed at random.
     Blocks keep the way real signals cluster in time and across coins; flipping
     signals one by one makes chance look easier to beat than it is.
   * *shifted*: all trades are moved to other dates by one random offset.  This
     keeps the mix of longs and shorts, so being long in a rising market is not
     mistaken for skill.

Checking many strategies and keeping the best is itself a way to get lucky, so the
bar in (2) rises with the number checked together: the chance of a fluke is held to
5% for the whole batch, not for each strategy.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from src.backtest.simulator import DAY_MS, HOUR_MS, Costs, Limits, Market, Order, simulate, summarize

MIN_TRADES = 30
MIN_RANDOM_RUNS = 100   # Always done, so the reported shares mean something even for a clear failure
FALSE_PASS_RATE = 0.05


def runs_needed(strategies: int, runs: int = 200) -> int:
    """Enough random runs to be able to reach the stricter bar for a batch."""
    return max(runs, int(np.ceil(2 * strategies / FALSE_PASS_RATE)))


def flip_blocks(orders: Sequence[Order], flipped: Sequence[Order], rng: np.random.Generator,
                block_ms: int) -> List[Order]:
    """Randomly reverse the direction of all orders within each block of time.

    ``flipped`` holds the same orders with their sides reversed.
    """
    if not orders:
        return []
    block = np.array([o.time for o in orders]) // block_ms
    block -= block.min()
    keep = (rng.random(int(block.max()) + 1) < 0.5)[block]
    return [o if k else f for o, f, k in zip(orders, flipped, keep.tolist())]


def shift_dates(orders: Sequence[Order], rng: np.random.Generator, block_ms: int, start: int, end: int) -> List[Order]:
    """Move all orders by the same random offset, wrapping around inside [start, end)."""
    span = end - start
    offset = int(rng.integers(block_ms // HOUR_MS, max(block_ms // HOUR_MS + 1, (span - block_ms) // HOUR_MS))) * HOUR_MS
    return [replace(o, time=start + (o.time - start + offset) % span) for o in orders]


def _net_bps(trades: Sequence[Dict]) -> float:
    notional = sum(t["notional"] for t in trades)
    return sum(t["net"] for t in trades) / notional * 1e4 if notional else 0.0


def check(markets: Mapping[str, Market], orders: Sequence[Order], *, start: int, holdout: int, end: int,
          capital: float = 2_000.0, costs: Costs = Costs(), limits: Limits = Limits(), runs: int = 200,
          block_days: float = 3.0, seed: int = 0, checked_together: int = 1) -> Dict:
    """Judge one strategy's orders.  Data from ``holdout`` on must not have been used to pick it."""
    if not start < holdout < end:
        raise ValueError("the holdout must start inside the tested window")

    def run(some_orders, window, with_costs=costs) -> Dict:
        return summarize(simulate(markets, some_orders, capital=capital, costs=with_costs, limits=limits,
                                  start=window[0], end=window[1]))

    windows: Dict[str, Tuple[int, int]] = {"selection": (start, holdout), "holdout": (holdout, end)}
    report = {name: run(orders, window) for name, window in windows.items()}
    report["holdout_at_double_costs"] = run(orders, windows["holdout"], costs.scaled(2))

    def held_out_result(some_orders) -> float:
        return _net_bps(simulate(markets, some_orders, capital=capital, costs=costs, limits=limits,
                                 start=holdout, end=end, curve_time=()).trades)

    held_out = sorted((o for o in orders if holdout <= o.time < end), key=lambda o: (o.time, -o.priority, o.coin))
    flipped = [replace(o, side=-o.side) for o in held_out]
    block_ms = int(block_days * DAY_MS)
    actual = held_out_result(held_out)
    allowed = FALSE_PASS_RATE / max(1, checked_together)
    copies = {
        "flipped": lambda rng: flip_blocks(held_out, flipped, rng, block_ms),
        "shifted": lambda rng: shift_dates(held_out, rng, block_ms, holdout, end),
    }
    luck = {}
    for stream, (kind, make) in enumerate(copies.items()):
        rng, results, as_good = np.random.default_rng([seed, stream]), [], 0
        while len(results) < runs:
            results.append(held_out_result(make(rng)))
            as_good += results[-1] >= actual
            if len(results) >= MIN_RANDOM_RUNS and (1 + as_good) / (runs + 1) > allowed:
                break   # Even beating every remaining copy could not bring it under the bar.
        luck[kind] = {
            "runs": len(results), "beaten": len(results) - as_good,
            "chance": round((1 + as_good) / (len(results) + 1), 5),
            "net_bps": [round(float(x), 2) for x in np.percentile(results, [2.5, 50, 97.5])],
        }

    failures = []
    for name in windows:
        if report[name]["trades"] < MIN_TRADES:
            failures.append(f"only {report[name]['trades']} trades in the {name} period (needs {MIN_TRADES})")
        elif report[name]["return_pct"] <= 0:
            failures.append(f"lost money in the {name} period ({report[name]['return_pct']:+.1f}%)")
    for kind, meaning in (("flipped", "random directions"), ("shifted", "the same trades on random dates")):
        if luck[kind]["chance"] > allowed:
            as_good, done = luck[kind]["runs"] - luck[kind]["beaten"], luck[kind]["runs"]
            failures.append(f"{meaning} did as well in {as_good / done:.0%} of {done} runs (allowed: {allowed:.1%})")
    report.update(
        passed=not failures, failures=failures, random_copies=luck, block_days=block_days,
        seed=seed, chance_allowed=round(allowed, 5), checked_together=checked_together,
    )
    return report
