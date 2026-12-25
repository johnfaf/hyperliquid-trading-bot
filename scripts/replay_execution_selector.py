"""Maker-first versus matched controls on one shared cash ledger per arm."""
from argparse import ArgumentParser
from collections import defaultdict
from math import fsum
from pathlib import Path

from scripts.replay_market_selector import (
    PREVIOUS, TEST, inputs, labels, month, read, recent, save,
)
from scripts.replay_shared_sma import (
    CAPITAL, CHASE, END, FEE, HOUR, MAKE, SLIP, START, STEP, YEAR, history, simulate, utc,
)
from src.backtest.execution_selector import select, train
from src.backtest.market_selector import DIRECTION, WINDOW

PRIOR = "07e564d8e91a5e03145e9f31cf25cf535b45fdee1c8002fe039ff0b7260e1ddb"
# source, sizing, penetration in bps (None = taker), slippage
ARMS = {
    "taker": ("pooled", "scaled", None, SLIP),
    "maker": ("pooled", "scaled", 1, SLIP),
    "maker_vol": ("pooled", "volatility", 1, SLIP),
    "coin": ("local", "scaled", 1, SLIP),
    "adaptive": ("local", "adaptive", 1, SLIP),
    "opportunity": ("combined", "adaptive", 1, SLIP),
    "full_taker": ("combined", "adaptive", None, SLIP),
    "maker_strict": ("pooled", "scaled", 5, SLIP),
    "maker_stress": ("pooled", "scaled", 5, 2 * SLIP),
    "full_strict": ("combined", "adaptive", 5, SLIP),
    "full_stress": ("combined", "adaptive", 5, 2 * SLIP),
}


def book(prices, rates, decisions, start, end, spec, *, hourly=False, delay=0):
    source, budget, depth, slip = spec
    signals = defaultdict(list)
    entries = {}
    for (t, c), (row, pick) in decisions.items():
        if t < start or t + delay >= end:
            continue
        extra = source == "combined" and bool(pick["extra"])
        action = (pick["local"] or pick["extra"]) if source == "combined" else pick[source]
        if action:
            fraction = pick["fraction"] if budget == "adaptive" else row["factor"]
            signals[t+delay].append((c, DIRECTION[action] * fraction))
            entries[t+delay, c] = dict(decision_at=t, regime=row["regime"], action=action, extra=extra)
    row, trades = simulate(prices, rates, signals, start, end, budget, slip,
                           hourly=hourly, maker_depth=depth)
    for trade in trades:
        ref = trade.get("signal_at", trade["at"]), trade["coin"]
        trade.update(entries[ref], side=trade.get("side", 1))
    row.update(marked_open=sum(o["reason"] == "window_end" for o in trades),
               eligible=len(entries), extra_candidates=sum(o["extra"] for o in entries.values()),
               extra_trades=sum(o["extra"] for o in trades),
               extra_net=fsum(o["net"] for o in trades if o["extra"]))
    return row, trades


def compare(out, prices, rates, obs, models, start, end, name, prior, hourly=False):
    decisions = {(t, c): (row, select(row, c, models[month(t)]))
                 for (t, c), row in obs.items() if start <= t < end}
    report = {}
    for arm, spec in ARMS.items():
        row, trace = book(prices, rates, decisions, start, end, spec, hourly=hourly)
        if arm == "taker":
            for field in ("net", "dd", "trades", "fees", "funding", "coins"):
                if row[field] != prior["walk"][field]:
                    raise ValueError(f"changed {name} control: {field}")
        row["trace_sha256"] = save(out / f"{name}-{arm}.json", trace)
        report[arm] = row
        print(name, arm, row["trades"], round(row["net"], 2), round(row["dd"], 2), flush=True)
    for arm in ("taker", "maker", "opportunity"):
        row, trace = book(prices, rates, decisions, start, end, ARMS[arm], hourly=hourly, delay=STEP)
        row["trace_sha256"] = save(out / f"{name}-{arm}_delay.json", trace)
        report[arm + "_delay"] = row
    return report


def run(base, out):
    previous = base / "sma24-shared"
    old = read(base / "market-selector/run-v2/summary.json", PRIOR)
    prior = read(previous / "replay-v1/summary.json", PREVIOUS)
    prices, rates, _ = history(base)
    obs, _ = inputs(prices, START, END)
    records = labels(prices, rates, obs, prior["all"]["scaled"], by_coin=True)
    models = {t: train(records, t) for t in sorted({month(u) for u in range(TEST, END+1, 24*HOUR)})}
    seed = dict(cutoff=END, records=[r for r in records if r["at"] >= END - WINDOW and r["end"] < END])
    if train(seed["records"], END) != models[END]:
        raise ValueError("nonreproducible seed")
    report = dict(capital=CAPITAL, orders_enabled=False, prior=PRIOR, training=utc(START),
                  test=utc(TEST), end_exclusive=utc(END), maker=MAKE, taker=FEE, chase=CHASE,
                  arms=ARMS, folds=len(models)-1, models_sha256=save(out / "models.json", models),
                  seed_sha256=save(out / "seed.json", seed))
    for name, start in (("matched", TEST), ("2026", YEAR)):
        report[name] = compare(out, prices, rates, obs, models, start, END, name, old[name])
    prices, rates, start, end, _ = recent(previous)
    obs, _ = inputs(prices, start, end)
    report.update(december_start=utc(start), december_end_exclusive=utc(end))
    report["december"] = compare(out, prices, rates, obs, models, start, end, "december", old["december"], True)
    save(out / "summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
