"""Higher allocation maker-first controls, pullbacks, risk targeting and market specialists."""
from argparse import ArgumentParser
from pathlib import Path
from typing import NamedTuple

from scripts.replay_execution_selector import book
from scripts.replay_market_selector import PREVIOUS, TEST, inputs, labels, month, read, recent, save
from scripts.replay_shared_sma import CAPITAL, END, HOUR, SLIP, START, STEP, YEAR, history, utc
from src.backtest.maker_allocation import choose, pullback, regime, train
from src.backtest.market_selector import WINDOW

PRIOR = "8584775dc2eff9846e6d408157a2086a0192e908109ccfedeecdb294817b5dad"


class Policy(NamedTuple):
    size: str = "thirds"
    wait: int = 0  # five-minute intervals
    depth: int | None = 1
    retrace: bool = False
    specialized: bool = False
    slip: float = SLIP


ARMS = {
    "taker": Policy("scaled", depth=None),
    "maker": Policy("scaled"),
    "maker_delay": Policy("scaled", 1),
    "thirds_taker": Policy(depth=None),
    "thirds": Policy(),
    "thirds_5": Policy(wait=1),
    "thirds_5_taker": Policy(wait=1, depth=None),
    "risk": Policy("risk_target"),
    **{f"risk_{n*5}": Policy("risk_target", n) for n in (1, 3, 6)},
    **{f"pullback_{n*5}": Policy("risk_target", n, retrace=True) for n in (1, 3, 6)},
    "specialist": Policy("risk_target", specialized=True),
    "specialist_5": Policy("risk_target", 1, specialized=True),
    "specialist_pullback_5": Policy("risk_target", 1, retrace=True, specialized=True),
    "thirds_5_strict": Policy(wait=1, depth=5),
    "thirds_5_stress": Policy(wait=1, depth=5, slip=2*SLIP),
    "risk_5_strict": Policy("risk_target", 1, 5),
    "risk_5_stress": Policy("risk_target", 1, 5, slip=2*SLIP),
    "specialist_5_stress": Policy("risk_target", 1, 5, specialized=True, slip=2*SLIP),
}


def evaluate_book(prices, rates, decisions, start, end, policy, *, hourly=False):
    delay = STEP * policy.wait
    selected = {}
    rejected = 0
    for (t, c), (row, actions) in decisions.items():
        action = actions["specialist" if policy.specialized else "pooled"]
        if not action or t < start or t + delay >= end:
            continue
        if policy.retrace and not pullback(action, row["price"], prices[c][t+delay-STEP].close):
            rejected += 1
            continue
        if policy.specialized and actions["market"] == "volatile":
            row = dict(row, factor=row["factor"] * .5)
        selected[t, c] = row, {"selected": action}
    summary, trace = book(prices, rates, selected, start, end,
                          ("selected", policy.size, policy.depth, policy.slip), hourly=hourly, delay=delay)
    for trade in trace:
        trade["market"] = decisions[trade["decision_at"], trade["coin"]][1]["market"]
    summary["retrace_rejections"] = rejected
    return summary, trace


def compare(out, prices, rates, obs, models, start, end, name, old, previous, hourly=False):
    decisions = {(t, c): (row, choose(row, models[month(t)]))
                 for (t, c), row in obs.items() if start <= t < end}
    result = {}
    controls = {a: previous[name][a] for a in ("taker", "maker", "maker_delay")}
    controls["thirds_taker"] = old[name]["walk_thirds"]
    for arm, policy in ARMS.items():
        row, trades = evaluate_book(prices, rates, decisions, start, end, policy, hourly=hourly)
        if arm in controls:
            for field in ("net", "dd", "trades", "funding", "fees", "coins"):
                if row[field] != controls[arm][field]:
                    raise ValueError(f"{name} {arm} control changed: {field}")
        row["trace_sha256"] = save(out / f"{name}-{arm}.json", trades)
        result[arm] = row
        print(name, arm, row["trades"], round(row["net"], 2), round(row["dd"], 2), flush=True)
    return result


def run(base, out):
    prev = read(base / "execution-selection/run-v1/summary.json", PRIOR)
    old = read(base / "market-selector/run-v2/summary.json", prev["prior"])
    original = base / "sma24-shared"
    ref = read(original / "replay-v1/summary.json", PREVIOUS)
    prices, rates, _ = history(base)
    obs, _ = inputs(prices, START, END)
    records = labels(prices, rates, obs, ref["all"]["scaled"], by_coin=True)
    for r in records:
        r["market"] = regime(obs[r["at"], r["coin"]])
    models = {t: train(records, t) for t in sorted({month(u) for u in range(TEST, END+1, 24*HOUR)})}
    seed = dict(cutoff=END, records=[r for r in records if r["at"] >= END-WINDOW and r["end"] < END])
    if train(seed["records"], END) != models[END]:
        raise ValueError("inconsistent calibration")
    report = dict(orders_enabled=False, prior=PRIOR, capital=CAPITAL, training=utc(START), test=utc(TEST),
                  end_exclusive=utc(END), folds=len(models)-1, arms={a: p._asdict() for a, p in ARMS.items()},
                  models_sha256=save(out / "models.json", models), seed_sha256=save(out / "seed.json", seed))
    for name, start in (("matched", TEST), ("2026", YEAR)):
        report[name] = compare(out, prices, rates, obs, models, start, END, name, old, prev)
    prices, rates, start, end, _ = recent(original)
    obs, _ = inputs(prices, start, end)
    report.update(december_start=utc(start), december_end_exclusive=utc(end))
    report["december"] = compare(out, prices, rates, obs, models, start, end, "december", old, prev, True)
    save(out / "summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
