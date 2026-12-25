"""Matched portfolio ablations and rolling validation from pinned candle archives."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from scripts.portfolio_mainnet import bars
from scripts.replay_shared_sma import CAPITAL, END, HOUR, SLIP, START, STEP, YEAR, history, simulate, utc
from src.backtest.market_selector import ARMS, COINS, DIRECTION, FLOOR_BPS, MIN_TRADES, WINDOW, decide, fit, observe

TEST = START + WINDOW
PREVIOUS = "edeee7e2d9a1c1d85f45fec3f7b628cd61e5b70e00d2ad63a342ec826fb34aeb"
DECEMBER = "bb9415a9dd96e514961fba3891dc84260c693cec159a6b8c824a110f6b71eb48"


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"changed input: {path.name}")
    return json.loads(raw)


def save(path, value):
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def month(t):
    dt = datetime.fromtimestamp(t / 1000, timezone.utc)
    return int(dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()*1000)


def inputs(prices, start, end):
    observations = {}
    regimes = Counter()
    for coin in COINS:
        tape = prices[coin]
        for hour in range(start, end, HOUR):
            row = observe([tape[hour - i*HOUR - STEP].close for i in range(48, -1, -1)], hour)
            regimes[row["regime"]] += 1
            if row["cross"] or row["momentum"]:
                observations[hour, coin] = row
    return observations, dict(regimes)


def route(observations, arm, start, models, frozen):
    signals = defaultdict(list)
    actions = {}
    for (t, c), row in observations.items():
        if t < start:
            continue
        model = models[month(t)] if arm == "walk" else frozen
        action = decide(row, arm, model)
        if action:
            signals[t].append((c, row["factor"] * DIRECTION[action]))
            actions[t, c] = action
    return signals, actions


def labels(prices, rates, observations, prior, *, by_coin=False):
    records = []
    for source in ("sma", "momentum"):
        signals, actions = route(observations, source, START, {}, None)
        summary, trades = simulate(prices, rates, signals, START, END, "scaled")
        if source == "sma":
            digest = sha256(json.dumps(trades, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
            if summary["net"] != prior["net"] or digest != prior["trace_sha256"]:
                raise ValueError("prior long-only trade record changed")
        records.extend(outcomes(trades, observations, actions, by_coin=by_coin))
    return records


def outcomes(trades, observations, actions, *, by_coin=False):
    for order in trades:
        if order["reason"] == "window_end":
            continue
        key = order["at"], order["coin"]
        yield dict(key=observations[key]["regime"] + ":" + actions[key],
                   at=order["at"], end=order["end"],
                   net_bps=10000*order["net"]/(order["price"]*order["qty"]),
                   **({"coin": order["coin"]} if by_coin else {}))


def calibrate(records, start=TEST, end=END):
    # Full event histories exist offline. Fit gets only outcomes closed before
    # each test month, never its prices, active trades or future labels.
    boundaries = sorted({month(t) for t in range(start, end+1, 24*HOUR)})
    return {t: fit((r for r in records if t - WINDOW <= r["at"] and r["end"] < t), t)
            for t in boundaries}


def compare(out, prices, rates, obs, models, frozen, start, end, name, hourly=False):
    report = {}
    for arm in ARMS:
        signals, actions = route(obs, arm, start, models, frozen)
        variants = [("scaled", SLIP)]
        if arm in ("sma", "walk"):
            variants += [("volatility", SLIP), ("fixed", SLIP), ("scaled", 2 * SLIP),
                         ("volatility", 2 * SLIP), ("thirds", SLIP)]
        for budget, slip in variants:
            row, trace = simulate(prices, rates, signals, start, end, budget, slip, hourly=hourly)
            suffix = ("" if budget == "scaled" else "_" + budget) + ("_stress" if slip > SLIP else "")
            key = arm + suffix
            for order in trace:
                ref = order["at"], order["coin"]
                order.update(action=actions[ref], regime=obs[ref]["regime"], side=order.get("side", 1))
            row["actions"] = dict(Counter(o["action"] for o in trace))
            row["eligible"] = len(actions)
            row["trace_sha256"] = save(out / f"{name}-{key}.json", trace)
            report[key] = row
            print(name, key, row["trades"], round(row["net"], 2), round(row["dd"], 2), flush=True)
    return report


def recent(folder):
    reference = read(folder / "Hyperliquid December replay.json", DECEMBER)
    start, end = [int(datetime.fromisoformat(reference[k]).timestamp()*1000) for k in ("start", "end_exclusive")]
    prices, rates = {}, {}
    for c in COINS:
        raw = read(folder / f"HL-{c}-20261210-20261224.json", reference["source"][c])
        prices[c] = bars(raw["candles"], c, "5m", start - 49*HOUR, end)
        rates[c] = {int(t): v for t, v in raw["funding"].items()}
        if (sorted(rates[c]) != list(range(start, end, HOUR))
                or not all(isfinite(v) and abs(v) <= .1 for v in rates[c].values())):
            raise ValueError("incomplete funding archive")
    return prices, rates, start, end, reference


def run(base, out):
    previous = base / "sma24-shared"
    prior = read(previous / "replay-v1/summary.json", PREVIOUS)
    prices, rates, _ = history(base)
    obs, regimes = inputs(prices, START, END)
    records = labels(prices, rates, obs, prior["all"]["scaled"])
    models = calibrate(records)
    frozen = models[TEST]
    seed = dict(cutoff=END, frozen=frozen, records=[r for r in records if r["at"] >= END - WINDOW])
    if fit(seed["records"], END) != models[END]:
        raise ValueError("inconsistent forward calibration")
    report = dict(training=utc(START), test=utc(TEST), end_exclusive=utc(END), capital=CAPITAL,
                  orders_enabled=False, floor_bps=FLOOR_BPS, min_trades=MIN_TRADES,
                  previous=PREVIOUS, december=DECEMBER, regimes=regimes, folds=len(models)-1,
                  models_sha256=save(out / "models.json", models),
                  seed_sha256=save(out / "seed.json", seed),
                  forward_sha256=save(out / "forward.json", models[END]))
    print("Previous SMA24 trace identical. Training records:", len(records), flush=True)
    for name, start in (("matched", TEST), ("2026", YEAR)):
        report[name] = compare(out, prices, rates, obs, models, frozen, start, END, name)
    if report["2026"]["sma"]["net"] != prior["2026"]["scaled"]["net"]:
        raise ValueError("2026 baseline changed")
    prices, rates, start, end, dec = recent(previous)
    obs, _ = inputs(prices, start, end)
    report["december"] = compare(out, prices, rates, obs, models, frozen, start, end, "december", True)
    if report["december"]["sma"]["net"] != dec["scaled"]["net"]:
        raise ValueError("December baseline changed")
    save(out / "summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
