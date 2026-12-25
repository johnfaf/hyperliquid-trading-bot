"""Separate December extension; never mix venues or append it to the matched test."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from time import sleep
from urllib.error import URLError

from scripts.dynamic_flow import groups
from scripts.replay_dynamic_allocation import observations, rejections, replay
from scripts.replay_market_selector import read, save
from scripts.replay_shared_sma import END, HOUR, STEP
from scripts.run_portfolio_shadow import query
from scripts.run_trailing_shadow import now
from src.backtest.dynamic_allocation import decide, train
from src.backtest.exit_protection import settlements
from src.backtest.lower_turnover import Candle, utc
from src.backtest.market_selector import COINS

STOP = END + (24*24+7)*HOUR
LEFT = END-49*HOUR


def fetch(*args, **kw):
    for i in range(3):
        try:
            return query(*args, **kw)
        except (URLError, TimeoutError):
            if i == 2:
                raise
            sleep(i+1)


def capture(out):
    if now() < STOP:
        raise ValueError("unfinished extension")
    data = {}
    for c in COINS:
        rows = []
        for t in range(LEFT, STOP, 480*STEP):
            rows.extend(fetch(c, "klines", t, min(t+480*STEP, STOP), 480, interval="5m"))
        data[c] = dict(rows=rows, rates=fetch(c, "fundingRate", END, STOP, 100))
        print(c, len(rows), len(data[c]["rates"]), flush=True)
    unpack(data)
    print(save(out / "public.json", data), flush=True)


def unpack(data):
    prices, rates, flow = {}, {}, {}
    for c in COINS:
        prices[c], rates[c] = {}, {}
        rows = data[c]["rows"]
        for t, r in zip(range(LEFT, STOP, STEP), rows, strict=True):
            bar = Candle(*map(float, r[1:5]))
            if (r[0] != t or r[6] != t+STEP-1 or not all(map(isfinite, bar))
                    or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
                raise ValueError("invalid December candle")
            prices[c][t] = bar
        for t, pressure in groups(rows, STEP):
            flow[t, c] = pressure
        for t, r in zip(settlements(c, END-1, STOP-1), data[c]["rates"], strict=True):
            rate = float(r["fundingRate"])
            if r["symbol"] != c+"USDT" or not t <= r["fundingTime"] < t+60000 or not abs(rate) <= .1:
                raise ValueError("invalid funding")
            rates[c][t] = rate
    return prices, rates, flow


def evaluate(out, pin, seed, seed_pin):
    data = read(out / "public.json", pin)
    prices, rates, flow = unpack(data)
    training = read(seed, seed_pin)
    if training["cutoff"] != END:
        raise ValueError("wrong December model")
    model = train(training["records"], END)
    obs = observations(prices, END, STOP, flow)
    decisions = {key: (row, decide(row, model)) for key, row in obs.items()}
    rejected = list(rejections(prices, rates, decisions, END, STOP, hourly=False))
    report = dict(start=utc(END), end_exclusive=utc(STOP), orders_enabled=False, market_sha256=pin,
                  seed_sha256=seed_pin, rejected=len(rejected), audit_sha256=save(out / "rejections.json", rejected))
    for arm in ("veto", "dynamic_365", "dynamic_30", "dynamic_60", "dynamic_90", "combined"):
        row, trace = replay(prices, rates, decisions, END, STOP, arm)
        row["trace_sha256"] = save(out / f"{arm}.json", trace)
        report[arm] = row
        print(arm, len(trace), round(row["net"], 2), round(row["dd"], 2))
    save(out / "summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--seed-pin")
    args = parser.parse_args()
    if args.pin:
        evaluate(args.out, args.pin, args.seed, args.seed_pin)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        capture(args.out)
