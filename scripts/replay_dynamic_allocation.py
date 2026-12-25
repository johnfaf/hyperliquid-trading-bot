"""Matched shared-cash consensus, range, flow and rejected-signal research."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from scripts.dynamic_flow import load
from scripts.replay_pilot_execution import passive
from scripts.replay_maker_allocation import ARMS as PRIOR_ARMS, evaluate_book
from scripts.replay_market_selector import PREVIOUS, TEST, labels, month, read, recent, save
from scripts.replay_shared_sma import CAPITAL, END, HOUR, SLIP, START, STEP, YEAR, history, simulate, utc
from src.backtest.dynamic_allocation import (
    DAYS, SIDE, SLEEVE, allocation, decide, features, level_fill, liquid, pressure, train,
)
from src.backtest.exit_protection import COSTS
from src.backtest.maker_allocation import regime
from src.backtest.market_selector import COINS, WINDOW

PRIOR = "0a496406ec6e1e7f0afadb3979539d215c9853d27209b6cf84d503e9f823535e"
DEPTH = "5edcf48095c11743197360c589c4ff380952738ef8e8c67823b57e47b95f7a6c"
APRIL = YEAR + 90 * 24 * HOUR
CONTROLS = ("thirds_5", "risk_5", "specialist_5")
ARMS = ("dynamic_365", "dynamic_365_taker", "dynamic_365_strict", "dynamic_365_stress",
        "dynamic_30", "dynamic_60", "dynamic_90", "range_price", "range_flow",
        "dynamic_range", "execution", "combined", "combined_stress", "combined_taker")


def archive(base, start, end):
    flow, quotes = {}, {}
    events = read(base / "dynamic-allocation/flow.json", DEPTH)
    if [(c, t) for c, t, _, _ in events] != [(c, t) for c in ("BTC", "ETH") for t in range(start, end, HOUR)]:
        raise ValueError("incomplete depth inventory")
    for c, t, volume, level in events:
        if volume:
            flow[t, c] = pressure(*volume)
        if level:
            if level["start"] != t+STEP:
                raise ValueError("wrong opening book")
            quotes[t+STEP, c] = level
    return flow, quotes


def observations(prices, start, end, flow, *, partial=False):
    result = {}
    for c in COINS:
        tape = prices[c]
        for t in range(start, end, HOUR):
            closed = [tape[t-i*HOUR-STEP].close for i in range(48, -1, -1)]
            row = features(closed, t, flow.get((t, c)) if partial else flow[t, c])
            if row["cross"] or row["momentum"] or row["raw"]:
                result[t, c] = row
    return result


def target(row, picks, arm):
    if arm in ("range_price", "range_flow"):
        action = row["raw" if arm == "range_price" else "reversal"]
        return action, 750 / SLEEVE, "range"
    if arm == "veto":
        return (row["momentum"] or ("sma" if row["cross"] else None)
                if not picks["365"]["pooled"] else None), 750 / SLEEVE, "rejected"
    if arm.startswith("dynamic_") and arm.split("_")[1].isdigit():
        return allocation(row, picks[arm.split("_")[1]])
    use_range = arm != "execution"
    return allocation(row, picks["90"], use_range=use_range)


def replay(prices, rates, decisions, start, end, arm, *, hourly=False, quotes=None):
    gated = arm in ("execution", "combined", "combined_stress", "combined_taker", "depth", "depth_control")
    signals = defaultdict(list)
    keys = {}
    blocked = Counter()
    for (t, c), (row, picks) in decisions.items():
        if not start <= t < end-STEP:
            continue
        action, size, mode = target(row, picks, arm)
        if not action:
            continue
        side = SIDE[action]
        if gated and not liquid(row["flow"], side, size*SLEEVE):
            blocked["weak" if row["flow"] else "missing"] += 1
            continue
        signals[t+STEP].append((c, side * size))
        keys[t+STEP, c] = dict(decision_at=t, action=action, mode=mode, regime=row["regime"],
                               sizing=size, flow=row["flow"])

    def route(c, t, side, amount, depth):
        if arm == "depth_control" and (t, c) in quotes:
            # Apply the same coverage mask after reserving the full opening batch.
            return passive(prices[c], t, side, COSTS[c][0], depth)
        return level_fill(quotes.get((t, c)), side, amount, prices[c][t-STEP].close)

    stress = arm.endswith("_stress")
    strict = stress or arm.endswith("_strict")
    budget = "scaled" if arm in ("veto", "range_flow", "range_price") else "dynamic"
    row, trace = simulate(prices, rates, signals, start, end, budget, SLIP * (2 if stress else 1),
                          hourly=hourly, maker_depth=None if arm.endswith("_taker") else (5 if strict else 1),
                          maker_policy=route if arm in ("depth", "depth_control") else None)
    for trade in trace:
        trade.update(keys[trade.get("signal_at", trade["at"]), trade["coin"]], side=trade.get("side", 1))
    row.update(blocked=dict(blocked), eligible=len(keys), modes=dict(Counter(v["mode"] for v in trace)),
               marked_open=sum(v["reason"] == "window_end" for v in trace))
    return row, trace


def rejections(prices, rates, decisions, start, end, *, hourly):
    # Audit-only independent outcomes. Never train on this file or sum its overlapping returns.
    for (t, c), (row, picks) in sorted(decisions.items()):
        if not start <= t < end-STEP:
            continue
        accepted = picks["365"]["pooled"]
        for candidate in (row["momentum"], "sma" if row["cross"] else None):
            if not candidate or accepted == candidate:
                continue
            reason = "alternative_selected" if accepted else "score"
            allowed = {"breakout": ("uptrend",), "breakdown": ("downtrend",), "sma": ("uptrend", "recovery")}
            if row["regime"] not in allowed[candidate]:
                reason = "regime"
            summary, trace = simulate(prices, rates, {t+STEP: [(c, SIDE[candidate])]}, t+STEP,
                                      min(end, t+24*HOUR+3*STEP), "scaled", hourly=hourly, maker_depth=1)
            trade = trace[0] if trace else None
            yield dict(at=t, coin=c, regime=row["regime"], candidate=candidate, reason=reason,
                       accepted=accepted, selected_by=[d for d, v in picks.items() if v["pooled"] == candidate],
                       outcome=trade, skipped=summary["skipped"])


def compare(out, prices, rates, obs, models, start, end, name, previous, quotes=None):
    hourly = quotes is not None
    decisions = {(t, c): (row, decide(row, models[month(t)]))
                 for (t, c), row in obs.items() if start <= t < end}
    baseline = {k: (r, p["365"]) for k, (r, p) in decisions.items()}
    report = {}
    for arm in (*CONTROLS, *ARMS, *(("depth_control", "depth") if hourly else ())):
        if arm in CONTROLS:
            row, trace = evaluate_book(prices, rates, baseline, start, end, PRIOR_ARMS[arm], hourly=hourly)
            for field in ("net", "dd", "fees", "funding", "trades", "coins"):
                if row[field] != previous[name][arm][field]:
                    raise ValueError(f"changed {name} control: {arm} {field}")
        else:
            row, trace = replay(prices, rates, decisions, start, end, arm, hourly=hourly, quotes=quotes)
        row["trace_sha256"] = save(out / f"{name}-{arm}.json", trace)
        report[arm] = row
        print(name, arm, len(trace), round(row["net"], 2), round(row["dd"], 2), flush=True)
    if name != "matched":
        left = max(start, APRIL)
        vetoes = list(rejections(prices, rates, decisions, left, end, hourly=hourly))
        row, trace = replay(prices, rates, decisions, left, end, "veto", hourly=hourly)
        row.update(start=utc(left), trace_sha256=save(out / f"{name}-veto.json", trace),
                   audit_sha256=save(out / f"{name}-rejections.json", vetoes),
                   rejected=len(vetoes), reasons=dict(Counter(v["reason"] for v in vetoes)))
        report["veto"] = row
        print(name, "rejected", len(vetoes), "portfolio", len(trace), round(row["net"], 2), flush=True)
    return report


def run(base, out):
    previous = read(base / "maker-allocation/run-v1/summary.json", PRIOR)
    folder = base / "sma24-shared"
    ref = read(folder / "replay-v1/summary.json", PREVIOUS)
    recent_prices, recent_rates, left_dec, end_dec, _ = recent(folder)
    last_flow, quotes = archive(base, left_dec, end_dec)
    flow = load(base)
    print("Validated volume bars", len(flow), flush=True)
    prices, rates, _ = history(base)
    obs = observations(prices, START, END, flow)
    records = labels(prices, rates, obs, ref["all"]["scaled"], by_coin=True)
    for r in records:
        r["market"] = regime(obs[r["at"], r["coin"]])
    models = {t: train(records, t) for t in sorted({month(u) for u in range(TEST, END+1, 24*HOUR)})}
    seed = dict(cutoff=END, records=[r for r in records if r["at"] >= END-WINDOW and r["end"] < END])
    if train(seed["records"], END) != models[END]:
        raise ValueError("seed mismatch")
    report = dict(prior=PRIOR, depth=DEPTH, orders_enabled=False, capital=CAPITAL, test=utc(TEST),
                  end_exclusive=utc(END), days=DAYS, folds=len(models)-1,
                  models_sha256=save(out / "models.json", models), seed_sha256=save(out / "seed.json", seed))
    for name, left in (("matched", TEST), ("2026", YEAR)):
        report[name] = compare(out, prices, rates, obs, models, left, END, name, previous)
    obs = observations(recent_prices, left_dec, end_dec, last_flow, partial=True)
    report.update(december_start=utc(left_dec), december_end_exclusive=utc(end_dec),
                  flow_samples=len(last_flow), depth_samples=len(quotes))
    report["december"] = compare(out, recent_prices, recent_rates, obs, models, left_dec, end_dec,
                                 "december", previous, quotes)
    save(out / "summary.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.evidence, args.out)
