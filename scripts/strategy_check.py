#!/usr/bin/env python3
"""Decide whether a strategy or arena agent has an edge worth trading.

Download history once (complete months, about 0.4 MB per coin and month):

    python -m scripts.strategy_check download --coins BTC,ETH,SOL --from 2024-01 --to 2026-11

Then judge one or more strategies on it.  The holdout must be data you did not look
at while choosing the strategy; once you have used it to choose, it is spent.

    python -m scripts.strategy_check run --strategies volume_breakout --timeframe 4h \\
        --stop 0.04 --target 0.08 --trail 0.03 --holdout 2025-12-24

Names are the candle strategies ("all" for every one) and arena agents as
"agent:breakout" ("agents" for every one).  Agents use their own sizing and exits, and
so does "crash_buyer" (docs/crash-buyer.md), which needs BTC and as many coins as you can get.

Sources that cannot be rebuilt from prices are judged from what the bot recorded, as
"recorded:copy_trade".  See what there is, and whether it is enough yet:

    python -m scripts.strategy_check recorded --signals /data/bot.signals.sqlite3
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.backtest import history as archive  # noqa: E402
from src.backtest import recorded  # noqa: E402
from src.backtest.candle_backtester import (  # noqa: E402
    STRATEGY_MAP, TIMEFRAME_MS, CandleBacktestConfig, signal_orders, strategy_signals,
)
from src.backtest.research_suite import DEFAULT_10_COIN_UNIVERSE  # noqa: E402
from src.backtest.simulator import HOUR_MS, Costs, Exits, Limits  # noqa: E402
from src.backtest.strategy_check import MIN_TRADES, check, runs_needed  # noqa: E402
from src.data import signal_log  # noqa: E402
from src.signals import crash_dips  # noqa: E402

DEFAULT_FOLDER = ROOT / "data" / "history"


def _day(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def expand(names: str) -> list[str]:
    from src.signals.alpha_arena import AlphaArena

    agents = [f"agent:{name}" for name in AlphaArena.SEED_STRATEGY_TYPES]
    out: list[str] = []
    for name in filter(None, (n.strip() for n in names.split(","))):
        group = {"all": list(STRATEGY_MAP), "agents": agents}.get(name, [name])
        unknown = {n for n in group if not n.startswith("recorded:")} - {*STRATEGY_MAP, *agents, "crash_buyer"}
        if unknown:
            raise SystemExit(f"unknown strategy {', '.join(unknown)}; choose from "
                             f"{', '.join([*STRATEGY_MAP, *agents])}, crash_buyer, all, agents")
        out += [n for n in group if n not in out]
    return out


def candle_orders(name: str, histories: dict, interval: int, args) -> list:
    cfg = CandleBacktestConfig(
        position_size_pct=args.fraction, max_leverage=1.0,
        stop_loss_pct=args.stop, take_profit_pct=args.target, trailing_stop_pct=args.trail,
    )
    orders = []
    for coin, history in histories.items():
        bars = history.bars(interval)
        signals = strategy_signals(name, bars["high"], bars["low"], bars["close"], bars["volume"], cfg)
        orders += signal_orders(coin, bars["time"], signals, interval, cfg, tag=name)
    return orders


def agent_orders(name: str, histories: dict, interval: int) -> list:
    from src.signals.alpha_arena import ArenaAgent, Backtester, candle_market, seed_params
    from src.signals.risk_policy import RiskPolicyEngine

    agent = ArenaAgent(agent_id=name, name=name, strategy_type=name, params=seed_params(name))
    backtester, orders = Backtester(risk_policy_engine=RiskPolicyEngine()), []
    for coin, history in histories.items():
        bars = history.bars(interval)
        keys = ("time", "open", "high", "low", "close", "volume")
        candles = [dict(zip(("timestamp", *keys[1:]), row)) for row in zip(*(bars[k].tolist() for k in keys))]
        orders += backtester.agent_orders(agent, coin, candles, candle_market(candles))
    return orders


def recorded_orders(name: str, coins: list[str], args) -> tuple[list, dict]:
    signals = signal_log.read(args.signals, name.removeprefix("recorded:"))
    exits = Exits(stop_pct=args.stop, target_pct=args.target, trail_pct=args.trail, trail_after_pct=args.trail)
    return recorded.signal_orders(signals, coins, exits, fraction=args.fraction,
                                  max_hold_ms=int(args.max_hold_hours * HOUR_MS))


def judge(name: str, args, coins: list[str], window: tuple[int, int, int], together: int) -> dict:
    histories = {coin: archive.load(coin, args.folder) for coin in coins}
    interval, skipped = TIMEFRAME_MS[args.timeframe], {}
    limits = Limits(max_positions=args.max_positions, max_exposure=args.max_exposure, cooldown_ms=interval)
    if name == "crash_buyer":
        rule = crash_dips.Rule()
        orders = crash_dips.orders(histories, rule)
        limits = Limits(max_positions=rule.coins, max_exposure=rule.coins * rule.fraction * 1.01)
    elif name.startswith("recorded:"):
        limits = replace(limits, cooldown_ms=archive.BAR_MS)   # These signals do not wait for a candle to close.
        orders, skipped = recorded_orders(name, coins, args)
    elif name.startswith("agent:"):
        orders = agent_orders(name.removeprefix("agent:"), histories, interval)
    else:
        orders = candle_orders(name, histories, interval, args)
    start, holdout, end = window
    report = check(
        {coin: h.market() for coin, h in histories.items()}, orders, start=start, holdout=holdout, end=end,
        capital=args.capital, costs=Costs(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps),
        limits=limits, runs=runs_needed(together, args.runs), checked_together=together, seed=args.seed,
    )
    return {"strategy": name, "signals": len(orders), "skipped": skipped, **report}


def show(reports: list[dict], coins: list[str], window: tuple[int, int, int], args) -> None:
    def beaten(report: dict, kind: str) -> str:
        copies = report["random_copies"][kind]
        return f"{copies['beaten'] / copies['runs']:.1%}"

    start, holdout, end = map(_date, window)
    first = reports[0]["strategy"]
    kind = "recorded" if first.startswith("recorded:") else "5m" if first == "crash_buyer" else args.timeframe
    print(f"\n${args.capital:,.0f} shared account, {len(coins)} coins, {kind} signals, 5m exits, "
          f"{args.fee_bps} bp fee + {args.slippage_bps} bp slippage per side, signed funding")
    print(f"Selection {start} to {holdout}; holdout {holdout} to {end}. Binance futures prices, not Hyperliquid's.\n")
    print(f"{'Strategy':<24}{'Selection':>11}{'Holdout':>10}{'2x costs':>10}{'Net/trade':>11}{'Trades':>8}"
          f"{'Max DD':>8}{'Beats random directions / dates':>33}  Verdict")
    for r in reports:
        h = r["holdout"]
        print(f"{r['strategy']:<24}{r['selection']['return_pct']:>+10.1f}%{h['return_pct']:>+9.1f}%"
              f"{r['holdout_at_double_costs']['return_pct']:>+9.1f}%{h.get('net_bps', 0):>+8.1f} bp{h['trades']:>8}"
              f"{h['max_drawdown_pct']:>7.1f}%{beaten(r, 'flipped'):>18} / {beaten(r, 'shifted'):<12}  "
              f"{'PASS' if r['passed'] else 'FAIL'}")
    for r in reports:
        if not r["passed"] and len(reports) <= 5:
            print(f"\n{r['strategy']} failed:")
            print("\n".join(f"  - {reason}" for reason in r["failures"]))
        if r["skipped"]:
            print(f"\n{r['strategy']} signals left out: " + ", ".join(f"{n} ({why})" for why, n in r["skipped"].items()))
    passed = [r["strategy"] for r in reports if r["passed"]]
    print(f"\nTo pass, a strategy must beat about {1 - reports[0]['chance_allowed']:.1%} of random copies "
          f"(checked together: {reports[0]['checked_together']}).")
    print(f"{len(passed)} of {len(reports)} passed{': ' + ', '.join(passed) if passed else ''}.")


def download(args) -> int:
    for coin in args.coins or DEFAULT_10_COIN_UNIVERSE:
        h = archive.download(coin, args.first, args.last, args.folder, base_url=args.archive_url)
        gaps = int((h.time[-1] - h.time[0]) // archive.BAR_MS + 1 - len(h.time))
        print(f"{coin}: {len(h.time):,} bars, {_date(h.time[0])} to {_date(h.time[-1])}, "
              f"{gaps} missing, {len(h.funding_time):,} funding settlements", flush=True)
    return 0


def show_recorded(args) -> int:
    if not args.signals.exists():
        raise SystemExit(f"no signal log at {args.signals}; the bot creates it when it runs")
    state = signal_log.summary(args.signals)
    if not state["days"]:
        raise SystemExit("the signal log is empty")
    print(f"Recorded on {state['days']} day(s) from {_date(state['first_ms'])} to {_date(state['last_ms'])}, "
          f"{state['cycles']:,} bot cycles, {state['rosters']} wallet lists, {state['bytes'] / 1e6:.1f} MB\n")
    print(f"{'Source':<16}{'Entries':>9}{'Exits':>8}{'Coins':>7}{'Actors':>8}{'Last 24h':>10}  First seen   Enough to check?")
    for s in state["sources"]:
        enough = "worth trying" if s["entries"] >= 4 * MIN_TRADES else f"no, needs about {4 * MIN_TRADES} entries"
        print(f"{s['source']:<16}{s['entries']:>9,}{s['exits']:>8,}{s['coins']:>7}{s['actors']:>8,}{s['last_day'] or 0:>10,}"
              f"  {_date(s['first_ms'])}   {enough}")
    return 0


def run(args) -> int:
    names = expand(args.strategies)
    from_log = [n.startswith("recorded:") for n in names]
    if any(from_log) and not all(from_log):
        raise SystemExit("check recorded sources separately from candle strategies and agents: they cover different dates")
    coins = args.coins or sorted(p.stem for p in args.folder.glob("*.npz"))
    if not coins:
        raise SystemExit(f"no history in {args.folder}; run the download command first")
    spans = [archive.load(coin, args.folder).time[[0, -1]] for coin in coins]
    first = int(min(s[0] for s in spans))
    if all(from_log):
        state = signal_log.summary(args.signals)
        if not state["days"]:
            raise SystemExit("the signal log is empty")
        first = max(first, state["first_ms"])
    start = _day(args.start) if args.start else first
    end = min(_day(args.end) if args.end else 1 << 62, int(min(s[1] for s in spans)) + archive.BAR_MS)
    if start >= end:
        raise SystemExit(f"nothing to check: signals or --start begin {_date(start)}, but price history ends {_date(end)}. "
                         "Download newer months; the archive only has complete ones.")
    holdout = _day(args.holdout) if args.holdout else (start + end) // 2
    window = (start, holdout, end)
    together = max(args.checked_together, len(names))
    work = partial(judge, args=args, coins=coins, window=window, together=together)
    if len(names) == 1:
        reports = [work(names[0])]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            reports = list(pool.map(work, names))
    show(reports, coins, window, args)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "coins": coins, "timeframe": args.timeframe, "start": _date(start), "holdout": _date(holdout),
            "end": _date(end), "reports": reports,
        }, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    shared.add_argument("--coins", type=lambda s: [c.strip() for c in s.split(",") if c.strip()])

    get = commands.add_parser("download", parents=[shared], help="fetch and verify 5-minute history")
    get.add_argument("--from", dest="first", required=True, metavar="YYYY-MM")
    get.add_argument("--to", dest="last", required=True, metavar="YYYY-MM", help="last complete month")
    get.add_argument("--archive-url", default=archive.ARCHIVE_URL)
    get.set_defaults(action=download)

    test = commands.add_parser("run", parents=[shared], help="judge strategies on downloaded history")
    test.add_argument("--strategies", required=True)
    test.add_argument("--timeframe", default="1h", choices=[t for t, ms in TIMEFRAME_MS.items() if ms >= 300_000])
    test.add_argument("--start", metavar="YYYY-MM-DD")
    test.add_argument("--holdout", metavar="YYYY-MM-DD", help="first unseen day; default is the midpoint")
    test.add_argument("--end", metavar="YYYY-MM-DD")
    test.add_argument("--checked-together", type=int, default=1,
                      help="how many strategies or settings you tried in all, if more than are listed")
    test.add_argument("--capital", type=float, default=2_000.0)
    test.add_argument("--fraction", type=float, default=0.15, help="notional per position / equity")
    defaults = CandleBacktestConfig()
    test.add_argument("--stop", type=float, default=defaults.stop_loss_pct)
    test.add_argument("--target", type=float, default=defaults.take_profit_pct)
    test.add_argument("--trail", type=float, default=defaults.trailing_stop_pct)
    test.add_argument("--max-hold-hours", type=float, default=24.0, help="for recorded signals")
    test.add_argument("--signals", type=Path, default=signal_log.path_for(), help="the bot's signal log")
    test.add_argument("--fee-bps", type=float, default=float(config.PAPER_TRADING_TAKER_FEE_BPS))
    test.add_argument("--slippage-bps", type=float, default=3.0)
    test.add_argument("--max-positions", type=int, default=10)
    test.add_argument("--max-exposure", type=float, default=1.5)
    test.add_argument("--runs", type=int, default=200)
    test.add_argument("--seed", type=int, default=0)
    test.add_argument("--workers", type=int)
    test.add_argument("--json", type=Path)
    test.set_defaults(action=run)

    look = commands.add_parser("recorded", help="show what the bot has recorded so far")
    look.add_argument("--signals", type=Path, default=signal_log.path_for())
    look.set_defaults(action=show_recorded)

    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
