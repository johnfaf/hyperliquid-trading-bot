"""Are the entries that a price rule refuses worse than the others?

For every finished hour of every coin in the archive this works out what the bot would have seen (market phase, distance
from the average, RSI, market score and so on), which entries each rule touches, and what a trade opened there had made
6 and 24 hours later.  A rule against an entry earns its place when those entries did worse than the rest of that side.

    python -m scripts.strategy_check download --coins BTC,ETH,SOL,DOGE,XRP,ADA,AVAX,LINK,LTC,BNB,DOT,BCH,ATOM,TRX \
        --from 2020-01 --to 2026-11
    python -m scripts.check_entry_rules

docs/entry-rules.md explains the table and what was changed because of it.  Nothing here trades or changes a setting.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import history as archive  # noqa: E402
from src.backtest.simulator import HOUR_MS, Costs  # noqa: E402

DEFAULT_FOLDER = Path("data/history")
AHEAD = (6, 24)          # hours after which a trade is judged
WARM_UP = 110            # hours before the numbers of a new coin settle
PERIODS = ((2020, 2022), (2022, 2024), (2024, 2100))
BIG = ("BTC", "ETH", "SOL")
VOTERS = {"BTC": 2.0, "ETH": 2.0, "SOL": 1.0, "DOGE": 1.0, "AVAX": 1.0, "LINK": 1.0}  # of the detector's own list
UP, DOWN, FLAT = "trending_up", "trending_down", "ranging"
STEEP = 0.035            # ENTRY_MAX_PRICE_EXTENSION_PCT: this far below the 20-hour average is a steep fall


def _lag(x: np.ndarray, n: int) -> np.ndarray:
    return np.r_[np.full(n, np.nan), x[:-n]]


def _mean(x: np.ndarray, n: int) -> np.ndarray:
    total = np.cumsum(np.r_[0.0, x])
    return np.r_[np.full(n - 1, np.nan), (total[n:] - total[:-n]) / n]


def _slope(price: np.ndarray, n: int) -> np.ndarray:
    """Slope of a straight line through the last n closes, as a share of the last one."""
    x = np.arange(n) - (n - 1) / 2
    return np.r_[np.full(n - 1, np.nan), np.convolve(price, x[::-1], "valid") / (x @ x)] / price


def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(len(x))
    out[n] = level = x[1:n + 1].mean()
    for i in range(n + 1, len(x)):
        out[i] = level = (level * (n - 1) + x[i]) / n
    return out


def market_phase(high, low, close, volume) -> dict[str, np.ndarray]:
    """``RegimeDetector.detect_regime`` for every hour at once; a test holds the two together."""
    before = np.r_[close[0], close[:-1]]
    span = np.maximum(high - low, np.maximum(abs(high - before), abs(low - before)))
    span[0] = 0
    up, down = np.diff(high, prepend=high[0]), -np.diff(low, prepend=low[0])
    plus, minus = np.where((up > down) & (up > 0), up, 0), np.where((down > up) & (down > 0), down, 0)
    fast = _mean(span, 5) / close
    speed = np.where(fast >= 0.035, 0, np.where((fast > 0) & (fast <= 0.010), 1, 2))
    versions = []
    for strength, usual, slope, back in ((8, 12, 10, 5), (21, 30, 30, 14), (14, 20, 20, 10)):
        u, d = _wilder(plus, strength), _wilder(minus, strength)
        with np.errstate(all="ignore"):
            versions.append((np.nan_to_num(abs(u - d) / (u + d) * 100), _mean(span, strength) / close,
                             _lag(_mean(volume, 3), 1) / _lag(_mean(volume, usual), 4), _slope(close, slope),
                             close / _lag(close, back - 1) - 1))
    strength, range_pct, traded, slope, move = (np.choose(speed, column) for column in zip(*versions))

    phase, sure = np.full(len(close), "unknown", "U13"), np.full(len(close), 0.4)
    quiet = strength < 20
    phase[quiet] = "ranging"
    sure[quiet] = np.minimum(0.5 + (20 - strength[quiet]) / 20 * 0.3 + 0.15 * (range_pct[quiet] < 0.02), 0.95)
    side = np.where(slope != 0, np.sign(slope), np.sign(move))
    for sign, name in ((1, UP), (-1, DOWN)):
        pick = (strength > 25) & (side == sign)
        phase[pick] = name
        sure[pick] = np.minimum(0.5 + (strength[pick] - 25) / 50, 0.95) * np.where(move[pick] * sign >= 0, 1, 0.7)
    wild = (range_pct > 0.05) & quiet
    phase[wild], sure[wild] = "volatile", np.minimum(0.6 + np.minimum(range_pct[wild] - 0.05, 0.05) * 4, 0.95)
    thin = traded < 0.15
    phase[thin], sure[thin] = "low_liquidity", np.minimum(0.85 - traded[thin], 0.95)
    return {"phase": phase, "sure": sure, "traded": traded, "slope": slope, "move": move}


def coin_hours(coin: str, folder: Path) -> dict[str, np.ndarray]:
    """What the bot would have seen at the end of each hour, and what the price did next."""
    history = archive.load(coin, folder)
    bars = history.bars(HOUR_MS)
    high, low, close, volume = (bars[name].astype(float) for name in ("high", "low", "close", "volume"))
    average = _mean(close, 20)
    spread = np.sqrt(np.maximum(_mean(close * close, 20) - average ** 2, 0))
    change = np.diff(close, prepend=close[0])
    with np.errstate(all="ignore"):
        rsi = 100 - 100 / (1 + _mean(np.maximum(change, 0), 14) / _mean(np.maximum(-change, 0), 14))
        band = (close - average) / (2 * spread)
        surge = volume / _lag(_mean(volume, 20), 1) > 1.5
        day = close / _lag(close, 24) - 1
    funding = history.funding_rate[np.maximum(np.searchsorted(history.funding_time, bars["time"] + HOUR_MS, "right") - 1, 0)]
    # above its 24-hour average again, for less than a day
    above = close > _mean(close, 24)
    fresh = above & (np.convolve(above & ~np.r_[True, above[:-1]], np.ones(24))[:len(close)] > 0)
    # src/analysis/features.py: overall_score
    slope = np.clip(_slope(close, 20) * 100, -1, 1)
    speed = 0.5 * (rsi - 50) / 50 + 0.5 * np.clip((close / _lag(close, 10) - 1) * 10, -1, 1)
    score = (0.3 * slope + 0.25 * speed + 0.1 * surge * np.where(slope > 0, 1, -1)
             + 0.15 * (band < -0.8) - 0.15 * (band > 0.8) - 0.15 * np.sign(funding) * (abs(funding) > 0.0005))
    # src/data/exchange_aggregator.py: the lean of the other exchanges, from this one exchange
    traded_usd = np.convolve(volume * close, np.ones(24))[:len(close)]
    lean = (0.3 * np.clip(day * 20, -1, 1) - 0.2 * np.clip(funding * 1000, -1, 1)
            + 0.1 * np.where(day > 0, 1, -1) * np.minimum(1, traded_usd / 1e9)) / 0.9
    out = {"hour": bars["time"] // HOUR_MS, **market_phase(high, low, close, volume), "distance": close / average - 1,
           "rsi": rsi, "band": band, "score": score, "lean": lean, "funding": funding, "fresh": fresh,
           **{f"after{n}": np.r_[close[n:] / close[:-n] - 1, np.full(n, np.nan)] for n in AHEAD}}
    return {"coin": np.full(len(close) - WARM_UP, coin), **{name: x[WARM_UP:] for name, x in out.items()}}


def whole_market(h: dict[str, np.ndarray], small_moves: bool = False) -> dict[str, np.ndarray]:
    """What the big coins and the vote of all coins say in each hour: 1 up, -1 down, 0 neither; and if most coins range.

    ``small_moves`` is the old reading, in which a move without a trend was enough."""
    at = (h["hour"] - h["hour"].min()).astype(int)
    hours = at.max() + 1

    def side_of(coin: str, least: float) -> np.ndarray:
        mine, out = h["coin"] == coin, np.zeros(hours, int)
        up, down = h["phase"][mine] == UP, h["phase"][mine] == DOWN
        if small_moves:
            up = up | (h["move"][mine] >= least) | (h["slope"][mine] >= least)
            down = ~up & (down | (h["move"][mine] <= -least) | (h["slope"][mine] <= -least))
        out[at[mine]] = np.where((h["sure"][mine] >= 0.58) & (h["traded"][mine] >= 0.75), up.astype(int) - down, 0)
        return out

    sides = np.stack([side_of(coin, 0.006) for coin in BIG])
    ups, downs = (sides == 1).sum(0), (sides == -1).sum(0)
    big = np.where((ups >= 2) & (ups > downs), 1, np.where((downs >= 2) & (downs > ups), -1, 0))
    votes = {name: np.zeros(hours) for name in np.unique(h["phase"])}
    for coin, weight in VOTERS.items():
        for name, total in votes.items():
            mine = (h["coin"] == coin) & (h["phase"] == name)
            total[at[mine]] += weight * h["sure"][mine]
    everyone = np.sum(list(votes.values()), axis=0)
    most = {name: votes.get(name, 0) / np.maximum(everyone, 1e-9) >= 0.6 for name in (UP, DOWN, FLAT)}
    return {"big": np.where(big == 0, side_of("BTC", 0.003), big)[at], "vote": (most[UP].astype(int) - most[DOWN])[at],
            "flat": most[FLAT][at]}


def small_moves(h: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Rose or fell a little without a trend, which the old rules took for a side."""
    calm = (h["phase"] != UP) & (h["phase"] != DOWN) & (h["sure"] >= 0.6)
    fell = calm & ((h["move"] <= -0.003) | (h["slope"] < -0.003))
    return calm & ~fell & ((h["move"] >= 0.003) | (h["slope"] > 0.003)), fell


class Rule(NamedTuple):
    used: str              # what the bot does with it today
    name: str
    side: int              # 1 long, -1 short
    touched: np.ndarray    # the entries this rule is about
    among: np.ndarray | bool = True


def rules(h: dict[str, np.ndarray]) -> list[Rule]:
    phase, distance, band = h["phase"], h["distance"], h["band"]
    sure, likely = h["sure"] >= 0.6, h["sure"] >= 0.55  # how sure the bot must be to refuse a side, and to rest
    steep, trend, ranges = distance < -STEEP, (phase == UP) | (phase == DOWN), (phase == FLAT) & likely
    rising = (h["slope"] > 0) & (h["move"] > 0) & (distance > 0)
    falling = (h["slope"] < 0) & (h["move"] < 0) & (distance < 0)
    now, before, (rose, fell) = whole_market(h), whole_market(h, small_moves=True), small_moves(h)
    return [
        Rule("refused", "Short against the coin's own uptrend", -1, (phase == UP) & sure),
        Rule("refused", "Long against the coin's own downtrend, no steep fall", 1, (phase == DOWN) & sure & ~steep),
        Rule("allowed", "Long against the coin's own downtrend after a steep fall", 1, (phase == DOWN) & sure & steep),
        Rule("refused", "Short after a steep fall", -1, steep),
        Rule("refused", "Long trend follower while the coin ranges", 1, ranges, rising),
        Rule("refused", "Long breakout while the coin ranges", 1, ranges, band > 1),
        Rule("refused", "Long reversal while the coin trends, no steep fall", 1, trend & likely & ~steep, band < -1),
        Rule("refused", "Short reversal while the coin trends", -1, trend & likely, band > 1),
        Rule("refused", "Short trend follower while the coin ranges", -1, ranges, falling),
        Rule("refused", "Short breakout while the coin ranges", -1, ranges, band < -1),
        Rule("less sure", "Short with a market score above 0.3", -1, h["score"] > 0.3),
        Rule("surer", "Long with a market score above 0.3", 1, h["score"] > 0.3),
        Rule("dropped", "Long with a market score below -0.3", 1, h["score"] < -0.3),
        Rule("dropped", "Short while the big coins trend up", -1, now["big"] == 1),
        Rule("dropped", "Long while the big coins trend down", 1, now["big"] == -1),
        Rule("dropped", "Short while most coins trend up", -1, now["vote"] == 1),
        Rule("dropped", "Long while most coins trend down", 1, now["vote"] == -1),
        Rule("dropped", "Long breakout while most coins range", 1, now["flat"], band > 1),
        Rule("dropped", "Short after a small rise without a trend", -1, rose),
        Rule("dropped", "Long after a small fall without a trend", 1, fell),
        Rule("dropped", "Short after a small rise of the big coins", -1, (before["big"] == 1) & (now["big"] != 1)),
        Rule("dropped", "Long after a small fall of the big coins", 1, (before["big"] == -1) & (now["big"] != -1)),
        Rule("dropped", "Short with an RSI below 22 outside a downtrend", -1, (h["rsi"] < 22) & (phase != DOWN)),
        Rule("dropped", "Long with an RSI above 78 outside an uptrend", 1, (h["rsi"] > 78) & (phase != UP)),
        Rule("dropped", "Short near the lower band, no steep fall", -1, band < -0.9, ~steep),
        Rule("dropped", "Long near the upper band", 1, band > 0.9),
        Rule("dropped", "Short while other exchanges lean long", -1, h["lean"] > 0.25),
        Rule("dropped", "Long while other exchanges lean short", 1, h["lean"] < -0.25),
        Rule("dropped", "Long while longs pay a high funding rate", 1, h["funding"] > 0.0005),
        Rule("dropped", "Short while a rise above the 24-hour average is fresh", -1, h["fresh"]),
        Rule("not built", "Long more than 3.5% above the 20-hour average", 1, distance > STEEP),
    ]


def refused(h: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """In which share of all hours the rules for every kind of idea refuse a long, a short, one of the two, or both."""
    phase, sure, steep = h["phase"], h["sure"] >= 0.6, h["distance"] < -STEEP
    up, down = (phase == UP) & sure, (phase == DOWN) & sure
    now, before, (rose, fell) = whole_market(h), whole_market(h, small_moves=True), small_moves(h)
    shares = {}
    for when, long, short in (
            ("before", down | fell | (before["big"] == -1) | (now["vote"] == -1), up | rose | (before["big"] == 1) | (now["vote"] == 1)),
            ("today", down & ~steep, up | steep)):
        shares[when] = {"long": float(long.mean()), "short": float(short.mean()),
                        "one": float((long | short).mean()), "both": float((long & short).mean())}
    return shares


def compare(result: np.ndarray, week: np.ndarray, touched: np.ndarray, among: np.ndarray) -> tuple[float, float, float]:
    """Average of the touched entries, of the others, and how clear the difference is.

    All coins move together and trades overlap, so whole weeks count as one observation.  Beyond -2 the touched
    entries were worse by more than chance explains, beyond +2 they were better."""
    among = among & np.isfinite(result)
    a, b = touched & among, ~touched & among
    if not (a.any() and b.any()):
        return float("nan"), float("nan"), float("nan")
    mean_a, mean_b = result[a].mean(), result[b].mean()
    part = np.zeros(len(result))
    part[a], part[b] = (result[a] - mean_a) / a.sum(), -(result[b] - mean_b) / b.sum()
    return mean_a, mean_b, (mean_a - mean_b) / np.sqrt((np.bincount(week, part) ** 2).sum())


def measure(h: dict[str, np.ndarray], costs_bps: float) -> list[dict]:
    week = ((h["hour"] - h["hour"].min()) // (24 * 7)).astype(int)
    year = 1970 + h["hour"] / (24 * 365.2425)
    every = np.ones(len(week), bool)
    rows = []
    for rule in rules(h):
        among = every & rule.among
        row = {"used": rule.used, "name": rule.name, "share": float((rule.touched & among).sum() / among.sum())}
        for n in AHEAD:
            result = rule.side * h[f"after{n}"] * 1e4 - costs_bps
            row[f"touched{n}"], row[f"others{n}"], row[f"t{n}"] = map(float, compare(result, week, rule.touched, among))
        worse = [compare(result, week, rule.touched, among & (year >= first) & (year < last)) for first, last in PERIODS]
        row["worse_periods"] = int(sum(a < b for a, b, _ in worse))
        rows.append(row)
    return rows


def average(h: dict[str, np.ndarray], costs_bps: float) -> dict[str, dict[str, float]]:
    """What any long and any short made on average, whatever the rules say."""
    return {name: {str(n): float(np.nanmean(side * h[f"after{n}"]) * 1e4 - costs_bps) for n in AHEAD}
            for name, side in (("long", 1), ("short", -1))}


def show(rows: list[dict]) -> str:
    """The table of docs/entry-rules.md."""
    lines = ["| Today | Entries | Share of hours | After 6 h | Others | After 24 h | Others | t | Worse in |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['used']} | {r['name']} | {r['share']:.1%} | {r['touched6']:+.0f} | {r['others6']:+.0f} | "
                     f"{r['touched24']:+.0f} | {r['others24']:+.0f} | {r['t24']:+.1f} | {r['worse_periods']} of {len(PERIODS)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--json", type=Path, help="also save the numbers, for the dashboard page")
    args = parser.parse_args(argv)
    coins = sorted(path.stem for path in args.folder.glob("*.npz"))
    missing = [coin for coin in BIG if coin not in coins]
    if missing:
        parser.error(f"no history for {', '.join(missing)} in {args.folder}; download it first, as shown above")
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(partial(coin_hours, folder=args.folder), coins))
    h = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    first, last = (datetime.fromtimestamp(float(x) * 3600, timezone.utc).date().isoformat()
                   for x in (h["hour"].min(), h["hour"].max()))
    costs = Costs()
    costs_bps = 2 * (costs.fee_bps + costs.slippage_bps)
    rows, shares, every = measure(h, costs_bps), refused(h), average(h, costs_bps)
    print(f"{len(coins)} coins, {first} to {last}, {len(h['hour']):,} coin hours.  Average result in basis points "
          f"after {costs_bps:.0f} for costs.\n")
    print(show(rows))
    print("\n" + ", ".join(f"any {side}: {made['6']:+.0f} after 6 h and {made['24']:+.0f} after 24 h" for side, made in every.items()))
    for when, share in shares.items():
        print(f"\n{when}: a long refused in {share['long']:.0%} of all hours, a short in {share['short']:.0%}, "
              f"one of the two in {share['one']:.0%}, both in {share['both']:.0%}")
    if args.json:
        args.json.write_text(json.dumps({"coins": coins, "first": first, "last": last, "coin_hours": len(h["hour"]),
                                         "refused": shares, "average": every, "rows": rows}, indent=1) + "\n",
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
