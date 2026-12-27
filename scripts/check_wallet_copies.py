"""Does copying wallets pay, and can the bot tell beforehand which ones are worth it?

This draws wallets at random from those that the daily search would look at, fetches their public trades of the last 60
days and the hourly prices, and copies every position that they opened: in at the next full hour, out by the bot's own
stop, target and time limit, or when the wallet is out.  Both sides pay our costs.

    python -m scripts.check_wallet_copies --wallets 900

docs/copying-wallets.md has the answer of December 2026.  900 wallets take about 45 minutes, because the exchange limits
the requests.  What was fetched stays in the folder, so a broken run goes on where it stopped; for new data name another
folder.  Nothing here trades or changes a setting.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.data import hyperliquid_client as hl  # noqa: E402
from src.discovery import golden_wallet  # noqa: E402
from src.discovery.adaptive_bot_detector import AdaptiveBotDetector  # noqa: E402
from src.discovery.trader_discovery import MAX_FILLS, analyze_fills, can_be_copied, candidates  # noqa: E402

HOUR, DAY = golden_wallet.HOUR_MS, golden_wallet.DAY_MS
MOST = 40                # A wallet counts for this many copies at most, so that a few busy ones do not decide the answer.
EXITS = {
    "the bot's exits": (config.RISK_POLICY_MAX_STOP_PRICE_PCT, config.RISK_POLICY_MAX_TAKE_PROFIT_PRICE_PCT,
                        config.RISK_POLICY_DEFAULT_TIME_LIMIT_HOURS),
    "the wallet's exits": (np.inf, np.inf, np.inf),
}


class Copy(NamedTuple):
    wallet: str
    known: int           # So many copies of this wallet were finished when this one was opened,
    earned: float        # and this is what they had made together.
    results: list        # What this one made, for each way out.


def fetch(folder: Path, count: int) -> None:
    """Everything that the test needs: each wallet and each coin in a file of its own."""
    for name in ("wallets", "prices"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    plan = folder / "plan.json"
    if not plan.exists():
        found = [wallet["address"] for wallet in candidates(hl.get_leaderboard())]
        if not found:
            raise SystemExit("The exchange sent no leaderboard. Try again later.")
        plan.write_text(json.dumps({"end": int(time.time() // 3600) * HOUR, "wallets": random.sample(found, min(count, len(found)))}))
    asked = json.loads(plan.read_text())
    since = asked["end"] - golden_wallet.LOOK_BACK_DAYS * DAY
    for number, address in enumerate(asked["wallets"], 1):
        path = folder / "wallets" / f"{address}.json"
        if path.exists():
            continue
        fills = hl.get_user_fills(address, start_time=since, most=MAX_FILLS)
        if fills is None:
            print(f"No answer about {address}. Start this again to ask once more.", flush=True)
            continue
        kept = [fill for fill in fills if fill["time"] < asked["end"] and can_be_copied(fill["coin"])]
        path.write_text(json.dumps(None if len(fills) > MAX_FILLS else kept))       # None: too busy to follow.
        if number % 50 == 0:
            print(f"{number} of {len(asked['wallets'])} wallets", flush=True)
    for coin in sorted({fill["coin"] for fills in wallets(folder).values() for fill in fills or []}):
        path = folder / "prices" / f"{coin}.json"
        if not path.exists():
            candles = hl.get_candles(coin, "1h", since, asked["end"])
            path.write_text(json.dumps([[int(candle["t"]), float(candle["o"])] for candle in candles]))


def wallets(folder: Path) -> dict:
    return {path.stem: json.loads(path.read_text()) for path in sorted((folder / "wallets").glob("*.json"))}


def hourly(folder: Path, end: int) -> dict:
    """The price of each coin at every full hour.  An hour without a trade has the price of the hour before."""
    since, prices = end - golden_wallet.LOOK_BACK_DAYS * DAY, {}
    for path in (folder / "prices").glob("*.json"):
        row = np.full((end - since) // HOUR + 1, np.nan)
        for at, price in json.loads(path.read_text()):
            if since <= at <= end:
                row[(at - since) // HOUR] = price
        for hour in range(1, len(row)):
            if np.isnan(row[hour]):
                row[hour] = row[hour - 1]
        if not np.isnan(row[-1]):
            prices[path.stem] = row
    return prices


def with_an_end(fills: list, prices: dict, end: int) -> list:
    """The trades of a wallet, and one more for each position that it still holds.

    Without those the answer would be too good: people close what has won and keep what has not.
    """
    newest = {fill["coin"]: fill for fill in sorted(fills, key=lambda fill: fill["time"])}
    more = []
    for coin, fill in newest.items():
        held = float(fill["start_position"] or 0) + fill["size"] * (1 if fill["side"] == "buy" else -1)
        if coin in prices and abs(held) > 1e-9:
            more.append({**fill, "side": "sell" if held > 0 else "buy", "size": abs(held), "start_position": held,
                         "price": float(prices[coin][-1]), "time": end})
    return fills + more


def follow(price: np.ndarray, side: int, entered: int, left: int, stop: float, target: float, hours: float) -> float:
    """What a copy made: in at one hour, out at the stop, at the target, after so many hours, or when the wallet was out."""
    move = 0.0
    for hour in range(entered + 1, left + 1):
        move = side * (price[hour] / price[entered] - 1)
        if move <= -stop or move >= target or hour - entered >= hours:
            break
    return move - 2 * golden_wallet.COST


def copy_all(address: str, fills: list, prices: dict, end: int) -> list[Copy]:
    since, copies = end - golden_wallet.LOOK_BACK_DAYS * DAY, []
    positions = golden_wallet.copied_trades(with_an_end(fills, prices, end))
    for position in positions:
        entered, left = (-(-(at - since) // HOUR) for at in (position.opened, position.closed))
        price = prices.get(position.coin)
        if price is None or entered >= left or np.isnan(price[entered]):
            continue     # Gone before the next full hour.
        before = [other.result for other in positions if other.closed <= position.opened]
        copies.append(Copy(address, len(before), sum(before), [
            follow(price, 1 if position.side == "long" else -1, entered, left, *way) for way in EXITS.values()]))
    return copies


def averages(copies: list[Copy], draws: np.ndarray, names: list[str]) -> np.ndarray:
    """The average of these copies, first as it is, then for each draw of the wallets.  Copies of one wallet are alike,
    so the wallets are drawn, not the copies."""
    sums, count = np.zeros((len(names), len(EXITS))), np.zeros(len(names))
    for copy in copies:
        sums[names.index(copy.wallet)] += copy.results
        count[names.index(copy.wallet)] += 1
    share = np.minimum(count, MOST) / np.maximum(count, 1)
    sums, count = sums * share[:, None], count * share
    draws = np.vstack([np.arange(len(names)), draws])
    with np.errstate(invalid="ignore"):         # A draw without any wallet of this group has no average.
        return sums[draws].sum(axis=1) / count[draws].sum(axis=1)[:, None]


def report(copies: list[Copy]) -> list[tuple]:
    """(group, wallets, copies, for each way out the average with the range that holds it nine times out of ten)."""
    enough, names = config.TRADER_MIN_CLOSED_TRADES, sorted({copy.wallet for copy in copies})
    draws = np.random.default_rng(1).integers(0, len(names), (3000, len(names)))
    paid = [copy for copy in copies if copy.known >= enough and copy.earned > 0]
    rest = [copy for copy in copies if not (copy.known >= enough and copy.earned > 0)]
    groups = {"Every copy": copies, "Its copies had paid before": paid,
              "Its copies had lost before": [copy for copy in rest if copy.known >= enough],
              f"Fewer than {enough} copies before": [copy for copy in rest if copy.known < enough]}
    rows, means = [], {}
    for name, group in groups.items():
        if group:
            means[name] = averages(group, draws, names)
            rows.append((name, len({copy.wallet for copy in group}), len(group), _ranges(means[name])))
    if paid and rest:
        better = means["Its copies had paid before"] - averages(rest, draws, names)
        rows.append(("Paid before, against all others", None, None, _ranges(better)))
    return rows


def _ranges(means: np.ndarray) -> list[tuple]:
    low, high = np.nanquantile(means[1:], (0.05, 0.95), axis=0)
    return list(zip(means[0], low, high))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wallets", type=int, default=900)
    parser.add_argument("--folder", type=Path, default=Path("data/wallet_copies"))
    args = parser.parse_args()
    fetch(args.folder, args.wallets)
    end = json.loads((args.folder / "plan.json").read_text())["end"]
    prices, detector, copies, busy, bots, quiet = hourly(args.folder, end), AdaptiveBotDetector(), [], 0, 0, 0
    for address, fills in wallets(args.folder).items():
        if fills is None:
            busy += 1
        elif not fills:
            quiet += 1
        elif detector.detect(fills, [], analyze_fills(fills), address).is_bot:
            bots += 1
        else:
            copies += copy_all(address, fills, prices, end)
    print(f"\n{busy} wallets trade too often, {bots} look like bots, {quiet} did nothing that can be copied. The others:\n")
    print(f"{'':32}{'wallets':>8}{'copies':>8}" + "".join(f"  {name:>27}" for name in EXITS))
    for name, people, count, ranges in report(copies):
        print(f"{name:32}{people or '':>8}{count or '':>8}" + "".join(f"  {m:+8.2%} ({low:+6.2%} to {high:+6.2%})" for m, low, high in ranges))


if __name__ == "__main__":
    main()
