"""Paper account that buys coins after a deep fall and sells them a day later.  The main bot runs it.

Prices, order books, fees and funding are real and public; the money is not.  There is no key and no code here that
could send an order.  What a buy is expected to bring is in ``src/signals/moments.py``, and the evidence in
``docs/coin-dip-buyer.md``.

Every full hour it looks at the 50 most traded coins.  Their hourly prices are in its file, so it carries on after a
restart.  What it missed meanwhile it takes from the exchange's candles.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

import config
from src.core import clock_provider
from src.data import hyperliquid_client
from src.signals import crash_dips, moments
from src.signals.moments import AVERAGE_HOURS, HOLD_HOURS, LEAST, MOST_TRADED, PLACES, SHARE, WEEK_HOURS
from src.trading.crash_buyer import DAY_MS, HALVE_AT, HOUR_MS, MAX_TRIES, MIN_ORDER, MINUTE_MS, STOP_AT, take

logger = logging.getLogger(__name__)

CANDIDATES = 90                      # Coins measured each day to find the most traded over a month
ON_TIME_MS = 2 * MINUTE_MS           # A price this soon after the full hour still counts as the price at that hour
GAP_MS = 3 * MINUTE_MS               # Without a look for this long, it does not run
LATE_MS = 90 * MINUTE_MS             # Without a decision for this long while it runs, something is wrong
_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1), started_ms INTEGER NOT NULL, start REAL NOT NULL, cash REAL NOT NULL,
    value REAL NOT NULL, size REAL NOT NULL DEFAULT 1, seen_ms INTEGER NOT NULL DEFAULT 0,
    resumed_ms INTEGER NOT NULL DEFAULT 0, hour INTEGER NOT NULL, done_hour INTEGER NOT NULL DEFAULT 0,
    ranked_day INTEGER NOT NULL DEFAULT 0, stopped_ms INTEGER
);
CREATE TABLE IF NOT EXISTS coins (coin TEXT PRIMARY KEY, price REAL, week REAL, distance REAL, expected REAL);
CREATE TABLE IF NOT EXISTS prices (coin TEXT, hour INTEGER, price REAL NOT NULL, PRIMARY KEY (coin, hour)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, coin TEXT NOT NULL, opened_ms INTEGER NOT NULL, due_ms INTEGER NOT NULL,
    week REAL NOT NULL, distance REAL NOT NULL, expected REAL NOT NULL,
    quantity REAL NOT NULL, entry_mid REAL NOT NULL, entry REAL NOT NULL, fees REAL NOT NULL,
    funding REAL NOT NULL DEFAULT 0, closed_ms INTEGER, exit_mid REAL, exit REAL, net REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_trade ON trades (coin) WHERE closed_ms IS NULL;
CREATE TABLE IF NOT EXISTS equity (hour INTEGER PRIMARY KEY, value REAL NOT NULL, open INTEGER NOT NULL);
"""


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".coin_dip_buyer.sqlite3")


class CoinDipBuyer:
    def __init__(self, path: Path, balance: float = 2_000.0, feed: Any = hyperliquid_client):
        self.path, self.feed = Path(path), feed
        self.fee = config.PAPER_TRADING_TAKER_FEE_BPS / 1e4
        self._minute = self._hour = self._asked_day = -1
        self._todo: List[str] = []                       # Coins whose past it still has to ask for
        self._tries: Dict[str, int] = {}                 # How often this hour the exchange did not answer for a coin
        self._volumes: Dict[str, np.ndarray] = {}        # Dollars traded in each coin on each of the last 30 days
        self._pause_until = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = clock_provider.unix_ms()
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO account (id, started_ms, start, cash, value, hour) VALUES (1, ?, ?, ?, ?, ?)",
                       (now, balance, balance, balance, now // HOUR_MS))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def tick(self, now: Optional[int] = None) -> None:
        """Called every few seconds.  The first call of each minute acts; the others ask for past prices."""
        now = clock_provider.unix_ms() if now is None else now
        minute = now // MINUTE_MS
        with closing(self._connect()) as db:
            if minute == self._minute:
                self._load(db, now)
                return
            # The feed also lists over a thousand spot ("@1") and outcome ("#10") markets.  Perpetuals have plain names.
            prices = {coin: price for coin, price in self.feed.get_all_mids().items() if price > 0 and coin.isalnum()}
            if "BTC" not in prices:
                return                                   # No answer: ask again on the next call
            self._minute = minute
            with db:   # Claim this minute, so that two running copies cannot both act on it.
                claimed = db.execute(
                    "UPDATE account SET resumed_ms = CASE WHEN seen_ms < ? THEN ? ELSE resumed_ms END, seen_ms = ? WHERE seen_ms < ?",
                    (now - GAP_MS, now, now, minute * MINUTE_MS)).rowcount
            if claimed:
                self._look(db, now, prices)

    # ── Past prices ───────────────────────────────────────────────

    def _load(self, db: sqlite3.Connection, now: int) -> None:
        """Ask for the last month of one coin.  All have their turn once a day, and after a start."""
        day = now // DAY_MS
        if now < self._pause_until:
            return
        if self._asked_day != day:
            contexts = self.feed.get_asset_contexts()
            if "BTC" in contexts:
                by_volume = sorted(set(contexts) - crash_dips.NOT_CRYPTO, key=lambda c: -contexts[c]["day_volume"])
                self._todo += [coin for coin in by_volume[:CANDIDATES] if coin not in self._todo]
                self._volumes, self._asked_day = {}, day
        elif self._todo:
            self._load_month(db, self._todo.pop(0), day, now)
            if not self._todo:
                self._rank(db, day)

    def _load_month(self, db: sqlite3.Connection, coin: str, day: int, now: int) -> None:
        first, hour = (day - crash_dips.LOOKBACK_DAYS) * 24, now // HOUR_MS
        candles = self.feed.get_candles(coin, "1h", start_time=first * HOUR_MS, end_time=now)
        if not candles:
            self._pause_until = now + MINUTE_MS          # Usually a rate limit, which asking again at once would prolong
            self._tries[coin] = self._tries.get(coin, 0) + 1
            if self._tries[coin] < MAX_TRIES:
                self._todo.append(coin)
            return
        self._tries.pop(coin, None)
        ended = {int(candle["t"]) // HOUR_MS + 1: candle for candle in candles}
        daily = np.zeros(crash_dips.LOOKBACK_DAYS)
        for end, candle in ended.items():
            if first < end <= day * 24:
                daily[(end - 1 - first) // 24] += float(candle["c"]) * float(candle["v"])
        self._volumes[coin] = np.where(daily > 0, daily, np.nan)
        price, rows = 0.0, []
        for end in range(min(ended), hour + 1):
            price = float(ended[end]["c"]) if end in ended else price       # An hour without a trade leaves the price
            rows.append((coin, end, price))
        with db:
            db.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?)", rows[-WEEK_HOURS - 1:])

    def _rank(self, db: sqlite3.Connection, day: int) -> None:
        if coins := crash_dips.most_traded(self._volumes, MOST_TRADED):
            with db:
                db.execute(f"DELETE FROM coins WHERE coin NOT IN ({', '.join('?' * len(coins))})", coins)
                db.executemany("INSERT OR IGNORE INTO coins (coin) VALUES (?)", [(coin,) for coin in coins])
                db.execute("UPDATE account SET ranked_day = ?", (day,))

    def _moments(self, db: sqlite3.Connection, hour: int) -> Dict[str, Optional[moments.Moment]]:
        """Where each of the most traded coins stood at this full hour.  None when a price that it takes is missing."""
        found = {}
        for (coin,) in db.execute("SELECT coin FROM coins").fetchall():
            known = dict(db.execute("SELECT hour, price FROM prices WHERE coin = ?", (coin,)).fetchall())
            last = [known.get(hour - back) for back in range(AVERAGE_HOURS)]
            found[coin] = None if None in last else moments.moment(last[0], sum(last) / len(last), known.get(hour - WEEK_HOURS))
        return found

    # ── Once a minute ─────────────────────────────────────────────

    def _look(self, db: sqlite3.Connection, now: int, prices: Mapping[str, float]) -> None:
        """Trade at every full hour, and again each minute while something did not work."""
        hour = now // HOUR_MS
        with db:
            if now % HOUR_MS < ON_TIME_MS:
                db.executemany("INSERT OR IGNORE INTO prices VALUES (?, ?, ?)", [(coin, hour, prices[coin]) for coin in prices])
            db.execute("DELETE FROM prices WHERE hour < ?", (hour - WEEK_HOURS,))
        if hour != self._hour:
            self._hour, self._tries = hour, {}
        if hour > db.execute("SELECT hour FROM account").fetchone()[0] and not self._end_hour(db, hour, now, prices):
            return
        account = db.execute("SELECT * FROM account").fetchone()
        waiting = account["ranked_day"] and account["done_hour"] < hour
        if (waiting or account["stopped_ms"] and self._open(db)) and self._trade(db, hour, now, prices):
            with db:
                db.execute("UPDATE account SET done_hour = ?", (hour,))
        with db:
            db.execute("UPDATE account SET value = ?", (self._equity(db, prices),))

    def _trade(self, db: sqlite3.Connection, hour: int, now: int, prices: Mapping[str, float]) -> bool:
        """Sell what is due, unless it would be bought again; then buy, best first.  Says whether all of it worked."""
        stood = self._moments(db, hour)
        said = {coin: moments.expected(at) for coin, at in stood.items() if at}
        with db:
            db.executemany("UPDATE coins SET price = ?, week = ?, distance = ?, expected = ? WHERE coin = ?", [
                (prices.get(coin), *(at or (None, None)), said.get(coin), coin) for coin, at in stood.items()])
        account, missing = db.execute("SELECT * FROM account").fetchone(), [coin for coin, at in stood.items() if not at]
        first = [coin for coin in missing if self._tries.get(coin, 0) < MAX_TRIES]
        self._todo = first + [coin for coin in self._todo if coin not in first]
        done = not missing
        for trade in self._open(db):
            if not account["stopped_ms"] and trade["due_ms"] <= now and said.get(trade["coin"], 0) >= LEAST:
                with db:
                    db.execute("UPDATE trades SET due_ms = ? WHERE id = ?", ((hour + HOLD_HOURS) * HOUR_MS, trade["id"]))
            elif account["stopped_ms"] or trade["due_ms"] <= now:
                done &= self._sell(db, trade, now, prices)
        held = {trade["coin"] for trade in self._open(db)}
        dollars = self._equity(db, prices) * SHARE * account["size"]
        for coin in sorted(said, key=lambda coin: (-said[coin], stood[coin].distance)):
            if account["stopped_ms"] or said[coin] < LEAST or len(held) >= PLACES or dollars < MIN_ORDER:
                break
            if coin in held or coin not in prices:
                continue
            if self._buy(db, coin, dollars, stood[coin], said[coin], now, prices[coin]):
                held.add(coin)
            else:
                done = False
        return done

    # ── Paper fills ───────────────────────────────────────────────

    def _buy(self, db: sqlite3.Connection, coin: str, dollars: float, at: moments.Moment, gain: float, now: int, mid: float) -> bool:
        filled = take(self._book(coin)[1], dollars=dollars)
        if filled is None:
            logger.warning("Coin dip buyer: no usable order book for %s; trying again next minute", coin)
            return False
        with db:
            db.execute("UPDATE account SET cash = cash - ?", (dollars * self.fee,))
            db.execute("INSERT INTO trades (coin, opened_ms, due_ms, week, distance, expected, quantity, entry_mid, entry, fees) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (coin, now, (now // HOUR_MS + HOLD_HOURS) * HOUR_MS, *at, gain, filled[1], mid, filled[0], dollars * self.fee))
        logger.info("Coin dip buyer: bought $%.0f of %s at %g on paper, %.0f%% below its average and %+.0f%% in a week",
                    dollars, coin, filled[0], -100 * at.distance, 100 * at.week)
        return True

    def _sell(self, db: sqlite3.Connection, trade: sqlite3.Row, now: int, prices: Mapping[str, float]) -> bool:
        coin, quantity = trade["coin"], trade["quantity"]
        mid, filled = prices.get(coin), take(self._book(coin)[0], quantity=quantity)
        if mid is None and now > trade["due_ms"] + HOUR_MS:
            # Without a price for this long, the exchange has dropped the coin and settled all positions near the last one
            last = db.execute("SELECT price FROM prices WHERE coin = ? ORDER BY hour DESC", (coin,)).fetchone()
            mid = last["price"] if last else trade["entry"]
            filled = mid, quantity
        if mid is None or filled is None:
            logger.warning("Coin dip buyer: cannot sell %s yet, no usable order book; trying again next minute", coin)
            return False
        gross, fee = quantity * (filled[0] - trade["entry"]), quantity * filled[0] * self.fee
        with db:
            db.execute("UPDATE account SET cash = cash + ?", (gross - fee,))
            db.execute("UPDATE trades SET closed_ms = ?, exit_mid = ?, exit = ?, fees = fees + ?, "
                       "net = ? - fees - ? - funding WHERE id = ?", (now, mid, filled[0], fee, gross, fee, trade["id"]))
        logger.info("Coin dip buyer: sold %s at %g on paper, %+.1f%% before costs", coin, filled[0],
                    100 * (filled[0] / trade["entry"] - 1))
        return True

    def _book(self, coin: str) -> Tuple[list, list]:
        """(bids, asks), best first; empty when the exchange does not answer."""
        levels = (self.feed.get_l2_book(coin) or {}).get("levels") or [[], []]
        return levels[0], levels[1]

    # ── Bookkeeping ───────────────────────────────────────────────

    @staticmethod
    def _open(db: sqlite3.Connection) -> List[sqlite3.Row]:
        return db.execute("SELECT * FROM trades WHERE closed_ms IS NULL ORDER BY id").fetchall()

    def _equity(self, db: sqlite3.Connection, prices: Mapping[str, float]) -> float:
        cash = db.execute("SELECT cash FROM account").fetchone()["cash"]
        return cash + sum(t["quantity"] * (prices.get(t["coin"], t["entry"]) - t["entry"]) for t in self._open(db))

    def _end_hour(self, db: sqlite3.Connection, hour: int, now: int, prices: Mapping[str, float]) -> bool:
        """Pay the funding of the hours that ended, save what the account is worth, and apply the loss limits."""
        account, trades = db.execute("SELECT * FROM account").fetchone(), self._open(db)
        contexts = self.feed.get_asset_contexts() if trades else {}
        if trades and "BTC" not in contexts:
            return False                                 # No answer: try again next minute
        with db:
            for trade in trades:
                if market := contexts.get(trade["coin"]):
                    hours = hour - max(account["hour"], trade["opened_ms"] // HOUR_MS)
                    paid = trade["quantity"] * market["oracle_price"] * float(market["funding"]) * hours
                    db.execute("UPDATE trades SET funding = funding + ? WHERE id = ?", (paid, trade["id"]))
                    db.execute("UPDATE account SET cash = cash - ?", (paid,))
            value = self._equity(db, prices)
            result = value / account["start"] - 1
            db.execute("INSERT OR REPLACE INTO equity VALUES (?, ?, ?)", (hour, value, len(trades)))
            db.execute("UPDATE account SET hour = ?", (hour,))
            if result <= -HALVE_AT:
                db.execute("UPDATE account SET size = 0.5")
            elif result >= -HALVE_AT / 2:
                db.execute("UPDATE account SET size = 1")
            if result <= -STOP_AT and not account["stopped_ms"]:
                db.execute("UPDATE account SET stopped_ms = ?", (now,))
                logger.critical("Coin dip buyer: down %.0f%% from the start. Selling everything and stopping.", -100 * result)
        return True


def status(path: Path, now: Optional[int] = None) -> Dict[str, Any]:
    """What the account has done so far, and where the coins stood at the last full hour, read from its file."""
    now = clock_provider.unix_ms() if now is None else now
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        account = dict(db.execute("SELECT * FROM account").fetchone())
        trades = [dict(row) for row in db.execute("SELECT * FROM trades ORDER BY id")]
        coins = [dict(row) for row in db.execute("SELECT * FROM coins ORDER BY expected DESC, distance")]
        values = [row["value"] for row in db.execute("SELECT value FROM equity")]
    closed = [trade for trade in trades if trade["closed_ms"]]
    seen, decided, since = account["seen_ms"], account["done_hour"] * HOUR_MS, account["resumed_ms"]
    late = (seen > max(decided, since) + LATE_MS                     # No decision, or a list of coins from two days ago
            or seen > since + DAY_MS and account["ranked_day"] < seen // DAY_MS - 1)
    return {
        **account, "trades": trades, "coins": coins, "open": len(trades) - len(closed), "closed": len(closed),
        "lowest": min(account["start"], account["value"], *values),
        "won": sum(trade["net"] > 0 for trade in closed),
        "average": sum(trade["net"] / (trade["quantity"] * trade["entry"]) for trade in closed) / len(closed) if closed else None,
        "decided_ms": decided, "next_ms": (now // HOUR_MS + 1) * HOUR_MS,
        "state": ("not running" if now - (seen or account["started_ms"]) > GAP_MS else "stopped" if account["stopped_ms"] else "stuck" if late
                  else "running" if decided else "starting"),
    }
