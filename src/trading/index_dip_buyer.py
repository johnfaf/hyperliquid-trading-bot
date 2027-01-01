"""Paper account that buys dips of the S&P 500 and the Nasdaq-100 on Hyperliquid.  The main bot runs it.

Prices, order books, fees and funding are real and public; the money is not.  There is no key and no code here that
could send an order.  The rules are in ``src/signals/index_dips.py`` and the evidence in ``docs/index-dip-buyer.md``.

Each day, when the US stock market has closed, it sells what no rule holds any longer and buys what a rule wants.  All
of it follows from the closing prices in its file, so after a pause it gets to the positions it would have had.
"""
from __future__ import annotations

import logging
import math
import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import config
from src.core import clock_provider
from src.data import hyperliquid_client
from src.signals import index_dips
from src.signals.index_dips import Day, Session
from src.trading.crash_buyer import HALVE_AT, HOUR_MS, MIN_ORDER, MINUTE_MS, STOP_AT, take

logger = logging.getLogger(__name__)

DEX = "xyz"                          # trade.xyz runs both markets on Hyperliquid
MARKETS = {"S&P 500": "xyz:SP500", "Nasdaq-100": "xyz:XYZ100"}
MAX_FEE = 0.0003                     # Per order.  These markets cost 0.009% while in "growth mode" and 0.09% without it
SETTLE_MS = 15_000                   # After the close, until the exchange's last prices of the day are final
LATE_MS = 5 * MINUTE_MS              # Without the closing prices for this long, something is wrong
GAP_MS = 3 * MINUTE_MS               # The same without a look
HALF_HOUR_MS = 30 * MINUTE_MS
HISTORY = timedelta(days=330)        # For the 200-day average, with some weeks to spare
THEN = ", then "                     # Between the rules that held a trade, when one took it over from another
_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1), started_ms INTEGER NOT NULL, start REAL NOT NULL, cash REAL NOT NULL,
    value REAL NOT NULL, size REAL NOT NULL DEFAULT 1, seen_ms INTEGER NOT NULL DEFAULT 0,
    hour INTEGER NOT NULL DEFAULT 0, stopped_ms INTEGER
);
CREATE TABLE IF NOT EXISTS markets (market TEXT PRIMARY KEY, fee REAL, price REAL, done_ms INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS days (
    market TEXT NOT NULL, day TEXT NOT NULL, high REAL, low REAL, close REAL NOT NULL, PRIMARY KEY (market, day)
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, market TEXT NOT NULL, why TEXT NOT NULL, opened_ms INTEGER NOT NULL,
    quantity REAL NOT NULL, entry_mid REAL NOT NULL, entry REAL NOT NULL, fees REAL NOT NULL,
    funding REAL NOT NULL DEFAULT 0, funded_ms INTEGER NOT NULL,
    closed_ms INTEGER, exit_mid REAL, exit REAL, net REAL
);
CREATE TABLE IF NOT EXISTS equity (hour INTEGER PRIMARY KEY, value REAL NOT NULL, open INTEGER NOT NULL);
"""


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".index_dip_buyer.sqlite3")


def taker_fee(market: Mapping[str, Any]) -> float:
    """What an order that trades at once costs there, by the formula in Hyperliquid's documentation ("Fees")."""
    scale = float(market.get("deployerFeeScale", 1))
    fee = config.PAPER_TRADING_TAKER_FEE_BPS / 1e4 * (1 + scale if scale < 1 else 2 * scale)
    return fee / 10 if market.get("growthMode") == "enabled" else fee


def finished(sessions: Sequence[Session], half_hours: Mapping[int, Mapping[str, Any]],
             four_hours: Mapping[int, Mapping[str, Any]], now: int) -> List[Day]:
    """The days that are known, from candles by the time they ended.

    The exchange keeps half hours for 104 days.  Of older days only the close is known, as the last price it still has
    from before; and the same goes for a day with a hole.
    """
    last = {**four_hours, **half_hours}
    ends, out = sorted(last), []
    for session in sessions:
        rows = [half_hours.get(end) for end in range(session.opens + HALF_HOUR_MS, session.closes + 1, HALF_HOUR_MS)]
        before = bisect_right(ends, session.closes)
        if all(rows):
            out.append(Day(session.day, max(float(r["h"]) for r in rows), min(float(r["l"]) for r in rows),
                           float(rows[-1]["c"])))
        elif now > session.closes + HOUR_MS and before and ends[before - 1] > session.opens:
            out.append(Day(session.day, None, None, float(last[ends[before - 1]]["c"])))
    return out


class IndexDipBuyer:
    def __init__(self, path: Path, balance: float = 2_000.0, feed: Any = hyperliquid_client):
        self.path, self.feed = Path(path), feed
        self._minute = -1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO account (id, started_ms, start, cash, value) VALUES (1, ?, ?, ?, ?)",
                       (clock_provider.unix_ms(), balance, balance, balance))
            db.executemany("INSERT OR IGNORE INTO markets (market) VALUES (?)", [(market,) for market in MARKETS])

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def tick(self, now: Optional[int] = None) -> None:
        """Called every few seconds.  The first call of each minute looks whether there is something to do."""
        now = clock_provider.unix_ms() if now is None else now
        minute = (now - SETTLE_MS) // MINUTE_MS
        if minute == self._minute:
            return
        with closing(self._connect()) as db:
            with db:   # Claim this minute, so that two running copies cannot both act on it.
                claimed = db.execute("UPDATE account SET seen_ms = ? WHERE seen_ms < ?",
                                     (now, minute * MINUTE_MS + SETTLE_MS)).rowcount
            self._minute = minute
            if claimed:
                self._look(db, now)

    def _look(self, db: sqlite3.Connection, now: int) -> None:
        """Act after a close, after the stop, and once an hour.  What does not work is tried again next minute."""
        account, last = db.execute("SELECT * FROM account").fetchone(), index_dips.last_session(now - SETTLE_MS)
        stopped = account["stopped_ms"] and self._open(db)
        waiting = [] if account["stopped_ms"] else [
            row["market"] for row in db.execute("SELECT market FROM markets WHERE done_ms < ?", (last.closes,))]
        if not (stopped or waiting or now // HOUR_MS > account["hour"]):
            return
        live = self.feed.get_builder_markets(DEX)
        if any(coin not in live for coin in MARKETS.values()):
            logger.warning("Index dip buyer: the exchange sent no prices; trying again next minute")
            return
        with db:
            for market, coin in MARKETS.items():
                db.execute("UPDATE markets SET fee = ?, price = ? WHERE market = ?",
                           (taker_fee(live[coin]), float(live[coin].get("midPx") or live[coin]["markPx"]), market))
        if not self._pay_funding(db, {market: float(live[coin]["oraclePx"]) for market, coin in MARKETS.items()}):
            return
        for trade in stopped or ():
            self._sell(db, trade, now)
        if waiting:
            self._trade(db, waiting, last, now)
        self._value(db, now)

    # ── After the close ───────────────────────────────────────────

    def _trade(self, db: sqlite3.Connection, waiting: Sequence[str], last: Session, now: int) -> None:
        """Sell what no rule holds any longer, then buy what is missing."""
        buys: Dict[str, List[str]] = {}
        fees = dict(db.execute("SELECT market, fee FROM markets").fetchall())
        for market in waiting:
            days = self._days(db, market, last, now)
            if not days or days[-1].day != last.day:
                logger.warning("Index dip buyer: no closing prices for the %s yet; trying again next minute", market)
                continue
            held = {trade["why"].split(THEN)[-1]: trade for trade in self._open(db) if trade["market"] == market}
            sold, taken, new = index_dips.changes(
                list(held), [rule for rule, holds in index_dips.wanted(days).items() if holds[-1]])
            if not all([self._sell(db, held[rule], now) for rule in sold]):
                continue
            with db:
                for old, rule in taken.items():
                    db.execute("UPDATE trades SET why = why || ? WHERE id = ?", (THEN + rule, held[old]["id"]))
            if new and (why_not := self._why_not(fees[market], now)):
                logger.info("Index dip buyer: does not buy the %s: %s", market, why_not)
                new = []
            buys[market] = new
        size, value = db.execute("SELECT size FROM account").fetchone()["size"], self._equity(db)
        dollars = value * index_dips.share(sum(map(len, buys.values())), self._invested(db) / value, size)
        for market, rules in buys.items():
            if dollars < MIN_ORDER or all([self._buy(db, market, rule, dollars, fees[market], now) for rule in rules]):
                with db:
                    db.execute("UPDATE markets SET done_ms = ? WHERE market = ?", (last.closes, market))

    @staticmethod
    def _why_not(fee: float, now: int) -> str:
        if fee > MAX_FEE:
            return f"an order costs {fee:.3%} now, more than {MAX_FEE:.3%}"
        return "the next session has begun" if now >= index_dips.next_session(now).opens else ""

    def _days(self, db: sqlite3.Connection, market: str, last: Session, now: int) -> List[Day]:
        """All finished sessions, after asking the exchange for those that are not in the file yet."""
        newest = db.execute("SELECT max(day) FROM days WHERE market = ?", (market,)).fetchone()[0]
        new = index_dips.sessions(date.fromisoformat(newest) + timedelta(days=1) if newest else last.day - HISTORY, last.closes)
        if new:
            half_hours = self._candles(market, "30m", HALF_HOUR_MS, new[0].opens, now)
            reaches_back = half_hours and min(half_hours) <= new[0].opens + HALF_HOUR_MS
            four_hours = {} if reaches_back else self._candles(market, "4h", 4 * HOUR_MS, new[0].opens, now)
            if half_hours and (reaches_back or four_hours):        # Otherwise the exchange did not answer
                with db:
                    db.executemany("INSERT OR REPLACE INTO days VALUES (?, ?, ?, ?, ?)", [
                        (market, day.isoformat(), *prices) for day, *prices in finished(new, half_hours, four_hours, now)])
        return _stored(db, market)

    def _candles(self, market: str, interval: str, length: int, since: int, now: int) -> Dict[int, Mapping[str, Any]]:
        """By the time they ended."""
        rows = self.feed.get_candles(MARKETS[market], interval, start_time=since, end_time=now)
        return {int(row["t"]) + length: row for row in rows}

    # ── Paper fills ───────────────────────────────────────────────

    def _buy(self, db: sqlite3.Connection, market: str, why: str, dollars: float, fee: float, now: int) -> bool:
        bids, asks = self._book(market)
        filled = take(asks, dollars=dollars)
        if filled is None or not bids:
            logger.warning("Index dip buyer: no usable order book for the %s; trying again next minute", market)
            return False
        price, quantity = filled
        with db:
            db.execute("UPDATE account SET cash = cash - ?", (dollars * fee,))
            db.execute("INSERT INTO trades (market, why, opened_ms, quantity, entry_mid, entry, fees, funded_ms) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (market, why, now, quantity, _middle(bids, asks), price, dollars * fee, now))
        logger.info("Index dip buyer: bought $%.0f of the %s at %g on paper: %s", dollars, market, price, why)
        return True

    def _sell(self, db: sqlite3.Connection, trade: sqlite3.Row, now: int) -> bool:
        market, quantity = trade["market"], trade["quantity"]
        bids, asks = self._book(market)
        filled = take(bids, quantity=quantity)
        if filled is None or not asks:
            logger.warning("Index dip buyer: cannot sell the %s yet, no usable order book; trying again next minute", market)
            return False
        price, gross = filled[0], quantity * (filled[0] - trade["entry"])
        with db:
            fee = quantity * price * db.execute("SELECT fee FROM markets WHERE market = ?", (market,)).fetchone()["fee"]
            db.execute("UPDATE account SET cash = cash + ?", (gross - fee,))
            db.execute("UPDATE trades SET closed_ms = ?, exit_mid = ?, exit = ?, fees = fees + ?, "
                       "net = ? - fees - ? - funding WHERE id = ?",
                       (now, _middle(bids, asks), price, fee, gross, fee, trade["id"]))
        logger.info("Index dip buyer: sold the %s at %g on paper, %+.2f%% before costs", market, price,
                    100 * (price / trade["entry"] - 1))
        return True

    def _book(self, market: str) -> Tuple[list, list]:
        """(bids, asks), best first; empty when the exchange does not answer."""
        levels = (self.feed.get_l2_book(MARKETS[market]) or {}).get("levels") or [[], []]
        return levels[0], levels[1]

    # ── Bookkeeping ───────────────────────────────────────────────

    @staticmethod
    def _open(db: sqlite3.Connection) -> List[sqlite3.Row]:
        return db.execute("SELECT * FROM trades WHERE closed_ms IS NULL ORDER BY id").fetchall()

    @staticmethod
    def _invested(db: sqlite3.Connection) -> float:
        return db.execute("SELECT total(quantity * price) FROM trades JOIN markets USING (market) "
                          "WHERE closed_ms IS NULL").fetchone()[0]

    @staticmethod
    def _equity(db: sqlite3.Connection) -> float:
        return db.execute("SELECT cash + (SELECT total(quantity * (price - entry)) FROM trades "
                          "JOIN markets USING (market) WHERE closed_ms IS NULL) FROM account").fetchone()[0]

    def _pay_funding(self, db: sqlite3.Connection, oracle: Mapping[str, float]) -> bool:
        """Book what every hour since the last time cost, and say whether the exchange told us."""
        for market in dict.fromkeys(trade["market"] for trade in self._open(db)):
            trades = [trade for trade in self._open(db) if trade["market"] == market]
            rates = self.feed.get_funding_history(MARKETS[market], min(trade["funded_ms"] for trade in trades) + 1)
            if rates is None:
                logger.warning("Index dip buyer: no funding rates for the %s; trying again next minute", market)
                return False
            with db:
                for trade in trades:
                    new = [row for row in rates if row["time"] > trade["funded_ms"]]
                    if new:
                        paid = trade["quantity"] * oracle[market] * sum(float(row["fundingRate"]) for row in new)
                        db.execute("UPDATE trades SET funding = funding + ?, funded_ms = ? WHERE id = ?",
                                   (paid, max(row["time"] for row in new), trade["id"]))
                        db.execute("UPDATE account SET cash = cash - ?", (paid,))
        return True

    def _value(self, db: sqlite3.Connection, now: int) -> None:
        """Save what the account is worth, and apply the loss limits."""
        account, value = db.execute("SELECT * FROM account").fetchone(), self._equity(db)
        result = value / account["start"] - 1
        with db:
            db.execute("INSERT OR REPLACE INTO equity VALUES (?, ?, ?)", (now // HOUR_MS, value, len(self._open(db))))
            db.execute("UPDATE account SET value = ?, hour = ?", (value, now // HOUR_MS))
            if result <= -HALVE_AT:
                db.execute("UPDATE account SET size = 0.5")
            elif result >= -HALVE_AT / 2:
                db.execute("UPDATE account SET size = 1")
            if result <= -STOP_AT and not account["stopped_ms"]:
                db.execute("UPDATE account SET stopped_ms = ?", (now,))
                logger.critical("Index dip buyer: down %.0f%% from the start. Selling everything and stopping.", -100 * result)


def _middle(bids: Sequence[Mapping[str, Any]], asks: Sequence[Mapping[str, Any]]) -> float:
    return (float(bids[0]["px"]) + float(asks[0]["px"])) / 2


def _stored(db: sqlite3.Connection, market: str) -> List[Day]:
    return [Day(date.fromisoformat(day), *prices) for day, *prices in db.execute(
        "SELECT day, high, low, close FROM days WHERE market = ? ORDER BY day", (market,))]


def status(path: Path, now: Optional[int] = None) -> Dict[str, Any]:
    """What the account has done so far and what it sees in its markets, read from its file."""
    now = clock_provider.unix_ms() if now is None else now
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        account = dict(db.execute("SELECT * FROM account").fetchone())
        trades = [{**dict(row), "until": index_dips.RULES[row["why"].split(THEN)[-1]]} for row in db.execute("SELECT * FROM trades ORDER BY id")]
        values = [row["value"] for row in db.execute("SELECT value FROM equity")]
        markets = [{**dict(row), **_seen(_stored(db, row["market"]))} for row in db.execute("SELECT * FROM markets ORDER BY rowid")]
    closed, last = [trade for trade in trades if trade["closed_ms"]], index_dips.last_session(now)
    behind = [market["market"] for market in markets if market["done_ms"] < last.closes]
    return {
        **account, "trades": trades, "markets": markets, "open": len(trades) - len(closed), "closed": len(closed),
        "lowest": min(account["start"], account["value"], *values),
        "won": sum(trade["net"] > 0 for trade in closed),
        "average": sum(trade["net"] / (trade["quantity"] * trade["entry"]) for trade in closed) / len(closed) if closed else None,
        "next_ms": index_dips.next_session(now).closes,
        "state": ("not running" if now - account["seen_ms"] > GAP_MS else "stopped" if account["stopped_ms"]
                  else "stuck" if behind and account["seen_ms"] > max(last.closes, account["started_ms"]) + LATE_MS
                  else "starting" if behind and not any(market["done_ms"] for market in markets)
                  else "fee" if all((market["fee"] or 0) > MAX_FEE for market in markets) else "running"),
    }


def _seen(days: Sequence[Day]) -> Dict[str, Any]:
    """What the rules see at the last close, and which of them hold the market."""
    if not days:
        return {"day": None, "holds": []}
    latest = {name: float(values[-1]) for name, values in index_dips.readings(days).items()}
    return {"day": days[-1].day, **{name: None if math.isnan(value) else value for name, value in latest.items()},
            "holds": [why for why, holds in index_dips.wanted(days).items() if holds[-1]]}
