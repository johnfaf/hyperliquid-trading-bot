"""Paper account for the crash buyer: looks at prices once a minute, buys market-wide crashes, sells a day later.

It never sends an order.  Fills are priced from Hyperliquid's live order book, because what
it costs to buy there during a crash is the one thing past prices cannot show.  The rule is in
``src/signals/crash_dips.py`` and the evidence in ``docs/crash-buyer.md``.

The account is a SQLite file of its own, so a restart carries on where it stopped.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from src.backtest.simulator import DAY_MS, HOUR_MS
from src.core import clock_provider
from src.core.email_alarm import Alarm
from src.data import hyperliquid_client
from src.signals import crash_dips

logger = logging.getLogger(__name__)

MINUTE_MS = 60_000
MIN_ORDER = 10.0       # Hyperliquid's smallest order, in dollars
CANDIDATES = 40        # Coins measured each day to find the 20 most traded over a month
MAX_TRIES = 5          # Requests for one coin's history before going on without it today
HALVE_AT = 0.15        # Down this much from the start: half-size buys, until half of it is won back
STOP_AT = 0.30         # Down this much from the start: sell everything and stop for good
SLOW_MS = 3 * MINUTE_MS   # What happens every minute is overdue after this
ALARM_GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot#crash-buyer"   # Short, or phones shrink the whole email
_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1), started_ms INTEGER NOT NULL, start REAL NOT NULL, cash REAL NOT NULL,
    value REAL NOT NULL, size REAL NOT NULL DEFAULT 1, funded_hour INTEGER NOT NULL, seen_ms INTEGER NOT NULL DEFAULT 0,
    btc_dip REAL, btc_needs REAL, stopped_ms INTEGER
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, coin TEXT NOT NULL, opened_ms INTEGER NOT NULL, due_ms INTEGER NOT NULL,
    quantity REAL NOT NULL, entry_mid REAL NOT NULL, entry REAL NOT NULL, fees REAL NOT NULL,
    funding REAL NOT NULL DEFAULT 0, btc_dip REAL NOT NULL, coin_dip REAL NOT NULL, coin_needs REAL NOT NULL,
    closed_ms INTEGER, exit_mid REAL, exit REAL, net REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_trade ON trades (coin) WHERE closed_ms IS NULL;
CREATE TABLE IF NOT EXISTS equity (hour INTEGER PRIMARY KEY, value REAL NOT NULL, open INTEGER NOT NULL);
"""


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".crash_buyer.sqlite3")


def alarm_for(account: Path) -> Alarm:
    return Alarm(account, "the crash buyer", ALARM_GUIDE)


def take(levels: Sequence[Dict[str, Any]], *, dollars: float = 0.0, quantity: float = 0.0) -> Optional[Tuple[float, float]]:
    """(average price, quantity) of a market order against one side of the book; None if it is too thin."""
    left, spent, got = dollars or quantity, 0.0, 0.0
    for level in levels:
        price, size = float(level["px"]), float(level["sz"])
        part = min(size, left / price if dollars else left)
        spent, got = spent + part * price, got + part
        left -= part * price if dollars else part
        if left <= (dollars or quantity) * 1e-9:
            return spent / got, got
    return None


class CrashBuyer:
    money = "paper"

    def __init__(self, path: Path, balance: float = 2_000.0, rule: crash_dips.Rule = crash_dips.Rule(),
                 feed: Any = hyperliquid_client):
        self.path, self.rule, self.feed = Path(path), rule, feed
        self.fee = config.PAPER_TRADING_TAKER_FEE_BPS / 1e4
        self.coins: List[str] = []                       # Today's most traded coins
        self.moves: Dict[str, float] = {}                # Their normal hourly moves
        self._prices: Dict[str, Dict[int, float]] = {}   # coin -> minute -> price, for the last hour
        self._minute = self._ranked_day = self._loading_day = -1
        self._todo: List[str] = []
        self._tries: Dict[str, int] = {}
        self._pause_until = 0
        self._hourly: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._filled_at: Dict[str, int] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = self._checked_ms = clock_provider.unix_ms()   # When a price check last worked
        self.alarm = alarm_for(self.path)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO account (id, started_ms, start, cash, value, funded_hour) "
                       "VALUES (1, ?, ?, ?, ?, ?)", (now, balance, balance, balance, now // HOUR_MS))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    # ── Every few seconds ─────────────────────────────────────────

    def tick(self, now: Optional[int] = None) -> None:
        now = clock_provider.unix_ms() if now is None else now
        try:
            self._check(now)
        finally:
            self.alarm.beat(now, self._report)   # Also when the check failed: that is what an alarm is for

    def _check(self, now: int) -> None:
        """Act on the first call of each minute; load history, one request at a time, on the others."""
        minute = now // MINUTE_MS
        if minute == self._minute:
            self._load_history(now)
            return
        # The feed also lists over a thousand spot ("@1") and outcome ("#10") markets.  Perpetuals have plain names.
        prices = {c: p for c, p in self.feed.get_all_mids().items() if p > 0 and c.isalnum()}
        if "BTC" not in prices:
            return   # No answer: ask again on the next call.
        self._minute = minute
        for coin, price in prices.items():
            seen = self._prices.setdefault(coin, {})
            seen[minute] = price
            for old in [m for m in seen if m <= minute - 60]:
                del seen[old]
        self._act(now, prices)
        self._checked_ms = now

    # ── History ───────────────────────────────────────────────────

    def _load_history(self, now: int) -> None:
        """Rank coins and measure normal moves once a day, then fill holes in the last hour.  One request per call."""
        day = now // DAY_MS
        if now < self._pause_until:
            return
        if self._loading_day != day:
            contexts = self.feed.get_asset_contexts()
            if "BTC" not in contexts:
                return
            by_volume = sorted(set(contexts) - crash_dips.NOT_CRYPTO, key=lambda c: -contexts[c]["day_volume"])
            self._todo = ["BTC"] + [c for c in by_volume[:CANDIDATES] if c != "BTC"]
            self._tries, self._hourly, self._loading_day = {}, {}, day
        elif self._todo:
            self._load_month(self._todo.pop(0), day, now)
            if not self._todo:
                self._rank(day)
        elif self._ranked_day == day:
            self._fill_last_hour(now)

    def _load_month(self, coin: str, day: int, now: int) -> None:
        first = (day - crash_dips.LOOKBACK_DAYS) * 24
        candles = self.feed.get_candles(coin, "1h", start_time=first * HOUR_MS, end_time=day * DAY_MS - 1)
        closes, dollars = np.full(crash_dips.LOOKBACK_DAYS * 24, np.nan), np.zeros(crash_dips.LOOKBACK_DAYS * 24)
        for candle in candles:
            hour = int(candle["t"]) // HOUR_MS - first
            if 0 <= hour < len(closes):
                closes[hour] = float(candle["c"])
                dollars[hour] = float(candle["c"]) * float(candle["v"])
        if candles:
            self._hourly[coin] = closes, dollars
            return
        self._pause_until = now + MINUTE_MS   # Usually a rate limit, which asking again at once would prolong
        self._tries[coin] = self._tries.get(coin, 0) + 1
        if coin == "BTC" or self._tries[coin] < MAX_TRIES:
            self._todo.append(coin)   # Nothing works without Bitcoin, so keep asking for it.

    def _rank(self, day: int) -> None:
        daily = {coin: dollars.reshape(-1, 24).sum(1) for coin, (_, dollars) in self._hourly.items()}
        self.coins = crash_dips.most_traded({c: np.where(v > 0, v, np.nan) for c, v in daily.items()}, self.rule.coins)
        self.moves = {coin: crash_dips.normal_move(closes) for coin, (closes, _) in self._hourly.items()}
        self._ranked_day, self._hourly = day, {}
        logger.info("Crash buyer: watching %s. Buys start when Bitcoin is %.1f%% below its hourly average.",
                    ", ".join(self.coins), 100 * self.rule.btc_moves * self.moves["BTC"])

    def _fill_last_hour(self, now: int) -> None:
        minute = now // MINUTE_MS
        for coin in dict.fromkeys(["BTC", *self.coins]):
            seen = self._prices.setdefault(coin, {})
            if len(seen) < 60 and self._filled_at.get(coin, 0) <= now - 10 * MINUTE_MS:
                self._filled_at[coin] = now
                for candle in self.feed.get_candles(coin, "1m", start_time=now - HOUR_MS - MINUTE_MS):
                    closed = int(candle["t"]) // MINUTE_MS + 1
                    if minute - 60 < closed <= minute:
                        seen.setdefault(closed, float(candle["c"]))
                return

    def _dip(self, coin: str) -> float:
        """How far the coin is below its average of the last hour, or NaN."""
        seen = self._prices.get(coin, {})
        closes = [seen.get(m, np.nan) for m in range(self._minute - 59, self._minute + 1)]
        return float(crash_dips.dips(closes, 60)[-1])

    # ── Once a minute ─────────────────────────────────────────────

    def _act(self, now: int, prices: Dict[str, float]) -> None:
        with closing(self._connect()) as db:
            btc_dip, btc_needs = self._dip("BTC"), -self.rule.btc_moves * self.moves.get("BTC", np.nan)
            with db:   # Claim this minute, so two running copies cannot both trade it.
                claimed = db.execute(
                    "UPDATE account SET seen_ms = ?, btc_dip = ?, btc_needs = ? WHERE seen_ms < ?",
                    (now, None if np.isnan(btc_dip) else btc_dip, None if np.isnan(btc_needs) else btc_needs,
                     self._minute * MINUTE_MS)).rowcount
            if not claimed:
                return
            prices = self._settle(db, now, prices)
            account = db.execute("SELECT * FROM account").fetchone()
            for trade in self._open(db):
                if now >= trade["due_ms"] or account["stopped_ms"]:
                    self._sell(db, trade, now, prices)
            if now // HOUR_MS > account["funded_hour"]:
                self._end_hour(db, now, prices)
            if btc_dip <= btc_needs:   # False when either is unknown
                self._buy_dips(db, now, prices, btc_dip)
            with db:
                db.execute("UPDATE account SET value = ?", (self._equity(db, prices),))

    # ── Paper fills.  crash_orders.py replaces these to send test orders instead ──

    def _settle(self, db: sqlite3.Connection, now: int, prices: Dict[str, float]) -> Dict[str, float]:
        """Clear up anything left from earlier, and return the prices that positions are valued at."""
        return prices

    def _contexts(self) -> Dict[str, Dict[str, Any]]:
        return self.feed.get_asset_contexts()

    def _buy(self, db: sqlite3.Connection, coin: str, dollars: float, now: int, prices: Dict[str, float],
             dips: Tuple[float, float, float]) -> bool:
        """Buy, and say whether the coin now counts as held."""
        filled = take(self._book(coin)[1], dollars=dollars)
        if filled is None:
            logger.warning("Crash buyer: no usable order book for %s; trying again next minute", coin)
            return False
        with db:
            self._bought(db, coin, filled[1], filled[0], prices[coin], dollars * self.fee, now, dips)
        return True

    def _sell(self, db: sqlite3.Connection, trade: sqlite3.Row, now: int, prices: Dict[str, float]) -> None:
        coin, quantity = trade["coin"], trade["quantity"]
        filled = take(self._book(coin)[0], quantity=quantity)
        if filled is None or coin not in prices:
            logger.warning("Crash buyer: cannot sell %s yet, no usable order book; trying again next minute", coin)
            return
        with db:
            self._sold(db, trade, quantity, filled[0], prices[coin], quantity * filled[0] * self.fee, now)

    # ── Bookkeeping, inside the caller's transaction ──────────────

    def _bought(self, db: sqlite3.Connection, coin: str, quantity: float, price: float, mid: float, fee: float,
                now: int, dips: Tuple[float, float, float]) -> int:
        """Returns the number of the new trade."""
        db.execute("UPDATE account SET cash = cash - ?", (fee,))
        trade_id = db.execute(
            "INSERT INTO trades (coin, opened_ms, due_ms, quantity, entry_mid, entry, fees, btc_dip, coin_dip, "
            "coin_needs) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (coin, now, now + self.rule.hold_ms, quantity, mid, price, fee, *dips)).lastrowid
        logger.info("Crash buyer: bought $%.0f of %s at %g, %.1f%% below its hourly average (%s)",
                    quantity * price, coin, price, -100 * dips[1], self.money)
        return trade_id

    def _sold(self, db: sqlite3.Connection, trade: sqlite3.Row, quantity: float, price: float, mid: float, fee: float,
              now: int) -> None:
        """Close the trade, or the part of it that was sold.  The rest stays open and is tried again."""
        share = min(1.0, quantity / trade["quantity"])
        if share < 1 - 1e-9:
            part = db.execute(
                "INSERT INTO trades (coin, opened_ms, due_ms, quantity, entry_mid, entry, fees, funding, btc_dip, "
                "coin_dip, coin_needs, closed_ms) SELECT coin, opened_ms, due_ms, ?, entry_mid, entry, fees * ?, "
                "funding * ?, btc_dip, coin_dip, coin_needs, ? FROM trades WHERE id = ?",
                (quantity, share, share, now, trade["id"])).lastrowid
            db.execute("UPDATE trades SET quantity = ?, fees = fees * ?, funding = funding * ? WHERE id = ?",
                       (round(trade["quantity"] - quantity, 8), 1 - share, 1 - share, trade["id"]))
        else:
            part = trade["id"]
        gross = quantity * (price - trade["entry"])
        db.execute("UPDATE account SET cash = cash + ?", (gross - fee,))
        db.execute("UPDATE trades SET closed_ms = ?, exit_mid = ?, exit = ?, fees = fees + ?, "
                   "net = ? - fees - ? - funding WHERE id = ?", (now, mid, price, fee, gross, fee, part))
        logger.info("Crash buyer: sold %s%s at %g, %+.1f%% before fees (%s)", "part of " if share < 1 - 1e-9 else "",
                    trade["coin"], price, 100 * (price / trade["entry"] - 1), self.money)

    @staticmethod
    def _open(db: sqlite3.Connection) -> List[sqlite3.Row]:
        return db.execute("SELECT * FROM trades WHERE closed_ms IS NULL ORDER BY id").fetchall()

    def _equity(self, db: sqlite3.Connection, prices: Dict[str, float]) -> float:
        cash = db.execute("SELECT cash FROM account").fetchone()["cash"]
        return cash + sum(t["quantity"] * (prices.get(t["coin"], t["entry"]) - t["entry"]) for t in self._open(db))

    def _buy_dips(self, db: sqlite3.Connection, now: int, prices: Dict[str, float], btc_dip: float) -> None:
        account = db.execute("SELECT * FROM account").fetchone()
        held = {t["coin"] for t in self._open(db)}
        if account["stopped_ms"]:
            return
        for coin in self.coins:
            dip, needs = self._dip(coin), -self.rule.coin_moves * self.moves[coin]
            if coin in held or not dip <= needs:
                continue
            dollars = self._equity(db, prices) * self.rule.fraction * account["size"]
            if len(held) >= self.rule.coins or dollars < MIN_ORDER:
                return
            if self._buy(db, coin, dollars, now, prices, (btc_dip, dip, needs)):
                held.add(coin)

    def _book(self, coin: str) -> Tuple[list, list]:
        """(bids, asks), best first; empty when the exchange does not answer."""
        levels = (self.feed.get_l2_book(coin) or {}).get("levels") or [[], []]
        return levels[0], levels[1]

    def _end_hour(self, db: sqlite3.Connection, now: int, prices: Dict[str, float]) -> None:
        """Pay hourly funding, save the account's value and apply the loss limits."""
        hour = now // HOUR_MS
        account, trades = db.execute("SELECT * FROM account").fetchone(), self._open(db)
        contexts = self._contexts() if trades else {}
        if any(t["coin"] not in contexts for t in trades):
            return   # Funding is unknown: try the whole step again next minute.
        with db:
            for trade in trades:
                hours = hour - max(account["funded_hour"], trade["opened_ms"] // HOUR_MS)
                context = contexts[trade["coin"]]
                paid = trade["quantity"] * context["oracle_price"] * float(context["funding"]) * hours
                db.execute("UPDATE trades SET funding = funding + ? WHERE id = ?", (paid, trade["id"]))
                db.execute("UPDATE account SET cash = cash - ?", (paid,))
            value = self._equity(db, prices)
            db.execute("INSERT OR REPLACE INTO equity VALUES (?, ?, ?)", (hour, value, len(trades)))
            db.execute("UPDATE account SET funded_hour = ?", (hour,))
            result = value / account["start"] - 1
            if result <= -HALVE_AT:
                db.execute("UPDATE account SET size = 0.5")
            elif result >= -HALVE_AT / 2:
                db.execute("UPDATE account SET size = 1")
            if result <= -STOP_AT and not account["stopped_ms"]:
                db.execute("UPDATE account SET stopped_ms = ?", (now,))
                logger.critical("Crash buyer: down %.0f%% from the start. Selling everything and stopping.", -100 * result)

    # ── For the email alarm ───────────────────────────────────────

    def _report(self, now: int) -> Tuple[str, str]:
        """(What keeps it from buying the next crash or from selling in time, or ""; what it holds)."""
        with closing(self._connect()) as db:
            account, trades = db.execute("SELECT * FROM account").fetchone(), self._open(db)
        late, trouble = overdue(account, trades, now), ""
        if now > self._checked_ms + SLOW_MS:
            trouble = "no price check has worked"
        elif late:
            trouble = f"it could not sell in time: {', '.join(late)}"
        elif account["stopped_ms"]:
            trouble = "it has stopped for good, by the loss limit or the close command"
        elif account["btc_dip"] is None or account["btc_needs"] is None:
            trouble = "it has too little price history to see a crash"
        elif self._ranked_day < now // DAY_MS - 1:
            trouble = "it gets no new price history, so its list of coins is out of date"
        elif account["value"] * self.rule.fraction * account["size"] < MIN_ORDER:
            trouble = f"the account is too small for the exchange's smallest order, ${MIN_ORDER:.0f}"
        return trouble, ", ".join(t["coin"] for t in trades) or "nothing"


def crash_days(trades: Sequence[Any]) -> int:
    """How many crashes these trades were in.  Those less than a day apart count as one, also across midnight."""
    days, began = 0, 0
    for opened in sorted(t["opened_ms"] for t in trades):
        if not days or opened >= began + DAY_MS:
            days, began = days + 1, opened
    return days


def overdue(account: Any, trades: Sequence[Any], now: int) -> List[str]:
    """Coins that should have been sold some minutes ago."""
    return [t["coin"] for t in trades if not t["closed_ms"]
            and now > min(t["due_ms"], account["stopped_ms"] or t["due_ms"]) + SLOW_MS]


def status(path: Path) -> Dict[str, Any]:
    """What the account has done so far, read from its file."""
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        account = dict(db.execute("SELECT * FROM account").fetchone())
        trades = [dict(t) for t in db.execute("SELECT * FROM trades ORDER BY id")]
        values = [row["value"] for row in db.execute("SELECT value FROM equity ORDER BY hour")]
        sends_orders = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'orders'").fetchone()
        orders = dict(db.execute("SELECT state, COUNT(*) FROM orders GROUP BY state").fetchall()) if sends_orders else None
        waiting = sends_orders and db.execute("SELECT MIN(at_ms) FROM orders WHERE state = 'sent'").fetchone()[0]
        refused = sends_orders and db.execute("SELECT coin, note, at_ms FROM orders WHERE state = 'refused' ORDER BY rowid DESC").fetchone()
    closed = [t for t in trades if t["closed_ms"]]
    costs = [t["entry"] / t["entry_mid"] - 1 for t in trades] + [1 - t["exit"] / t["exit_mid"] for t in closed]
    return {
        **account, "orders": orders, "refused": refused and dict(refused), "waiting_ms": waiting, "trades": trades,
        "open": len(trades) - len(closed), "closed": len(closed),
        "lowest": min(account["start"], account["value"], *values),
        "won": sum(t["net"] > 0 for t in closed),
        "average": sum(t["net"] / (t["quantity"] * t["entry"]) for t in closed) / len(closed) if closed else None,
        "book_cost": sum(costs) / len(costs) if costs else None,
        "crash_days": crash_days(trades),
    }
