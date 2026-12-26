"""The crash buyer with orders on an exchange instead of simulated fills: with play money on Hyperliquid's test
network (testnet.py), or with real money behind a lock (real_money.py).

It watches the real market and uses the rule, sizes and bookkeeping of crash_buyer.py.  What differs is
that buying and selling can go wrong halfway:

* an order is saved before it is sent, in the same file as the trades, so a restart forgets nothing;
* an order without a clear answer is looked up until its fate is known.  It is never sent again, and
  counts as never arrived only when the exchange, by its own clock, can no longer accept it;
* quantities, prices and fees come from the exchange's list of fills, and are saved together with the
  trade they open or close;
* once an hour the positions are compared with the exchange's;
* it never holds more than the money in the account can carry, as its owner may have taken some out.
"""
from __future__ import annotations

import logging
import math
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.backtest.simulator import DAY_MS, HOUR_MS
from src.data import hyperliquid_client
from src.signals import crash_dips
from src.trading.crash_buyer import MINUTE_MS, SLOW_MS, CrashBuyer
from src.trading.hyperliquid_account import VALID_MS, HyperliquidAccount, Lost, Refused, total

logger = logging.getLogger(__name__)

BUY_ROOM = 0.01        # Pay at most this much above the best offer, or buy less
SELL_ROOM = 0.03       # Accept at most this much below the best bid; the rest is tried again
GRACE_MS = 60_000      # After an order's expiry and this wait, what the exchange says about it is final
CARRY = 1.5            # Hold at most this many times the money in the account: prices must then fall by another 60%
                       # before the exchange closes anything.  With all its money there, it holds half of it at most
_ORDERS = """
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY, coin TEXT NOT NULL, buy INTEGER NOT NULL, trade INTEGER, quantity REAL NOT NULL,
    price_limit REAL NOT NULL, mid REAL NOT NULL, at_ms INTEGER NOT NULL, sent_ms INTEGER NOT NULL,
    btc_dip REAL, coin_dip REAL, coin_needs REAL,
    state TEXT NOT NULL CHECK (state IN ('sent', 'done', 'refused')),
    oid INTEGER, filled REAL NOT NULL DEFAULT 0, price REAL, fee REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS outside_sales (tid INTEGER PRIMARY KEY);   -- Already in the books
"""


class OrderBuyer(CrashBuyer):
    def __init__(self, path: Path, venue: HyperliquidAccount, balance: float = 1_000.0,
                 rule: crash_dips.Rule = crash_dips.Rule(), feed: Any = hyperliquid_client):
        super().__init__(path, balance, rule, feed)
        self.venue, self.money = venue, venue.money
        self._mids: Dict[str, float] = {}
        self._heard_ms = self._checked_ms         # When the exchange last answered
        self._look_ms, self._unfit = 0, ""        # When to look at the account and its key again, and what was wrong
        self._backing = 0, 0.0                    # The money in the account, and in which check that was
        with closing(self._connect()) as db, db:
            db.executescript(_ORDERS)

    def _rank(self, day: int) -> None:
        super()._rank(day)
        try:
            missing = [coin for coin in self.coins if coin not in self.venue.markets()]
        except Lost:
            return
        logger.info("Crash buyer: coins that %s does not have: %s", self.venue.name, ", ".join(missing) or "none")

    # ── What the paper account gets from the real market comes from the account's own exchange here ──

    def _contexts(self) -> Dict[str, Dict[str, Any]]:
        try:
            return self.venue.get_asset_contexts()
        except Lost:
            return {}

    def _book(self, coin: str) -> Tuple[list, list]:
        try:
            bids, asks = self.venue.get_l2_book(coin)["levels"]
            return bids, asks
        except (Lost, KeyError, TypeError, ValueError):
            return [], []

    def _settle(self, db: sqlite3.Connection, now: int, prices: Dict[str, float]) -> Dict[str, float]:
        """Find out what became of every order without a clear answer; return the exchange's prices."""
        for order in db.execute("SELECT * FROM orders WHERE state = 'sent' ORDER BY sent_ms").fetchall():
            try:
                found = self.venue.find(order["id"])
                if found is None:
                    if self._final(order):
                        self._refused(db, order["id"], "never arrived")
                elif found[2]:
                    self._filled(db, order["id"], found[0], found[2])
                elif found[1] != "open":
                    self._refused(db, order["id"], found[1])
            except Lost as exc:
                logger.warning("Crash buyer: still unknown what became of an order in %s: %s", order["coin"], exc)
        try:
            self._mids = self.venue.get_all_mids()
            self._heard_ms = now
        except Lost as exc:
            logger.warning("Crash buyer: no fresh prices: %s", exc)
        return self._mids

    def _final(self, order: sqlite3.Row) -> bool:
        return self.venue.clock() > order["sent_ms"] + VALID_MS + GRACE_MS

    # ── Orders ────────────────────────────────────────────────────

    def _buy(self, db: sqlite3.Connection, coin: str, dollars: float, now: int, prices: Dict[str, float],
             dips: Tuple[float, float, float]) -> bool:
        if db.execute("SELECT 1 FROM orders WHERE coin = ? AND state = 'sent'", (coin,)).fetchone():
            return True   # Its fate is unknown, so it may be held already.
        try:
            if why := self.venue.locked():
                logger.warning("Crash buyer: not buying %s. Locked: %s", coin, why)
                return False
            tradable = coin in self.venue.markets()
            if tradable and not self._can_carry(db, dollars, now, prices):
                logger.warning("Crash buyer: not buying %s, there is too little money in the account", coin)
                return False
        except Lost:
            return False
        asks = self._book(coin)[1] if tradable and coin in prices else []
        if not asks:
            return False
        best = float(asks[0]["px"])
        quantity = self.venue.lots(coin, dollars / best)
        return self._send(db, coin, quantity, best * (1 + BUY_ROOM), prices[coin], now, dips=dips)

    def _can_carry(self, db: sqlite3.Connection, dollars: float, now: int, prices: Dict[str, float]) -> bool:
        if self._backing[0] != now:
            self._backing = now, self.venue.dollars()
        held = sum(t["quantity"] * prices.get(t["coin"], t["entry"]) for t in self._open(db))
        unknown = db.execute("SELECT TOTAL(quantity * price_limit) FROM orders WHERE buy AND state = 'sent'").fetchone()[0]
        return held + unknown + dollars <= CARRY * self._backing[1]

    def _sell(self, db: sqlite3.Connection, trade: sqlite3.Row, now: int, prices: Dict[str, float]) -> None:
        coin = trade["coin"]
        if db.execute("SELECT 1 FROM orders WHERE coin = ? AND state = 'sent'", (coin,)).fetchone():
            return   # Wait for the answer to the last one.
        bids = self._book(coin)[0]
        if not bids:
            logger.warning("Crash buyer: cannot sell %s yet, nobody is bidding; trying again next minute", coin)
            return
        best = float(bids[0]["px"])
        if not self._send(db, coin, trade["quantity"], best * (1 - SELL_ROOM), prices.get(coin, best), now, trade["id"]):
            self._compare(db, now, prices)   # Perhaps it is gone already

    def _send(self, db: sqlite3.Connection, coin: str, quantity: float, limit: float, mid: float, now: int,
              trade: Optional[int] = None, dips: Tuple = (None, None, None)) -> bool:
        """Save an order, send it once and book the result.  False means that surely nothing was traded."""
        try:
            sent = self.venue.clock()
        except Lost as exc:
            logger.warning("Crash buyer: cannot order %s now: %s", coin, exc)
            return False
        order_id = "0x" + secrets.token_hex(16)
        with db:
            db.execute("INSERT INTO orders (id, coin, buy, trade, quantity, price_limit, mid, at_ms, sent_ms, "
                       "btc_dip, coin_dip, coin_needs, state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'sent')",
                       (order_id, coin, trade is None, trade, quantity, limit, mid, now, sent, *dips))
        try:
            self._filled(db, order_id, *self.venue.place(order_id, coin, trade is None, quantity, limit, sent))
        except Refused as exc:
            self._refused(db, order_id, str(exc))
            return False
        except Lost as exc:
            logger.warning("Crash buyer: no clear answer to an order in %s (%s); looking it up next minute", coin, exc)
        return True

    def _filled(self, db: sqlite3.Connection, order_id: str, oid: int, reported: float) -> None:
        """Save what an order traded, and the trade it opens or closes, in one step."""
        order = db.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        fills = [f for f in self.venue.fills(order["sent_ms"] - MINUTE_MS) if f["oid"] == oid]
        quantity, price, fee = total(fills)
        # The list can lag behind, so it must add up.  One exception: when a sell asks for more than is held, the
        # exchange sells all there is and still reports what was asked for.
        everything = max((float(f["startPosition"]) for f in fills), default=math.inf)
        if not math.isclose(quantity, reported, rel_tol=1e-9) and (
                order["buy"] or not math.isclose(quantity, everything, rel_tol=1e-9)):
            raise Lost(f"{reported:g} is said to be traded, but the list of fills has {quantity:g} so far")
        with db:
            db.execute("UPDATE orders SET state = 'done', oid = ?, filled = ?, price = ?, fee = ? WHERE id = ?",
                       (oid, quantity, price, fee, order_id))
            if order["buy"]:
                trade_id = self._bought(db, order["coin"], quantity, price, order["mid"], fee, order["at_ms"],
                                        (order["btc_dip"], order["coin_dip"], order["coin_needs"]))
                db.execute("UPDATE orders SET trade = ? WHERE id = ?", (trade_id, order_id))
            else:
                trade = db.execute("SELECT * FROM trades WHERE id = ?", (order["trade"],)).fetchone()
                self._sold(db, trade, quantity, price, order["mid"], fee, order["at_ms"])

    @staticmethod
    def _refused(db: sqlite3.Connection, order_id: str, reason: str) -> None:
        with db:
            db.execute("UPDATE orders SET state = 'refused', note = ? WHERE id = ?", (reason, order_id))
            coin = db.execute("SELECT coin FROM orders WHERE id = ?", (order_id,)).fetchone()["coin"]
        logger.warning("Crash buyer: an order in %s traded nothing: %s", coin, reason)

    # ── Comparing with the exchange ───────────────────────────────

    def _end_hour(self, db: sqlite3.Connection, now: int, prices: Dict[str, float]) -> None:
        if prices:   # Without them the account's value is unknown: try again next minute.
            super()._end_hour(db, now, prices)
            self._compare(db, now, prices)

    def _report(self, now: int) -> Tuple[str, str]:
        trouble, held = super()._report(now)
        if now > self._heard_ms + SLOW_MS:
            return trouble or f"{self.venue.name} does not answer", held
        if now >= self._look_ms:   # Not every minute, as the exchange allows only so many of these questions
            try:
                self.venue.check_key()   # A key stops working after half a year at most
                self._unfit = self.venue.trouble(self._most() / CARRY)
            except Lost:
                pass
            except ValueError as exc:
                logger.warning("Crash buyer: it cannot trade: %s", exc)
                self._unfit = "the key of its API wallet no longer works"
            self._look_ms = now + (5 * MINUTE_MS if self._unfit else HOUR_MS)
        return trouble or self._unfit, held

    def _most(self) -> float:
        """The most it may hold at once, in dollars."""
        with closing(self._connect()) as db:
            account = db.execute("SELECT * FROM account").fetchone()
        return account["value"] * account["size"] * self.rule.fraction * self.rule.coins

    def _compare(self, db: sqlite3.Connection, now: int, prices: Dict[str, float]) -> None:
        """Close in the books what was sold outside the bot, by hand or by the exchange."""
        if db.execute("SELECT 1 FROM orders WHERE state = 'sent'").fetchone():
            return
        try:
            held = self.venue.positions()
            for trade in self._open(db):
                coin, quantity, there = trade["coin"], trade["quantity"], held.pop(trade["coin"], 0.0)
                left = min(max(there, 0.0), quantity)   # Of this trade.  Anything else there is not the bot's.
                if abs(there - left) > quantity * 1e-6:
                    held[coin] = round(there - left, 8)
                gone = round(quantity - left, 8)
                if gone > quantity * 1e-6:
                    self._gone(db, trade, gone, now, prices)
        except Lost as exc:
            logger.warning("Crash buyer: could not compare with the exchange: %s", exc)
            return
        for coin, quantity in held.items():
            logger.warning("Crash buyer: the account also has %g %s that is not the bot's; leaving it alone", quantity, coin)

    def _gone(self, db: sqlite3.Connection, trade: sqlite3.Row, gone: float, now: int, prices: Dict[str, float]) -> None:
        """Book the sales that explain it.  Without any, one wrong answer must not make the bot forget a position."""
        coin = trade["coin"]
        bought = db.execute("SELECT sent_ms FROM orders WHERE trade = ? AND buy", (trade["id"],)).fetchone()["sent_ms"]
        known = {row[0] for row in db.execute("SELECT oid FROM orders WHERE oid IS NOT NULL")}
        booked = {row[0] for row in db.execute("SELECT tid FROM outside_sales")}
        sales = [f for f in self.venue.fills(bought) if f["coin"] == coin and f["side"] == "A"
                 and f["oid"] not in known and f["tid"] not in booked]
        sold, price, fee = total(sales)
        if sold < gone * (1 - 1e-6):
            # "Reduce only order would increase position": the exchange refused to sell it, as there is none.
            refused = db.execute("SELECT * FROM orders WHERE trade = ? AND note LIKE '%reduce%only%' ORDER BY sent_ms",
                                 (trade["id"],)).fetchone()
            if not (refused and self._final(refused)):
                logger.warning("Crash buyer: the exchange shows %g %s less than the books, but no sale explains it; "
                               "changing nothing", gone, coin)
                return
            sold, price, fee = gone, prices.get(coin, trade["entry"]), 0.0
        logger.warning("Crash buyer: %g %s was sold outside the bot, at %g", gone, coin, price)
        with db:
            db.executemany("INSERT INTO outside_sales VALUES (?)", [(f["tid"],) for f in sales])
            self._sold(db, trade, gone, price, prices.get(coin, price), fee * gone / sold, now)


# ── Drill ─────────────────────────────────────────────────────────

class _MadeUpCrash:
    """Real coin names with an invented calm month and then a crash, so that a drill need not wait for one."""

    def __init__(self, coins: List[str]):
        self.coins, self.crashed = ["BTC", *(c for c in coins if c != "BTC")], False

    def get_all_mids(self) -> Dict[str, float]:
        return {c: (90.0 if c == "BTC" else 70.0) if self.crashed else 100.0 for c in self.coins}

    def get_asset_contexts(self) -> Dict[str, Dict[str, float]]:
        return {c: {"day_volume": 1.0} for c in self.coins}

    def get_candles(self, coin: str, interval: str, start_time: int, end_time: Optional[int] = None) -> List[Dict]:
        step = HOUR_MS if interval == "1h" else MINUTE_MS
        return [{"t": t, "c": 100.0 + (t // step % 2 if interval == "1h" else 0), "v": 1.0}
                for t in range(start_time - start_time % step, end_time or start_time + HOUR_MS, step)]


def drill(venue: HyperliquidAccount, path: Path, coins: int, wait: Callable[[float], None], say: Callable[[str], None] = print,
          dollars: float = 25.0) -> bool:
    """Fake a crash: buy each coin for ``dollars``, restart, sell, and compare every step with the exchange.

    Takes about a minute.
    """
    checks: List[Tuple[str, bool]] = []

    def check(what: str, passed: bool) -> None:
        checks.append((what, passed))
        say(f"  {'ok  ' if passed else 'FAIL'}  {what}")

    def ask(question: Callable, *about: Any) -> Any:
        """One missed answer must not end the drill halfway, with coins still held."""
        for _ in range(9):
            try:
                return question(*about)
            except Lost:
                wait(5)
        return question(*about)

    if ask(venue.positions):
        raise ValueError("the account already holds something; close it first, so that the drill can be checked")
    began, busiest, tradable = ask(venue.clock), ask(venue.get_asset_contexts), ask(venue.markets)
    names = ["BTC", *(c for c in sorted(busiest, key=lambda c: -busiest[c]["day_volume"])
                      if c in tradable and c not in {"BTC", *crash_dips.NOT_CRYPTO})][:coins]
    feed = _MadeUpCrash(names)
    rule = crash_dips.Rule(hold_ms=60 * MINUTE_MS)
    clock = (began // DAY_MS * DAY_MS) + 12 * HOUR_MS          # A made-up clock too, away from the change of day

    def start() -> OrderBuyer:
        return OrderBuyer(path, venue, dollars / rule.fraction, rule, feed)

    def minutes(buyer: OrderBuyer, count: int, until: Optional[Callable[[], bool]] = None) -> None:
        """Let made-up minutes pass, with a real pause while something is not done yet."""
        nonlocal clock
        for _ in range(count):
            for second in range(2 * coins + 5):
                buyer.tick(clock + second)
            clock += MINUTE_MS
            if until and until():
                return
            if until:
                wait(2 if settled() else 10)

    def rows(query: str) -> List[sqlite3.Row]:
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(query).fetchall()

    def books() -> Dict[str, float]:
        return {t["coin"]: t["quantity"] for t in rows("SELECT coin, quantity FROM trades WHERE closed_ms IS NULL")}

    def settled() -> bool:
        return not rows("SELECT 1 FROM orders WHERE state = 'sent'")

    def crash(buyer: OrderBuyer, count: int, until: Optional[Callable[[], bool]] = None) -> None:
        """Let it crash for a while, and then wait until every order's fate is known."""
        feed.crashed = True
        minutes(buyer, count, until)
        feed.crashed = False
        minutes(buyer, 12, settled)

    say(f"Pretending a crash in {', '.join(names)}")
    buyer = start()
    minutes(buyer, 3)
    crash(buyer, 5, lambda: settled() and len(books()) == len(names))
    bought = books()
    for t in rows("SELECT * FROM trades ORDER BY id"):
        say(f"        bought {t['quantity']:g} {t['coin']} at {t['entry']:g}, ${t['quantity'] * t['entry']:.2f}, fee ${t['fees']:.4f}")
    check(f"bought {len(bought)} of {len(names)} coins", len(bought) >= min(2, len(names)))
    check("the exchange holds exactly what the books say", ask(venue.positions) == bought)

    buyer = start()
    minutes(buyer, 2)
    crash(buyer, 2)
    check("after a restart, in the same crash, nothing was bought twice",
          all(books().get(coin) == quantity for coin, quantity in bought.items()) and ask(venue.positions) == books())

    clock = max([clock, *(t["due_ms"] for t in rows("SELECT due_ms FROM trades"))])   # Skip ahead to the time to sell
    minutes(buyer, 60, lambda: settled() and not books())
    for t in rows("SELECT * FROM trades WHERE closed_ms IS NOT NULL ORDER BY id"):
        say(f"        sold   {t['quantity']:g} {t['coin']} at {t['exit']:g}, result ${t['net'] + t['funding']:+.4f}")
    left = ask(venue.positions)
    check("everything was sold again", not books() and not left)

    paid = sum((-1 if f["side"] == "B" else 1) * float(f["sz"]) * float(f["px"]) - float(f["fee"])
               for f in ask(venue.fills, began))
    booked = sum(t["net"] + t["funding"] for t in rows("SELECT * FROM trades WHERE closed_ms IS NOT NULL"))
    check(f"the result in the books (${booked:+.4f}) is the exchange's (${paid:+.4f})", abs(paid - booked) < 1e-6)
    refused = rows("SELECT coin, note FROM orders WHERE state = 'refused'")
    for order in refused:
        say(f"        traded nothing: {order['coin']}, {order['note']}")
    passed = all(ok for _, ok in checks)
    if left:
        say(f"  Still held on {venue.name}: {left}. Close it there by hand before the next drill.")
    say(f"DRILL {'PASSED' if passed else 'FAILED'}: {len(rows('SELECT 1 FROM orders'))} orders, {len(refused)} traded nothing, "
        f"cost ${-paid:.2f} of {venue.money}")
    return passed
