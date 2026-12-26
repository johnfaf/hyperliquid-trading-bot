"""Practice account that earns Polymarket's daily rewards for resting offers.  The main bot runs it.

Order books, trades and reward pools are real and public; the money is not.  There is no account, no key and
no code here that could send an order.  The rule is in ``src/signals/polymarket_offers.py`` and the evidence,
with what practice can and cannot show, in ``docs/polymarket-rewards.md``.

Once a minute it looks at the books of its questions, works out from the trades since the last look which of
its offers would have been taken, adds the reward of that minute, and moves its offers.  Every half hour it
picks questions again.  The account is a SQLite file of its own, so a restart carries on where it stopped.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import config
from src.core import clock_provider
from src.data.polymarket_public import BOOKS_PER_CALL, DETAILS_PER_CALL, Book, PolymarketPublic, Question
from src.signals import polymarket_offers as offers

logger = logging.getLogger(__name__)

MINUTE_MS, HOUR_MS, DAY_MS = 60_000, 3_600_000, 86_400_000
GAP_MS = 3 * MINUTE_MS            # Without a look for this long, the exchange would have cancelled our offers
CHOOSE_EVERY_MS = 30 * MINUTE_MS
RETRY_MS = 5 * MINUTE_MS          # After choosing failed
CHOICE_LASTS_MS = 2 * HOUR_MS     # Offers are pulled when no newer choice worked for this long
KNOWN_FOR_MS = 6 * HOUR_MS        # Price history and topics are asked for again after this
MEASURED = 300                    # Most questions whose price history is asked for
PATIENCE_MS = 8 * HOUR_MS         # Shares that we got are offered near the best price for this long, then sold at once
REST_MS = DAY_MS                  # After a hit the question is left alone for a day: hits come in clusters
PAYOUT = 1.0                      # Polymarket pays nothing for a day that earned less than this
KEPT_FREE = 0.05                  # Part of the money that is not offered, because prices move between looks
HALVE_AT = 0.15                   # Down this much from the start: half the offers, until half of it is won back
STOP_AT = 0.30                    # Down this much from the start: sell everything and stop for good
THINK_S = 2.5                     # Longest that one call spends on choosing, so that the next look is on time
_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1), started_ms INTEGER NOT NULL, start REAL NOT NULL, cash REAL NOT NULL,
    value REAL NOT NULL, size REAL NOT NULL DEFAULT 1, seen_ms INTEGER NOT NULL DEFAULT 0,
    swept_ms INTEGER NOT NULL DEFAULT 0, chosen_ms INTEGER NOT NULL DEFAULT 0, stopped_ms INTEGER
);
CREATE TABLE IF NOT EXISTS questions (
    condition TEXT PRIMARY KEY, text TEXT NOT NULL, page TEXT NOT NULL, token TEXT NOT NULL, pool REAL NOT NULL,
    reach REAL NOT NULL, smallest REAL NOT NULL, rivals REAL NOT NULL, fee REAL NOT NULL, distance REAL NOT NULL,
    topics TEXT NOT NULL, shares REAL NOT NULL, pays REAL NOT NULL, gains REAL NOT NULL,
    earned REAL NOT NULL DEFAULT 0, rest_ms INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS offers (
    condition TEXT NOT NULL, bid INTEGER NOT NULL, price REAL NOT NULL, shares REAL NOT NULL, ahead REAL NOT NULL,
    placed_ms INTEGER NOT NULL, ended_ms INTEGER
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, condition TEXT NOT NULL, opened_ms INTEGER NOT NULL, shares REAL NOT NULL,
    entry REAL NOT NULL, held REAL NOT NULL, price REAL NOT NULL, gross REAL NOT NULL DEFAULT 0,
    fees REAL NOT NULL DEFAULT 0, closed_ms INTEGER
);
CREATE TABLE IF NOT EXISTS days (day INTEGER PRIMARY KEY, earned REAL NOT NULL, minutes REAL NOT NULL, paid REAL);
CREATE TABLE IF NOT EXISTS equity (hour INTEGER PRIMARY KEY, value REAL NOT NULL, offered REAL NOT NULL);
"""


class Known(NamedTuple):
    """What changes slowly about a question."""
    low: float
    high: float
    fee: float
    topics: Tuple[str, ...]
    usable: bool
    at_ms: int


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".polymarket_rewards.sqlite3")


class PolymarketRewards:
    def __init__(self, path: Path, balance: float = 2_000.0, rule: offers.Rule = offers.Rule(), feed: Any = None):
        self.path, self.rule, self.feed = Path(path), rule, feed or PolymarketPublic()
        self._minute = -1
        self._next_choice = 0
        self._choosing: Optional[Iterator[None]] = None
        self._known: Dict[str, Known] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO account (id, started_ms, start, cash, value) VALUES (1, ?, ?, ?, ?)",
                       (clock_provider.unix_ms(), balance, balance, balance))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def tick(self, now: Optional[int] = None) -> None:
        """Called every few seconds: look on the first call of each minute, choose questions on the others."""
        now = clock_provider.unix_ms() if now is None else now
        if now // MINUTE_MS != self._minute:
            self._look(now)
            self._minute = now // MINUTE_MS
        else:
            self._think(now)

    # ── Once a minute ─────────────────────────────────────────────

    def _look(self, now: int) -> None:
        with closing(self._connect()) as db:
            account = db.execute("SELECT * FROM account").fetchone()
            rows = db.execute("SELECT * FROM questions WHERE shares > 0 OR condition IN (SELECT condition FROM offers) "
                              "OR condition IN (SELECT condition FROM trades WHERE closed_ms IS NULL)").fetchall()
            questions = {row["condition"]: row for row in rows}
            offered = [row[0] for row in db.execute("SELECT DISTINCT condition FROM offers")]
            held = [row[0] for row in db.execute("SELECT condition FROM trades WHERE closed_ms IS NULL")]
            found = self.feed.books([row["token"] for row in rows]) if rows else {}
            books = {c: found[row["token"]] for c, row in questions.items()
                     if row["token"] in found and found[row["token"]].bids and found[row["token"]].asks}
            pause = now - account["seen_ms"] > GAP_MS
            fills = self.feed.trades(offered, account["swept_ms"] / 1000, 1000 if pause else 100) if offered else {}
            gone = [c for c in held if c not in books]
            settled = self.feed.settled(gone) if gone else {}
            with db:   # Claim this minute, so that two running copies cannot both act on it.
                if not db.execute("UPDATE account SET seen_ms = ? WHERE seen_ms < ?",
                                  (now, now // MINUTE_MS * MINUTE_MS)).rowcount:
                    return
                self._sweep(db, account, fills, now)
                self._crossed(db, books, now)
                self._earn(db, account["seen_ms"], questions, books, now)
                self._get_rid(db, questions, books, settled, now)
                self._place(db, questions, books, now)
                self._value(db, books, now)

    def _sweep(self, db: sqlite3.Connection, account: sqlite3.Row, fills: Dict[str, List[offers.Trade]], now: int) -> None:
        """Find out from other people's trades which of our offers would have been taken.

        New trades take up to half a minute to be published, so every look judges the minute before the last
        look, against the offers of that time.  A hit pulls all offers in the question, also the newer ones:
        a real bot would have known at once.
        """
        swept, last = account["swept_ms"], account["seen_ms"]
        windows = [(swept, last)]
        if now - last > GAP_MS:
            windows.append((last, last + MINUTE_MS))   # The offers stood for a while after the last look.
        for start, end in windows:
            standing: Dict[str, Dict[bool, sqlite3.Row]] = {}
            for row in db.execute("SELECT rowid, * FROM offers WHERE placed_ms <= ? AND (ended_ms IS NULL OR ended_ms >= ?)",
                                  (start, end)):
                standing.setdefault(row["condition"], {})[bool(row["bid"])] = row
            for condition, sides in standing.items():
                state = {bid: [row["price"], row["shares"], row["ahead"]] for bid, row in sides.items()}
                hits = offers.taken(state, [f for f in fills.get(condition, []) if start < f[0] * 1000 <= end])
                for bid, (shares, when) in sorted(hits.items(), key=lambda hit: hit[1][1]):
                    self._hit(db, condition, bid, shares, sides[bid]["price"], int(when * 1000))
                if not hits:
                    for bid, row in sides.items():
                        db.execute("UPDATE offers SET ahead = ? WHERE rowid = ?", (state[bid][2], row["rowid"]))
        if len(windows) > 1:
            db.execute("DELETE FROM offers")
        db.execute("DELETE FROM offers WHERE ended_ms IS NOT NULL")
        db.execute("UPDATE account SET swept_ms = ?", (last if len(windows) == 1 else now,))

    def _crossed(self, db: sqlite3.Connection, books: Dict[str, Book], now: int) -> None:
        """Somebody now offers to trade at our price or better: with a real offer of ours, that trade had happened."""
        for row in db.execute("SELECT * FROM offers").fetchall():
            book = books.get(row["condition"])
            if book is None:
                continue
            against = [size for price, size in (book.asks if row["bid"] else book.bids)
                       if (price <= row["price"] + offers.SAME if row["bid"] else price >= row["price"] - offers.SAME)]
            if against:
                self._hit(db, row["condition"], bool(row["bid"]), min(row["shares"], sum(against)), row["price"], now)

    def _hit(self, db: sqlite3.Connection, condition: str, bid: bool, shares: float, price: float, at_ms: int) -> None:
        self._trade(db, condition, shares if bid else -shares, price, 0.0, at_ms)
        db.execute("DELETE FROM offers WHERE condition = ?", (condition,))

    def _trade(self, db: sqlite3.Connection, condition: str, shares: float, price: float, fee: float, at_ms: int) -> None:
        """Book shares bought, or sold if negative.  Selling more than we hold is the same as buying "No"."""
        db.execute("UPDATE account SET cash = cash - ? - ?", (shares * price, fee))
        open_trade = db.execute("SELECT * FROM trades WHERE condition = ? AND closed_ms IS NULL", (condition,)).fetchone()
        if open_trade:   # Never more of the same: a hit pulls the other offers
            back = max(shares, -open_trade["held"]) if open_trade["held"] > 0 else min(shares, -open_trade["held"])
            left = open_trade["held"] + back
            db.execute("UPDATE trades SET held = ?, gross = gross + ?, fees = fees + ?, closed_ms = ? WHERE id = ?",
                       (left, back * (open_trade["entry"] - price), fee, None if abs(left) > offers.SAME else at_ms,
                        open_trade["id"]))
            logger.info("Reward offers: got rid of %g shares at %.3f, after %.3f (practice money)", abs(back), price, open_trade["entry"])
            shares -= back
        if abs(shares) > offers.SAME:
            db.execute("INSERT INTO trades (condition, opened_ms, shares, entry, held, price) VALUES (?, ?, ?, ?, ?, ?)",
                       (condition, at_ms, shares, price, shares, price))
            db.execute("UPDATE questions SET rest_ms = ? WHERE condition = ?", (at_ms + REST_MS, condition))
            logger.info("Reward offers: our offer to %s %g shares at %.3f was taken (practice money)",
                        "buy" if shares > 0 else "sell", abs(shares), price)

    def _earn(self, db: sqlite3.Connection, last: int, questions: Dict[str, sqlite3.Row], books: Dict[str, Book],
              now: int) -> None:
        """Pay out finished days, then add what the offers standing since the last look earned."""
        for row in db.execute("SELECT * FROM days WHERE day < ? AND paid IS NULL", (now // DAY_MS,)).fetchall():
            paid = row["earned"] if row["earned"] >= PAYOUT else 0.0
            db.execute("UPDATE days SET paid = ? WHERE day = ?", (paid, row["day"]))
            db.execute("UPDATE account SET cash = cash + ?", (paid,))
            logger.info("Reward offers: a day's rewards of $%.2f were paid (practice money)", paid)
        db.execute("INSERT OR IGNORE INTO days VALUES (?, 0, 0, NULL)", (now // DAY_MS,))
        minutes, earned = (now - last) / MINUTE_MS, 0.0
        standing: Dict[str, Dict[bool, sqlite3.Row]] = {}    # Empty after a pause
        for row in db.execute("SELECT * FROM offers"):
            standing.setdefault(row["condition"], {})[bool(row["bid"])] = row
        for condition, sides in standing.items():
            question, book = questions[condition], books.get(condition)
            mid = book and offers.middle(book.bids, book.asks, question["smallest"])
            if not mid:
                continue
            ours = offers.pair(*(
                offers.points(sides[bid]["price"], sides[bid]["shares"], mid, question["reach"])
                if bid in sides and sides[bid]["shares"] >= question["smallest"] else 0.0 for bid in (True, False)), mid)
            others = max(question["rivals"], offers.rivals(book.bids, book.asks, mid, question["reach"], question["smallest"]))
            reward = question["pool"] * offers.share(ours, others, self.rule) * minutes / 1440
            db.execute("UPDATE questions SET earned = earned + ? WHERE condition = ?", (reward, condition))
            earned += reward
        db.execute("UPDATE days SET earned = earned + ?, minutes = minutes + ? WHERE day = ?",
                   (earned, minutes if standing else 0.0, now // DAY_MS))

    def _get_rid(self, db: sqlite3.Connection, questions: Dict[str, sqlite3.Row], books: Dict[str, Book],
                 settled: Dict[str, float], now: int) -> None:
        """Sell at whatever the book pays what nobody bought from us in time, and close decided questions."""
        stopped = db.execute("SELECT stopped_ms FROM account").fetchone()[0]
        for trade in db.execute("SELECT * FROM trades WHERE closed_ms IS NULL").fetchall():
            condition, held = trade["condition"], trade["held"]
            if condition in settled:
                self._trade(db, condition, -held, settled[condition], 0.0, now)
            elif condition in books and (stopped or now >= trade["opened_ms"] + PATIENCE_MS):
                left, spent = abs(held), 0.0
                for price, size in books[condition].bids if held > 0 else books[condition].asks:
                    part = min(left, size)
                    left, spent = left - part, spent + part * price
                sold = abs(held) - left
                average = spent / sold
                self._trade(db, condition, -sold if held > 0 else sold, average,
                            questions[condition]["fee"] * average * (1 - average) * sold, now)
            else:
                continue
            db.execute("DELETE FROM offers WHERE condition = ?", (condition,))

    def _place(self, db: sqlite3.Connection, questions: Dict[str, sqlite3.Row], books: Dict[str, Book], now: int) -> None:
        """Put every offer where it should be now.  One that stays keeps its place in the queue."""
        account = db.execute("SELECT * FROM account").fetchone()
        held = {t["condition"]: t["held"] for t in db.execute("SELECT * FROM trades WHERE closed_ms IS NULL")}
        resting = {q["condition"] for q in db.execute("SELECT condition FROM questions WHERE rest_ms > ?", (now,))}
        choosing = not account["stopped_ms"] and now - account["chosen_ms"] <= CHOICE_LASTS_MS
        money = self._free(db)
        wanted: Dict[Tuple[str, bool], Tuple[float, float, float]] = {}
        for condition, question in sorted(questions.items(), key=lambda item: -item[1]["gains"]):
            book = books.get(condition)
            if book is None:
                continue
            if condition in held:
                long = held[condition] > 0
                price, ahead = offers.leave(*((book.asks, book.bids) if long else (book.bids, book.asks)), book.tick)
                wanted[condition, not long] = price, abs(held[condition]), ahead
            elif choosing and question["shares"] and condition not in resting:
                mid = offers.middle(book.bids, book.asks, question["smallest"])
                if mid is None or not self.rule.lowest <= mid <= 1 - self.rule.lowest:
                    continue
                spots = {bid: offers.place(book.bids if bid else book.asks, bid, mid, question["reach"], book.tick,
                                           question["distance"], self.rule.cushion) for bid in (True, False)}
                if not all(spots.values()):
                    continue
                cost = question["shares"] * (spots[True][0] + 1 - spots[False][0])
                if cost <= money:
                    money -= cost
                    for bid, (price, ahead) in spots.items():
                        wanted[condition, bid] = price, question["shares"], ahead
        for row in db.execute("SELECT rowid, * FROM offers").fetchall():
            want = wanted.get((row["condition"], bool(row["bid"])))
            if want and abs(want[0] - row["price"]) < offers.SAME and abs(want[1] - row["shares"]) < offers.SAME:
                # Those before us can only become fewer.
                db.execute("UPDATE offers SET ahead = ? WHERE rowid = ?", (min(row["ahead"], want[2]), row["rowid"]))
                del wanted[row["condition"], bool(row["bid"])]
            else:
                db.execute("UPDATE offers SET ended_ms = ? WHERE rowid = ?", (now, row["rowid"]))
        db.executemany("INSERT INTO offers VALUES (?, ?, ?, ?, ?, ?, NULL)",
                       [(condition, bid, *want, now) for (condition, bid), want in wanted.items()])

    @staticmethod
    def _free(db: sqlite3.Connection) -> float:
        """Money that backs nothing yet.  Shares of "No" that we hold are booked as Yes shares sold, which brought in
        cash, but they cost what is missing to one dollar each."""
        return db.execute("SELECT cash - (SELECT COALESCE(SUM(-held), 0) FROM trades WHERE closed_ms IS NULL AND held < 0) "
                          "FROM account").fetchone()[0]

    def _value(self, db: sqlite3.Connection, books: Dict[str, Book], now: int) -> None:
        """Value the account at what its shares would fetch now, and once an hour apply the loss limits."""
        for condition, book in books.items():
            db.execute("UPDATE trades SET price = CASE WHEN held > 0 THEN ? ELSE ? END WHERE condition = ? AND closed_ms IS NULL",
                       (book.bids[0][0], book.asks[0][0], condition))
        db.execute("UPDATE account SET value = cash + (SELECT COALESCE(SUM(held * price), 0) FROM trades WHERE closed_ms IS NULL)")
        value = db.execute("SELECT value FROM account").fetchone()[0]
        if not db.execute("INSERT OR IGNORE INTO equity VALUES (?, ?, ?)", (now // HOUR_MS, value, _offered(db))).rowcount:
            return
        account = db.execute("SELECT * FROM account").fetchone()
        result = value / account["start"] - 1
        if result <= -HALVE_AT:
            db.execute("UPDATE account SET size = 0.5")
        elif result >= -HALVE_AT / 2:
            db.execute("UPDATE account SET size = 1")
        if result <= -STOP_AT and not account["stopped_ms"]:
            db.execute("UPDATE account SET stopped_ms = ?", (now,))
            logger.critical("Reward offers: down %.0f%% from the start. Selling everything and stopping (practice money).",
                            -100 * result)

    # ── Every half hour, a few requests at a time ─────────────────

    def _think(self, now: int) -> None:
        if self._choosing is None:
            if now < self._next_choice:
                return
            self._choosing = self._choose(now)
        until = time.monotonic() + THINK_S
        try:
            next(self._choosing)
            while time.monotonic() < until:
                next(self._choosing)
        except StopIteration:
            self._choosing, self._next_choice = None, now + CHOOSE_EVERY_MS
        except Exception as exc:   # The account goes on with the last choice
            self._choosing, self._next_choice = None, now + RETRY_MS
            logger.warning("Reward offers: could not choose questions, trying again in %d minutes: %s: %s",
                           RETRY_MS // MINUTE_MS, type(exc).__name__, exc)

    def _choose(self, now: int) -> Iterator[None]:
        """Compare all paying questions and decide where to offer how much.  Yields after every request."""
        with closing(self._connect()) as db:
            if db.execute("SELECT stopped_ms FROM account").fetchone()[0]:
                return
        rule, found, cursor = self.rule, {}, ""
        while cursor is not None:
            page, cursor = self.feed.paying_questions(cursor)
            yield
            found.update((q.condition, q) for q in page if q.pool >= rule.pool and q.reach and q.smallest
                         and q.ends >= now / 1000 + rule.days_left * 86_400)
            if page and page[-1].pool < rule.pool:
                break
        hopeful: List[Tuple[float, Question, Book]] = []
        listed = list(found.values())
        for start in range(0, len(listed), BOOKS_PER_CALL):
            part = listed[start:start + BOOKS_PER_CALL]
            books = self.feed.books([q.token for q in part])
            yield
            for question in part:
                spot = self._spot(question, books.get(question.token))
                if spot and spot.gains(spot.smallest, rule) >= rule.gain * spot.smallest * spot.money:
                    hopeful.append((spot.gains(spot.smallest, rule) / spot.money / spot.smallest, question, books[question.token]))
        hopeful = sorted(hopeful, key=lambda item: -item[0])[:MEASURED]
        yield from self._learn([question for _, question, _ in hopeful], now)
        spots = [spot for _, question, book in hopeful if question.condition in self._known
                 and (spot := self._spot(question, book, self._known[question.condition]))]
        with closing(self._connect()) as db, db:
            account = db.execute("SELECT * FROM account").fetchone()
            busy = {row[0] for row in db.execute("SELECT condition FROM questions WHERE rest_ms > ? UNION "
                                                 "SELECT condition FROM trades WHERE closed_ms IS NULL", (now,))}
            spots = [spot for spot in spots if spot.condition not in busy]
            used: Counter[str] = Counter()     # Dollars at risk in shares that we still hold
            for row in db.execute("SELECT held, entry, topics FROM trades JOIN questions USING (condition) WHERE closed_ms IS NULL"):
                for topic in json.loads(row["topics"]):
                    used[topic] += abs(row["held"]) * (row["entry"] if row["held"] > 0 else 1 - row["entry"])
            shares = offers.share_out(spots, self._free(db) * (1 - KEPT_FREE) * account["size"], account["value"], rule, used)
            db.execute("UPDATE questions SET shares = 0, pays = 0, gains = 0")
            for spot in spots:
                if amount := shares.get(spot.condition):
                    q = found[spot.condition]
                    db.execute(
                        "INSERT INTO questions (condition, text, page, token, pool, reach, smallest, rivals, fee, distance, topics, "
                        "shares, pays, gains) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (condition) DO UPDATE "
                        "SET pool = excluded.pool, reach = excluded.reach, smallest = excluded.smallest, rivals = excluded.rivals, "
                        "fee = excluded.fee, distance = excluded.distance, topics = excluded.topics, shares = excluded.shares, "
                        "pays = excluded.pays, gains = excluded.gains",
                        (q.condition, q.text, q.page, q.token, q.pool, q.reach, q.smallest, q.rivals, self._known[q.condition].fee,
                         spot.distance, json.dumps(spot.topics), amount, spot.pays(amount, rule), spot.gains(amount, rule)))
            db.execute("UPDATE account SET chosen_ms = ?", (now,))
        logger.info("Reward offers: %d questions pay at least $%.0f a day; offering in %d of them (practice money)",
                    len(found), rule.pool, len(shares))

    def _spot(self, question: Question, book: Optional[Book], known: Optional[Known] = None) -> Optional[offers.Spot]:
        """Where to offer in this question.  Without ``known``, as if its price never moved and trading were free."""
        if book is None or known and not known.usable:
            return None
        moved, fee, topics = 0.0, 0.0, (question.event,)
        if known:
            mid = offers.middle(book.bids, book.asks, question.smallest) or question.price
            moved, fee, topics = max(known.high, mid) - min(known.low, mid), known.fee, topics + known.topics
        return offers.find_spot(question.condition, book.bids, book.asks, book.tick, question.pool, question.reach,
                                question.smallest, question.rivals, self.rule, moved, fee, topics)

    def _learn(self, questions: Sequence[Question], now: int) -> Iterator[None]:
        """Ask for the topics, fee and price history of questions that are new to us or were last asked hours ago."""
        self._known = {c: known for c, known in self._known.items() if now - known.at_ms < KNOWN_FOR_MS}
        new = [q for q in questions if q.condition not in self._known]
        details = {}
        for start in range(0, len(new), DETAILS_PER_CALL):
            details.update(self.feed.details([q.condition for q in new[start:start + DETAILS_PER_CALL]]))
            yield
        first = now // 1000 - self.rule.moved_days * 86_400
        for question in new:
            detail = details.get(question.condition)
            if detail is None:
                continue
            history = self.feed.prices(question.token, first, now // 1000)
            yield
            prices = [price for _, price in history]
            old_enough = bool(history) and history[0][0] < first + 6 * 3600
            soon = detail.starts is not None and detail.starts < now / 1000 + self.rule.days_left * 86_400
            self._known[question.condition] = Known(min(prices, default=0.0), max(prices, default=1.0), detail.fee,
                                                    detail.topics, old_enough and not soon and not detail.delayed, now)


def _offered(db: sqlite3.Connection) -> float:
    """Dollars that all standing offers tie up."""
    return db.execute("SELECT COALESCE(SUM(shares * CASE bid WHEN 1 THEN price ELSE 1 - price END), 0) FROM offers "
                      "WHERE ended_ms IS NULL").fetchone()[0]


def status(path: Path, now: Optional[int] = None) -> Dict[str, Any]:
    """What the account has done so far, read from its file."""
    now = clock_provider.unix_ms() if now is None else now
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        account = dict(db.execute("SELECT * FROM account").fetchone())
        days = [dict(row) for row in db.execute("SELECT * FROM days ORDER BY day")]
        trades = [dict(row) for row in db.execute(
            "SELECT t.*, gross - fees + held * (price - entry) AS net, q.text, q.page FROM trades t "
            "JOIN questions q USING (condition) ORDER BY id")]
        questions = [dict(row) for row in db.execute(
            "SELECT q.*, b.price AS bid, a.price AS ask, COALESCE(b.shares, a.shares) AS offered FROM questions q "
            "LEFT JOIN offers b ON b.condition = q.condition AND b.bid = 1 AND b.ended_ms IS NULL "
            "LEFT JOIN offers a ON a.condition = q.condition AND a.bid = 0 AND a.ended_ms IS NULL "
            "ORDER BY q.gains DESC, q.earned DESC")]
        values = [row["value"] for row in db.execute("SELECT value FROM equity ORDER BY hour")]
        offered = _offered(db)
    watched = sum(day["minutes"] for day in days) / 1440
    return {
        **account, "days": days, "trades": trades, "questions": questions, "offered": offered,
        "offering": [q for q in questions if q["bid"] is not None or q["ask"] is not None],
        "state": ("not running" if now - account["seen_ms"] > GAP_MS else "stopped" if account["stopped_ms"]
                  else "starting" if not account["chosen_ms"]
                  else "stuck" if now - account["chosen_ms"] > CHOICE_LASTS_MS else "running"),
        "lowest": min(account["start"], account["value"], *values),
        "paid": sum(day["paid"] or 0 for day in days), "today": sum(day["earned"] for day in days if day["paid"] is None),
        "a_day": sum(day["earned"] for day in days) / watched if watched >= 0.5 else None,
        "traded": sum(trade["net"] for trade in trades), "open": sum(trade["closed_ms"] is None for trade in trades),
    }
