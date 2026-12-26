"""The reward offers stand where the rule says, are hit by real trades only, and the practice money always adds up."""
import random
import sqlite3
from collections import Counter
from contextlib import closing
from types import SimpleNamespace

import pytest

import config
from scripts import polymarket_rewards as command
from src.data.polymarket_public import Book, Details, PolymarketPublic, Question
from src.signals.polymarket_offers import (Rule, Spot, find_spot, leave, middle, pair, place, points, rivals, share,
                                           share_out, taken)
from src.trading import polymarket_rewards as rewards
from src.trading.polymarket_rewards import DAY_MS, HOUR_MS, MINUTE_MS, PolymarketRewards, path_for, status

NOON = 20_800 * DAY_MS + 12 * HOUR_MS
BIDS, ASKS = [(0.49, 1000.0), (0.48, 1000.0), (0.40, 1000.0)], [(0.51, 1000.0), (0.52, 1000.0), (0.60, 1000.0)]
CALM = Book(BIDS, ASKS, 0.01)


class Feed:
    """Polymarket's answers: calm questions with $100 a day each, and trades that are published half a minute late."""

    def __init__(self, names="AB"):
        self.now, self.silent, self.asked = NOON, set(), Counter()
        self.questions = {name: Question(name, f"Will {name} happen?", f"page-{name}", f"event-{name}", f"yes-{name}", 0.5,
                                         100.0, 0.05, 100.0, 500.0, NOON / 1000 + 60 * 86_400) for name in names}
        self.book = {name: CALM for name in names}
        self.about = {name: Details(0.05, (f"topic-{name}",), None, False) for name in names}
        self.price = {name: [0.49, 0.51] for name in names}
        self.happened = {name: [] for name in names}
        self.decided, self.books_asked = {}, set()

    def _answer(self, name):
        self.asked[name] += 1
        if name in self.silent:
            raise ConnectionError(name)

    def paying_questions(self, cursor=""):
        self._answer("questions")
        return list(self.questions.values()), None

    def books(self, tokens):
        self._answer("books")
        self.books_asked |= {token[4:] for token in tokens}
        return {token: self.book[token[4:]] for token in tokens if token[4:] in self.book}

    def details(self, conditions):
        self._answer("details")
        return {name: self.about[name] for name in conditions if name in self.about}

    def prices(self, token, start, end, every=300):
        self._answer("prices")
        history = self.price[token[4:]]
        return [(start + i * every, history[i % len(history)]) for i in range(int(end - start) // every)]

    def trades(self, conditions, since, rows=100):
        self._answer("trades")
        return {name: [t for t in self.happened[name] if since <= t[0] <= self.now / 1000 - 30] for name in conditions}

    def settled(self, conditions):
        self._answer("settled")
        return {name: self.decided[name] for name in conditions if name in self.decided}


class Clock:
    """Runs an account from minute to minute."""

    def __init__(self, account, feed, now=NOON):
        self.account, self.feed, self.now = account, feed, now

    def minutes(self, count, calls=3):
        for _ in range(count):
            for second in range(calls):
                self.feed.now = self.now + second * 5_000
                self.account.tick(self.feed.now)
            self.now += MINUTE_MS
        return self.see()

    def trade(self, name, price, shares, seconds_ago=30):
        self.feed.happened[name].append(((self.now - seconds_ago * 1000) / 1000, price, shares))

    def see(self):
        report = status(self.account.path, self.now - MINUTE_MS)
        assert report["value"] == pytest.approx(report["start"] + report["paid"] + report["traded"])
        return report


@pytest.fixture
def feed():
    return Feed()


@pytest.fixture
def start(tmp_path, feed):
    """An account that has chosen its questions and placed its first offers."""
    def begin(**rule):
        clock = Clock(PolymarketRewards(tmp_path / "rewards.sqlite3", 2_000.0, Rule(**rule), feed), feed)
        clock.minutes(2)
        return clock
    return begin


def standing(path):
    with closing(sqlite3.connect(path)) as db:
        return {(name, "buy" if bid else "sell"): (price, shares) for name, bid, price, shares in
                db.execute("SELECT condition, bid, price, shares FROM offers WHERE ended_ms IS NULL")}


# ── The sums ──────────────────────────────────────────────────────────────────────────────

def test_points_follow_polymarkets_formula():
    assert middle([(0.50, 5.0), *BIDS], ASKS, 100) == pytest.approx(0.50)   # The five shares at 0.50 are too few to count
    assert middle(BIDS, [], 100) is None and middle([(0.52, 100.0)], ASKS, 100) is None
    assert points(0.48, 100, 0.50, 0.05) == pytest.approx(100 * (3 / 5) ** 2)
    assert points(0.451, 100, 0.50, 0.05) > 0 and points(0.40, 100, 0.50, 0.05) == 0
    assert pair(30, 60, 0.5) == 30 and pair(0, 60, 0.5) == 20 and pair(0, 60, 0.05) == 0
    assert rivals([*BIDS, (0.47, 99.0)], ASKS, 0.50, 0.05, 100) == pytest.approx(1000 * 0.8 ** 2 + 1000 * 0.6 ** 2)
    assert share(100, 900, Rule()) == pytest.approx(0.1) and share(100, 0, Rule()) == 0.5 and share(0, 0, Rule()) == 0


def test_offers_stand_behind_other_peoples_money():
    near = dict(reach=0.05, tick=0.01, distance=0.2)
    assert place(BIDS, True, 0.50, cushion=200, **near) == (0.48, 1000.0)        # $490 wait at 0.49
    assert place(ASKS, False, 0.50, cushion=200, **near) == (0.52, 1000.0)
    assert place(BIDS, True, 0.50, cushion=600, **near) == (0.47, 0)             # That takes the $480 at 0.48 as well
    assert place(BIDS, True, 0.50, cushion=2_000, **near) is None                # Never that much
    assert place(BIDS, True, 0.50, cushion=1_000, **near) is None                # Only so far away that it earns nothing
    assert place(BIDS, True, 0.50, 0.05, 0.01, 0.8, 200)[0] == 0.46
    assert place([(0.495, 1000.0)], True, 0.50, 0.05, 0.001, 0.35, 200)[0] == pytest.approx(0.482)   # Not nearer than wanted


def test_what_we_got_is_offered_first_in_line_without_crossing():
    assert leave(ASKS, BIDS, 0.01) == (0.50, 0) and leave(BIDS, ASKS, 0.01) == (0.50, 0)
    assert leave(ASKS, [(0.50, 10.0)], 0.01) == (0.51, 1000.0)
    assert leave(BIDS, [(0.50, 10.0)], 0.01) == (0.49, 1000.0)


def test_only_trades_that_reach_our_offers_take_them():
    def hits(trades, ahead=50.0):
        offers = {True: [0.48, 100.0, ahead], False: [0.52, 100.0, ahead]}
        return taken(offers, trades), offers

    assert hits([(1, 0.49, 1e6), (2, 0.51, 1e6)])[0] == {}
    got, left = hits([(1, 0.48, 40.0)])
    assert got == {} and left[True][2] == 10                     # Those before us were served, and fewer are left
    assert hits([(1, 0.48, 40.0), (2, 0.48, 40.0)])[0] == {True: (30.0, 2)}
    assert hits([(1, 0.47, 40.0)])[0] == {True: (40.0, 1)}       # Beyond our price we come first
    assert hits([(1, 0.53, 500.0)])[0] == {False: (100.0, 1)}
    assert hits([(1, 0.47, 40.0), (9, 0.47, 40.0), (12, 0.47, 40.0)])[0] == {True: (80.0, 1)}   # Pulled after 10 seconds
    assert hits([(1, 0.47, 40.0), (5, 0.53, 40.0)])[0] == {True: (40.0, 1), False: (40.0, 5)}


def test_the_place_that_gains_most_is_chosen():
    def best(rule=Rule(), **what):
        return find_spot("A", BIDS, ASKS, 0.01, 100.0, 0.05, 100.0, 0.0, rule, **what)

    calm, moving, dear = best(), best(moved=0.10), best(moved=0.10, fee=0.05)
    assert (calm.bid, calm.ask, calm.rivals) == (0.48, 0.52, pytest.approx(1000))
    assert calm.pays(100, Rule()) == pytest.approx(0.8 * 100 * 36 / 1036)    # A good moment does not last
    assert calm.gains(100, Rule()) == pytest.approx(0.7 * 0.8 * 100 * 36 / 1036 - 0.15)
    assert moving.lost == pytest.approx(0.0015 + 0.0009 * 0.10 / 0.02) and dear.lost == pytest.approx(1.5 * moving.lost)
    assert best(moved=0.26) is None and best(Rule(lowest=0.51)) is None
    assert best(Rule(loss_moved=0.04), moved=0.10).bid == 0.46       # It stands further off where that is worth it
    assert find_spot("A", BIDS, ASKS, 0.01, 100.0, 0.05, 100.0, 9_000.0, Rule()).rivals == 9_000   # Polymarket's own count


def spot(name, topics=(), pool=100.0, smallest=100.0):
    return Spot(name, pool, smallest, 1000.0, 0.2, 0.48, 0.52, 0.36, 0.0015, topics)


def test_money_is_spread_over_questions_and_topics():
    assert share_out([spot("A")], 2_000, 2_000, Rule()) == {"A": 200}                # $96 of at most $100
    assert share_out([spot("A")], 150, 2_000, Rule()) == {"A": 100}                  # Both sides cost $96 together
    assert share_out([spot("A", pool=5.0)], 2_000, 2_000, Rule()) == {}              # Pays less than it loses
    assert 0 < spot("A", pool=10.0).gains(100, Rule()) and share_out([spot("A", pool=10.0)], 2_000, 2_000, Rule()) == {}   # Too little
    same = [spot(f"Q{i}", ("Space",)) for i in range(5)]
    assert sum(share_out(same, 2_000, 2_000, Rule()).values()) * 0.48 <= 0.15 * 2_000
    many = [spot(f"Q{i}", ("Politics",)) for i in range(11)]
    assert 0.15 * 2_000 < sum(share_out(many, 9_999, 2_000, Rule()).values()) * 0.48 <= 0.40 * 2_000
    assert share_out(same, 2_000, 2_000, Rule(), {"Space": 260.0}) == {}             # Held shares count as well
    better = share_out([spot("poor", pool=20.0), spot("rich")], 200, 9_999, Rule())
    assert better == {"rich": 200}


# ── The account ───────────────────────────────────────────────────────────────────────────

def test_it_chooses_offers_and_earns_its_share(start, feed):
    clock = start()
    assert standing(clock.account.path) == {(name, side): (price, 200) for name in "AB"
                                            for side, price in (("buy", 0.48), ("sell", 0.52))}
    report = clock.minutes(10)
    a_day = 2 * 100 * 72 / 1072
    assert report["today"] == pytest.approx(10 * a_day / 1440) and report["paid"] == 0 and report["value"] == 2_000
    assert report["state"] == "running" and report["offered"] == pytest.approx(2 * 200 * 0.96)
    assert [q["pays"] for q in report["offering"]] == pytest.approx([0.8 * a_day / 2] * 2)
    assert report["days"][0]["minutes"] == 10


def test_unusual_questions_are_left_alone(start, feed):
    for name, change in {
        "poor": dict(pool=2.9), "ending": dict(ends=NOON / 1000 + 4.9 * 86_400), "nothing": dict(reach=0.0),
        "wild": {}, "fresh": {}, "match": {}, "slow": {}, "decided": {}, "unknown": {},
    }.items():
        feed.questions[name] = feed.questions["A"]._replace(condition=name, token=f"yes-{name}", event=name, **change)
        feed.book[name], feed.price[name], feed.about[name] = CALM, [0.5], Details(0.0, (name,), None, False)
    feed.price["wild"] = [0.3, 0.6]
    feed.about["match"] = Details(0.0, (), NOON / 1000 + 86_400, False)
    feed.about["slow"] = Details(0.0, (), None, True)
    feed.book["decided"] = Book([(0.97, 1000.0)], [(0.98, 1000.0)], 0.01)
    del feed.about["unknown"]
    prices = feed.prices
    feed.prices = lambda token, first, end, every=300: prices(token, first + (2 * 86_400 if token == "yes-fresh" else 0), end)
    assert {name for name, _ in standing(start().account.path)} == {"A", "B"}
    assert not feed.books_asked & {"poor", "ending", "nothing"}


def test_the_queue_before_us_is_served_first(start, feed):
    clock = start()
    clock.trade("A", 0.48, 600)                    # 1,000 shares waited there before ours
    assert clock.minutes(2)["trades"] == []
    clock.trade("A", 0.48, 500)
    assert clock.minutes(2)["trades"][0]["shares"] == 100


def test_after_a_hit_nothing_else_stands(start, feed):
    clock = start()
    clock.trade("A", 0.47, 50)
    before = clock.minutes(1)["today"]
    clock.trade("A", 0.47, 50, seconds_ago=20)     # Before the bot has seen the first trade
    report = clock.minutes(1)
    assert report["today"] - before == pytest.approx(100 * 72 / 1072 / 1440)   # Only the other question earned
    trade, = clock.minutes(3)["trades"]
    assert trade["shares"] == trade["held"] == 50


def test_a_hit_is_offered_again_and_the_question_rests_for_a_day(start, feed, caplog):
    clock = start()
    clock.trade("A", 0.51, 500)                    # Not our price
    clock.trade("A", 0.47, 150)                    # Through our bid at 0.48
    with caplog.at_level("INFO"):
        report = clock.minutes(2)
    trade, = report["trades"]
    assert (trade["shares"], trade["entry"], trade["net"]) == (150, 0.48, pytest.approx(150 * 0.01))   # Worth 0.49 now
    assert {k: v for k, v in standing(clock.account.path).items() if k[0] == "A"} == {("A", "sell"): (0.50, 150)}
    assert "our offer to buy 150 shares at 0.480 was taken (practice money)" in caplog.text

    clock.trade("A", 0.50, 60)
    clock.trade("A", 0.51, 40)
    trade, = clock.minutes(2)["trades"]
    assert trade["held"] == 50 and trade["gross"] == pytest.approx(100 * 0.02)
    clock.trade("A", 0.55, 500)
    report = clock.minutes(2)
    assert report["trades"][0]["net"] == pytest.approx(150 * 0.02) and report["open"] == 0
    assert report["value"] == pytest.approx(2_003)
    assert {name for name, _ in standing(clock.account.path)} == {"B"}

    report = clock.minutes(60)                     # It chooses again, but not this question
    assert {q["condition"]: q["shares"] for q in report["questions"]} == {"A": 0, "B": 200}
    clock.now = report["trades"][0]["opened_ms"] + rewards.REST_MS
    clock.minutes(3)
    assert {name for name, _ in standing(clock.account.path)} == {"A", "B"}


def test_what_nobody_buys_is_sold_after_eight_hours(start, feed):
    clock = start()
    clock.trade("A", 0.53, 200)                    # Our offer to sell at 0.52 is taken: we own 200 "No" shares
    trade, = clock.minutes(2)["trades"]
    assert (trade["shares"], trade["entry"]) == (-200, 0.52)
    with closing(clock.account._connect()) as db:
        assert clock.account._free(db) == pytest.approx(2_000 - 200 * 0.48)
    feed.book["A"] = Book([(0.55, 1000.0)], [(0.57, 150.0), (0.58, 1000.0)], 0.01)
    report = clock.minutes(3)
    assert standing(clock.account.path)["A", "buy"] == (0.56, 200)
    assert report["value"] == pytest.approx(2_000 - 200 * 0.05)

    clock.now = trade["opened_ms"] + rewards.PATIENCE_MS - MINUTE_MS
    assert clock.minutes(1)["open"] == 1
    trade, = clock.minutes(1)["trades"]
    average = (150 * 0.57 + 50 * 0.58) / 200
    assert trade["closed_ms"] and trade["fees"] == pytest.approx(200 * 0.05 * average * (1 - average))
    assert trade["net"] == pytest.approx(200 * (0.52 - average) - trade["fees"])
    assert ("A", "buy") not in standing(clock.account.path)


def test_the_book_shows_trades_that_would_have_happened(start, feed):
    clock = start()
    feed.book["A"] = Book([(0.45, 1000.0)], [(0.47, 80.0), (0.50, 1000.0)], 0.01)   # Somebody sells below our bid
    trade, = clock.minutes(1)["trades"]
    assert (trade["shares"], trade["entry"]) == (80, 0.48)


def test_trades_before_our_offers_and_after_a_pause_do_not_count(start, feed):
    clock = start()
    path = clock.account.path
    clock.trade("A", 0.10, 500, seconds_ago=70)    # Our offers stand since the last minute
    assert clock.minutes(3)["trades"] == []
    before = status(path)["today"]
    clock.now += HOUR_MS                           # The computer was off
    clock.trade("A", 0.47, 500, seconds_ago=3_000)
    clock.trade("B", 0.47, 500, seconds_ago=3_630)
    clock.account = PolymarketRewards(path, 9_999.0, feed=feed)   # The balance is only for a new account
    report = clock.minutes(1)
    assert [(t["condition"], t["shares"]) for t in report["trades"]] == [("B", 200)]   # Offers do not vanish at once
    assert report["today"] == before and report["start"] == 2_000
    assert {k for k in standing(path) if k[0] == "A"} == {("A", "buy"), ("A", "sell")}


def test_two_running_copies_act_once(start, feed):
    clock = start()
    copy = PolymarketRewards(clock.account.path, feed=feed)
    before = status(clock.account.path)["today"]
    clock.account.tick(clock.now)
    after = status(clock.account.path)["today"]
    copy.tick(clock.now + 1_000)
    assert after > before and status(clock.account.path)["today"] == after


def test_rewards_are_paid_at_midnight_if_they_reach_a_dollar(start, feed):
    clock = start()
    clock.minutes(12 * 60)
    report = clock.see()
    assert report["days"][0]["paid"] == pytest.approx(report["days"][0]["earned"]) and report["paid"] > 5
    assert report["value"] == pytest.approx(2_000 + report["paid"])
    with closing(sqlite3.connect(clock.account.path)) as db, db:
        db.execute("UPDATE days SET earned = 0.99 WHERE paid IS NULL")
    clock.now += DAY_MS
    report = clock.minutes(1)
    assert [day["paid"] for day in report["days"]] == [pytest.approx(report["paid"]), 0, None]


@pytest.mark.parametrize("answer, result", [(1.0, 0.52), (0.0, -0.48)])
def test_a_decided_question_pays_a_dollar_or_nothing(start, feed, answer, result):
    clock = start()
    clock.trade("A", 0.47, 200)
    clock.minutes(2)
    del feed.book["A"]                             # Trading has ended
    assert clock.minutes(3)["open"] == 1           # but nothing is decided
    feed.decided["A"] = answer
    trade, = clock.minutes(1)["trades"]
    assert trade["closed_ms"] and trade["net"] == pytest.approx(200 * result)


def test_loss_limits(start, feed):
    clock = start(per_question=0.9, per_topic=0.9)
    clock.trade("A", 0.10, 9_999)
    held = clock.minutes(2)["trades"][0]["shares"]
    assert held >= 1_000

    def worth(share_of_start):
        price = round((2_000 * share_of_start - 2_000 + held * 0.48) / held, 4)
        feed.book["A"] = Book([(price, 1e6)], [(price + 0.01, 1e6)], 0.0001)
        clock.now = (clock.now // HOUR_MS + 1) * HOUR_MS
        return clock.minutes(3)

    assert worth(0.86)["size"] == 1 and worth(0.84)["size"] == 0.5
    assert worth(0.90)["size"] == 0.5 and worth(0.93)["size"] == 1 and worth(0.71)["stopped_ms"] is None
    report = worth(0.69)
    assert report["stopped_ms"] and report["state"] == "stopped" and report["open"] == 0 and report["offered"] == 0
    asked = feed.asked["questions"]
    clock.minutes(120)
    assert feed.asked["questions"] == asked and standing(clock.account.path) == {}


def test_offers_never_cost_more_than_there_is(start, feed):
    clock = start(per_question=0.9, per_topic=0.9)
    full = clock.see()["offered"]
    assert 1_700 < full <= 1_900
    with closing(sqlite3.connect(clock.account.path)) as db, db:
        db.execute("UPDATE account SET size = 0.5")
    assert clock.minutes(31)["offered"] == pytest.approx(full / 2, abs=96)

    with closing(sqlite3.connect(clock.account.path)) as db, db:
        db.execute("UPDATE account SET cash = 500, start = 500")
    assert 0 < clock.minutes(1)["offered"] <= 500


def test_shares_that_we_hold_count_towards_the_limit_of_their_topic(tmp_path):
    feed = Feed("ABCDE")
    feed.about = {name: Details(0.0, ("Space",), None, False) for name in "ABCDE"}
    clock = Clock(PolymarketRewards(tmp_path / "rewards.sqlite3", feed=feed), feed)
    assert sum(q["offered"] for q in clock.minutes(2)["offering"]) == 600    # $48 a hundred, of $300
    clock.trade("A", 0.47, 500)
    report = clock.minutes(35)
    assert sum(q["offered"] for q in report["offering"]) == 600 and report["trades"][0]["held"] >= 100


def test_it_goes_on_with_the_last_choice_but_not_for_hours(start, feed, caplog):
    clock = start()
    feed.silent = {"questions"}
    report = clock.minutes(100)
    assert "could not choose questions, trying again in 5 minutes: ConnectionError" in caplog.text
    assert len(report["offering"]) == 2 and report["state"] == "running"
    report = clock.minutes(30)
    assert report["offering"] == [] and report["state"] == "stuck"
    feed.silent = set()
    assert len(clock.minutes(7)["offering"]) == 2


def test_a_look_that_failed_is_repeated(start, feed):
    clock = start()
    feed.silent = {"trades"}
    with pytest.raises(ConnectionError):
        clock.account.tick(clock.now)
    feed.silent = set()
    before = clock.see()["today"]
    clock.account.tick(clock.now + 5_000)
    assert clock.see()["today"] > before


def test_slow_facts_are_asked_once_in_six_hours(start, feed):
    clock = start()
    assert feed.asked["prices"] == 2 and feed.asked["details"] == 1
    clock.minutes(5 * 60)
    assert feed.asked["prices"] == 2 and feed.asked["questions"] >= 10
    clock.minutes(2 * 60)
    assert feed.asked["prices"] == 4


def test_choosing_never_delays_the_next_look(tmp_path, feed, monkeypatch):
    monkeypatch.setattr(rewards, "THINK_S", 0)     # One request a call
    clock = Clock(PolymarketRewards(tmp_path / "rewards.sqlite3", feed=feed), feed)
    ran = [clock.minutes(1)["state"] for _ in range(5)]
    assert ran[0] == "starting" and ran[-1] == "running"


def test_the_sums_hold_through_wild_hours(tmp_path):
    chance, feed = random.Random(4), Feed("ABCDEFGHIJ")
    clock = Clock(PolymarketRewards(tmp_path / "rewards.sqlite3", feed=feed), feed)
    for _ in range(9 * 60):
        for name in feed.book:
            if chance.random() < 0.1:
                mid = min(0.8, max(0.2, (feed.book[name].bids[0][0] + feed.book[name].asks[0][0]) / 2 + chance.choice((-0.01, 0.01))))
                bids, asks = ([(round(mid + way * step / 100, 2), chance.uniform(100, 2_000)) for step in range(1, 5)] for way in (-1, 1))
                feed.book[name] = Book(bids, asks, 0.01)
            if chance.random() < 0.05:
                clock.trade(name, round(feed.book[name].bids[0][0] + chance.uniform(-0.03, 0.05), 2), chance.uniform(1, 300))
        clock.minutes(1)
        with closing(clock.account._connect()) as db:
            offers = standing(clock.account.path)
            both = [(side, price, shares) for (name, side), (price, shares) in offers.items()
                    if (name, "buy") in offers and (name, "sell") in offers]
            assert clock.account._free(db) >= sum(shares * (price if side == "buy" else 1 - price) for side, price, shares in both)
    report = clock.see()
    assert len(report["trades"]) >= 5 and any(t["closed_ms"] for t in report["trades"]) and report["value"] != 2_000
    assert all(abs(t["shares"]) * (t["entry"] if t["shares"] > 0 else 1 - t["entry"]) < 0.05 * 2_000 + 5 for t in report["trades"])


# ── Reading Polymarket ────────────────────────────────────────────────────────────────────

class Web:
    """Answers with what Polymarket sent on 26 December 2026, shortened."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def _next(self, url, what):
        self.asked.append((url, what))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.answers.pop(0))

    def get(self, url, params, timeout):
        return self._next(url, dict(params) if isinstance(params, dict) else params)

    def post(self, url, json, timeout):
        return self._next(url, json)


def ask(*answers):
    public = PolymarketPublic()
    public._http = Web(*answers)
    return public


def test_reading_the_reward_list():
    row = {"condition_id": "0xa", "question": "Will it?", "event_slug": "will-it", "event_id": 7, "end_date": "2027-01-01 04:59:00+00",
           "tokens": [{"token_id": "1", "outcome": "Yes", "price": 0.4}, {"token_id": "2", "outcome": "No", "price": 0.6}],
           "rewards_config": [{"rate_per_day": 100, "start_date": "2026-01-01", "end_date": "2500-12-31"},
                              {"rate_per_day": 50, "start_date": "2020-01-01", "end_date": "2020-12-31"}],
           "rewards_max_spread": 4.5, "rewards_min_size": 50, "market_competitiveness": 2.5}
    public = ask({"data": [row], "next_cursor": "NTAw"}, {"data": [], "next_cursor": "LTE="})
    (question,), cursor = public.paying_questions()
    assert question == Question("0xa", "Will it?", "will-it", "7", "1", 0.4, 100.0, 0.045, 50.0, 250.0, 1798779540.0)
    assert public.paying_questions(cursor) == ([], None)
    assert public._http.asked[1][1]["next_cursor"] == "NTAw"


def test_reading_books_and_details():
    public = ask([{"asset_id": "1", "bids": [{"price": "0.01", "size": "5"}, {"price": "0.4", "size": "7.5"}],
                   "asks": [{"price": "0.99", "size": "1"}, {"price": "0.42", "size": "2"}], "tick_size": "0.001"}])
    assert public.books(["1", "2"]) == {"1": Book([(0.4, 7.5), (0.01, 5.0)], [(0.42, 2.0), (0.99, 1.0)], 0.001)}
    public = ask([{"conditionId": "0xa", "feeSchedule": {"rate": 0.05}, "tags": [{"label": "Politics"}], "secondsDelay": 3},
                  {"conditionId": "0xb", "feeSchedule": None, "gameStartTime": "2027-01-01 05:00:00+00"}],
                 [{"conditionId": "0xa", "umaResolutionStatus": "resolved", "outcomePrices": '["1", "0"]'},
                  {"conditionId": "0xb", "umaResolutionStatus": "proposed", "outcomePrices": '["0.99", "0.01"]'}],
                 {"data": [{"timestamp": 300, "price": 0.4, "resolution_seconds": 300}]})
    assert public.details(["0xa", "0xb"]) == {"0xa": Details(0.05, ("Politics",), None, True),
                                              "0xb": Details(0.0, (), 1798779600.0, False)}
    assert public.settled(["0xa", "0xb"]) == {"0xa": 1.0}
    assert public.prices("1", 0, 600) == [(300.0, 0.4)]


def test_reading_trades():
    def row(when, transaction, price, size, outcome=0, condition="0xa"):
        return {"timestamp": when, "transaction_hash": transaction, "price": price, "size": size, "outcome_index": outcome,
                "condition_id": condition}

    first = [row(50, "t3", 0.40, 10), row(50, "t3", 0.60, 4, 1), row(50, "t3", 0.39, 6),   # One buyer or seller, two makers
             row(40, "t2", 0.70, 5, 1, "0xb")]
    public = ask({"data": first, "pagination": {"next_cursor": "more"}},
                 {"data": [row(30, "t1", 0.41, 8), row(20, "t0", 0.42, 8)], "pagination": {"next_cursor": "more"}})
    trades = public.trades(["0xa", "0xb"], since=25)
    assert trades == {"0xa": [(30.0, 0.41, 8.0), (50.0, 0.39, 6.0), (50.0, pytest.approx(0.40), 4.0)],
                      "0xb": [(40.0, pytest.approx(0.30), 5.0)]}
    (_, one), (_, two) = public._http.asked       # Nothing older is asked for
    assert one["condition"] == "0xa,0xb" and one["taker_only"] == "false" and two["cursor"] == "more"


# ── Running it ────────────────────────────────────────────────────────────────────────────

def test_status_and_close_commands(start, feed, capsys):
    clock = start()
    path = str(clock.account.path)
    with pytest.raises(SystemExit, match="no account"):
        command.main(["status", "--file", path + ".missing"])
    clock.trade("A", 0.47, 150)
    clock.minutes(2)
    assert command.main(["status", "--file", path]) == 0
    printed = capsys.readouterr().out
    assert "Practice account: $2,001.50 from $2,000.00" in printed and "NOT RUNNING: last look" in printed
    assert "Trading: $+1.50 in 1 trades, 1 still open" in printed and "still has 150, $+1.50  Will A happen?" in printed
    assert "200 shares, buys at 0.48 and sells at 0.52; earned $0" in printed

    assert command.main(["close", "--file", path]) == 0
    assert "when it runs again. It is NOT RUNNING now." in capsys.readouterr().out
    report = clock.minutes(1)
    assert report["state"] == "stopped" and report["open"] == 0 and standing(path) == {}
    command.main(["status", "--file", path])
    assert "Stopped for good" in capsys.readouterr().out


def test_the_bot_starts_it_unless_it_is_turned_off(monkeypatch):
    import main

    monkeypatch.setattr(main.health_registry, "register", lambda *args, **kwargs: None)
    for enabled in (True, False):
        monkeypatch.setattr(config, "POLYMARKET_REWARDS_ENABLED", enabled)
        bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
        started = {}
        bot.task_runner = SimpleNamespace(register=lambda name, target, **kwargs: started.update({name: target}))
        bot.container = SimpleNamespace(polymarket=None, options_scanner=None)
        bot._register_background_tasks()
        name = "bg-polymarket-rewards"
        assert (name in started) is (name in bot._startup_background_task_names) is enabled
    assert path_for().exists() and str(path_for()).endswith(".polymarket_rewards.sqlite3")
