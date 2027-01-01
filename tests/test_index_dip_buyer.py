"""The index dip buyer follows its three rules at the US close, keeps honest books on paper, and survives pauses."""
import sqlite3
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import config
from scripts import index_dip_buyer as command
from src.backtest import index_dip_check
from src.backtest.simulator import DAY_MS, simulate
from src.data import hyperliquid_client
from src.signals.index_dips import (
    DIP, MONDAY, RULES, WEAK_CLOSE as WEAK, Day, changes, last_session, next_session, readings, session, sessions, share, wanted,
)
from src.trading.index_dip_buyer import MARKETS, MAX_FEE, IndexDipBuyer, finished, path_for, status, taker_fee

SECOND, MINUTE, HOUR = 1_000, 60_000, 3_600_000
LENGTHS = {"30m": HOUR // 2, "4h": 4 * HOUR}
SP, NASDAQ = MARKETS.values()
FEE = 0.00009                                # While the markets are in growth mode
MON, TUE, WED, THU, FRI = (date(2027, 3, day) for day in range(8, 13))


def rising(until=MON - timedelta(days=3), count=230, end=7_000.0):
    """A quiet market that gains 5 points a day and closes in the middle of its range, so that no rule buys."""
    days = [s.day for s in sessions(until - timedelta(days=400), session(until).closes)][-count:]
    return [quiet(day, end - 5 * (count - 1 - i)) for i, day in enumerate(days)]


def quiet(day, close):
    return Day(day, close + 20, close - 20, close)


class Exchange:
    """Stands in for Hyperliquid: the prices of each day that a test sets, and whatever else the account asks for."""

    def __init__(self, sp, nasdaq=None):
        self.days = {SP: list(sp), NASDAQ: list(nasdaq) if nasdaq else [quiet(d.day, 20_000 + i) for i, d in enumerate(sp)]}
        self.now, self.rate, self.spread, self.silent, self.asked, self.moved = 0, 0.0, 0.0001, set(), [], {}
        self.settings = {"growthMode": "enabled", "deployerFeeScale": "1.0"}
        self.rows = {(coin, interval): self._candles(days, length) for coin, days in self.days.items() for interval, length in LENGTHS.items()}

    @staticmethod
    def _candles(days, length):
        rows = []
        for at, high, low, close in days:
            s = session(at)
            first = s.opens if length < HOUR else s.closes // length * length - length
            rows += [{"t": t, "h": str(high if t == s.opens + length else close), "l": str(low if t == s.opens else close), "c": str(close)}
                     for t in range(first, s.closes - length + 1, length)]
        return rows

    def price(self, coin):
        known = [d.close for d in self.days[coin] if session(d.day).closes <= self.now]
        return self.moved.get(coin, known[-1])

    def get_builder_markets(self, dex):
        assert dex == "xyz"
        return {} if "markets" in self.silent else {
            coin: {"name": coin, **self.settings, "midPx": str(self.price(coin)), "markPx": "1", "oraclePx": str(self.price(coin))} for coin in self.days}

    def get_candles(self, coin, interval, start_time, end_time):
        self.asked.append((coin, interval))
        if interval in self.silent or coin in self.silent:
            return []
        rows = self.rows[coin, interval]
        times = [row["t"] for row in rows]
        since = max(start_time, end_time - 5_000 * LENGTHS[interval])
        return rows[bisect_left(times, since):bisect_right(times, end_time)]

    def get_l2_book(self, coin):
        price = self.price(coin)
        return None if "book" in self.silent else {"levels": [
            [{"px": str(price * (1 - self.spread)), "sz": "1000"}], [{"px": str(price * (1 + self.spread)), "sz": "1000"}]]}

    def get_funding_history(self, coin, start_time):
        if "funding" in self.silent:
            return None
        hours = range(-(-start_time // HOUR), self.now // HOUR + 1)
        return [{"time": hour * HOUR + 7, "fundingRate": str(self.rate)} for hour in hours if start_time <= hour * HOUR + 7 <= self.now]


@pytest.fixture
def start(tmp_path):
    """An account that has looked at the last close of a quiet market, and the days that follow."""
    def begin(*then, nasdaq=None, balance=2_000.0):
        exchange = Exchange(rising() + list(then), nasdaq and rising(end=25_000.0) + list(nasdaq))
        buyer = IndexDipBuyer(tmp_path / "account.sqlite3", balance, exchange)
        tell(buyer, "UPDATE account SET started_ms = ?", session(MON).opens - 2 * DAY_MS)
        look(buyer, session(MON).opens - 2 * DAY_MS)
        return buyer
    return begin


def look(buyer, now):
    buyer.feed.now = now
    buyer.tick(now)
    return status(buyer.path, now)


def close_of(day, later=20 * SECOND):
    return session(day).closes + later


def tell(buyer, query, *values):
    with sqlite3.connect(buyer.path) as db:
        return db.execute(query, values).fetchall()


def utc(*when):
    return int(datetime(*when, tzinfo=timezone.utc).timestamp() * 1000)


# One falling day for each rule, and one for all three, seen from a close of 7,000 on Friday or 7,005 on Monday
WEAK_DAY = (7_015, 6_975, 6_978)
DIP_DAY = (7_010, 6_930, 6_950)
FALLING = (7_010, 6_970, 6_990)
ALL_THREE = (7_010, 6_928, 6_930)


# ── The rules ─────────────────────────────────────────────────────

def holding(days):
    return [rule for rule, holds in wanted(days).items() if holds[-1]]


@pytest.mark.parametrize("day, prices, rules", [
    (TUE, WEAK_DAY, [WEAK]), (TUE, DIP_DAY, [DIP]), (MON, FALLING, [MONDAY]), (MON, ALL_THREE, [WEAK, DIP, MONDAY]), (TUE, FALLING, []),
])
def test_each_rule_buys_its_own_kind_of_fall(day, prices, rules):
    days = rising() + ([quiet(MON, 7_005)] if day == TUE else [])
    assert holding(days) == [] and holding([*days, Day(day, *prices)]) == rules


def test_a_dip_is_held_until_the_five_day_average_and_bought_only_above_the_200_day_average():
    days = [*rising(), quiet(MON, 7_005), Day(TUE, *DIP_DAY)]
    assert holding([*days, quiet(WED, 6_960)]) == [DIP] and holding([*days, quiet(WED, 6_960), quiet(THU, 7_020)]) == []
    assert holding(days[-150:]) == []                              # Too few days to know the average
    falling = [d._replace(high=14_000 - d.low, low=14_000 - d.high, close=14_000 - d.close) for d in days[:-1]]
    assert readings([*falling, quiet(TUE, 6_900)])["rsi"][-1] < 10 and holding([*falling, quiet(TUE, 6_900)]) == []


def test_the_week_begins_on_the_first_day_that_the_market_is_open():
    days = rising(until=date(2027, 5, 28))                          # Monday the 31st is a holiday
    assert holding([*days, quiet(date(2027, 6, 1), 6_990)]) == [MONDAY]
    assert holding([*days, quiet(date(2027, 6, 1), 7_005), quiet(date(2027, 6, 2), 7_000)]) == []


def test_a_day_without_a_range_or_with_only_a_close_is_not_a_weak_close():
    days = rising()
    assert holding([*days, Day(MON, 7_001, 7_001, 7_001)]) == [] and holding([*days, Day(MON, None, None, 7_001)]) == []
    assert all(len(values) == 0 for values in wanted([]).values())


def test_the_rsi_is_wilders():
    close = [100, 101, 99, 99.5, 98, 97, 103]
    up, down, expected = 1.0, 0.0, [100.0]
    for change in np.diff(close)[1:]:
        up, down = (up + max(change, 0)) / 2, (down + max(-change, 0)) / 2
        expected.append(100 * up / (up + down))
    assert readings([quiet(MON, c) for c in close])["rsi"][1:] == pytest.approx(expected)


def test_all_buys_together_never_take_more_than_the_account():
    assert [share(n, 0) for n in (1, 3, 4, 6)] == pytest.approx([1 / 3, 1 / 3, 1 / 4, 1 / 6])
    assert share(1, 0.75) == pytest.approx(0.25) and share(2, 0.75) == pytest.approx(0.125) and share(4, 0.75) == 0 == share(0, 0)
    assert share(3, 0, 0.5) == pytest.approx(1 / 6) and share(1, 1.02) == 0


def test_a_position_passes_from_a_rule_that_ends_to_one_that_begins():
    assert changes([], [WEAK, MONDAY]) == ([], {}, [WEAK, MONDAY]) and changes([WEAK, DIP], [DIP]) == ([WEAK], {}, [])
    assert changes([MONDAY], [WEAK, DIP]) == ([], {MONDAY: WEAK}, [DIP]) and changes([WEAK, MONDAY], [DIP]) == ([MONDAY], {WEAK: DIP}, [])


# ── The calendar ──────────────────────────────────────────────────

@pytest.mark.parametrize("year, closed, early", [      # As published by the New York Stock Exchange
    (2027, "01-01 01-18 02-15 03-26 05-31 06-18 07-05 09-06 11-25 12-24", "11-26"),
    (2028, "01-17 02-21 04-14 05-29 06-19 07-04 09-04 11-23 12-25", "07-03 11-24"),
    (2029, "01-01 01-15 02-19 03-30 05-28 06-19 07-04 09-03 11-22 12-25", "07-03 11-23 12-24"),
])
def test_the_calendar_knows_the_holidays_and_the_short_days(year, closed, early):
    days = [date(year, 1, 1) + timedelta(days=n) for n in range(365)]
    assert " ".join(f"{d:%m-%d}" for d in days if d.weekday() < 5 and not session(d)) == closed
    assert " ".join(f"{d:%m-%d}" for d in days if session(d) and session(d).closes - session(d).opens < 6 * HOUR) == early


def test_the_market_closes_at_four_in_new_york_whatever_the_season():
    assert session(FRI)[1:] == (utc(2027, 3, 12, 14, 30), utc(2027, 3, 12, 21))
    assert session(date(2027, 3, 15))[1:] == (utc(2027, 3, 15, 13, 30), utc(2027, 3, 15, 20))
    assert session(date(2027, 11, 26)).closes == utc(2027, 11, 26, 18)


def test_the_last_and_the_next_session():
    friday = session(FRI)
    assert next_session(friday.closes - 1).day == FRI and last_session(friday.closes - 1).day == THU
    assert next_session(friday.closes).day == date(2027, 3, 15) and last_session(friday.closes).day == FRI
    assert last_session(utc(2027, 3, 14, 23)).day == FRI and [s.day for s in sessions(THU, friday.closes)] == [THU, FRI]


# ── The account ───────────────────────────────────────────────────

def test_a_weak_close_is_bought_right_after_the_close_and_sold_at_the_next(start):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), quiet(WED, 6_990))
    buyer.feed.rate = 0.00001
    assert look(buyer, close_of(MON))["trades"] == [] and look(buyer, close_of(TUE, -MINUTE))["trades"] == []
    assert look(buyer, close_of(TUE, 5 * SECOND))["trades"] == []         # The last prices may not be final yet
    report = look(buyer, close_of(TUE))
    trade, = report["trades"]
    assert (trade["market"], trade["why"], trade["closed_ms"], report["open"]) == ("S&P 500", WEAK, None, 1)
    assert trade["entry"] == pytest.approx(6_978 * 1.0001) and trade["entry_mid"] == pytest.approx(6_978)
    bought = trade["quantity"] * trade["entry"]
    assert bought == pytest.approx(2_000 / 3) and report["value"] == pytest.approx(2_000 - bought * (FEE + 0.0001), abs=1e-3)
    for minute in range(1, 24 * 60, 30):
        report = look(buyer, close_of(TUE, minute * MINUTE))
    assert len(report["trades"]) == report["open"] == 1
    report = look(buyer, close_of(WED))
    trade, = report["trades"]
    q = trade["quantity"]
    assert trade["exit"] == pytest.approx(6_990 * 0.9999) and trade["fees"] == pytest.approx(q * (trade["entry"] + trade["exit"]) * FEE)
    assert trade["funding"] == pytest.approx(q * 0.00001 * (23 * 6_978 + 6_990), rel=1e-6)         # 24 hours
    assert trade["net"] == pytest.approx(q * (trade["exit"] - trade["entry"]) - trade["fees"] - trade["funding"])
    assert report["value"] == report["cash"] == pytest.approx(2_000 + trade["net"])
    assert (report["open"], report["closed"], report["won"]) == (0, 1, 1) and report["average"] == pytest.approx(trade["net"] / bought)


def test_three_rules_take_a_third_each(start):
    report = look(start(Day(MON, *ALL_THREE)), close_of(MON))
    assert [t["why"] for t in report["trades"]] == [WEAK, DIP, MONDAY]
    assert sum(t["quantity"] * t["entry"] for t in report["trades"]) == pytest.approx(2_000, rel=1e-3)


def test_two_markets_share_what_there_is(start):
    report = look(start(Day(MON, *ALL_THREE), nasdaq=[Day(MON, 25_030, 24_700, 24_705)]), close_of(MON))
    assert [(t["market"], t["why"]) for t in report["trades"]] == [(market, rule) for market in MARKETS for rule in RULES]
    assert [t["quantity"] * t["entry"] for t in report["trades"]] == pytest.approx([2_000 / 6] * 6)


def test_what_one_rule_would_sell_and_another_one_buy_is_kept(start):
    buyer = start(Day(MON, *FALLING), Day(TUE, 7_000, 6_984, 6_985), quiet(WED, 6_990))
    look(buyer, close_of(MON))
    report = look(buyer, close_of(TUE))
    assert [(t["why"], t["closed_ms"]) for t in report["trades"]] == [(f"{MONDAY}, then {WEAK}", None)]
    report = look(buyer, close_of(WED))
    assert report["closed"] == len(report["trades"]) == 1


def test_it_buys_during_the_night_but_not_once_the_next_session_has_begun(start, tmp_path):
    prices = quiet(MON, 7_005), Day(TUE, *WEAK_DAY), quiet(WED, 6_990)
    night = start(*prices)
    look(night, close_of(MON))
    assert look(night, session(WED).opens - MINUTE)["open"] == 1
    night.path.unlink()
    morning = start(*prices)
    look(morning, close_of(MON))
    assert look(morning, session(WED).opens + MINUTE)["trades"] == []
    assert look(morning, close_of(WED))["trades"] == []


def test_it_sells_late_rather_than_not(start):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), quiet(WED, 6_990))
    look(buyer, close_of(MON)), look(buyer, close_of(TUE))
    assert look(buyer, session(THU).opens + HOUR)["closed"] == 1


@pytest.mark.parametrize("silent", ["30m", "markets", "book"])
def test_what_the_exchange_does_not_answer_is_asked_again(start, silent):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), quiet(WED, 6_990))
    look(buyer, close_of(MON))
    for day, done in ((TUE, "open"), (WED, "closed")):
        buyer.feed.silent = {silent}
        for minute in range(7):
            report = look(buyer, close_of(day, minute * MINUTE + 20 * SECOND))
            assert report[done] == 0 and report["state"] == ("stuck" if minute > 4 else "running")
        buyer.feed.silent = set()
        report = look(buyer, close_of(day, 8 * MINUTE))
        assert report[done] == 1 == len(report["trades"]) and report["state"] == "running"


def test_one_market_without_prices_does_not_hold_up_the_other(start):
    buyer = start(Day(MON, *ALL_THREE), nasdaq=[Day(MON, 25_030, 24_700, 24_705)])
    buyer.feed.silent = {NASDAQ}
    assert {t["market"] for t in look(buyer, close_of(MON))["trades"]} == {"S&P 500"}
    buyer.feed.silent = set()
    report = look(buyer, close_of(MON, 2 * MINUTE))
    assert len(report["trades"]) == 3 and report["state"] == "running"        # The other one took all there was


def test_funding_that_is_not_known_yet_is_booked_later(start):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), quiet(WED, 6_990))
    buyer.feed.rate = 0.0001
    look(buyer, close_of(MON)), look(buyer, close_of(TUE))
    buyer.feed.silent = {"funding"}
    look(buyer, close_of(TUE, 2 * HOUR))
    assert look(buyer, close_of(TUE, 5 * HOUR))["trades"][0]["funding"] == 0
    buyer.feed.silent = set()
    report = look(buyer, close_of(TUE, 5 * HOUR + 2 * MINUTE))
    trade = report["trades"][0]
    assert trade["funding"] == pytest.approx(5 * 0.0001 * trade["quantity"] * 6_978)
    assert report["value"] == pytest.approx(report["cash"] + trade["quantity"] * (6_978 - trade["entry"]))


def test_restarts_and_a_second_copy_change_nothing(start):
    buyer = start(Day(MON, *FALLING), Day(TUE, *WEAK_DAY), quiet(WED, 6_990), quiet(THU, 6_995))
    other = IndexDipBuyer(buyer.path, 2_000.0, buyer.feed)
    for day in (MON, TUE, WED, THU):
        for minute in range(3):
            look(buyer, close_of(day, minute * MINUTE + 20 * SECOND)), look(other, close_of(day, minute * MINUTE + 25 * SECOND))
            buyer = IndexDipBuyer(buyer.path, 5_000.0, buyer.feed)
    report = status(buyer.path, close_of(THU))
    assert report["start"] == 2_000 and [t["why"] for t in report["trades"]] == [f"{MONDAY}, then {WEAK}"] and report["closed"] == 1


# ── The fee ───────────────────────────────────────────────────────

@pytest.mark.parametrize("settings, fee", [
    ({"growthMode": "enabled", "deployerFeeScale": "1.0"}, 0.00009), ({"deployerFeeScale": "1.0"}, 0.0009), ({}, 0.0009),
    ({"growthMode": "enabled", "deployerFeeScale": "0.5"}, 0.0000675), ({"deployerFeeScale": "3.0"}, 0.0027), ({"deployerFeeScale": "0.0"}, 0.00045),
])
def test_the_fee_follows_the_exchanges_formula(settings, fee):
    assert taker_fee(settings) == pytest.approx(fee)


def test_it_stops_buying_when_the_fee_rises_and_still_sells(start):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), Day(WED, 6_985, 6_940, 6_942), quiet(THU, 7_010))
    look(buyer, close_of(MON)), look(buyer, close_of(TUE))
    buyer.feed.settings = {"deployerFeeScale": "1.0"}
    assert look(buyer, close_of(TUE, 2 * HOUR))["state"] == "fee"          # Seen within the hour, not only at the next buy
    look(buyer, close_of(WED))
    report = look(buyer, close_of(THU))
    assert report["closed"] == len(report["trades"]) == 1 and report["trades"][0]["fees"] > 6 * report["trades"][0]["quantity"]
    assert [market["fee"] for market in report["markets"]] == pytest.approx([0.0009] * 2) and MAX_FEE < 0.0009


# ── The loss limits ───────────────────────────────────────────────

def test_half_size_after_15_percent_and_the_end_after_30(start):
    buyer = start(Day(MON, *ALL_THREE), quiet(TUE, 6_935), Day(WED, 6_925, 6_880, 6_881))
    look(buyer, close_of(MON))
    buyer.feed.moved = {SP: 6_930 * 0.84}
    assert look(buyer, close_of(MON, HOUR))["size"] == 0.5
    buyer.feed.moved = {SP: 6_930 * 0.94}
    assert look(buyer, close_of(MON, 2 * HOUR))["size"] == 1                # Half of it is won back
    buyer.feed.moved = {SP: 6_930 * 0.69}
    report = look(buyer, close_of(MON, 3 * HOUR))
    assert report["state"] == "stopped" and report["open"] == 3
    report = look(buyer, close_of(MON, 3 * HOUR + MINUTE))
    assert report["open"] == 0 and report["value"] == pytest.approx(0.69 * 2_000, rel=2e-3)
    for day in (TUE, WED):
        assert len(look(buyer, close_of(day))["trades"]) == 3


def test_half_size_buys_half_as_much(start):
    buyer = start(Day(MON, *FALLING))
    tell(buyer, "UPDATE account SET size = 0.5, cash = 1700, value = 1700")
    trade, = look(buyer, close_of(MON))["trades"]
    assert trade["quantity"] * trade["entry"] == pytest.approx(1_700 / 6)


# ── Prices ────────────────────────────────────────────────────────

def test_the_first_look_loads_enough_history_and_later_ones_only_what_is_new(start):
    buyer = start(quiet(MON, 7_005), quiet(TUE, 7_010))
    stored = tell(buyer, "SELECT day, high, close FROM days WHERE market = 'S&P 500' ORDER BY day")
    assert len(stored) > 210 and stored[-1] == ("2027-03-05", 7_020, 7_000) and stored[0][1] is None
    assert [d.close for d in rising()][-len(stored):] == [close for _, _, close in stored]
    assert set(buyer.feed.asked) == {(coin, interval) for coin in MARKETS.values() for interval in LENGTHS}
    buyer.feed.asked.clear()
    look(buyer, close_of(MON)), look(buyer, close_of(MON, MINUTE)), look(buyer, close_of(TUE))
    assert buyer.feed.asked == [(coin, "30m") for _ in range(2) for coin in MARKETS.values()]


@pytest.mark.parametrize("silent", ["30m", "4h"])
def test_half_a_history_is_not_kept(tmp_path, silent):
    buyer = IndexDipBuyer(tmp_path / "account.sqlite3", feed=Exchange(rising()))
    buyer.feed.silent = {silent}
    now = session(MON).opens - DAY_MS
    tell(buyer, "UPDATE account SET started_ms = ?", now)
    assert look(buyer, now)["state"] == "starting" and tell(buyer, "SELECT * FROM days") == []
    buyer.feed.silent = set()
    assert look(buyer, now + MINUTE)["state"] == "running" and len(tell(buyer, "SELECT * FROM days")) > 420


def test_a_day_with_a_hole_has_a_close_but_no_range():
    day = session(TUE)
    rows = {end: {"h": "11", "l": "9", "c": str(end)} for end in range(day.opens + HOUR // 2, day.closes + 1, HOUR // 2)}
    assert finished([day], rows, {}, day.closes) == [Day(TUE, 11, 9, day.closes)]
    del rows[day.closes]
    assert finished([day], rows, {}, day.closes + MINUTE) == []                  # It may still come
    assert finished([day], rows, {}, day.closes + 2 * HOUR) == [Day(TUE, None, None, day.closes - HOUR // 2)]
    assert finished([day], {}, {day.opens - HOUR: {"c": "1"}, day.closes + HOUR: {"c": "2"}}, day.closes + DAY_MS) == []
    assert finished([day], {}, {day.closes - HOUR: {"c": "3"}}, day.closes + DAY_MS) == [Day(TUE, None, None, 3)]


def test_the_requests_to_the_exchange(monkeypatch):
    sent, answers = [], {"metaAndAssetCtxs": [{"universe": [{"name": SP, "growthMode": "enabled"}]}, [{"midPx": "7000"}]], "fundingHistory": []}
    monkeypatch.setattr(hyperliquid_client, "_post", lambda payload, **_: sent.append(payload) or answers.get(payload["type"]))
    assert hyperliquid_client.get_builder_markets("xyz") == {SP: {"name": SP, "growthMode": "enabled", "midPx": "7000"}}
    assert hyperliquid_client.get_funding_history(SP, 5) == []
    assert sent == [{"type": "metaAndAssetCtxs", "dex": "xyz"}, {"type": "fundingHistory", "coin": SP, "startTime": 5}]
    answers.clear()
    assert hyperliquid_client.get_builder_markets("xyz") == {} and hyperliquid_client.get_funding_history(SP, 5) is None


# ── The strategy check uses the same rules in the same way ────────

def wild(seed, since, count):
    """Made-up days of a market that moves as much as the real ones."""
    rng, close, out = np.random.default_rng(seed), 5_000.0, []
    for s in sessions(since, session(since).closes + 3 * count * DAY_MS)[:count]:
        before, close = close, close * np.exp(rng.normal(0.0006, 0.012))
        high, low = max(before, close) * np.exp(rng.exponential(0.004)), min(before, close) * np.exp(-rng.exponential(0.004))
        out.append(Day(s.day, float(high), float(low), float(close)))
    return out


def test_the_account_makes_the_trades_that_were_checked(tmp_path):
    days = {market: wild(seed, date(2026, 1, 2), 330) for seed, market in enumerate(MARKETS)}
    exchange = Exchange(*days.values())
    exchange.rate = index_dip_check.FUNDING / 365 / 24
    buyer = IndexDipBuyer(tmp_path / "account.sqlite3", feed=exchange)
    dates = [d.day for d in days["S&P 500"]]
    for day in dates:
        look(buyer, close_of(day))
    report = status(buyer.path, close_of(dates[-1]))
    bars, orders = index_dip_check.orders(days)
    result = simulate(bars, orders, costs=index_dip_check.COSTS, limits=index_dip_check.LIMITS, curve_time=())
    made = sorted((t["market"], datetime.fromtimestamp(t["opened_ms"] / 1000, timezone.utc).date(),
                   datetime.fromtimestamp(t["closed_ms"] / 1000, timezone.utc).date()) for t in report["trades"] if t["closed_ms"])
    checked = sorted((t["coin"][:-2], dates[t["entry_time"] // DAY_MS], dates[t["exit_time"] // DAY_MS]) for t in result.trades)
    assert made == checked and len(made) > 100 and not result.rejected
    assert {t["why"].split(",")[0] for t in report["trades"]} == set(RULES)
    gained = sum(t["net"] for t in report["trades"] if t["closed_ms"]) / 2_000
    assert gained == pytest.approx(result.final / result.capital - 1, abs=0.003)


def test_the_check_tells_a_real_edge_from_luck(monkeypatch, capsys):
    monkeypatch.setattr(index_dip_check, "TRIED", 1)
    luck = {market: wild(seed, date(2012, 1, 3), 700) for seed, market in enumerate(MARKETS)}
    lifted = {}
    for market, days in luck.items():                       # The same days, but each weak close is followed by a rise
        weak, factor, lifted[market] = wanted(days)[WEAK], 1.0, []
        for i, day in enumerate(days):
            factor *= 1.01 if i and weak[i - 1] else 1.0
            lifted[market].append(Day(day.day, day.high * factor, day.low * factor, day.close * factor))
    for prices, answer, verdict in ((lifted, 0, "PASS"), (luck, 1, "FAIL: ")):
        monkeypatch.setattr(index_dip_check, "download", lambda prices=prices: prices)
        assert command.main(["check"]) == answer
        text = capsys.readouterr().out
        assert verdict in text and "2012-01-03 to 2013-05-13" in text and "Year by year: 2012 " in text


def test_the_check_reads_the_daily_prices_of_both_funds(monkeypatch):
    now = session(TUE).opens + HOUR
    stamps = [session(day).opens // 1000 for day in (date(2027, 3, 5), MON, TUE)]
    quote = {"high": [12.0, 13.0, 14.0], "low": [10.0, 11.0, 12.0], "close": [11.0, 12.0, 13.0]}
    answer = {"chart": {"result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}]}}
    asked = []
    monkeypatch.setattr(index_dip_check.time, "time", lambda: now / 1000)
    monkeypatch.setattr(index_dip_check.requests, "get", lambda url, **_: asked.append(url) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: answer))
    days = index_dip_check.download()
    assert [url.rsplit("/", 1)[1] for url in asked] == ["SPY", "QQQ"]
    assert days == {market: [Day(date(2027, 3, 5), 12.0, 10.0, 11.0), Day(MON, 13.0, 11.0, 12.0)] for market in MARKETS}     # Today is not over
    with pytest.raises(ValueError, match="same days"):
        index_dip_check.orders({"a": days["S&P 500"], "b": days["S&P 500"][:1]})


# ── The command and the bot ───────────────────────────────────────

def test_the_command_shows_and_closes_the_account(start, monkeypatch, capsys):
    buyer = start(quiet(MON, 7_005), Day(TUE, *WEAK_DAY), Day(WED, *DIP_DAY))
    for day in (MON, TUE, WED):
        look(buyer, close_of(day))
    path, now = str(buyer.path), close_of(WED, MINUTE)
    monkeypatch.setattr(command.time, "time", lambda: now / 1000)
    monkeypatch.setattr("src.core.clock_provider.unix_ms", lambda: now)
    assert command.main(["status", "--file", path]) == 0
    text = capsys.readouterr().out
    for shown in ("Paper account: $1,997.20 from $2,000.00 since 2027-03-06 (-0.1%)", "Next decision: 2027-03-11 21:00 UTC", "closed at 6950 on 2027-03-10, at 25% of the day's range, RSI",
                  "from the 200-day average; fee 0.009%. Dip in a rise says hold", "$667 of the S&P 500 at 6978.7",
                  "(Weak close, then Dip in a rise), held until a close above the 5-day average", "No rule says hold"):
        assert shown in text, shown
    assert command.main(["close", "--file", path]) == 0 and "within a minute or two" in capsys.readouterr().out
    report = look(buyer, now + MINUTE)
    assert report["state"] == "stopped" and report["open"] == 0 and report["closed"] == 1
    now += HOUR
    command.main(["status", "--file", path, "--last", "1"])
    text = capsys.readouterr().out
    assert "Stopped for good on 2027-03-10 21:01 UTC" in text and "NOT RUNNING" in text and "sold 2027-03-10 21:02 at 6949" in text
    with pytest.raises(SystemExit, match="no account at"):
        command.main(["status", "--file", path + "x"])


def test_the_bot_starts_it_unless_it_is_turned_off(monkeypatch):
    import main

    monkeypatch.setattr(main.health_registry, "register", lambda *args, **kwargs: None)
    for enabled in (True, False):
        monkeypatch.setattr(config, "INDEX_DIP_BUYER_ENABLED", enabled)
        bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
        started = {}
        bot.task_runner = SimpleNamespace(register=lambda name, target, **kwargs: started.update({name: target}))
        bot.container = SimpleNamespace(polymarket=None, options_scanner=None)
        bot._register_background_tasks()
        name = "bg-index-dip-buyer"
        assert (name in started) is (name in bot._startup_background_task_names) is enabled
    assert path_for().exists() and str(path_for()).endswith(".index_dip_buyer.sqlite3")
