"""The crash buyer buys only market-wide crashes, keeps honest books, survives restarts, and calls for help when it cannot work."""
import logging
import math
import os
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

import config
from scripts import crash_buyer as command
from scripts import strategy_check
from src.backtest.simulator import DAY_MS, HOUR_MS
from src.core import email_alarm
from src.signals.crash_dips import Rule, dips, most_traded, normal_move, orders
from src.trading import crash_report
from src.trading.crash_buyer import ALARM_GUIDE, CrashBuyer, alarm_for, path_for, status, take

MINUTE = 60_000
NOON = 20_000 * DAY_MS + 12 * HOUR_MS
FEE = config.PAPER_TRADING_TAKER_FEE_BPS / 1e4


class Exchange:
    """Hyperliquid's answers.  Hourly returns alternate up and down by a coin's normal move."""

    def __init__(self):
        self.price = {"BTC": 100.0, "ETH": 10.0, "SOL": 1.0}
        self.normal = {"BTC": 0.005, "ETH": 0.01, "SOL": 0.01}
        self.funding, self.spread, self.depth, self.silent, self.asked = 0.0, 0.001, 1e9, set(), []

    def get_all_mids(self):
        return {} if "mids" in self.silent else {**self.price, "@1": 5.0, "#114910": 0.5, "PURR/USDC": 0.1}

    def get_asset_contexts(self):
        if "contexts" in self.silent:
            return {}
        return {c: {"day_volume": 1e6, "oracle_price": p, "funding": str(self.funding)} for c, p in self.price.items()}

    def get_candles(self, coin, interval, start_time, end_time=None):
        self.asked.append((coin, interval))
        if coin in self.silent:
            return []
        if interval == "1m":
            return [{"t": t, "c": str(self.price[coin]), "v": "1"} for t in range(start_time // MINUTE * MINUTE, start_time + HOUR_MS, MINUTE)]
        return [{"t": t, "c": str(100 * math.exp(self.normal[coin] * (i % 2))), "v": "10"}
                for i, t in enumerate(range(start_time, end_time, HOUR_MS))]

    def get_l2_book(self, coin):
        if "book" in self.silent:
            return None
        price = self.price[coin]
        return {"levels": [[{"px": str(price * (1 - self.spread)), "sz": str(self.depth)}],
                           [{"px": str(price * (1 + self.spread)), "sz": str(self.depth)}]]}


def run(buyer, start, minutes, calls=3):
    for t in range(start, start + minutes * MINUTE, MINUTE):
        for second in range(calls):
            buyer.tick(t + second * 1_000)
    return start + minutes * MINUTE


@pytest.fixture
def exchange():
    return Exchange()


@pytest.fixture
def open_account(tmp_path, exchange):
    """A buyer that has loaded its history and watched an hour of calm prices, and the time that is now."""
    def start(**rule):
        buyer = CrashBuyer(tmp_path / "account.sqlite3", 2_000.0, Rule(**rule), exchange)
        with sqlite3.connect(buyer.path) as db:
            db.execute("UPDATE account SET started_ms = ?, funded_hour = ?", (NOON, NOON // HOUR_MS))
        return buyer, run(buyer, NOON, 5, calls=6)
    return start


def crash(exchange, btc=0.98, eth=0.90, sol=0.90):
    exchange.price = {"BTC": 100.0 * btc, "ETH": 10.0 * eth, "SOL": 1.0 * sol}


def trades(buyer):
    return status(buyer.path)["trades"]


# --- the rule -----------------------------------------------------------------------------

def test_a_normal_move_is_the_spread_of_hourly_returns():
    closes = 100 * np.exp(0.01 * (np.arange(720) % 2))
    assert normal_move(closes) == pytest.approx(0.01, rel=1e-3)
    closes[::3] = np.nan   # Leaves about 240 pairs of neighbouring hours
    assert normal_move(closes) == pytest.approx(0.01, rel=1e-2)
    assert math.isnan(normal_move(closes[:200]))


def test_a_dip_is_measured_from_the_average_of_the_last_hour():
    closes = np.r_[np.full(59, 100.0), 90.0]
    assert dips(closes, 60)[-1] == pytest.approx(90 / (5_990 / 60) - 1)
    assert np.isnan(dips(closes, 60)[:-1]).all() and np.isnan(dips(closes[1:], 60)).all()

    closes[:5] = np.nan
    assert dips(closes, 60)[-1] == pytest.approx(90 / (5_490 / 55) - 1)
    closes[5] = np.nan     # Too little of the hour is known
    assert np.isnan(dips(closes, 60)[-1])


def test_coins_are_ranked_by_a_typical_day_not_a_busy_one():
    volume = {"steady": [5.0] * 30, "spike": [1.0] * 29 + [1e9], "new": [99.0] * 13, "PAXG": [99.0] * 30,
              "gaps": [np.nan] * 10 + [4.0] * 20}
    assert most_traded(volume, 3) == ["steady", "gaps", "spike"]
    assert most_traded(volume, 1) == ["steady"]


@pytest.fixture(scope="module")
def past():
    """40 days of 5-minute history: day 35 is a market-wide crash, day 37 a crash of ETH alone.

    NEW is listed on day 22, so on day 35 it has only traded for 13 full days.
    """
    rng, bars = np.random.default_rng(3), 288 * 40
    out = {}
    for coin in ("BTC", "ETH", "NEW"):
        returns = rng.normal(0, 0.001, bars)
        if coin == "ETH":
            returns[288 * 37 + 100] -= 0.2
        returns[288 * 35 + 100] -= 0.05 if coin == "BTC" else 0.2
        close = 100 * np.exp(np.cumsum(returns))
        open_ = np.r_[100, close[:-1]]
        settled = np.arange(0, bars * 300_000, 8 * HOUR_MS)
        listed = 288 * 22 if coin == "NEW" else 0
        out[coin] = SimpleNamespace(
            time=np.arange(bars)[listed:] * 300_000, open=open_[listed:], close=close[listed:],
            high=np.maximum(open_, close)[listed:], low=np.minimum(open_, close)[listed:],
            volume=np.full(bars - listed, 50.0 if coin == "BTC" else 5.0),
            funding_time=settled, funding_rate=np.zeros(len(settled)))
    return out


def test_history_signals_only_when_the_whole_market_falls(past):
    found = orders(past)
    crash_bar_closes = (288 * 35 + 101) * 300_000

    assert {o.time // DAY_MS for o in found} == {35} and "NEW" not in {o.coin for o in found}
    assert min(o.time for o in found if o.coin == "ETH") == crash_bar_closes
    assert {(o.side, o.fraction, o.exits.max_hold_ms) for o in found} == {(1, 0.025, DAY_MS)}
    with pytest.raises(ValueError, match="needs BTC"):
        orders({"ETH": past["ETH"]})


def test_history_signals_do_not_depend_on_what_came_later(past):
    cut = (288 * 35 + 101) * 300_000
    changed = {}
    for coin, h in past.items():   # From the crash on: wild prices, and ETH suddenly trades the most
        later = h.time >= cut
        wild = np.where(later & (h.time // HOUR_MS % 2 == 0), 1.5, 1.0)
        changed[coin] = SimpleNamespace(time=h.time, close=h.close * wild,
                                        volume=np.where(later, 1.0 if coin == "BTC" else 1e9, h.volume))
    for rule in (Rule(), Rule(coins=1)):
        assert [o for o in orders(changed, rule) if o.time <= cut] == [o for o in orders(past, rule) if o.time <= cut]
    assert "ETH" in {o.coin for o in orders(past)} and "ETH" not in {o.coin for o in orders(past, Rule(coins=1))}


def test_the_strategy_check_can_judge_it(past, tmp_path, capsys):
    for coin, history in past.items():
        np.savez(tmp_path / f"{coin}.npz", **vars(history))
    assert strategy_check.main(["run", "--folder", str(tmp_path), "--strategies", "crash_buyer", "--runs", "20"]) == 0
    printed = capsys.readouterr().out
    assert "3 coins, 5m signals" in printed and "crash_buyer" in printed


# --- the paper account --------------------------------------------------------------------

def test_buys_a_market_wide_crash_and_sells_a_day_later(open_account, exchange):
    buyer, now = open_account()
    exchange.funding = 0.0001
    crash(exchange, sol=0.96)          # SOL falls 4 normal moves, not 6

    now = run(buyer, now, 3)
    (trade,) = trades(buyer)
    assert trade["coin"] == "ETH" and trade["opened_ms"] == now - 3 * MINUTE
    assert trade["quantity"] * trade["entry"] == pytest.approx(50.0)
    assert trade["entry"] == pytest.approx(9.0 * 1.001) and trade["entry_mid"] == pytest.approx(9.0)

    exchange.price["ETH"] = 9.9
    run(buyer, now, 24 * 60)
    (trade,) = trades(buyer)
    assert trade["closed_ms"] == trade["opened_ms"] + DAY_MS
    sold = 9.9 * 0.999
    gross = trade["quantity"] * (sold - trade["entry"])
    fees = FEE * trade["quantity"] * (sold + trade["entry"])
    funding = 24 * 0.0001 * 9.9 * trade["quantity"]
    assert trade["net"] == pytest.approx(gross - fees - funding)
    after = status(buyer.path)
    assert after["cash"] == pytest.approx(2_000 + trade["net"]) and after["value"] == pytest.approx(after["cash"])
    assert (after["closed"], after["open"], after["won"], after["crash_days"]) == (1, 0, 1, 1)
    assert after["average"] == pytest.approx(trade["net"] / 50) and after["book_cost"] == pytest.approx(0.001)


def test_leaves_a_coin_that_crashes_alone(open_account, exchange):
    buyer, now = open_account()
    crash(exchange, btc=0.995)
    run(buyer, now, 30)
    assert trades(buyer) == []


def test_holds_one_position_per_coin_and_no_more_than_the_rule_allows(open_account, exchange):
    buyer, now = open_account()
    crash(exchange)
    now = run(buyer, now, 5)                                   # Prices stay low enough to buy throughout
    assert sorted(t["coin"] for t in trades(buyer)) == ["ETH", "SOL"]

    full = CrashBuyer(buyer.path.with_name("full.sqlite3"), rule=Rule(coins=1), feed=exchange)
    full.coins, full.moves, full._prices = ["ETH", "SOL"], buyer.moves, buyer._prices
    run(full, now, 1)
    assert len(trades(full)) == 1


def test_tries_again_when_the_order_book_is_missing_or_thin(open_account, exchange):
    buyer, now = open_account()
    crash(exchange)
    exchange.silent = {"book"}
    now = run(buyer, now, 1)
    exchange.silent, exchange.depth = set(), 0.001
    now = run(buyer, now, 1)
    assert trades(buyer) == []

    exchange.depth = 1e9
    run(buyer, now, 1)
    assert {t["coin"] for t in trades(buyer)} == {"ETH", "SOL"}


def test_a_restart_keeps_positions_and_does_not_buy_them_twice(open_account, exchange, tmp_path):
    buyer, now = open_account()
    crash(exchange)
    now = run(buyer, now, 2)
    before = trades(buyer)

    again = CrashBuyer(buyer.path, 9_999.0, feed=exchange)     # The balance is only for a new account
    now = run(again, now, 10, calls=6)
    assert trades(again) == before and status(again.path)["start"] == 2_000

    late = before[0]["due_ms"] + 3 * HOUR_MS                   # Down when the position was due
    run(CrashBuyer(buyer.path, feed=exchange), late, 1)
    assert all(t["closed_ms"] == late for t in trades(buyer))


def test_two_copies_on_one_account_do_not_both_trade(open_account, exchange):
    buyer, now = open_account()
    crash(exchange)
    now = run(buyer, now, 1)
    due, book = trades(buyer)[0]["due_ms"], exchange.get_l2_book
    twin = CrashBuyer(buyer.path, feed=Exchange())

    def meanwhile(coin):   # The other copy wakes up while this one is selling
        twin.tick(due + 1)
        return book(coin)
    exchange.get_l2_book = meanwhile
    buyer.tick(due)
    sold = trades(buyer)
    assert len(sold) == 2 and all(t["closed_ms"] == due for t in sold)
    assert status(buyer.path)["cash"] == pytest.approx(2_000 + sum(t["net"] for t in sold))


def test_funding_is_paid_for_every_hour_even_after_a_failed_request(open_account, exchange):
    buyer, now = open_account()
    crash(exchange, sol=1.0)
    exchange.funding = 0.001
    now = run(buyer, now, 1)
    exchange.silent = {"contexts"}
    now = run(buyer, now, 130)                                 # Two hours pass without an answer
    assert trades(buyer)[0]["funding"] == 0
    exchange.silent = set()
    run(buyer, now, 1)
    (trade,) = trades(buyer)
    assert trade["funding"] == pytest.approx(2 * 0.001 * 9.0 * trade["quantity"])


def test_loss_limits_halve_the_size_and_then_stop_for_good(open_account, exchange):
    buyer, now = open_account(fraction=0.5)
    crash(exchange, sol=1.0)                                   # ETH takes half of the account at 9
    now = run(buyer, now, 1)
    exchange.price["ETH"] = 6.0
    now = run(buyer, now, 60)
    down_17 = status(buyer.path)
    assert down_17["value"] / 2_000 == pytest.approx(0.83, abs=0.005) and down_17["size"] == 0.5

    crash(exchange, btc=0.965, eth=0.6, sol=0.5)
    now = run(buyer, now, 1)
    assert trades(buyer)[-1]["coin"] == "SOL"
    assert trades(buyer)[-1]["quantity"] * trades(buyer)[-1]["entry"] == pytest.approx(0.25 * 2_000 * 0.83, rel=0.01)

    exchange.price.update(ETH=3.0, SOL=0.4)
    now = run(buyer, now, 61)
    stopped = status(buyer.path)
    assert stopped["stopped_ms"] and stopped["open"] == 0
    crash(exchange, btc=0.9, eth=0.1, sol=0.1)
    run(buyer, now, 5)
    assert len(trades(buyer)) == 2


def test_a_silent_exchange_is_not_a_crash(open_account, exchange):
    buyer, now = open_account()
    exchange.silent = {"mids"}
    now = run(buyer, now, 10)
    exchange.silent = {"BTC", "ETH", "SOL"}                    # Prices are back, but the gap cannot be filled yet
    crash(exchange)
    now = run(buyer, now, 5)
    assert trades(buyer) == []


def test_history_is_asked_for_again_and_unknown_coins_are_left_out(tmp_path, exchange):
    exchange.silent = {"BTC", "SOL"}
    buyer = CrashBuyer(tmp_path / "account.sqlite3", feed=exchange)
    now = run(buyer, NOON, 8)
    assert buyer.coins == [] and len(exchange.asked) <= 9      # One refusal a minute, not one per call
    now = run(buyer, now, 8)
    assert exchange.asked.count(("SOL", "1h")) == 5 and exchange.asked.count(("ETH", "1h")) == 1

    exchange.silent = {"SOL"}
    run(buyer, now, 5)
    assert sorted(buyer.coins) == ["BTC", "ETH"]


def test_only_perpetuals_are_remembered(open_account, exchange):
    buyer, _ = open_account()
    assert set(buyer._prices) == set(exchange.price)


def test_a_market_order_walks_the_book():
    asks = [{"px": "10", "sz": "2"}, {"px": "11", "sz": "10"}]
    assert take(asks, dollars=20) == (10, 2)
    price, quantity = take(asks, dollars=42)
    assert quantity == pytest.approx(4) and price == pytest.approx(10.5)
    assert take(asks, quantity=4) == (pytest.approx(10.5), pytest.approx(4))
    assert take(asks, quantity=13) is None and take([], dollars=1) is None


# --- the email alarm ----------------------------------------------------------------------

ADDRESS = "https://hc-ping.com/abcdef01-2345-6789-abcd-ef0123456789"   # Made up


class Service:
    """Healthchecks.io with one new check, as its published source code works.  Nobody changed the check's settings."""
    period, grace, guide = DAY_MS, HOUR_MS, ALARM_GUIDE

    def __init__(self):
        self.now, self.status, self.reported, self.started = NOON, "new", None, None
        self.signals, self.emails, self.last, self.answer = [], [], "", None

    def post(self, url, data, timeout):
        assert max(timeout) <= 10, "a silent service must not hold up trading for long"
        if self.answer:
            return self.answer(url)
        address, event = url[:len(ADDRESS)], url[len(ADDRESS):]
        if address != ADDRESS:
            return SimpleNamespace(status_code=200, text="OK (not found)")
        assert event in {"", "/start", "/fail"}
        self.signals.append((self.now, event))
        lines = data.decode().splitlines()
        assert max(len(line) for line in lines if line != self.guide) <= 45 and lines[-1] == self.guide
        self.last = " ".join(" ".join(lines).split())
        if event == "/start":
            self.started = self.now
        else:
            self.reported, self.started = self.now, None
            self.becomes("down" if event == "/fail" else "up", self.now)
        return SimpleNamespace(status_code=200, text="OK\n")

    def becomes(self, status, when):
        if status != self.status and (self.status, status) != ("new", "up"):
            self.emails.append((status.upper(), when, self.last))
        self.status = status

    def wait_until(self, now):
        self.now = now
        due = min(self.reported + self.period, self.started or math.inf) + self.grace if self.status == "up" else math.inf
        if now >= due:
            self.becomes("down", due)


@pytest.fixture
def service(monkeypatch):
    fake = Service()
    monkeypatch.setattr(email_alarm.requests, "post", fake.post)
    return fake


@pytest.fixture
def watched(open_account, service):
    """A crash buyer with an alarm, the time that is now, and a way to let time pass for both it and the service."""
    buyer, now = open_account()
    buyer._checked_ms = now
    email_alarm.file_for(buyer.path).write_text(ADDRESS)

    def live(now, minutes, buyer=buyer):
        for t in range(now, now + minutes * MINUTE, MINUTE):
            service.wait_until(t)
            for second in range(3):
                try:
                    buyer.tick(t + second * 1_000)
                except ArithmeticError:   # Raised by a test; the bot logs such things and goes on
                    pass
        return now + minutes * MINUTE
    return buyer, now, live


def test_an_email_comes_an_hour_after_it_goes_silent(watched, service, exchange):
    buyer, now, live = watched
    crash(exchange)
    now = live(now, 3 * 60)
    assert service.emails == [] and service.status == "up"
    assert len(service.signals) == 2 * 3 * 12                       # Two every five minutes

    last = service.signals[-1][0]                                   # The server is switched off
    service.wait_until(last + HOUR_MS - 1)
    assert service.emails == []
    service.wait_until(last + HOUR_MS)
    ((state, when, text),) = service.emails
    assert (state, when) == ("DOWN", last + HOUR_MS)
    assert "all is well, and it holds ETH, SOL. If the subject says DOWN, nothing was heard" in text and email_alarm.utc(last) in text

    live(last + 3 * HOUR_MS, 15, CrashBuyer(buyer.path, feed=exchange))
    assert [e[0] for e in service.emails] == ["DOWN", "UP"]


def test_a_short_pause_of_the_exchange_is_not_worth_an_email(watched, service, exchange):
    buyer, now, live = watched
    now = live(now, 10)
    exchange.silent = {"mids"}
    now = live(now, 30)
    exchange.silent = set()
    now = live(now, 60)
    assert service.emails == []

    exchange.silent = {"mids"}
    since = now - MINUTE
    now = live(now, 6 * 60)
    ((state, when, text),) = service.emails                         # One, though the signals go on
    assert state == "DOWN" and since + 30 * MINUTE <= when <= since + 36 * MINUTE
    assert "running, but something has been wrong since" in text and "no price check has worked" in text
    failures = [t for t, event in service.signals if event == "/fail"]
    assert len(failures) > 60 and min(np.diff(failures)) == 5 * MINUTE

    exchange.silent = set()
    live(now, 15)
    assert [e[0] for e in service.emails] == ["DOWN", "UP"] and "all is well" in service.emails[1][2]


def test_a_restart_causes_no_email(watched, service, exchange):
    buyer, now, live = watched
    now = live(now, 10)
    live(now, 60, CrashBuyer(buyer.path, feed=exchange))            # It has no price history at first
    assert service.emails == [] and service.signals[-1][0] > now + 50 * MINUTE


def goes_on(buyer, exchange, monkeypatch):
    pass


def cannot_sell(buyer, exchange, monkeypatch):
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE trades SET due_ms = opened_ms")
    exchange.silent = {"book"}


def loses_too_much(buyer, exchange, monkeypatch):
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE account SET cash = 1300")


def loses_too_much_and_cannot_sell(buyer, exchange, monkeypatch):
    loses_too_much(buyer, exchange, monkeypatch)
    exchange.silent = {"book"}


def buys_half_of_too_little(buyer, exchange, monkeypatch):
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE account SET start = 800, cash = 600")    # Down a quarter


def forgets_its_history(buyer, exchange, monkeypatch):
    buyer.moves, buyer._loading_day, exchange.silent = {}, -1, {"BTC"}


def has_yesterdays_history(buyer, exchange, monkeypatch):
    buyer._ranked_day -= 1
    buyer._loading_day, exchange.silent = -1, {"contexts"}


def gets_no_history(buyer, exchange, monkeypatch):
    has_yesterdays_history(buyer, exchange, monkeypatch)
    buyer._ranked_day -= 1


def cannot_ask(buyer, exchange, monkeypatch):
    monkeypatch.setattr(exchange, "get_all_mids", lambda: 1 / 0)


def cannot_act(buyer, exchange, monkeypatch):
    monkeypatch.setattr(buyer, "_act", lambda *_: 1 / 0)


@pytest.mark.parametrize("trouble, words", [
    (goes_on, None),
    (cannot_sell, "it could not sell in time: ETH, SOL"),
    (loses_too_much, "it has stopped for good"),
    (loses_too_much_and_cannot_sell, "it could not sell in time: ETH, SOL"),
    (buys_half_of_too_little, "too small for the exchange's smallest order, $10"),
    (forgets_its_history, "too little price history"),
    (has_yesterdays_history, None),
    (gets_no_history, "no new price history"),
    (cannot_ask, "no price check has worked"),
    (cannot_act, "no price check has worked"),
])
def test_an_email_says_what_is_wrong(watched, service, exchange, monkeypatch, trouble, words):
    buyer, now, live = watched
    crash(exchange)
    now = live(now, 10)
    trouble(buyer, exchange, monkeypatch)
    live(now, 2 * 60)
    if words is None:
        assert service.emails == []
    else:
        ((state, when, text),) = service.emails
        assert state == "DOWN" and words in text and when < now + 100 * MINUTE


def test_only_another_kind_of_trouble_causes_another_email(watched, service):
    """Else something harmless that goes on for a week would hide that a coin cannot be sold."""
    buyer, now, _ = watched
    alarm, minute = alarm_for(buyer.path), 0

    def emails(minutes, *troubles):
        """What was sent while these were reported in turn, one each minute."""
        nonlocal minute
        service.emails.clear()
        for n in range(minutes):
            service.wait_until(now + minute * MINUTE)
            alarm.beat(service.now, lambda _: (troubles[n % len(troubles)], "nothing"))
            minute += 1
        return [(state, text.split(": ", 1)[1].split(". What")[0] if state == "DOWN" else "") for state, _, text in service.emails]

    locked = "buying is locked: books cost 0.66%", "buying is locked: books cost 0.67%"
    worse = "it could not sell in time: ETH", "no price check has worked"
    assert emails(10, "") == [] and emails(29, *locked) == []
    assert emails(300, *locked) in ([("DOWN", locked[0])], [("DOWN", locked[1])])
    began = service.now
    assert emails(29, *worse) == [] and emails(100, *locked) == [] and emails(29, *worse) == []      # Not for half an hour
    up, down = emails(1, *worse[::-1])
    assert up == ("UP", "") and down[0] == "DOWN" and down[1] in worse
    told, other = down[1], worse[1 - worse.index(down[1])]
    since = f"wrong since {email_alarm.utc(began + 129 * MINUTE)}: {told}"
    assert since in service.last and emails(300, told, told, other) == [] and since in service.last
    ((state, _),) = emails(10, "")
    assert state == "UP" and "all is well" in service.last
    assert emails(29, told) == [] and emails(9, told) == [("DOWN", told)]


@pytest.mark.parametrize("answer", [
    lambda url: (_ for _ in ()).throw(requests.ConnectionError(f"no route to {url}")),
    lambda url: (_ for _ in ()).throw(OSError(f"{url} is broken")),
    lambda url: SimpleNamespace(status_code=200, text="OK (rate limited)"),
    lambda url: SimpleNamespace(status_code=200, text="OK (not found)"),
    lambda url: SimpleNamespace(status_code=503, text="OK"),
    lambda url: SimpleNamespace(status_code=200, text=f"Blocked: {url}"),
])
def test_a_broken_alarm_does_not_disturb_trading(watched, service, exchange, answer, caplog):
    buyer, now, live = watched
    crash(exchange, sol=1.0)
    service.answer = answer
    with caplog.at_level(logging.WARNING):
        now = live(now, 10)
    assert [t["coin"] for t in trades(buyer)] == ["ETH"]
    said = [r for r in caplog.records if "the email alarm" in r.getMessage()]
    assert len(said) == 10 and not any(r.exc_info for r in said)    # Tried once a minute, and one line each time
    assert ADDRESS[-36:] not in caplog.text                         # Whoever knows it can silence the alarm
    service.answer = None                                           # It recovers by itself
    live(now, 1)
    assert [event for _, event in service.signals] == ["", "/start"]


def test_when_it_cannot_see_how_it_is_doing_it_goes_on_trading_and_says_so(watched, service, exchange, monkeypatch, caplog):
    buyer, now, live = watched
    crash(exchange, sol=1.0)
    monkeypatch.setattr(buyer, "_report", lambda now: {}[now])
    live(now, 40)
    assert [t["coin"] for t in trades(buyer)] == ["ETH"] and "cannot see how it is doing" in caplog.text
    ((state, _, text),) = service.emails
    assert state == "DOWN" and "it cannot see how it is doing: KeyError" in text


def test_a_fault_in_the_alarm_itself_does_not_disturb_trading(watched, exchange, monkeypatch, caplog):
    buyer, now, live = watched
    crash(exchange, sol=1.0)
    monkeypatch.setattr(buyer.alarm, "_send", lambda *_: {}["fault"])
    live(now, 10)
    assert [t["coin"] for t in trades(buyer)] == ["ETH"] and "the email alarm failed" in caplog.text


def test_without_an_alarm_nothing_is_sent(watched, service, exchange):
    buyer, now, live = watched
    now = live(now, 10)
    email_alarm.file_for(buyer.path).unlink()
    service.signals.clear()
    now = live(now, 30)
    exchange.silent = {"mids"}
    now = live(now, 90)
    assert service.signals == []
    email_alarm.file_for(buyer.path).write_text(ADDRESS)            # Set up in the middle of some trouble
    now = live(now, 25)
    assert service.signals == []                                    # It only counts from now on
    live(now, 10)
    assert [event for _, event in service.signals][:2] == ["", "/fail"]


def test_trouble_is_told_although_the_test_email_of_the_set_up_said_down_already(watched, service, exchange):
    buyer, now, live = watched
    exchange.silent = {"mids"}
    service.now = now
    email_alarm.file_for(buyer.path).unlink()
    alarm_for(buyer.path).arm(ADDRESS)
    live(now, 60)
    assert [state for state, *_ in service.emails] == ["DOWN", "UP", "DOWN"]
    assert "no price check has worked" in service.emails[-1][2]


def test_setting_up_the_alarm(watched, service, exchange, monkeypatch, capsys):
    buyer, now, live = watched
    file = email_alarm.file_for(buyer.path)
    file.unlink()
    service.wait_until(now)

    def set_up(*typed):
        answers = iter(typed)
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        assert command.main(["alarm", "--file", str(buyer.path)]) == 0
        return capsys.readouterr().out

    assert "Nothing was changed" in set_up("") and not file.exists()
    unknown = ADDRESS.replace("abcdef01", "00000000")
    said = set_up("someone@example.org", unknown, "")
    assert "36 letters" in said and "does not know this address" in said and not file.exists() and service.emails == []

    page = f"  https://healthchecks.io/checks/{ADDRESS[-36:].upper()}/details/ "   # Copied from the browser instead
    assert "The alarm is set" in set_up(page)
    assert file.read_text() == ADDRESS and file.stat().st_mode & 0o777 == 0o600
    ((state, _, text),) = service.emails
    assert state == "DOWN" and "only a test" in text
    now = live(now, 2)
    assert [e[0] for e in service.emails] == ["DOWN", "UP"]         # The running crash buyer has found the address

    set_up(unknown, "")                                             # A mistake keeps the old one
    assert file.read_text() == ADDRESS
    set_up(ADDRESS)                                                 # Setting it up again tests it again,
    set_up(ADDRESS)                                                 # also when the alarm is still on
    assert [e[0] for e in service.emails] == ["DOWN", "UP", "DOWN", "UP", "DOWN"]
    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError))
    assert command.main(["alarm", "--file", str(buyer.path)]) == 0 and "docker exec -it" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no account"):
        command.main(["alarm", "--file", str(buyer.path) + ".missing"])


def test_status_says_whether_the_alarm_works(watched, service, exchange, monkeypatch, capsys):
    buyer, now, live = watched
    file, touch = email_alarm.file_for(buyer.path), os.utime

    def shown(at):
        monkeypatch.setattr(command.time, "time", lambda: at / 1000)
        command.main(["status", "--file", str(buyer.path)])
        return capsys.readouterr().out

    # Files get the real time, so move it to the made-up one
    monkeypatch.setattr(email_alarm.os, "utime", lambda path: touch(path, (service.now / 1000, service.now / 1000)))
    now = live(now, 12)
    assert "Email alarm: on" in shown(now)
    service.answer = lambda url: SimpleNamespace(status_code=200, text="OK (not found)")
    broken = now
    now = live(now, 20)
    assert "Email alarm: NOT WORKING since" in shown(now) and command._day(broken)[:15] in shown(now)
    late = shown(now + HOUR_MS)                                     # It does not run at all: then the email is on its way
    assert "NOT RUNNING" in late and "Email alarm: on" in late
    file.unlink()
    assert f"Email alarm: off. How to set it up: {ALARM_GUIDE}" in shown(now)


class Rounds:
    """Stops the program after some rounds instead of waiting for a signal.  Each takes half a minute."""

    def __init__(self, count, monkeypatch):
        self.left, self.now = count, 1_000.0
        monkeypatch.setattr(command.threading, "Event", lambda: self)
        monkeypatch.setattr(command.signal, "signal", lambda *_: None)
        monkeypatch.setattr(command.time, "monotonic", lambda: self.now)

    def wait(self, _seconds):
        self.left, self.now = self.left - 1, self.now + 30
        return self.left < 0


def test_the_dashboard_hears_how_it_goes_but_no_secret(open_account, exchange, tmp_path, monkeypatch):
    buyer, now = open_account()
    crash(exchange)
    now = run(buyer, now, 1)
    email_alarm.file_for(buyer.path).write_text(ADDRESS)
    folder, writes, write = tmp_path / "shown", [], crash_report.write
    folder.mkdir()
    monkeypatch.setenv("CRASH_BUYER_STATUS_DIR", str(folder))
    monkeypatch.setattr(command, "CrashBuyer", lambda *_: SimpleNamespace(tick=lambda: None, money="paper", path=buyer.path))
    monkeypatch.setattr(command.time, "time", lambda: now / 1000)
    monkeypatch.setattr(crash_report, "write", lambda *a: (writes.append(a), write(*a)))
    Rounds(5, monkeypatch)
    assert command.main(["run", "--file", str(buyer.path)]) == 0
    assert len(writes) == 3 and [f.name for f in folder.iterdir()] == ["paper.json"]    # Once a minute, whole files only
    text = (folder / "paper.json").read_text()
    assert ADDRESS not in text and email_alarm.ID.search(text) is None
    seen = crash_report.read(folder / "paper.json", now)
    assert seen["alarm_mark"] == email_alarm.mark(ADDRESS + "\n") != email_alarm.mark(ADDRESS[:-1])
    assert seen["running"] and seen["trades"] == trades(buyer) and len(seen["trades"]) == 2
    assert seen["lock"] == ["the paper account has finished 0 of 3 crash days"]
    assert not crash_report.read(folder / "paper.json", now + 10 * MINUTE)["running"]


def test_it_goes_on_when_the_dashboard_cannot_be_told(open_account, tmp_path, monkeypatch, caplog):
    buyer, _ = open_account()
    ticks = []
    monkeypatch.setenv("CRASH_BUYER_STATUS_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(command, "CrashBuyer", lambda *_: SimpleNamespace(tick=lambda: ticks.append(1), money="paper", path=buyer.path))
    Rounds(4, monkeypatch)
    assert command.main(["run", "--file", str(buyer.path)]) == 0 and len(ticks) == 4
    assert "The dashboard cannot be told" in caplog.text


def test_status_tells_of_late_sales_and_missing_history(open_account, exchange, monkeypatch, capsys):
    buyer, now = open_account()
    crash(exchange)
    run(buyer, now, 1)
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE trades SET due_ms = opened_ms")
        db.execute("UPDATE account SET btc_dip = NULL")
    monkeypatch.setattr(command.time, "time", lambda: now / 1000 + 600)
    command.main(["status", "--file", str(buyer.path)])
    printed = capsys.readouterr().out
    assert "LATE: it could not sell ETH, SOL in time" in printed and "Not ready to buy" in printed


def test_the_link_in_the_emails_leads_to_the_guide():
    def headings(file):
        return {h.lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", (ROOT / file).read_text(), re.M)}

    assert ALARM_GUIDE.split("#")[1] in headings("README.md") and len(ALARM_GUIDE) < 65
    assert "(docs/crash-buyer.md#email-alarm)" in (ROOT / "README.md").read_text() and "email-alarm" in headings("docs/crash-buyer.md")


# --- running it ---------------------------------------------------------------------------

def test_status_command(open_account, exchange, capsys):
    buyer, now = open_account()
    with pytest.raises(SystemExit, match="no account"):
        command.main(["status", "--file", str(buyer.path) + ".missing"])
    with pytest.raises(SystemExit, match="at least 1,200"):
        command.main(["run", "--file", str(buyer.path), "--balance", "500"])
    crash(exchange, sol=1.0)
    run(buyer, now, 24 * 60 + 2)
    assert command.main(["status", "--file", str(buyer.path)]) == 0
    printed = capsys.readouterr().out
    assert "1 finished trades on 1 crash days, 0 open" in printed and "LATE" not in printed
    assert "NOT RUNNING" in printed and "buying starts at -1.00%" in printed


def test_the_bot_starts_it_unless_it_is_turned_off(monkeypatch):
    import main

    monkeypatch.setattr(main.health_registry, "register", lambda *args, **kwargs: None)
    for enabled in (True, False):
        monkeypatch.setattr(config, "CRASH_BUYER_ENABLED", enabled)
        bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
        started = {}
        bot.task_runner = SimpleNamespace(register=lambda name, target, **kwargs: started.update({name: target}))
        bot.container = SimpleNamespace(options_scanner=None)
        bot._register_background_tasks()
        assert ("bg-crash-buyer" in started) is ("bg-crash-buyer" in bot._startup_background_task_names) is enabled
    assert path_for().exists() and str(path_for()).endswith(".crash_buyer.sqlite3")


ROOT = Path(__file__).resolve().parent.parent


def test_the_small_container_uses_the_bots_own_versions():
    small = (ROOT / "deploy/crash-buyer/Dockerfile").read_text()
    base = r"^FROM (\S+@sha256:[0-9a-f]{64})"
    assert re.search(base, small, re.M).group(1) == re.search(base, (ROOT / "Dockerfile").read_text(), re.M).group(1)
    locked = set(re.findall(r"^([\w.-]+)==", (ROOT / "requirements.lock").read_text(), re.M))
    packages = set(re.search(r"set\('([^']+)'", small).group(1).replace("\\", " ").split())
    assert {"numpy", "requests", "eth-account", "msgpack"} <= packages <= locked and "--require-hashes" in small
