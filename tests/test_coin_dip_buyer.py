"""The coin dip buyer buys what the table says, holds it for a day, keeps honest books on paper, and survives pauses."""
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

import config
from scripts import coin_dip_buyer as command
from src.backtest import moment_study
from src.signals import moments
from src.signals.moments import LEAST, PLACES, SHARE, Moment, expected
from src.trading import coin_dip_buyer as module
from src.trading.coin_dip_buyer import CoinDipBuyer, path_for, status

SECOND, MINUTE, HOUR, DAY = 1_000, 60_000, 3_600_000, 86_400_000
NOON = moment_study._ms("2027-03-10") + 12 * HOUR
FEE = 0.00045
SPREAD = 0.0002
COINS = ("BTC", "ETH", "DOGE", "kPEPE", "SOL", "ARB")


class Exchange:
    """Stands in for Hyperliquid: one price an hour for each coin, 100 until a test changes it."""

    def __init__(self, coins=COINS):
        self.now, self.rate, self.silent, self.asked = NOON, 0.0, set(), []
        self.changes = {coin: [] for coin in coins}          # (hour, price) from then on
        self.volume = {coin: 1e6 * (len(coins) - i) for i, coin in enumerate(coins)}
        self.born, self.gone = {}, {}

    def falls(self, coin, share, hour=0):
        """Within one hour, ``hour`` hours after noon."""
        at = NOON // HOUR + hour
        self.changes[coin].append((at, self.at(coin, at) * (1 - share)))

    def at(self, coin, hour):
        return next((price for since, price in reversed(self.changes[coin]) if since <= hour), 100.0)

    def there(self, coin, hour):
        return self.born.get(coin, 0) <= hour < self.gone.get(coin, 1e9)

    def get_all_mids(self):
        hour = self.now // HOUR
        return {} if "mids" in self.silent else {
            **{coin: self.at(coin, hour) for coin in self.changes if self.there(coin, hour)}, "@1": 1.0, "#10": .5, "PAXG": 4_000.0}

    def get_asset_contexts(self):
        return {} if "contexts" in self.silent else {
            **{coin: {"day_volume": self.volume[coin], "oracle_price": self.at(coin, self.now // HOUR), "funding": str(self.rate)}
               for coin in self.changes if self.there(coin, self.now // HOUR)},
            "PAXG": {"day_volume": 1e12, "oracle_price": 4_000.0, "funding": "0"}}

    def get_candles(self, coin, interval, start_time, end_time):
        assert interval == "1h" and end_time == self.now
        self.asked.append(coin)
        if "candles" in self.silent or coin in self.silent:
            return []
        hours = [h for h in range(start_time // HOUR, self.now // HOUR) if self.there(coin, h + 1)]
        rows = [{"t": h * HOUR, "c": str(self.at(coin, h + 1)), "v": str(self.volume[coin] / 24 / self.at(coin, h + 1))} for h in hours]
        return rows + [{"t": self.now // HOUR * HOUR, "c": "1e9", "v": "1e9"}] if rows else []     # The running hour must not count

    def get_l2_book(self, coin):
        if "book" in self.silent or not self.there(coin, self.now // HOUR):
            return None
        price = self.at(coin, self.now // HOUR)
        return {"levels": [[{"px": repr(price * (1 - SPREAD)), "sz": "1e9"}], [{"px": repr(price * (1 + SPREAD)), "sz": "1e9"}]]}


def minutes(buyer, count):
    """Calls it three times a minute, as the bot does."""
    for _ in range(count * 3):
        buyer.tick(buyer.feed.now)
        buyer.feed.now += 20 * SECOND
    return status(buyer.path, buyer.feed.now)


def hours(buyer, count=1):
    """On to the first minutes of later hours.  The quiet minutes in between are left out."""
    for _ in range(count):
        buyer.feed.now = (buyer.feed.now // HOUR + 1) * HOUR
        tell(buyer, "UPDATE account SET seen_ms = ?", buyer.feed.now - 20 * SECOND)
        settle(buyer)
    return status(buyer.path, buyer.feed.now)


def settle(buyer):
    """Until it has asked for everything it wants to know, and looked once more."""
    minutes(buyer, 2)
    while buyer._todo or buyer._asked_day != buyer.feed.now // DAY:
        minutes(buyer, 1)
    return minutes(buyer, 1)


def tell(buyer, query, *values):
    with sqlite3.connect(buyer.path) as db:
        return db.execute(query, values).fetchall()


@pytest.fixture
def start(tmp_path, monkeypatch):
    """An account that has loaded its prices, in a market where nothing happens."""
    def begin(exchange=None, balance=2_000.0):
        feed = exchange or Exchange()
        feed.now = NOON - 2 * HOUR + 7 * MINUTE
        monkeypatch.setattr(module.clock_provider, "unix_ms", lambda: feed.now)
        buyer = CoinDipBuyer(tmp_path / "account.sqlite3", balance, feed)
        settle(buyer)
        hours(buyer)
        return buyer
    return begin


# ── Buying and selling ────────────────────────────────────────────

def test_it_buys_after_a_deep_fall_and_sells_a_day_later(start):
    buyer = start()
    assert status(buyer.path, buyer.feed.now)["state"] == "running" and status(buyer.path, buyer.feed.now)["trades"] == []
    buyer.feed.rate = .0001
    buyer.feed.falls("DOGE", .35)
    s = hours(buyer)
    trade, = s["trades"]
    average = (19 * 100 + 65) / 20
    assert (trade["coin"], trade["opened_ms"], trade["due_ms"]) == ("DOGE", NOON, NOON + DAY)
    assert (trade["week"], trade["distance"]) == (pytest.approx(-.35), pytest.approx(65 / average - 1))
    assert trade["expected"] == expected(Moment(-.35, 65 / average - 1)) >= LEAST
    assert trade["entry"] == pytest.approx(65 * (1 + SPREAD)) and trade["quantity"] * trade["entry"] == pytest.approx(2_000 * SHARE)

    buyer.feed.falls("DOGE", -.20, hour=10)                                    # A fifth up again, and then nothing
    assert hours(buyer, 23)["open"] == 1
    s = hours(buyer)
    trade, = s["trades"]
    assert (s["open"], s["closed"], s["won"], trade["closed_ms"]) == (0, 1, 1, NOON + DAY)
    bought, sold = 65 * (1 + SPREAD), 78 * (1 - SPREAD)
    quantity = 2_000 * SHARE / bought
    funding = quantity * .0001 * (65 * 9 + 78 * 15)                            # Every full hour, at the price of that hour
    net = quantity * (sold - bought) - FEE * quantity * (bought + sold) - funding
    assert trade["funding"] == pytest.approx(funding) and trade["net"] == pytest.approx(net)
    assert s["value"] == s["cash"] == pytest.approx(2_000 + net) and s["average"] == pytest.approx(net / 50)


@pytest.mark.parametrize("share, week_before", [(.05, 100), (.12, 100), (-.35, 100), (.35, None)])
def test_it_leaves_everything_else_alone(start, share, week_before):
    """A small fall, a rise, and a coin that is too young to have been there a week ago."""
    exchange = Exchange()
    if week_before is None:
        exchange.born["DOGE"] = NOON // HOUR - 160
    buyer = start(exchange)
    buyer.feed.falls("DOGE", share)
    s = hours(buyer)
    assert s["trades"] == [] and max(coin["expected"] or 0 for coin in s["coins"]) < LEAST


def test_the_best_go_first_and_twenty_coins_are_the_most(start):
    coins = ("BTC", *(f"C{i}" for i in range(28)))
    buyer = start(Exchange(coins))
    falls = {coin: .31 + .01 * (i * 11 % 28) for i, coin in enumerate(coins[1:])}     # 31% to 58%, in no order
    for coin, share in falls.items():
        buyer.feed.falls(coin, share)
    s = hours(buyer)
    told = {coin: expected(Moment(-share, (1 - share) / (1 - share / 20) - 1)) for coin, share in falls.items()}
    assert len(set(told.values())) == 2
    assert [t["coin"] for t in s["trades"]] == sorted(falls, key=lambda coin: (-told[coin], -falls[coin]))[:PLACES]
    assert hours(buyer, 3)["open"] == PLACES                                   # And none of them twice


def test_a_coin_that_would_be_bought_again_is_kept_for_another_day(start):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    buyer.feed.falls("DOGE", .20, hour=24)
    hours(buyer, 24)
    fees = status(buyer.path, buyer.feed.now)["trades"][0]["fees"]
    trade, = hours(buyer)["trades"]
    assert trade["closed_ms"] is None and trade["due_ms"] == NOON + 2 * DAY and trade["fees"] == fees
    hours(buyer, 23)
    trade, = hours(buyer)["trades"]
    assert trade["closed_ms"] == NOON + 2 * DAY


def test_only_the_most_traded_coins_of_the_last_month_count(start, monkeypatch):
    monkeypatch.setattr(module, "MOST_TRADED", 3)
    buyer = start()
    assert {coin["coin"] for coin in status(buyer.path)["coins"]} == {"BTC", "ETH", "DOGE"}      # Gold is no coin
    for coin in ("DOGE", "ARB"):
        buyer.feed.falls(coin, .35)
    assert [t["coin"] for t in hours(buyer)["trades"]] == ["DOGE"]
    buyer.feed.volume["ARB"] = 1e9
    hours(buyer, 24)
    assert {coin["coin"] for coin in status(buyer.path)["coins"]} == {"BTC", "ETH", "ARB"}
    # Sold after its day all the same.  The new list takes a while after midnight, so it counts from one o'clock.
    assert [(t["coin"], t["opened_ms"], t["closed_ms"]) for t in status(buyer.path)["trades"]] == [
        ("DOGE", NOON, NOON + DAY), ("ARB", NOON + 13 * HOUR, None)]


# ── When something does not work ──────────────────────────────────

@pytest.mark.parametrize("silent", ["mids", "book"])
def test_what_the_exchange_does_not_answer_is_asked_again(start, silent):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    buyer.feed.silent.add(silent)
    assert hours(buyer)["trades"] == []
    buyer.feed.silent.clear()
    trade, = settle(buyer)["trades"]
    assert NOON + 3 * MINUTE <= trade["opened_ms"] < NOON + 8 * MINUTE and trade["due_ms"] == NOON + DAY

    hours(buyer, 23)
    buyer.feed.silent.add(silent)
    assert hours(buyer, 1)["open"] == 1
    buyer.feed.silent.clear()
    assert minutes(buyer, 1)["trades"][0]["closed_ms"] == NOON + DAY + 3 * MINUTE


def test_without_funding_rates_the_hour_waits(start):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    hours(buyer)
    buyer.feed.rate = .0001
    buyer.feed.silent.add("contexts")
    hours(buyer, 3)
    assert tell(buyer, "SELECT funding FROM trades") == [(0,)]
    buyer.feed.silent.clear()
    trade, = minutes(buyer, 1)["trades"]
    assert trade["funding"] == pytest.approx(3 * .0001 * 65 * trade["quantity"])


def test_after_a_pause_it_asks_for_the_hours_that_it_missed(start):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    hours(buyer)
    buyer.feed.falls("ETH", .35, hour=25)
    buyer.feed.now = NOON + 26 * HOUR + 30 * MINUTE
    assert status(buyer.path, buyer.feed.now)["state"] == "not running"
    again = CoinDipBuyer(buyer.path, 2_000.0, buyer.feed)
    minutes(again, 1)
    s = status(buyer.path, buyer.feed.now)
    assert (s["state"], s["trades"][0]["closed_ms"]) == ("running", NOON + 26 * HOUR + 30 * MINUTE)       # Late rather than not
    s = minutes(again, 8)
    assert [(t["coin"], t["closed_ms"] is None) for t in s["trades"]] == [("DOGE", False), ("ETH", True)]
    assert s["trades"][1]["week"] == pytest.approx(-.35)


def test_a_coin_without_past_prices_is_given_up_for_the_day(start):
    exchange = Exchange()
    exchange.silent.add("ARB")
    buyer = start(exchange)
    assert exchange.asked.count("ARB") == module.MAX_TRIES and "ARB" not in {coin["coin"] for coin in status(buyer.path)["coins"]}
    exchange.silent.clear()
    hours(buyer, 14)
    assert "ARB" in {coin["coin"] for coin in status(buyer.path)["coins"]}


def test_after_an_outage_of_hours_it_asks_again(start):
    buyer = start()
    buyer.feed.silent.add("candles")
    buyer.feed.now = NOON + 2 * HOUR + 5 * MINUTE
    buyer.feed.asked.clear()
    minutes(buyer, 50)
    assert len(buyer.feed.asked) == module.MAX_TRIES * len(COINS)              # Then it leaves the exchange alone until three o'clock
    assert status(buyer.path, buyer.feed.now)["decided_ms"] == NOON - HOUR
    minutes(buyer, 8)
    buyer.feed.silent.clear()
    buyer.feed.falls("DOGE", .35, hour=3)
    s = minutes(buyer, 8)
    assert (s["state"], s["decided_ms"], s["open"]) == ("running", NOON + 3 * HOUR, 1)


def test_a_coin_that_the_exchange_drops_is_settled_at_its_last_price(start):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    hours(buyer)
    buyer.feed.falls("DOGE", .10, hour=5)
    buyer.feed.gone["DOGE"] = NOON // HOUR + 8
    s = hours(buyer, 24)
    assert s["open"] == 1                                                      # It may come back within the hour
    trade = hours(buyer, 2)["trades"][0]
    assert trade["exit"] == trade["exit_mid"] == pytest.approx(65 * .9)


def test_restarts_and_a_second_copy_change_nothing(start):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    copies = [buyer, *(CoinDipBuyer(buyer.path, 5_000.0, buyer.feed) for _ in range(2))]
    buyer.feed.now = NOON
    tell(buyer, "UPDATE account SET seen_ms = ?", NOON - 20 * SECOND)
    for _ in range(6):
        for copy in copies:
            copy.tick(buyer.feed.now)
        buyer.feed.now += 20 * SECOND
    s = status(buyer.path, buyer.feed.now)
    assert len(s["trades"]) == 1 and s["start"] == 2_000


# ── The loss limits ───────────────────────────────────────────────

def test_half_size_after_15_percent_and_the_end_after_30(start):
    buyer = start()
    tell(buyer, "UPDATE account SET cash = 1690")
    buyer.feed.falls("DOGE", .35)
    hours(buyer)
    assert tell(buyer, "SELECT quantity * entry, size FROM trades, account") == [(pytest.approx(1_690 * SHARE / 2, rel=1e-3), .5)]
    tell(buyer, "UPDATE account SET cash = 1860")
    hours(buyer)
    assert tell(buyer, "SELECT size FROM account") == [(1,)]
    tell(buyer, "UPDATE account SET cash = 1390")
    buyer.feed.falls("ETH", .35, hour=2)
    s = hours(buyer)
    assert (s["state"], s["open"], s["closed"]) == ("stopped", 0, 1)           # Sold at once, and nothing bought
    assert hours(buyer, 3)["closed"] == 1


# ── What others see ───────────────────────────────────────────────

def test_the_states(tmp_path, monkeypatch):
    feed = Exchange()
    monkeypatch.setattr(module.clock_provider, "unix_ms", lambda: feed.now)
    feed.silent.add("candles")
    buyer = CoinDipBuyer(tmp_path / "new.sqlite3", 2_000.0, feed)
    assert status(buyer.path, feed.now)["state"] == "starting" and status(buyer.path, feed.now + 4 * MINUTE)["state"] == "not running"
    assert minutes(buyer, 2)["state"] == "starting"
    assert minutes(buyer, 90)["state"] == "stuck"
    feed.silent.clear()
    feed.now += DAY                                                            # It gave up for the day, and has been off since
    assert minutes(buyer, 2)["state"] == "starting" and settle(buyer)["state"] == "running"
    assert minutes(buyer, 75)["state"] == "running"
    feed.silent.add("book")
    feed.falls("DOGE", .35, hour=(feed.now - NOON) // HOUR + 1)
    for _ in range(2):
        hours(buyer)
    assert minutes(buyer, 35)["state"] == "stuck"                              # One that it cannot buy holds up the decision


def test_the_command_shows_and_closes_the_account(start, monkeypatch, capsys):
    buyer = start()
    buyer.feed.falls("DOGE", .35)
    hours(buyer)
    monkeypatch.setattr(command, "status", lambda path: status(path, buyer.feed.now))
    monkeypatch.setattr(command.time, "time", lambda: buyer.feed.now / 1000)
    here = ["--file", str(buyer.path)]
    assert command.main(["status", *here]) == 0
    said = capsys.readouterr().out
    for words in ("Paper account: $", "1 of 6 coins at a good moment at 2027-03-10 12:00 UTC", "DOGE", "(-35% in a week, 34% below its average)",
                  "2027-03-10 12:00  $50 of DOGE at 65.013", "held until 2027-03-11 12:00"):
        assert words in said, said
    assert command.main(["close", *here]) == 0 and "within a minute" in capsys.readouterr().out
    assert minutes(buyer, 1)["open"] == 0
    command.main(["status", *here])
    said = capsys.readouterr().out
    assert "Stopped for good on 2027-03-10 12:0" in said and "Finished trades: 1, 0% won" in said
    buyer.feed.now += HOUR
    command.main(["status", *here])
    command.main(["close", *here])
    said = capsys.readouterr().out
    assert "NOT RUNNING: last look" in said and "NOT RUNNING now" in said
    with pytest.raises(SystemExit, match="no account at"):
        command.main(["status", "--file", str(buyer.path) + "x"])


def test_the_check_command_learns_tests_and_writes(monkeypatch, tmp_path, capsys):
    """With made-up prices that fall deep now and then and always recover within a day."""
    rng, steps, prices = np.random.default_rng(3), 1_500 * 24, {}
    for i in range(6):
        level = 100 * np.exp(np.cumsum(rng.normal(0, .002, steps)))
        for hour in range(500 + 37 * i, steps - 30, 400):
            level[hour:hour + 20] *= np.linspace(.8, 1, 20)
        opens = np.r_[level[0], level[:-1]]
        prices[f"C{i}"] = {
            "time": moment_study._ms("2020-01-01") + np.arange(steps) * HOUR, "open": opens, "close": level, "high": np.maximum(opens, level),
            "low": np.minimum(opens, level), "dollars": np.full(steps, 1e6), "funding_time": np.array([], int), "funding_rate": np.array([])}
    monkeypatch.setattr(moment_study, "download", lambda folder: None)
    monkeypatch.setattr(moment_study, "load", lambda folder: prices)
    monkeypatch.setattr(moment_study, "listed", lambda: {name: (0, 10**14) for name in prices})
    judged = moment_study.judge
    monkeypatch.setattr(moment_study, "judge", lambda p, buys, start, split: judged(p, buys, "2021-06-01", "2022-10-01", runs=20))
    monkeypatch.setattr(moment_study, "runs_needed", lambda *_: 20)
    monkeypatch.setattr(moment_study, "TRIED", 1)
    monkeypatch.setattr(command, "FILE", tmp_path / "moments.json")
    assert command.main(["check", "--folder", str(tmp_path), "--write"]) == 0
    said = capsys.readouterr().out
    assert said.count("PASS") == 2 and "in random directions: 0 of 20 did as well" in said and "said 1.5% or more" in said
    assert (tmp_path / "moments.json").stat().st_size > 1_000


def test_the_account_makes_the_trades_that_were_checked(start):
    """The same falls through the study and through the account: the same coins, bought and sold at the same hours."""
    exchange, rng = Exchange(), np.random.default_rng(5)
    for coin in COINS[1:]:
        for hour in range(int(rng.integers(0, 20)), 90, 31):
            exchange.falls(coin, deep := rng.uniform(.25, .45), hour=hour)
            exchange.falls(coin, 1 - 1 / (1 - deep), hour=hour + int(rng.integers(8, 30)))
    buyer = start(exchange)
    s = hours(buyer, 100)
    first, last = NOON // HOUR - 40 * 24, NOON // HOUR + 99
    prices = {}
    for coin in COINS:
        level = np.array([exchange.at(coin, hour) for hour in range(first, last + 1)])
        prices[coin] = {"time": np.arange(first, last) * HOUR, "open": level[:-1], "close": level[1:], "dollars": np.full(len(level) - 1, exchange.volume[coin] / 24),
                        "funding_time": np.array([], int), "funding_rate": np.array([])}
    found = moment_study.hours(prices)
    table = np.array(moments.table()["long"]).ravel()
    wanted, free = [], {}
    for order in moment_study.orders(found, table[moment_study.cells(found)]):
        if order.time < NOON - 2 * HOUR or order.time < free.get(order.coin, 0):
            continue
        if order.time == free.get(order.coin):                                 # Due, and a good moment again: it is kept
            wanted[[coin for coin, *_ in wanted].index(order.coin)][2] += DAY
        else:
            wanted.append([order.coin, order.time, order.time + DAY])
        free[order.coin] = order.time + DAY
    over = [trade for trade in wanted if trade[2] <= NOON + 75 * HOUR]
    assert len(over) >= 4 and [[t["coin"], t["opened_ms"], t["closed_ms"]] for t in s["trades"]][:len(over)] == over


def test_the_bot_starts_it_unless_it_is_turned_off(monkeypatch):
    import main

    monkeypatch.setattr(main.health_registry, "register", lambda *args, **kwargs: None)
    for enabled in (True, False):
        monkeypatch.setattr(config, "COIN_DIP_BUYER_ENABLED", enabled)
        bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
        started = {}
        bot.task_runner = SimpleNamespace(register=lambda name, target, **kwargs: started.update({name: target}))
        bot.container = SimpleNamespace(polymarket=None, options_scanner=None)
        bot._register_background_tasks()
        name = "bg-coin-dip-buyer"
        assert (name in started) is (name in bot._startup_background_task_names) is enabled
    assert path_for().exists() and str(path_for()).endswith(".coin_dip_buyer.sqlite3")
