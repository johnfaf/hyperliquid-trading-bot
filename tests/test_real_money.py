"""Real money: nothing is bought until the lock is open, and then with the same care as play money."""
import json
import sqlite3
from decimal import Decimal
from types import SimpleNamespace

import pytest

from scripts import crash_buyer as command
from src.core import email_alarm
from src.signals.crash_dips import Rule
from src.trading import crash_lock, hyperliquid_account, real_money, testnet
from src.trading.crash_buyer import CrashBuyer, status
from src.trading.crash_orders import OrderBuyer, drill
from src.trading.hyperliquid_account import Refused
from tests.test_crash_orders import (AGENT, KEY, MINUTE, OWNER, Clock, Exchange, RealMarket, books, held,  # noqa: F401
                                     quick_disk)

HOUR, DAY = 3_600_000, 86_400_000
LONG_AGO = 1_790_000_000_000 // DAY * DAY


class Practice:
    """The accounts on paper and with test orders, as files that a test can change."""

    def __init__(self, folder):
        self.paper, self.test = folder / "bot.crash_buyer.sqlite3", folder / "bot.crash_test.sqlite3"
        CrashBuyer(self.paper, feed=RealMarket())
        OrderBuyer(self.test, SimpleNamespace(money="play money"), feed=RealMarket())
        for n in range(3):
            self.trade(self.paper, 10 * n * DAY)
        self.trade(self.test, 10 * DAY)
        self.change(self.test, "INSERT INTO orders (id, coin, buy, quantity, price_limit, mid, at_ms, sent_ms, state) "
                               f"VALUES ('0x1', 'SOL', 1, 1, 1, 1, {LONG_AGO}, {LONG_AGO}, 'done')")

    def trade(self, path, after=0, cost=0.001, sold=True):
        """A coin bought this long after LONG_AGO, and sold a day later.  Both cost this much more than the middle."""
        opened = LONG_AGO + after
        self.change(path, "INSERT INTO trades (coin, opened_ms, due_ms, quantity, entry_mid, entry, fees, btc_dip, coin_dip, coin_needs) "
                          f"VALUES ('COIN' || {opened}, {opened}, {opened + DAY}, 1, 100, {100 * (1 + cost)}, 0, -0.02, -0.1, -0.05)")
        if sold:
            self.change(path, f"UPDATE trades SET closed_ms = {opened + DAY}, exit_mid = 100, exit = {100 * (1 - cost)}, net = 0 "
                              "WHERE closed_ms IS NULL")

    @staticmethod
    def change(path, *statements):
        with sqlite3.connect(path) as db:
            for statement in statements:
                db.execute(statement)
        db.close()


@pytest.fixture
def practice(tmp_path):
    (tmp_path / "practice").mkdir()
    return Practice(tmp_path / "practice")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def exchange(monkeypatch, clock):
    exchange = Exchange(clock, "real")
    monkeypatch.setattr(hyperliquid_account, "post", exchange.post)
    return exchange


@pytest.fixture
def venue(exchange, practice):
    return real_money.RealMoney(OWNER, KEY, practice.paper, practice.test)


@pytest.fixture
def running(venue, exchange, tmp_path, clock):
    """A buyer that knows the market, and a function that lets minutes pass."""
    market = RealMarket()
    clock.ms -= clock.ms % DAY - DAY // 2      # Noon, so that no day changes
    buyer = OrderBuyer(tmp_path / "account.sqlite3", venue, rule=Rule(), feed=market)

    def minutes(count):
        for _ in range(count):
            for second in range(16 if count < 5 else 1):
                buyer.tick(clock.ms + second)
            clock.ms += MINUTE
    minutes(2)
    return buyer, market, minutes


# --- the lock -----------------------------------------------------------------------------

def test_the_lock_opens_when_everything_was_seen(practice, tmp_path):
    assert crash_lock.missing(practice.paper) == crash_lock.missing(practice.paper, practice.test) == []
    alarm = tmp_path / "alarm"
    assert crash_lock.missing(practice.paper, practice.test, alarm) == ["the email alarm is not set up"]
    alarm.write_text("https://hc-ping.com/an-address")
    assert crash_lock.missing(practice.paper, practice.test, alarm) == []


def only(practice, account, *trades):
    practice.change(account, "DELETE FROM trades")
    for trade in trades:
        practice.trade(account, **trade)


@pytest.mark.parametrize("change, reason", [
    (lambda p: only(p, p.paper), "the paper account has finished 0 of 3 crash days"),
    (lambda p: only(p, p.paper, {}, {"after": 5 * DAY}), "the paper account has finished 2 of 3 crash days"),
    (lambda p: only(p, p.paper, {}, {"after": 5 * DAY}, {"after": 9 * DAY, "sold": False}), "the paper account has finished 2 of 3 crash days"),
    # One crash that lasts past midnight, and one that comes back the next morning, are not three
    (lambda p: only(p, p.paper, {"after": 23 * HOUR}, {"after": 25 * HOUR}, {"after": 40 * HOUR}),
     "the paper account has finished 1 of 3 crash days"),
    (lambda p: only(p, p.paper, {"after": 40 * HOUR}, {}, {"after": 23 * HOUR}, {"after": 90 * HOUR}, {"after": 91 * HOUR}), None),
    (lambda p: only(p, p.paper, *({"after": n * DAY, "cost": 0.0066} for n in range(3))),
     "order books cost the paper account 0.66% per side, which must be under 0.65%"),
    (lambda p: only(p, p.paper, *({"after": n * DAY, "cost": 0.0064} for n in range(3))), None),
    (lambda p: only(p, p.paper, *({"after": n * DAY, "cost": 0.01 * (n == 1)} for n in range(3))), None),       # On average
    (lambda p: p.change(p.paper, "UPDATE account SET stopped_ms = 1"), "the paper account has stopped for good"),
    (lambda p: p.paper.unlink(), "the paper account cannot be read"),
    (lambda p: p.change(p.paper, "DELETE FROM account"), "the paper account cannot be read"),
    (lambda p: p.change(p.paper, "ALTER TABLE trades RENAME closed_ms TO sold_ms"), "the paper account cannot be read"),
    (lambda p: p.paper.write_text("Something else, long enough to look like a file with an account in it. " * 9), "the paper account cannot be read"),
    (lambda p: p.change(p.paper, "CREATE TABLE orders (state, coin, note, at_ms)"), "the file of the paper account belongs to another account"),
    (lambda p: p.test.unlink(), "the account with test orders cannot be read"),
    (lambda p: p.change(p.test, "DELETE FROM account"), "the account with test orders cannot be read"),
    (lambda p: only(p, p.test), "the test orders have not bought and sold in a crash yet"),
    (lambda p: only(p, p.test, {"sold": False}), "the test orders have not bought and sold in a crash yet"),
    (lambda p: p.change(p.test, "DROP TABLE orders"), "the test orders have not bought and sold in a crash yet"),
    (lambda p: p.change(p.test, "UPDATE orders SET state = 'sent'", f"UPDATE account SET seen_ms = {LONG_AGO + HOUR + 1}"),
     "a test order has been waiting for an answer for more than an hour"),
    (lambda p: p.change(p.test, "UPDATE orders SET state = 'sent'", f"UPDATE account SET seen_ms = {LONG_AGO + HOUR - 1}"), None),
])
def test_what_keeps_the_lock_shut(practice, venue, change, reason):
    change(practice)
    assert crash_lock.missing(practice.paper, practice.test) == ([reason] if reason else [])
    assert venue.locked() == (reason or "")


def test_nothing_is_bought_while_it_is_locked(running, exchange, practice, venue, clock, caplog):
    buyer, market, minutes = running
    only(practice, practice.paper, {}, {"after": 5 * DAY})
    sent = []
    exchange.fault = lambda kind: sent.append(kind)
    market.fallen = True
    minutes(3)
    assert held(exchange) == {} and "order" not in sent and status(buyer.path)["orders"] == {}
    assert "not buying BTC. Locked: the paper account has finished 2 of 3 crash days" in caplog.text
    with pytest.raises(Refused, match="2 of 3 crash days"):        # Nor does any other way lead around it
        venue.place("0x" + "0" * 32, "BTC", True, 0.001, 50_000, clock.ms)
    assert drill(venue, buyer.path.with_name("drill"), 1, clock.wait, lambda line: None) is False      # Not even a small trade
    assert "order" not in sent and exchange.orders == {}

    practice.trade(practice.paper, 9 * DAY)                        # The third crash day is over
    minutes(1)
    assert held(exchange) == books(buyer) == {"BTC": 0.0005, "ETH": 0.0156, "SOL": 0.4}


def test_it_sells_in_time_when_the_lock_shuts_again(running, exchange, practice):
    buyer, market, minutes = running
    market.fallen = True
    minutes(1)
    assert len(held(exchange)) == 3
    market.fallen = False
    practice.trade(practice.paper, 20 * DAY, cost=0.09)
    minutes(24 * 60)
    assert held(exchange) == {} == books(buyer) and status(buyer.path)["closed"] == 3
    market.fallen = True
    minutes(3)
    assert held(exchange) == {} and len(exchange.orders) == 6


def test_a_crash_with_real_money(running, exchange):
    """What tests/test_crash_orders.py shows for play money holds here too: the same code, another address and signature."""
    buyer, market, minutes = running
    market.fallen, exchange.fault = True, lambda kind: "reply lost" if kind == "order" else None
    minutes(2)
    exchange.fault = lambda kind: None
    assert books(buyer) == held(exchange) == {"BTC": 0.0005, "ETH": 0.0156, "SOL": 0.4}
    assert set(exchange.bought().values()) == {1}
    minutes(24 * 60)
    assert held(exchange) == {} == books(buyer) and status(buyer.path)["orders"] == {"done": 6}


# --- the money ----------------------------------------------------------------------------

@pytest.mark.parametrize("mode, perps, spot, there", [
    ("default", "2000.5", "7", 2000.5), ("disabled", "2000.5", "7", 2000.5), ("dexAbstraction", "2000.5", "7", 2000.5),
    ("unifiedAccount", "0", "2000.5", 2000.5), ("portfolioMargin", "0", "-3", -3), ("default", "0", "2000", 0),
])
def test_money_is_looked_for_where_the_account_keeps_it(venue, exchange, mode, perps, spot, there):
    exchange.mode, exchange.perps, exchange.spot = mode, perps, spot
    assert venue.dollars() == there


def test_it_never_holds_more_than_the_money_there_can_carry(running, exchange, caplog):
    """The books say $1,000, but the owner has taken most of it out."""
    buyer, market, minutes = running
    exchange.perps, market.fallen = "40", True
    minutes(3)
    assert len(held(exchange)) == 2 and held(exchange) == books(buyer)    # $25 each, and $75 would be over 1.5 times $40
    assert "not buying SOL, there is too little money in the account" in caplog.text
    exchange.perps = "1000"
    minutes(1)
    assert len(held(exchange)) == 3 and set(exchange.bought().values()) == {1}


def test_orders_with_an_unknown_fate_count_as_held(running, exchange):
    buyer, market, minutes = running
    exchange.perps, market.fallen = "40", True
    exchange.fault = lambda kind: {"order": "reply lost", "orderStatus": True}.get(kind)
    minutes(3)
    assert len(held(exchange)) == 2 and books(buyer) == {} and status(buyer.path)["orders"] == {"sent": 2}


def test_it_does_not_buy_when_it_cannot_see_the_money(running, exchange):
    buyer, market, minutes = running
    market.fallen, exchange.fault = True, lambda kind: kind == "userAbstraction"
    minutes(2)
    assert held(exchange) == {} and exchange.orders == {}
    exchange.fault = lambda kind: None
    minutes(1)
    assert len(held(exchange)) == 3


# --- the key ------------------------------------------------------------------------------

def test_only_an_api_wallet_of_this_account_is_accepted(venue, exchange, practice):
    venue.check_key()
    assert venue.ends_ms is None
    exchange.ends = 1_810_000_000_000
    venue.check_key()
    assert venue.ends_ms == 1_810_000_000_000
    with pytest.raises(ValueError, match="Hyperliquid does not know"):
        real_money.RealMoney("0x" + "b" * 40, KEY, practice.paper, practice.test).check_key()
    mixed_up = real_money.RealMoney(AGENT, KEY, practice.paper, practice.test)
    with pytest.raises(ValueError, match="takes the address of your account here"):
        mixed_up.check_key()
    exchange.roles["real"][AGENT] = {"role": "user"}
    with pytest.raises(ValueError, match="key of the account itself, which can move its money"):
        mixed_up.check_key()
    exchange.roles["real"] = {}
    with pytest.raises(ValueError, match="Hyperliquid does not know"):
        venue.check_key()


def test_a_key_that_ends_soon_buys_nothing_but_sells(running, exchange, venue, clock):
    buyer, market, minutes = running
    exchange.ends = clock.ms + 2 * DAY + 5 * MINUTE
    venue.check_key()
    market.fallen = True
    minutes(1)
    assert len(held(exchange)) == 3
    market.fallen = False
    minutes(24 * 60)
    assert held(exchange) == {}
    market.fallen = True
    minutes(2)
    assert held(exchange) == {} and len(exchange.orders) == 6
    assert status(buyer.path)["refused"]["note"] == "the key ends too soon to be sure of selling again"


def test_an_order_for_one_exchange_is_worthless_on_the_other(venue, exchange, clock, monkeypatch):
    test_network, sent = Exchange(clock, "test"), []

    def post(url, body):
        sent.append((url, body))
        return (test_network if "testnet" in url else exchange).post(url, body)
    monkeypatch.setattr(hyperliquid_account, "post", post)

    venue.place("0x" + "0" * 32, "BTC", True, 0.001, 50_000, clock.ms)
    url, body = sent[-1]
    assert url == "https://api.hyperliquid.xyz/exchange" and held(exchange) == {"BTC": 0.001}
    assert "does not exist" in test_network.exchange(body)["response"] and held(test_network) == {}

    testnet.Testnet(OWNER, KEY).place("0x" + "1" * 32, "BTC", True, 0.002, 50_000, clock.ms)
    url, body = sent[-1]
    assert url == "https://api.hyperliquid-testnet.xyz/exchange" and held(test_network) == {"BTC": 0.002}
    assert "does not exist" in exchange.exchange(body)["response"] and held(exchange) == {"BTC": 0.001}


# --- the alarm ----------------------------------------------------------------------------

@pytest.mark.parametrize("trouble, words", [
    (lambda e, p, now: only(p, p.paper), "buying is locked: the paper account has finished 0 of 3 crash days"),
    (lambda e, p, now: setattr(e, "ends", now + 6 * DAY), "the key of its API wallet ends within a week"),
    (lambda e, p, now: setattr(e, "ends", now + 8 * DAY), None),
    (lambda e, p, now: e.roles.update(real={}), "the key of its API wallet no longer works"),
    (lambda e, p, now: setattr(e, "perps", "330"), "its account has too little money for a crash"),     # $500 at once, over 1.5
    (lambda e, p, now: setattr(e, "perps", "340"), None),
    (lambda e, p, now: setattr(e, "fault", lambda kind: "silent"), "Hyperliquid does not answer"),
])
def test_the_alarm_says_what_keeps_real_money_from_buying(running, exchange, practice, venue, clock, monkeypatch, trouble, words):
    buyer, _, minutes = running
    signals = []

    def signal(url, data, timeout):
        signals.append((url.rsplit("/", 1)[1], " ".join(data.decode().split())))
        return SimpleNamespace(status_code=200, text="OK")
    monkeypatch.setattr(email_alarm.requests, "post", signal)
    buyer.alarm.file.write_text("https://hc-ping.com/an-address")
    minutes(70)
    assert {event for event, _ in signals} == {"an-address", "start"}
    trouble(exchange, practice, clock.ms)
    minutes(130)
    said = {text.split(": ", 1)[1].split(". What")[0] for event, text in signals if event == "fail"}
    assert said == ({words} if words else set())


# --- setting it up ------------------------------------------------------------------------

@pytest.fixture
def desk(monkeypatch, exchange, practice, tmp_path, clock):
    """The command line of a server where the practice accounts are.  ``desk(command, *what is typed)``."""
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr(command.config, "DB_PATH", str(folder / "bot.db"))
    monkeypatch.setenv("CRASH_BUYER_PAPER_FILE", str(practice.paper))
    monkeypatch.setenv("CRASH_BUYER_TEST_FILE", str(practice.test))
    monkeypatch.setattr(command.time, "sleep", clock.wait)
    exchange.perps = "2000"

    def desk(line, *typed):
        left = list(typed)
        monkeypatch.setattr("builtins.input", lambda prompt: (print(prompt), left.pop(0))[1])
        monkeypatch.setattr(command.getpass, "getpass", lambda prompt: left.pop(0))
        code = command.main(line.split())
        assert not left, "it did not ask for everything"
        return code
    desk.account, desk.key = folder / "bot.crash_real.sqlite3", folder / "real_key.json"
    return desk


def test_a_locked_setup_asks_for_nothing(desk, exchange, practice, capsys):
    only(practice, practice.paper, {})
    practice.test.unlink()
    assert desk("real-setup") == 1 and desk("real-check") == 1
    printed = capsys.readouterr().out
    assert printed == 2 * ("Real money stays locked:\n  - the paper account has finished 1 of 3 crash days\n"
                           "  - the account with test orders cannot be read\n")
    assert not desk.key.exists() and not desk.account.exists() and exchange.orders == {}


def test_setup_starts_with_one_small_trade(desk, exchange, capsys):
    assert desk("real-setup", OWNER, KEY, "2,000", "REAL MONEY") == 0
    printed = capsys.readouterr().out
    assert "In this account $2,000.00 can trade" in printed and "Which amount, from 1,200 to 4,000 dollars?" in printed
    assert "up to $1,000 at once" in printed and "When $600 is lost" in printed and "about $11 of Bitcoin" in printed
    assert "DRILL PASSED: 2 orders, 0 traded nothing, cost $0.03 of real money" in printed and "The account is ready" in printed
    assert KEY[2:] not in printed
    assert exchange.bought() == {"BTC": 1} and held(exchange) == {}
    bought = next(f for f in exchange.fills if f["side"] == "B")
    assert 10 < sum(Decimal(f["sz"]) * Decimal(f["px"]) for f in exchange.fills if f["oid"] == bought["oid"]) < 12
    assert json.loads(desk.key.read_text()) == {"account": OWNER, "key": KEY} and desk.key.stat().st_mode & 0o777 == 0o600
    account = status(desk.account)
    assert account["start"] == account["cash"] == 2000 and account["trades"] == [] and account["orders"] == {}


@pytest.mark.parametrize("amount", ["1,199", "4001", "", "lots", "-2000", "nan"])
def test_setup_refuses_odd_amounts(desk, exchange, amount):
    with pytest.raises(SystemExit, match="not an amount in this range"):
        desk("real-setup", OWNER, KEY, amount)
    assert not desk.account.exists() and exchange.orders == {}


@pytest.mark.parametrize("word", ["", "yes", "real money"])
def test_setup_needs_its_owners_word(desk, exchange, word):
    with pytest.raises(SystemExit, match="Nothing was bought"):
        desk("real-setup", OWNER, KEY, "$2000", word)
    assert not desk.account.exists() and exchange.orders == {}
    assert desk("real-setup", "$2000", "REAL MONEY") == 0              # The key is remembered
    assert desk.account.exists()


def test_setup_says_when_the_money_is_in_the_wrong_place(desk, exchange):
    exchange.perps, exchange.spot = "0", "2000"
    with pytest.raises(SystemExit, match="under Spot, transfer it to Perps"):
        desk("real-setup", OWNER, KEY)
    exchange.mode = "unifiedAccount"
    assert desk("real-setup", "2000", "REAL MONEY") == 0


def test_setup_wants_margin_that_a_crash_cannot_liquidate(desk, exchange):
    exchange.isolated = {"SOL", "ETH"}
    with pytest.raises(SystemExit, match=r"set to isolated margin: ETH, SOL\."):
        desk("real-setup", OWNER, KEY)
    exchange.isolated = set()
    assert desk("real-setup", "2000", "REAL MONEY") == 0


def test_nothing_starts_when_the_first_trade_goes_wrong(desk, exchange, capsys):
    exchange.fault = lambda kind: "refused" if kind == "order" else None
    with pytest.raises(SystemExit, match="did not go as it should"):
        desk("real-setup", OWNER, KEY, "2000", "REAL MONEY")
    assert not desk.account.exists() and "DRILL FAILED" in capsys.readouterr().out
    exchange.fault = lambda kind: None
    exchange.position["ETH"] = Decimal(1)
    with pytest.raises(SystemExit, match="already holds something"):
        desk("real-setup", "2000", "REAL MONEY")
    assert not desk.account.exists()


def test_a_new_key_needs_no_open_lock_and_no_trade(desk, exchange, practice, capsys):
    """The account may hold coins that must be sold, so nothing may stand in the way of a new key."""
    desk("real-setup", OWNER, KEY, "2000", "REAL MONEY")
    orders = len(exchange.orders)
    desk.key.unlink()
    practice.paper.unlink()
    exchange.position["ETH"] = Decimal(1)
    with pytest.raises(SystemExit, match="real_key.json; run: python -m scripts.crash_buyer real-setup"):
        desk("run --real-orders")
    assert desk("real-setup", OWNER, KEY) == 0 and "goes on as before" in capsys.readouterr().out
    assert len(exchange.orders) == orders and status(desk.account)["start"] == 2000


@pytest.mark.parametrize("left", [None, "", "no account"])
def test_running_never_starts_an_account(desk, clock, monkeypatch, left):
    """Somebody may delete the account while a bot is running, which leaves an empty file."""
    monkeypatch.setattr(command.threading, "Event", lambda: SimpleNamespace(set=None, wait=lambda seconds: True))
    monkeypatch.setattr(command.signal, "signal", lambda *args: None)
    desk("real-setup", OWNER, KEY, "2000", "REAL MONEY")
    desk.account.unlink()
    if left is not None:
        desk.account.write_text(left)
    with pytest.raises(SystemExit, match="no account with real money at .*real-setup"):
        desk("run --real-orders")
    if left != "no account":
        next(desk.account.parent.glob("drill-*")).unlink()     # Its name goes by the second, and a real one takes a minute
        clock.ms += 5_000
        assert desk("real-setup", "1500", "REAL MONEY") == 0 and status(desk.account)["start"] == 1500


def test_running_with_real_money(desk, exchange, monkeypatch):
    desk("real-setup", OWNER, KEY, "1,500", "REAL MONEY")
    started = []
    monkeypatch.setattr(OrderBuyer, "tick", lambda self: started.append(self))
    monkeypatch.setattr(command.threading, "Event", lambda: SimpleNamespace(set=None, wait=lambda seconds: len(started) > 1))
    monkeypatch.setattr(command.signal, "signal", lambda *args: None)
    assert desk("run --real-orders") == 0
    buyer = started[0]
    assert type(buyer.venue) is real_money.RealMoney and buyer.path == desk.account and buyer.money == "real money"
    assert buyer.venue.locked() == "the email alarm is not set up"
    buyer.alarm.file.write_text("https://hc-ping.com/an-address")
    assert buyer.venue.locked() == ""
    with sqlite3.connect(buyer.path) as db:
        assert db.execute("SELECT start FROM account").fetchone()[0] == 1500


def test_status_tells_about_the_lock(desk, practice, capsys):
    desk("status --file " + str(practice.paper))
    assert f"Real money: this account has shown enough. How to go on: {crash_lock.GUIDE}\n" in capsys.readouterr().out
    only(practice, practice.paper)
    desk("status --file " + str(practice.paper))
    printed = capsys.readouterr().out
    assert "Paper account" in printed and "Real money: locked, because the paper account has finished 0 of 3 crash days\n" in printed
    desk("status --test-orders --file " + str(practice.test))
    assert "Test-network account" in (printed := capsys.readouterr().out) and "Real money" not in printed

    practice.trade(practice.paper)
    OrderBuyer(desk.account, SimpleNamespace(money="real money"), 2000)
    desk("status --real-orders")
    printed = capsys.readouterr().out
    assert "Real-money account: $2,000.00" in printed and "Prices there are not real" not in printed
    assert "Buying is LOCKED, because the paper account has finished 1 of 3 crash days; the email alarm is not set up\n" in printed
