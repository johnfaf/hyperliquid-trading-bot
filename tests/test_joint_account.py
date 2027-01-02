"""The joint account earns what its three parts earn, adds up nothing that it has not heard, and keeps its loss limits."""
import json
import sqlite3
from datetime import date, datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import config
from scripts import joint_account as command
from src.core import clock_provider
from src.data import hyperliquid_client
from src.signals.crash_dips import Rule
from src.signals.index_dips import Day, session
from src.trading import crash_buyer, crash_report, index_dip_buyer
from src.trading import joint_account as module
from src.trading.joint_account import JointAccount, path_for, status
from tests import test_crash_buyer
from tests.test_index_dip_buyer import ALL_THREE, MON, TUE, Exchange, quiet, rising

SECOND, MINUTE, HOUR, DAY = 1_000, 60_000, 3_600_000, 86_400_000
NOON = int(datetime(2027, 1, 4, 12, tzinfo=timezone.utc).timestamp() * 1000)    # A Monday


class World:
    """The pool and the two accounts that are followed, each as a test sets it."""

    def __init__(self, now=NOON):
        self.now, self.value, self.earned, self.silent, self.asked = now, 100e6, 50e6, set(), 0
        self.crash = {"started_ms": 1, "value": 2_000.0, "open": 0, "invested": 0.0}
        self.dips = {"started_ms": 2, "value": 5_000.0, "open": 0, "invested": 0.0}

    def get_vault(self, address):
        assert address == "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
        self.asked += 1
        return None if "pool" in self.silent else {"value": self.value, "earned": self.earned, "yearly": 0.067}

    def moves(self, pool=0.0, **buyers):
        """Each of them by a share of what it is worth."""
        self.earned += pool * self.value
        self.value += pool * self.value
        for buyer, share in buyers.items():
            getattr(self, buyer)["value"] *= 1 + share

    def hear(self, buyer):
        return lambda now: None if buyer in self.silent else {**getattr(self, buyer), "seen_ms": now}


def live(account, minutes=60):
    """The bot calls it every 20 seconds."""
    world = account.feed
    for world.now in range(world.now, world.now + minutes * MINUTE, 20 * SECOND):
        account.tick()
    world.now += 20 * SECOND
    return status(account.path)


@pytest.fixture
def start(tmp_path, monkeypatch):
    """An account of $2,000 a few minutes after noon.  From then on it looks at five past each hour."""
    world = World()
    monkeypatch.setattr(clock_provider, "unix_ms", lambda: world.now)

    def begin(buyers=("crash", "dips"), minutes=6):
        account = JointAccount(tmp_path / "account.sqlite3", 2_000.0, world, {buyer: world.hear(buyer) for buyer in buyers})
        live(account, minutes)
        return account
    return begin


# ── What it earns ─────────────────────────────────────────────────

def test_it_earns_what_its_three_parts_earn(start):
    account = start()
    world, first = account.feed, status(account.path)
    assert (first["value"], first["pool"], first["state"], world.asked) == (2_000, 1_000, "running", 2)
    world.moves(pool=.02, crash=.01, dips=-.005)
    s = live(account)
    assert s["brought"] == pytest.approx({"crash": 20, "dips": -10, "pool": 20})     # The two on all of it, the pool on its half
    assert (s["value"], s["pool"], s["growth"], world.asked) == pytest.approx((2_030, 1_020, .02, 3))
    world.moves(pool=-.01, crash=.01)
    s = live(account)
    assert s["brought"] == pytest.approx({"crash": 20 + 20.30, "dips": -10, "pool": 20 - 10.20})
    assert (s["value"], s["lowest"], s["yearly"], s["start"]) == pytest.approx((2_040.10, 2_000, .067, 2_000))


@pytest.mark.parametrize("moved", [0.0, 60e6, -60e6])
def test_money_that_others_put_in_or_take_out_is_no_gain_of_the_pool(start, moved):
    account = start()
    account.feed.moves(pool=.01)
    account.feed.value += moved
    account.feed.moves(pool=.01)
    assert live(account)["growth"] == pytest.approx(.0201, abs=1e-4)


@pytest.mark.parametrize("buyer, name", [("crash", "crash buyer"), ("dips", "index dip buyer")])
def test_a_buyer_that_falls_silent_is_added_in_one_step_when_it_is_back(start, buyer, name):
    account = start()
    world = account.feed
    world.silent = {buyer}
    world.moves(pool=.01, **{buyer: .05})
    s = live(account, 5 * 60)
    assert (s["state"], s["silent"]) == ("waiting", [name]) and s["value"] == pytest.approx(2_010)      # The others go on
    world.silent = set()
    s = live(account, 1)                                                          # Without waiting for the next full hour
    assert (s["state"], s["silent"]) == ("running", []) and s["brought"][buyer] == pytest.approx(.05 * 2_010)


def test_a_buyer_that_was_set_up_anew_counts_from_there_on(start):
    account = start()
    account.feed.crash.update(started_ms=9, value=500.0)
    assert live(account)["value"] == 2_000
    account.feed.moves(crash=.1)
    assert live(account)["brought"]["crash"] == pytest.approx(200)


@pytest.mark.parametrize("trouble", ["no answer", "an empty pool"])
def test_without_an_answer_about_the_pool_it_waits_and_then_adds_all_of_it(start, trouble):
    account = start()
    world, asked = account.feed, account.feed.asked
    world.moves(pool=.02, crash=.01)
    world.silent, worth, world.value = {"pool"} if trouble == "no answer" else set(), world.value, 0.0
    s = live(account, 3 * 60)
    assert (s["state"], s["value"]) == ("asking", 2_000) and world.asked > asked + 100       # Once a minute
    world.silent, world.value = set(), worth
    s = live(account, 1)
    assert s["state"] == "running" and s["value"] == pytest.approx(2_040)


def test_money_is_moved_only_when_the_pool_is_far_from_half(start):
    for gain, value, pool in ((.24, 2_480, 1_000), (.02, 2_529.6, 1_264.8), (-.30, 1_770.72, 885.36)):
        account = start(minutes=1)
        account.feed.moves(crash=gain)
        s = live(account)
        assert (s["value"], s["pool"]) == pytest.approx((value, pool))           # 40.3%, then 39.5% and 71% before it is moved


def test_it_agrees_with_a_second_calculation(start):
    """A month of random gains, silent hours, and money that others move in and out of the pool."""
    rng, account = np.random.default_rng(3), start()
    world, value, pool, asleep = account.feed, 2_000.0, 1_000.0, {"crash": 1.0, "dips": 1.0}
    for _ in range(700):
        world.now += HOUR
        gains = {"pool": rng.normal(5e-5, 5e-4), "crash": rng.normal(1e-4, 3e-3), "dips": rng.normal(1e-4, 2e-3)}
        world.silent = {buyer for buyer in asleep if rng.random() < .2}
        world.moves(**gains)
        world.value += rng.normal(0, 2e5)
        account.tick()
        before, pool = value, pool * (1 + gains["pool"])
        value += pool - pool / (1 + gains["pool"])
        for buyer in asleep:
            asleep[buyer] *= 1 + gains[buyer]
            if buyer not in world.silent:
                value, asleep[buyer] = value + before * (asleep[buyer] - 1), 1.0
        pool = value / 2 if not .4 < pool / value < .6 else pool
    s = status(account.path)
    assert (s["value"], s["pool"]) == pytest.approx((value, pool), rel=1e-4) and abs(value / 2_000 - 1) > .02
    assert s["start"] + sum(s["brought"].values()) == pytest.approx(s["value"])


# ── Loss limits ───────────────────────────────────────────────────

def test_half_size_after_15_percent_and_the_end_after_30(start, caplog):
    account = start()
    world = account.feed
    world.crash.update(open=3, invested=150.0)
    world.moves(crash=-.16)
    s = live(account)
    assert s["value"] == pytest.approx(1_680)
    assert (s["buyers"]["crash"]["size"], s["buyers"]["dips"]["size"]) == (1, .5)          # The coins that it holds are not sold for it
    world.moves(crash=.01)
    world.crash.update(open=0, invested=0.0)
    s = live(account)
    assert s["value"] == pytest.approx(1_696.8) and s["buyers"]["crash"]["size"] == .5
    world.moves(crash=.16)
    s = live(account)
    assert s["value"] == pytest.approx(1_832.544) and s["buyers"]["crash"]["size"] == .5   # -8.4%: not yet half of it won back
    world.moves(dips=.02)
    s = live(account)
    assert s["value"] == pytest.approx(1_850.869) and {buyer["size"] for buyer in s["buyers"].values()} == {1}
    world.moves(crash=-.20)
    world.dips.update(open=1, invested=2_500.0)
    s = live(account)
    assert s["value"] == pytest.approx(1_480.696) and s["state"] == "running" and s["invested"] == pytest.approx(s["value"] * 2_500 / world.dips["value"])
    world.moves(dips=-.06)
    s = live(account)
    assert s["value"] == pytest.approx(1_391.854) and (s["state"], s["pool"], s["invested"], bool(s["stopped_ms"])) == ("stopped", 0, 0, True)
    assert "down 30% from the start" in caplog.text
    asked = world.asked
    world.moves(pool=.1, crash=.5)
    s = live(account, 180)
    assert s["value"] == pytest.approx(1_391.854) and s["state"] == "stopped" and world.asked == asked


def test_it_warns_while_the_pool_is_two_percent_below_its_best(start):
    account, seen = start(), []
    for gain in (.05, -.019, -.002, .002, .03):
        account.feed.moves(pool=gain)
        s = live(account)
        seen.append((s["state"], round(s["fall"], 4)))
    assert seen == [("running", 0), ("running", .019), ("pool", .021), ("running", .019), ("running", 0)]


# ── Pauses, copies and the file ───────────────────────────────────

def test_restarts_and_a_second_copy_change_nothing(start):
    first = start()
    world, second = first.feed, start(minutes=1)
    asked, world.silent = world.asked, {"pool"}
    world.moves(pool=.02, crash=.01)
    for _ in range(3 * 65):
        world.now += 20 * SECOND
        first.tick()
        second.tick()
    assert world.asked == asked + 8                                               # Once in each of the last eight minutes
    world.silent = set()
    s = live(start(minutes=1), 30)
    assert s["value"] == pytest.approx(2_040) and world.asked == asked + 9


def test_after_a_pause_of_the_bot_it_adds_what_it_missed(start):
    account = start()
    world = account.feed
    world.moves(pool=.01, crash=.02)
    world.now += 3 * DAY
    assert status(account.path)["state"] == "not running"
    s = live(start(minutes=1), 1)
    assert s["state"] == "running" and s["value"] == pytest.approx(2_050)


def test_the_weeks_go_from_monday_to_sunday(start):
    account = start()
    for crash in (.01, .02, -.01):                                               # On Monday, on Saturday, and on the next Monday
        account.feed.moves(pool=.001, crash=crash)
        live(account)
        account.feed.now += 5 * DAY - 2 * HOUR if crash == .01 else 2 * DAY - HOUR
    last, first = status(account.path)["weeks"]
    assert (first["monday"], last["monday"]) == (date(2027, 1, 4), date(2027, 1, 11))
    assert (first["before"], first["value"]) == pytest.approx((2_000, 2_062.42), abs=.01) and last["before"] == first["value"]
    assert (first["crash"], last["crash"], last["pool"]) == pytest.approx((60.42, -20.62, 1.002), abs=.01)


def test_what_the_server_costs_is_counted_until_it_stops(start, monkeypatch):
    account = start()
    began = status(account.path)["started_ms"]
    monkeypatch.setattr(config, "JOINT_ACCOUNT_SERVER_COST", 20.0)
    assert status(account.path, began + 365 * DAY)["server"] == pytest.approx(240, abs=.2)
    with sqlite3.connect(account.path) as db:
        module.stop(db, began + 100 * DAY)
        module.stop(db, began + 200 * DAY)
    assert status(account.path, began + 365 * DAY)["server"] == pytest.approx(240 * 100 / 365.25)


# ── The accounts that it follows ──────────────────────────────────

@pytest.mark.parametrize("inside", [True, False])
def test_it_follows_the_real_accounts(tmp_path, monkeypatch, inside):
    """Of $1,000 each.  One buys three coins after a crash, the other one the S&P 500 at the close of the same Monday."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(config, "CRASH_BUYER_ENABLED", inside)
    monkeypatch.setattr(crash_report, "FOLDER", tmp_path)
    world = World(session(MON).closes - HOUR)
    monkeypatch.setattr(clock_provider, "unix_ms", lambda: world.now)
    coins, indices = test_crash_buyer.Exchange(), Exchange([*rising(), Day(MON, *ALL_THREE), quiet(TUE, 7_000)])
    crash = crash_buyer.CrashBuyer(crash_buyer.path_for() if inside else tmp_path / "elsewhere.sqlite3", 1_000.0, Rule(), coins)
    dips = index_dip_buyer.IndexDipBuyer(index_dip_buyer.path_for(), 1_000.0, indices)
    joint = JointAccount(path_for(), 2_000.0, world)

    def go(minutes, every=1):
        for _ in range(0, minutes, every):
            indices.now = world.now
            for now in range(world.now, world.now + 20 * SECOND, 3 * SECOND):
                crash.tick(now)
            dips.tick(world.now)
            if not inside:
                crash_report.write(tmp_path / "paper.json", crash_report.about(crash.path, world.now))
            joint.tick(world.now)
            world.now += every * MINUTE
        return status(joint.path)

    assert go(30)["state"] == "running"
    test_crash_buyer.crash(coins)
    s = go(40)
    assert s["buyers"]["crash"]["invested"] == pytest.approx(.05, abs=.001) and s["buyers"]["dips"]["invested"] == pytest.approx(.99, abs=.02)
    assert s["invested"] == pytest.approx(s["value"] * 1.04, rel=.02)
    test_crash_buyer.crash(coins, eth=.99, sol=.99)
    go(24 * 60, every=6)
    s = go(60)
    accounts = crash_buyer.status(crash.path), index_dip_buyer.status(dips.path, world.now)
    assert min(len(account["trades"]) for account in accounts) > 0 and not any(account["open"] for account in accounts)
    gains = [account["value"] / 1_000 - 1 for account in accounts]
    assert s["brought"]["crash"] == pytest.approx(2_000 * gains[0], rel=.02) and gains[0] > .004
    assert s["brought"]["dips"] == pytest.approx(2_000 * gains[1], rel=.02) and gains[1] > .008
    assert s["invested"] == 0 and s["state"] == "running"
    world.now += HOUR                                                             # Both stand still
    joint.tick(world.now)
    assert status(joint.path)["silent"] == ["crash buyer", "index dip buyer"]


def test_a_report_that_is_old_broken_or_missing_is_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CRASH_BUYER_ENABLED", False)
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(crash_report, "FOLDER", tmp_path)
    account, file = JointAccount(path_for(), 2_000.0, World()), tmp_path / "paper.json"
    report = {"seen_ms": NOON, "started_ms": 1, "value": 1_000.0, "open": 0, "trades": []}
    file.write_text(json.dumps(report))
    assert account._hear("crash", NOON + MINUTE)["value"] == 1_000 and account._hear("crash", NOON + 4 * MINUTE) is None
    for text in ("{", "[]", '{"seen_ms": null}', json.dumps({**report, "trades": [{}]})):
        file.write_text(text)
        assert account._hear("crash", NOON + MINUTE) is None
    file.unlink()
    assert account._hear("crash", NOON) is None and account._hear("dips", NOON) is None      # And no index dip buyer yet
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bot.joint_account.sqlite3"]


def test_an_index_dip_buyer_that_is_switched_off_is_not_waited_for(start, monkeypatch):
    for enabled in (True, False):
        monkeypatch.setattr(config, "INDEX_DIP_BUYER_ENABLED", enabled)
        assert ("dips" in module._followed()) is enabled
    account = start()
    account.feed.moves(dips=.01)
    live(account)
    s = live(start(buyers=["crash"]), 60)
    assert list(s["buyers"]) == ["crash"] and s["state"] == "running" and s["brought"]["dips"] == pytest.approx(20)


def test_the_request_to_the_exchange(monkeypatch):
    sent, answer = [], {"apr": .0672, "portfolio": [
        ["day", {"accountValueHistory": [[1, "1.0"]], "pnlHistory": [[1, "1.0"]]}],
        ["allTime", {"accountValueHistory": [[1, "0.0"], [2, "140.5"]], "pnlHistory": [[1, "0.0"], [2, "-3.25"]]}]]}
    monkeypatch.setattr(hyperliquid_client, "_post", lambda payload, **_: sent.append(payload) or answer)
    assert hyperliquid_client.get_vault("0xabc") == {"value": 140.5, "earned": -3.25, "yearly": .0672}
    assert sent == [{"type": "vaultDetails", "vaultAddress": "0xabc"}]
    for answer in (None, {}, [], {"portfolio": []}, {"portfolio": [["allTime", {"accountValueHistory": [], "pnlHistory": []}]], "apr": 0}):
        assert hyperliquid_client.get_vault("0xabc") is None


# ── The command and the bot ───────────────────────────────────────

def test_the_command_shows_and_closes_the_account(start, monkeypatch, capsys):
    account = start()
    monkeypatch.setattr(config, "JOINT_ACCOUNT_SERVER_COST", 20.0)
    monkeypatch.setattr(module, "path_for", lambda: account.path)
    monkeypatch.setattr(command, "path_for", lambda: account.path)

    def says(*arguments):
        assert command.main(list(arguments)) == 0
        return capsys.readouterr().out

    account.feed.crash.update(open=2, invested=100.0)
    account.feed.moves(pool=-.025, crash=.01)
    live(account)
    account.feed.silent = {"dips"}
    account.feed.now += 30 * DAY
    live(account, 6)
    text = says("status")
    assert "Paper account: $1,995.00 from $2,000.00 since 2027-01-04 (-0.2%), lowest -0.2%" in text
    assert "After $20 a month for the server: $1,975.2" in text and "POOL: it is 2.5% below its best value" in text
    assert "WAITS: it does not hear from the index dip buyer" in text and "crash buyer\n" not in text
    assert "In the pool: $975.00, 49% of it. In the market: $98.76, carried by $1,020.00 outside the pool" in text
    assert "Each part brought: crash buyer +$20.00, index dip buyer +$0.00, Hyperliquid's pool -$25.00" in text
    assert text.count("Week from") == 2 and says("status", "--weeks", "1").count("Week from") == 1
    account.feed.silent = {"pool"}
    live(account, 180)
    assert "WAITS: the exchange gives no answer about the pool" in says("status")
    account.feed.now += HOUR
    assert "NOT RUNNING: last look 2027-02-03 " in says("status")
    assert "stopped for good" in says("close") and "Stopped for good on " in says("status")
    with pytest.raises(SystemExit, match="no account at"):
        command.main(["status", "--file", str(account.path.with_name("none"))])


def test_the_bot_starts_it_unless_it_is_turned_off(monkeypatch):
    import main

    registered = {}
    monkeypatch.setattr(main.health_registry, "register", lambda name, **kwargs: registered.update({name: kwargs}))
    for enabled in (True, False):
        monkeypatch.setattr(config, "JOINT_ACCOUNT_ENABLED", enabled)
        bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
        started = {}
        bot.task_runner = SimpleNamespace(register=lambda name, target, **kwargs: started.update({name: target}))
        bot.container = SimpleNamespace(polymarket=None, options_scanner=None)
        bot._register_background_tasks()
        assert ("bg-joint-account" in started) is ("bg-joint-account" in bot._startup_background_task_names) is enabled
    assert path_for().exists() and str(path_for()).endswith(".joint_account.sqlite3")
    assert registered["bg-joint-account"] == {"affects_trading": False}
