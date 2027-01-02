"""The main bot's email alarm: an email when it stops, hangs or fails, or when an account inside it cannot do its job."""
import contextlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import config
import main
from scripts import email_alarm as command
from src.core import bot_alarm, clock_provider, email_alarm
from src.core.cycles import trading_cycle
from src.core.health_registry import SubsystemHealthRegistry, SubsystemState
from src.data import database as db
from src.signals.index_dips import Day, session
from src.trading import coin_dip_buyer, crash_report, index_dip_buyer, joint_account
from tests import test_coin_dip_buyer, test_joint_account
from tests.test_crash_buyer import ADDRESS, Service
from tests.test_index_dip_buyer import ALL_THREE, MON, TUE, WED, Exchange, quiet, rising

ROOT = Path(__file__).resolve().parent.parent
MINUTE, HOUR, DAY = 60_000, 3_600_000, 86_400_000


@pytest.fixture
def service(monkeypatch):
    fake = Service()
    fake.guide = bot_alarm.GUIDE
    monkeypatch.setattr(email_alarm.requests, "post", fake.post)
    return fake


class Bot:
    """The main loop and its alarm, minute by minute, with an index dip buyer that buys all three rules on Monday's close."""

    def __init__(self, service):
        exchange = Exchange([*rising(), Day(MON, *ALL_THREE), quiet(TUE, 6_940), quiet(WED, 6_945)])
        self.service, self.now = service, session(MON).closes - 3 * HOUR
        self.rounds = self.trading_rounds = self.dip_buyer_looks = self.prices = True
        self.failed = lambda minute: False
        self.health = SubsystemHealthRegistry()
        self.health.register("bg-housekeeping")
        self.start()
        self.dips = index_dip_buyer.IndexDipBuyer(index_dip_buyer.path_for(), 2_000, exchange)
        self.coins = self.joint = None

    def start(self):
        self.alarm = bot_alarm.BotAlarm(self.health)

    def live(self, minutes):
        """By the minute, and after two hours in steps of five."""
        began = self.now
        while self.now < began + minutes * MINUTE:
            self.service.wait_until(self.now)
            if self.dip_buyer_looks:
                self.dips.feed.now = self.now
                self.dips.tick()
            if self.coins:
                for self.coins.feed.now in range(self.now, self.now + MINUTE, 20_000):
                    self.coins.tick(self.coins.feed.now)
            if self.joint:
                self.joint.tick()
            if self.rounds and (self.trading_rounds or self.now // MINUTE % 15):
                self.alarm.worked(trading=self.now // MINUTE % 15 == 0)
            self.health.set_status("bg-housekeeping", SubsystemState.FAILED if self.failed(self.now // MINUTE) else SubsystemState.HEALTHY)
            self.alarm.tick()
            self.now += MINUTE if self.now < began + 2 * HOUR else 5 * MINUTE

    def off(self, minutes):
        self.now += minutes * MINUTE
        self.service.wait_until(self.now)


@pytest.fixture
def bot(tmp_path, monkeypatch, service):
    """One whose alarm is set up and has reported for an hour."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(config, "COIN_DIP_BUYER_ENABLED", False)
    monkeypatch.setattr(config, "JOINT_ACCOUNT_ENABLED", False)
    monkeypatch.setattr(db, "get_open_paper_trades", lambda: [{}, {}])
    monkeypatch.setattr(bot_alarm.shutil, "disk_usage", lambda folder: SimpleNamespace(free=15e9))
    monkeypatch.setattr(bot_alarm, "get_all_mids", lambda: {"BTC": 87_000.0} if bot.prices else {})
    monkeypatch.setattr(clock_provider, "unix_ms", lambda: bot.now)
    bot = SimpleNamespace(now=session(MON).closes - 3 * HOUR)
    bot = Bot(service)
    email_alarm.file_for(Path(config.DB_PATH)).write_text(ADDRESS)
    bot.live(60)
    assert service.status == "up" and service.emails == []
    return bot


@pytest.fixture
def both(bot, monkeypatch):
    """One whose coin dip buyer, which looks every minute, has bought a coin in the last hour."""
    monkeypatch.setattr(config, "COIN_DIP_BUYER_ENABLED", True)
    bot.coins = coin_dip_buyer.CoinDipBuyer(coin_dip_buyer.path_for(), 2_000, test_coin_dip_buyer.Exchange())
    bot.coins.feed.falls("DOGE", .35, hour=(bot.now - test_coin_dip_buyer.NOON) // HOUR)
    bot.live(60)
    return bot


def test_while_all_is_well_no_email_comes(bot, service):
    bot.live(26 * 60)
    assert service.emails == [] and service.status == "up"
    assert "Last report of the main bot, 2027-03-09 " in service.last
    assert "all is well, and it holds 2 paper trades, the index dip buyer 3. If the subject says DOWN, nothing" in service.last


def test_an_email_comes_an_hour_after_it_stopped_but_not_for_an_update(bot, service):
    bot.off(5)
    bot.start()
    bot.live(60)
    assert service.emails == []
    last = service.signals[-1][0]
    bot.off(70)
    assert [(state, when) for state, when, _ in service.emails] == [("DOWN", last + HOUR)]
    bot.start()
    bot.live(10)
    assert [state for state, *_ in service.emails] == ["DOWN", "UP"]


def hangs(bot, monkeypatch):
    bot.rounds = False


def gets_no_prices(bot, monkeypatch):
    bot.prices = False
    gets_no_prices_for_it(bot, monkeypatch)


def fails_every_trading_round(bot, monkeypatch):
    bot.trading_rounds = False


def fails_one_trading_round_in_two(bot, monkeypatch):
    bot.failed = lambda minute: setattr(bot, "trading_rounds", minute // 15 % 2 == 0)


def has_a_dip_buyer_that_hangs(bot, monkeypatch):
    bot.dip_buyer_looks = False


def gets_no_prices_for_it(bot, monkeypatch):
    bot.dips.feed.silent = {"markets"}


def gets_no_closing_prices(bot, monkeypatch):
    bot.dips.feed.silent = {"30m"}


def never_started_it(bot, monkeypatch):
    bot.dip_buyer_looks = False
    bot.dips.path.unlink()


def does_not_want_it(bot, monkeypatch):
    never_started_it(bot, monkeypatch)
    monkeypatch.setattr(config, "INDEX_DIP_BUYER_ENABLED", False)


def has_stopped_it(bot, monkeypatch):
    with sqlite3.connect(bot.dips.path) as account:
        account.execute("UPDATE account SET stopped_ms = ?", (bot.now,))


def finds_the_fee_too_high(bot, monkeypatch):
    bot.dips.feed.settings["growthMode"] = "disabled"


def fills_its_disk(bot, monkeypatch):
    monkeypatch.setattr(bot_alarm.shutil, "disk_usage", lambda folder: SimpleNamespace(free=1.94e9))


def has_a_part_that_keeps_failing(bot, monkeypatch):
    bot.failed = lambda minute: minute % 10 < 5            # It is started again after five minutes, and fails once more


def had_a_part_that_failed(bot, monkeypatch):
    until = bot.now // MINUTE + 10
    bot.failed = lambda minute: minute < until


def cannot_read_its_account(bot, monkeypatch):
    bot.dip_buyer_looks = False
    bot.dips.path.write_text("This is no database, though it is long enough to look like one that somebody has damaged. " * 20)


@pytest.mark.parametrize("trouble, within, words", [
    (gets_no_prices, 52, "it gets no prices from Hyperliquid: none since 2027-03-08 18:59 UTC"),
    (hangs, 52, "it hangs or keeps failing: no good round since 2027-03-08 18:59 UTC"),
    (fails_every_trading_round, 82, "it cannot look for new trades: no good look since 2027-03-08 18:45 UTC"),
    (fails_one_trading_round_in_two, None, None),
    (has_a_dip_buyer_that_hangs, 40, "the index dip buyer does not work any more"),
    (gets_no_prices_for_it, 90, "the index dip buyer gets no answer from the exchange"),
    (gets_no_closing_prices, 160, "the index dip buyer could not act on the last close of the stock market"),
    (never_started_it, 35, "the index dip buyer has not started"),
    (does_not_want_it, None, None),
    (had_a_part_that_failed, None, None),
    (cannot_read_its_account, 32, "it cannot see how it is doing: DatabaseError"),
])
def test_an_email_says_what_is_wrong_until_it_is_right_again(bot, service, monkeypatch, trouble, within, words):
    began = bot.now
    trouble(bot, monkeypatch)
    bot.live(27 * 60)
    if words is None:
        assert service.emails == []
        return
    ((state, when, text),) = service.emails                 # It stays DOWN, and causes no second email
    assert state == "DOWN" and words in text and began + 29 * MINUTE <= when <= began + within * MINUTE
    assert "The main bot is running, but something has been wrong since 2027-03-08 " in text and ADDRESS[-36:] not in text


@pytest.mark.parametrize("trouble, words", [
    (has_stopped_it, "the index dip buyer has stopped for good, by its loss limit or the close command"),
    (finds_the_fee_too_high, "the index dip buyer buys nothing, because an order there costs too much now"),
    (fills_its_disk, "the disk is nearly full: 1.9 GB left"),
    (has_a_part_that_keeps_failing, "a part of it has failed: bg-housekeeping"),
])
def test_what_may_last_is_told_once_and_does_not_hide_that_the_bot_stops(bot, service, monkeypatch, trouble, words):
    began = bot.now
    trouble(bot, monkeypatch)
    bot.live(28 * 60)
    (down, when, text), (up, later, more) = service.emails
    assert (down, up) == ("DOWN", "UP") and words in text and when < began + 100 * MINUTE and DAY <= later - began <= DAY + 70 * MINUTE
    assert f"You know already that {words.split(':')[0]}. If the subject" in more
    bot.off(61)
    assert service.emails[-1][0] == "DOWN" and len(service.emails) == 3
    bot.start()
    bot.live(20)
    assert [state for state, *_ in service.emails] == ["DOWN", "UP", "DOWN"]    # Told again after a restart


def test_it_tells_about_the_coin_dip_buyer_too(both, service):
    both.live(60)
    assert service.emails == [] and "2 paper trades, the index dip buyer 0, the coin dip buyer 1. If" in service.last


@pytest.mark.parametrize("trouble, within, words", [
    ("hangs", 40, "the coin dip buyer does not work any more"),
    ("has no file", 35, "the coin dip buyer has not started"),
    ("contexts", 150, "the coin dip buyer gets no answer from the exchange"),
    ("candles", 130, "the coin dip buyer could not act on the prices of the last hour"),
    ("mids", 52, "it gets no prices from Hyperliquid: none since 2027-03-08 19:59 UTC"),
    ("stopped", 40, "the coin dip buyer has stopped for good, by its loss limit or the close command"),
    ("not wanted", None, None),
])
def test_what_can_be_wrong_with_the_coin_dip_buyer(both, service, monkeypatch, trouble, within, words):
    began, buyer = both.now, both.coins
    if trouble in ("hangs", "has no file", "not wanted"):
        both.coins = None
    if trouble in ("has no file", "not wanted"):
        buyer.path.unlink()
    with sqlite3.connect(buyer.path) if both.coins else contextlib.nullcontext() as account:
        if trouble == "candles":                                # And without the prices of a week ago it cannot decide
            account.execute("DELETE FROM prices WHERE hour < ?", (both.now // HOUR - 24,))
        if trouble == "stopped":
            account.execute("UPDATE account SET stopped_ms = ?", (both.now,))
    monkeypatch.setattr(config, "COIN_DIP_BUYER_ENABLED", trouble != "not wanted")
    buyer.feed.silent, both.prices = {trouble}, trouble != "mids"
    for _ in range(4):                                          # Each of them by the minute
        both.live(60)
    if words is None:
        assert service.emails == []
        return
    ((state, when, text),) = service.emails
    assert state == "DOWN" and words in text and began + 29 * MINUTE <= when <= began + within * MINUTE


@pytest.fixture
def joint(bot, service, monkeypatch):
    """One with the joint account, whose pool and buyers a test can change."""
    monkeypatch.setattr(config, "JOINT_ACCOUNT_ENABLED", True)
    world = test_joint_account.World()
    bot.joint = joint_account.JointAccount(joint_account.path_for(), 2_000, world, {buyer: world.hear(buyer) for buyer in ("crash", "dips")})
    bot.live(60)
    assert service.emails == [] and "2 paper trades, the index dip buyer 0. If" in service.last
    return bot


@pytest.mark.parametrize("trouble, within, words", [
    ("hangs", 40, "the joint account does not work any more"),
    ("has no file", 35, "the joint account has not started"),
    ("no answer", 150, "the joint account gets no answer from the exchange"),
    ("no crash buyer", 95, "the joint account does not hear from the crash buyer"),
    ("no buyers", 95, "the joint account does not hear from the crash buyer and the index dip buyer"),
    ("pool", 95, "Hyperliquid's own pool has lost money: it is 2.5% below its best value"),
    ("stopped", 40, "the joint account has stopped for good, by its loss limit or the close command"),
    ("not wanted", None, None),
])
def test_what_can_be_wrong_with_the_joint_account(joint, service, monkeypatch, trouble, within, words):
    began, account = joint.now, joint.joint
    if trouble in ("hangs", "has no file", "not wanted"):
        joint.joint = None
    if trouble in ("has no file", "not wanted"):
        account.path.unlink()
    if trouble == "stopped":
        with sqlite3.connect(account.path) as db_file:
            joint_account.stop(db_file, joint.now)
    if trouble == "pool":
        account.feed.moves(pool=-.025)
    account.feed.silent = {"no answer": {"pool"}, "no crash buyer": {"crash"}, "no buyers": {"crash", "dips"}}.get(trouble, set())
    monkeypatch.setattr(config, "JOINT_ACCOUNT_ENABLED", trouble != "not wanted")
    for _ in range(4):
        joint.live(60)
    if words is None:
        assert service.emails == []
        return
    ((state, when, text),) = service.emails
    assert state == "DOWN" and f"{words}. " in text and began + 29 * MINUTE <= when <= began + within * MINUTE


def test_a_pool_that_stays_low_does_not_hide_that_the_bot_stops(joint, service):
    joint.joint.feed.moves(pool=-.025)
    joint.live(27 * 60)
    assert [state for state, *_ in service.emails] == ["DOWN", "UP"] and "You know already that Hyperliquid's own pool has lost money" in service.last
    joint.off(100)
    assert [state for state, *_ in service.emails] == ["DOWN", "UP", "DOWN"]


def test_the_worst_comes_first_and_something_worse_is_told_too(bot, service, monkeypatch):
    fills_its_disk(bot, monkeypatch)
    bot.live(60)
    hangs(bot, monkeypatch)
    bot.live(60)
    (first, _, disk), (second, *_), (third, _, hang) = service.emails
    assert (first, second, third) == ("DOWN", "UP", "DOWN")
    assert "the disk is nearly full: 1.9 GB left" in disk and "it hangs or keeps failing: no good round since 2027-03-08 19:59 UTC" in hang


def test_after_a_start_it_says_nothing_until_a_round_has_worked(bot, service):
    bot.off(5)
    bot.start()
    began, bot.rounds = bot.now, False
    service.signals.clear()
    bot.live(25)
    assert service.signals == [] and service.emails == []
    bot.live(10)
    ((state, when, text),) = service.emails
    assert state == "DOWN" and when == began + 30 * MINUTE and "no good round since 2027-03-08 19:05 UTC" in text
    bot.start()
    bot.live(25)
    assert len(service.emails) == 1
    bot.live(10)                                                # A restart did not help
    assert [state for state, *_ in service.emails] == ["DOWN", "UP", "DOWN"] and "no good round" in service.emails[-1][2]
    bot.rounds = True
    bot.live(6)
    assert service.status == "up" and len(service.emails) == 4


# --- the rounds ---------------------------------------------------------------------------

@pytest.mark.parametrize("trading", [True, False])
@pytest.mark.parametrize("worked", [True, False])
def test_only_rounds_without_an_error_count(monkeypatch, trading, worked):
    bot, told = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot), []
    bot.container, bot._cycle_count, bot._fast_cycle_count = SimpleNamespace(), 0, 0
    bot.runtime_config = SimpleNamespace(poll=lambda container: None)
    bot.runtime_monitor = SimpleNamespace(evaluate_and_alert=lambda **_: None)
    bot.alarm = SimpleNamespace(worked=lambda trading: told.append(trading))
    for name in ("run_reporting", "heartbeat_active", "check_file_kill_switch"):
        monkeypatch.setattr(main, name, lambda *_: False)
    for name in ("run_trading_cycle", "run_fast_cycle"):
        monkeypatch.setattr(main, name, lambda *_: worked)
    (bot._run_trading_cycle if trading else bot._fast_cycle)()
    assert told == [trading] * worked


def test_a_trading_round_that_breaks_off_did_not_work():
    broken = SimpleNamespace(live_trader=None, scorer=SimpleNamespace(score_all_strategies=lambda: 1 / 0))
    assert trading_cycle.run_trading_cycle(broken, 1) is False


def test_the_bot_starts_the_alarm_with_its_other_parts(monkeypatch):
    started = {}
    monkeypatch.setattr(main.health_registry, "register", lambda *args, **kwargs: None)
    bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
    bot.task_runner = SimpleNamespace(register=lambda name, target, **_: started.update({name: target}))
    bot.container = SimpleNamespace(options_scanner=None)
    bot._register_background_tasks()
    assert started["bg-alarm"] == bot.alarm.tick and "bg-alarm" in bot._startup_background_task_names
    started["bg-alarm"]()                                      # Without an address it does nothing


# --- setting it up ------------------------------------------------------------------------

def test_setting_it_up(bot, service, monkeypatch, tmp_path, capsys):
    file = email_alarm.file_for(Path(config.DB_PATH))
    Path(config.DB_PATH).touch()
    paper, inside = (ADDRESS.replace("abcdef01", part) for part in ("11111111", "22222222"))
    monkeypatch.setattr(crash_report, "FOLDER", tmp_path / "shown")
    crash_report.FOLDER.mkdir()
    (crash_report.FOLDER / "paper.json").write_text(json.dumps({"alarm_mark": email_alarm.mark(paper)}))
    (crash_report.FOLDER / "test.json").write_text(json.dumps({"alarm": "from a version without marks"}))
    (crash_report.FOLDER / "real.json").write_text("{")
    (tmp_path / "bot.crash_buyer.alarm").write_text(inside + "\n")

    def set_up(*typed):
        answers = iter(typed)
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        assert command.main([]) == 0
        return capsys.readouterr().out

    assert "is on, and works" in set_up("")
    old = time.time() - 600
    os.utime(file, (old, old))
    assert f"nothing has got through since {email_alarm.utc(int(old * 1000))}" in set_up("")
    file.unlink()
    service.signals.clear()
    said = set_up(paper, inside.upper(), "")
    assert "is off" in said and said.count("another of your alarms has this address") == 2 and "Nothing was changed" in said
    assert service.signals == [] and not file.exists()
    said = set_up(ADDRESS)
    assert "sends you an email when the main bot stops" in said and "when the main bot reports that it is ready" in said
    assert file.read_text() == ADDRESS and file.stat().st_mode & 0o777 == 0o600
    bot.live(10)
    (down, _, text), (up, *_) = service.emails
    assert (down, up) == ("DOWN", "UP") and "only a test, sent while setting up the alarm of the main bot" in text
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "other.db"))
    with pytest.raises(SystemExit, match="no bot at"):
        command.main([])


def test_the_link_in_the_emails_leads_to_the_guide():
    def headings(file):
        return {h.lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", (ROOT / file).read_text(), re.M)}

    assert bot_alarm.GUIDE.split("#")[1] in headings("README.md") and len(bot_alarm.GUIDE) < 65
    assert "(docs/email-alarm.md)" in (ROOT / "README.md").read_text() and (ROOT / "docs/email-alarm.md").exists()
