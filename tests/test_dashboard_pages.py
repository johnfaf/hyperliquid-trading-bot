"""The pages that say what the bot does right now: Status, Refusals, the dip buyers, Positions, Traders, Audit and What was tested."""
import json
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import config
from src.core.data_source_registry import DataSourceRegistry
from src.core.health_registry import SubsystemHealthRegistry, SubsystemState
from src.core.price_text import price_text
from src.data import database as db, decision_journal, refusals, signal_log
from src.notifications import telegram_bot
from src.signals import index_dips, moments
from src.trading import coin_dip_buyer, crash_buyer, crash_report, index_dip_buyer, joint_account
from src.ui.reporter import Reporter
from src.ui.v2 import coin_dip_page, crash_page, dip_page, joint_page, parts, refusal_report, state
from src.ui.v2.app import _TEMPLATES_DIR, create_app
from src.ui.v2.cache import invalidate
from src.ui.v2.routers import audit, tested, traders
from src.ui.v2.trade_review import open_book
from src.ui.v2.words import plain

NOW = datetime.now(timezone.utc)
PAGES = ("/running", "/refusals", "/joint-account", "/crash-buyer", "/index-dip-buyer", "/coin-dip-buyer", "/positions", "/traders", "/audit",
         "/tested")


@pytest.fixture(autouse=True)
def bot(tmp_path, monkeypatch):
    """A bot that has just started: an empty database and no part running."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr(crash_report, "FOLDER", tmp_path / "status")
    monkeypatch.setattr(crash_page, "path_for", lambda: tmp_path / "bot.crash_buyer.sqlite3")
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", True)
    crash_report.FOLDER.mkdir()
    state.reset_components()
    invalidate()
    yield
    state.reset_components()
    invalidate()


@pytest.fixture
def client(operator_session):
    return operator_session(TestClient(create_app(), base_url="https://testserver", headers={"Origin": "https://testserver"}))


def running(name, status=SubsystemState.HEALTHY, reason="", **stats):
    """A part of the bot that answers with these numbers."""
    registry = state.get_components().health_registry or SubsystemHealthRegistry()
    registry.register(name)
    registry.set_status(name, status, reason)
    state.set_components(health_registry=registry, **{name: SimpleNamespace(get_stats=lambda: stats, enabled=True)})


def row(name):
    seen = parts.snapshot()
    return next(part for part in seen["ideas"] + seen["helpers"] if part["name"] == name)


def refuse(reason, hours_ago=1, source="strategy", trade=None):
    at = (NOW - timedelta(hours=hours_ago)).isoformat()
    with db.get_connection() as conn:
        number = conn.execute("SELECT count(*) FROM decision_snapshots").fetchone()[0]
        conn.execute("""
            INSERT INTO decision_snapshots (decision_id, created_at, updated_at, coin, side, source, final_status,
                rejection_reason, paper_trade_id) VALUES (?, ?, ?, 'BTC', 'long', ?, ?, ?, ?)
        """, (f"page{number}", at, at, source, "paper_opened" if trade else "rejected", reason, trade))


class RealTrader:
    """Stands in for the live trader with two real positions, one of them without a stop."""
    dry_run, public_address = False, "0x" + "1" * 40
    daily_pnl = daily_realized_pnl = daily_unrealized_pnl = -3.21
    max_daily_loss = 50.0

    def __init__(self):
        self.stopped, self.silent, self.done = True, set(), []
        self.held = [{"coin": "BTC", "size": 0.001, "side": "long", "entry_price": 86_900, "unrealized_pnl": 0.4, "leverage": 3},
                     {"coin": "kPEPE", "size": -12_000, "side": "short", "entry_price": 0.0043, "unrealized_pnl": -1.08, "leverage": 2}]
        self.api_manager = SimpleNamespace(post=self.ask)

    def ask(self, request, **_):
        if request["type"] in self.silent:
            raise ConnectionError("no answer")
        if request["type"] == "allMids":
            return {"BTC": "87300"}
        return [{"time": 1_798_000_000_000, "coin": "SOL", "side": "A", "sz": "0.4", "px": "131.2", "fee": "0.01", "closedPnl": "-1.32", "dir": "Close Long"},
                {"time": 1_798_000_060_000, "coin": "ETH", "side": "B", "sz": "0.02", "px": "2890", "fee": "0.01", "closedPnl": "0.0", "dir": "Open Long"}]

    def get_positions(self, force_fresh=False):
        return None if "positions" in self.silent else list(self.held)

    def get_open_orders(self):
        return None if "orders" in self.silent else [{"coin": "BTC", "leg": "sl", "trigger_px": 85_100}]

    def _classify_protective_leg(self, order):
        return order

    def get_kill_switch_state(self):
        return {"active": self.stopped, "reason": "daily loss of $52", "status_reason": None, "operator_bypass": False}

    def operator_clear_kill_switch(self, *, reason, operator):
        self.stopped = False
        self.done.append((reason, operator))
        return {"cleared": True}

    def cancel_entry_orders_detailed(self, coin=None):
        return {"success": "cancel" not in self.silent}

    def close_position(self, coin):
        self.done.append(coin)
        if "close" not in self.silent:
            self.held = [row for row in self.held if row["coin"].upper() != coin]
        return {"status": "ok"}


@pytest.fixture
def trader():
    trader = RealTrader()
    state.set_components(live_trader=trader)
    return trader


def test_the_real_positions_are_shown_with_their_stops(client, trader):
    page = client.get("/positions").text
    assert "daily loss of $52" in page and page.count('data-open="close-position"') == 2
    assert page.count("No stop") == 1 and "85,100" in page and "87,300" in page and "No price" in page
    trader.dry_run = True                       # Without real orders this part is left out, and nobody asks for it
    trader.get_positions = None
    invalidate()
    assert "Real positions" not in client.get("/positions").text and client.get("/api/positions").json()["positions"] == []


def test_what_the_exchange_does_not_answer_is_never_shown_as_nothing(client, trader):
    trader.silent = {"orders", "allMids"}
    page = client.get("/positions").text
    assert "No stop" not in page and page.count("<td>Unknown</td>") == 4 and page.count("No price") == 2
    trader.silent = {"positions"}
    invalidate()
    page = client.get("/positions").text
    assert "nobody knows here what is open" in page and "No real position is open" not in page
    assert "<strong>Unknown</strong>" in page
    trader.silent = {"userFills"}
    assert "did not answer" in client.get("/positions?fragment=trades").text


def test_the_latest_real_trades_come_newest_first(client, trader):
    page = client.get("/positions?fragment=trades").text
    assert page.index("ETH") < page.index("SOL") and "Opened" in page and "-$1.32" in page and "2026-12-23" in page


def test_a_real_position_is_closed_by_hand_with_a_reason(client, trader):
    close = "/api/operator/close_position"
    assert client.post(close, data={"coin": "kPEPE", "audit_reason": "no"}).json()["message"]
    assert trader.done == []
    answer = client.post(close, data={"coin": "kPEPE", "audit_reason": "its stop is stuck"})
    assert answer.status_code == 200 and trader.done == ["KPEPE"] and len(trader.held) == 1
    assert "kPEPE" not in client.get("/positions").text
    for silent in ("cancel", "close"):          # The page has a sentence for everything that can go wrong
        trader.silent = {silent}
        answer = client.post(close, data={"coin": "BTC", "audit_reason": "its stop is stuck"})
        assert answer.status_code == 409 and answer.json()["message"]


def test_the_kill_switch_is_cleared_by_hand_with_a_reason(client, trader):
    clear = "/api/operator/clear_kill_switch"
    assert client.post(clear, data={"audit_reason": ""}).status_code == 400 and trader.stopped
    assert client.post(clear, data={"audit_reason": "a wrong price, now gone"}).json()["ok"]
    assert trader.done == [("a wrong price, now gone", "dashboard")] and "kill switch has stopped" not in client.get("/positions").text


def test_the_pages_load_nothing_from_elsewhere(client):
    for template in _TEMPLATES_DIR.rglob("*.html"):
        assert re.findall(r"<(?:script|link|img|iframe)[^>]*(?:src|href)=\"(?!/)[^\"]*", template.read_text()) == [], template
    page, style = client.get("/positions"), client.get("/static/desk.css")
    assert page.headers["cache-control"] == "no-store"
    assert style.headers["cache-control"] == "no-cache"         # Asked for each time, so an update shows at once
    assert client.get("/static/desk.css", headers={"If-None-Match": style.headers["etag"]}).status_code == 304


def test_each_part_that_renews_itself_comes_back_with_the_same_name(client, trader):
    state.set_components(live_trader=trader, calibration=SimpleNamespace(), agent_scorer=None)
    for address in ("/positions?fragment=summary", "/positions?fragment=trades"):
        part = client.get(address).text
        name, again = re.search(r'id="([\w-]+)" data-renew="([^"]+)" data-every="\d+" data-on="[\w,]+"', part).groups()
        assert again == address and part.count(f'id="{name}"') == 1


@pytest.mark.parametrize("page", PAGES)
def test_only_the_owner_sees_these_pages(page):
    stranger = TestClient(create_app(), base_url="https://testserver")
    assert stranger.get(page, follow_redirects=False).headers["location"] == "/login"


@pytest.mark.parametrize("page", ("/", *PAGES))
def test_a_bot_that_has_just_started_can_be_looked_at(client, page):
    assert client.get(page).status_code == 200


# ── Status ───────────────────────────────────────────────────────

def test_every_part_tells_how_it_is_doing(client):
    running("position_monitor", followed_wallets=0, exits_only_wallets=0)
    running("llm_filter", SubsystemState.FAILED, "It did not start: no key")
    running("options_flow", SubsystemState.DISABLED, "OPTIONS_FLOW_ENABLED is false.")
    assert row("Wallet feed")["state"] == parts.WAITING and "The copy scan itself looks" in row("Wallet feed")["now"]
    assert row("Second look")["state"] == parts.BROKEN and row("Second look")["now"] == "It did not start: no key"
    assert row("Options traders") | {"what": ""} == {
        "name": "Options traders", "what": "", "state": parts.OFF, "ideas": 0, "trades": 0, "refused": None,
        "now": "OPTIONS_FLOW_ENABLED is false."}
    assert row("Copy trading")["now"] == "It is not started in this mode."
    text = client.get("/running").text
    assert "It did not start: no key" in text and "The server has sent no status" in text


def test_one_part_that_cannot_answer_does_not_hide_the_others(caplog):
    running("trade_memory", total_trades=7)
    running("agent_scorer")   # has no get_scorecard
    assert row("Trade memory")["now"] == "Remembers 7 trades."
    assert row("Track record")["state"] == parts.LIMITED and row("Track record")["now"] == "Its status cannot be read."
    assert "No status from agent_scorer" in caplog.text


def test_a_part_that_works_badly_is_not_shown_as_working():
    running("trade_memory", SubsystemState.DEGRADED, "The last three saves failed.", total_trades=1)
    assert row("Trade memory")["state"] == parts.LIMITED
    assert row("Trade memory")["now"] == "Remembers 1 trade. The last three saves failed."


def test_entries_that_could_not_be_stored_show_up(monkeypatch):
    monkeypatch.setattr(decision_journal, "_WRITE_FAILURES", {})      # Other tests break the database on purpose.
    running("bg-housekeeping")
    assert row("Database")["state"] == parts.ON
    monkeypatch.setattr(decision_journal, "_WRITE_FAILURES", {"snapshot_write": 1, "status_update": 2})
    assert row("Database")["state"] == parts.LIMITED and "3 entries about ideas could not be stored" in row("Database")["now"]


def test_the_email_alarm_says_whether_it_works_and_never_its_address(client, tmp_path):
    running("bg-alarm")
    assert row("Email alarm")["state"] == parts.OFF and "docs/email-alarm.md says how to set it up" in row("Email alarm")["now"]
    file = tmp_path / "bot.alarm"
    file.write_text("https://hc-ping.com/abcdef01-2345-6789-abcd-ef0123456789")
    assert row("Email alarm")["state"] == parts.ON
    assert "Email alarm" in client.get("/running").text and "abcdef01" not in client.get("/running").text
    os.utime(file, (time.time() - 7_260,) * 2)
    assert row("Email alarm")["state"] == parts.BROKEN and "The last signal got through 2 hours ago" in row("Email alarm")["now"]


def test_a_source_shows_what_its_ideas_became(client):
    running("options_flow")
    running("decision_firewall")
    assert row("Safety rules")["now"] == "No idea to judge in the last 24 hours."
    refuse("Low confidence 14% < 40%", source="options_flow")
    refuse("Low confidence 31% < 40%", source="options_flow")
    refuse(None, source="options_flow", trade=5)
    refuse("Low confidence 14% < 40%", source="options_flow", hours_ago=30)
    seen = row("Options traders")
    assert (seen["ideas"], seen["trades"], seen["refused"]) == (3, 1, "Too little confidence")
    assert row("Safety rules")["now"] == "1 of 3 ideas became paper trades in the last 24 hours."


def test_the_first_wallet_search_is_not_called_the_last():
    """The page said "last never" for as long as it ran."""
    running("strategy_identifier")
    assert row("Strategies of other wallets")["now"] == "No strategy found yet. It searches now, which takes about an hour."
    db.set_bot_state("last_wallet_search", NOW.timestamp() - 7_200)
    assert row("Strategies of other wallets")["now"] == "No strategy found yet. It searches once a day, last 2 hours ago."
    for kind, wallet in (("breakout", "0xa"), ("scalping", "0xa"), ("breakout", "0xb")):
        db.save_strategy(f"{kind}_{wallet}", "", kind, {"source_wallet": wallet})
    assert row("Strategies of other wallets")["now"] == "3 strategies from 2 wallets. It searches once a day, last 2 hours ago."


def test_the_options_market_shows_which_way_it_leans():
    running("options_flow")
    feeds = DataSourceRegistry()
    state.set_components(data_source_registry=feeds)
    assert row("Options traders")["now"] == "No look at the options market yet."
    feeds.mark_up("options_flow", metadata={"leans": {"BTC": "41 bets, 27% net up", "ETH": "13 bets, 15% net down"}})
    assert row("Options traders")["now"] == (
        "In the last 24 hours: BTC 41 bets, 27% net up. ETH 13 bets, 15% net down.")
    feeds.mark_down("options_flow", reason="Deribit did not answer for 2 of 2 coins.")
    assert row("Options traders")["state"] == parts.BROKEN


def test_the_loss_limits_say_in_plain_words_why_nothing_opens(monkeypatch):
    blocked = {"blocked": True, "reason": "equity_history_unavailable"}
    monkeypatch.setattr(parts, "paper_status", lambda now: blocked)
    assert row("Loss limits")["now"] == "No new trades: the value of the account has not been recorded yet."
    monkeypatch.setattr(parts, "paper_status", lambda now: {
        "blocked": False, "daily_loss": 12.0, "daily_budget": 100.0, "drawdown": 80.0, "drawdown_budget": 500.0})
    assert row("Loss limits")["now"] == "Lost $12 today, at most $100. $80 below the best value, at most $500."
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", False)
    assert row("Loss limits")["state"] == parts.OFF


def test_jobs_beside_the_bot(monkeypatch):
    assert parts.snapshot()["jobs"] is None
    monkeypatch.setattr(parts, "host_status", lambda *_: {"jobs": {
        "pilot_report": {"timer_active": True, "result": "success", "age_seconds": 7_300},
        "study_backup": {"timer_active": True, "result": "exit-code", "age_seconds": 90_000},
        "stock": {"timer_active": False, "result": "success", "age_seconds": 5},
        "stock_report": {"timer_active": True, "result": "success", "age_seconds": None}}})
    jobs = {job["name"]: (job["state"], job["now"]) for job in parts.snapshot()["jobs"]}
    assert jobs[parts.JOBS["pilot_report"]] == (parts.ON, "Last run 2 hours ago.")
    assert jobs[parts.JOBS["study_backup"]] == (parts.BROKEN, "The last run failed, 1 day ago.")
    assert jobs[parts.JOBS["stock"]] == (parts.OFF, "Its timer is stopped.")
    assert jobs[parts.JOBS["stock_report"]] == (parts.WAITING, "Waits for its first run.")
    assert jobs[parts.JOBS["copy_forward"]] == (parts.OFF, "Not installed.")


# ── Refusals ─────────────────────────────────────────────────────

def test_refusals_are_counted_by_rule_and_named_in_plain_words(client):
    refuse("Low confidence 14% < 40%")
    refuse("Low confidence 31% < 40%", source="options_flow")
    refuse("Current market read blocks long: BTC is trending_down (74% sure)")
    refuse(None, trade=3)
    refuse("Low confidence 14% < 40%", hours_ago=60)
    refuse("Low confidence 14% < 40%", hours_ago=2)
    seen = refusal_report.report(24)
    assert (seen["total"], seen["different"], seen["refused"], seen["executed"]) == (5, 2, 4, 1)
    assert [(rule["title"], rule["count"], rule["different"]) for rule in seen["rules"]] == [
        ("Too little confidence", 3, 2), ("Against the coin's trend", 1, 1)]
    assert seen["rules"][0]["verdict"] == ("Not checked yet", "neutral")
    assert client.get("/refusals?hours=168").text.count("Too little confidence") >= 1
    assert 'href="/refusals?hours=24" aria-current="true"' in client.get("/refusals?hours=5").text
    overview = client.get("/").text
    assert "Why ideas did not become trades" in overview and "Against the coin&#39;s trend" in overview


@pytest.mark.parametrize("kind, played, words", [
    (refusals.DATA, None, "Should not happen"), (refusals.FAULT, None, "Should not happen"),
    (refusals.LIMIT, None, "Limits the risk"), (refusals.TIMING, {"verdict": "wins"}, "Limits the risk"),
    (refusals.IDEA, None, "Not checked yet"), (refusals.MARKET, {"verdict": "loses"}, "Right"),
    (refusals.RECORD, {"verdict": "wins"}, "Too strict"), (refusals.IDEA, {"verdict": "unclear"}, "Not clear"),
    (refusals.IDEA, {"verdict": "too early"}, "Too few yet"),
])
def test_a_rule_is_judged_by_what_it_kept_away(kind, played, words):
    assert refusal_report.verdict(kind, played)[0] == words


def test_a_journal_that_cannot_be_read_is_not_shown_as_no_refusals(client, monkeypatch):
    monkeypatch.setattr(refusal_report.decision_journal, "summarize_recent_decisions", lambda hours: {"available": False, "reason": "x"})
    assert "The decision journal cannot be read." in client.get("/refusals").text
    assert "The trade ideas of this window cannot be read" in client.get("/").text


# ── Crash buyer ──────────────────────────────────────────────────

def account(kind="paper", ago_s=20, **changes):
    """What a crash buyer in its own container writes into the shared folder."""
    now = int(NOW.timestamp() * 1000)
    seen = {"started_ms": now - 5 * crash_buyer.DAY_MS, "seen_ms": now - ago_s * 1000, "stopped_ms": None, "start": 2_000.0,
            "value": 2_050.0, "lowest": 1_990.0, "open": 0, "closed": 0, "won": 0, "average": None, "btc_dip": -0.001,
            "btc_needs": -0.012, "book_cost": None, "orders": {}, "trades": [], "late": [], "alarm": "on", "alarm_ms": now,
            "lock": ["the paper account has finished 0 of 3 crash days"], **changes}
    (crash_report.FOLDER / f"{kind}.json").write_text(json.dumps(seen))


def trade(days_ago, coin="ETH", closed=True):
    opened = int(NOW.timestamp() * 1000) - days_ago * crash_buyer.DAY_MS
    return {"id": days_ago, "coin": coin, "opened_ms": opened, "due_ms": opened + crash_buyer.DAY_MS, "quantity": 0.05, "entry": 1_000.0,
            "closed_ms": opened + crash_buyer.DAY_MS if closed else None, "exit": 1_030.0 if closed else None, "net": 1.4 if closed else None}


def test_without_a_crash_buyer_the_page_says_how_to_get_one(client):
    text = client.get("/crash-buyer").text
    assert "No crash buyer reports here yet." in text and "deploy/crash-buyer/install.sh" in text
    assert crash_page.snapshot()["state"] == ("No status", "neutral")


def test_crash_buyers_in_their_own_containers_are_shown(client):
    account(trades=[trade(3), trade(1, "SOL", closed=False)], open=1, closed=1, won=1, average=0.028)
    account("test", trades=[trade(3)], orders={"done": 2, "refused": 0, "sent": 0}, alarm="off")
    seen = crash_page.snapshot()
    assert [(a["name"], a["state"][0]) for a in seen["accounts"]] == [("Paper money", "Holds 1 coin"), ("Test orders", "Waits for a crash")]
    assert [step[1:] for step in seen["steps"]] == [("1 of 3", False), ("Seen at the first crash", False), ("Bought and sold", True)]
    text = client.get("/crash-buyer").text
    assert "$2,050.00" in text and "+$1.40 (+2.80%)" in text and "Nobody hears when it stops" in text
    assert "Orders: 2 traded, 0 traded nothing, 0 waiting for an answer." in text


@pytest.mark.parametrize("changes, words", [
    ({"ago_s": 600}, "Not running"), ({"stopped_ms": 5}, "Stopped for good"), ({"late": ["ETH"]}, "Cannot sell"),
    ({"btc_needs": None, "btc_dip": None}, "Loading prices"),
])
def test_trouble_of_a_crash_buyer_is_seen_on_the_overview(client, changes, words):
    account(**changes)
    account("test")
    if words != "Loading prices":
        assert crash_page.snapshot()["state"] == (words, "bad")
    assert words in client.get("/").text and words in client.get("/crash-buyer").text


def test_real_money_is_shown_as_locked_until_the_lock_opens():
    account("real")
    assert crash_page.snapshot()["accounts"][0]["state"] == ("Locked", "warn")
    account("real", lock=[])
    assert crash_page.snapshot()["accounts"][0]["state"] == ("Waits for a crash", "good")


def test_an_unreadable_account_is_named_and_the_others_stay(client):
    account("test")
    (crash_report.FOLDER / "paper.json").write_text("{")
    text = client.get("/crash-buyer").text
    assert "The account cannot be read: Paper money, in its own container." in text and "Play money" not in text
    assert "Test orders" in text and "No crash buyer reports here yet." not in text


def test_the_crash_buyer_inside_the_bot_is_shown_too(client):
    with sqlite3.connect(crash_page.path_for()) as file:
        file.execute("CREATE TABLE anything (x)")
    assert "The account cannot be read: Paper money, inside this bot." in client.get("/crash-buyer").text
    crash_page.path_for().unlink()
    crash_buyer.CrashBuyer(crash_page.path_for())
    invalidate()
    account()
    seen = crash_page.snapshot()
    assert [a["where"] for a in seen["accounts"]] == ["Inside this bot", "In its own container"] and seen["twice"]
    assert "Two paper accounts make the same trades." in client.get("/crash-buyer").text


# ── Index dip buyer ──────────────────────────────────────────────

def dips(fee=0.00009, done=True, ago_s=20, **changes):
    """The account after a weak close of the S&P 500, before it has any price of the Nasdaq-100."""
    now, path = int(time.time() * 1000), index_dip_buyer.path_for()
    last = index_dips.last_session(now)
    index_dip_buyer.IndexDipBuyer(path, 2_000.0, feed=None)
    with sqlite3.connect(path) as file:
        for name, value in {"started_ms": last.opens, "value": 2_010, "seen_ms": now - ago_s * 1000, **changes}.items():
            file.execute(f"UPDATE account SET {name} = ?", (value,))
        file.execute("UPDATE markets SET fee = ?, price = 6980, done_ms = ?", (fee, last.closes if done else 0))
        file.executemany("INSERT INTO days VALUES ('S&P 500', ?, ?, ?, ?)", [
            ((last.day - timedelta(days=1)).isoformat(), 7_030, 6_990, 7_010), (last.day.isoformat(), 7_015, 6_975, 6_978)])
        file.executemany("INSERT INTO trades (market, why, opened_ms, quantity, entry_mid, entry, fees, funded_ms, closed_ms, exit, net) "
                         "VALUES ('S&P 500', ?, ?, 0.1, 6978, 6979, 0.06, 0, ?, ?, ?)", [
                             ("Falling Monday, then Weak close", last.closes - 7 * 86_400_000, last.closes - 6 * 86_400_000, 6_900, -8.03),
                             ("Weak close", last.closes, None, None, None)])


def test_the_index_dip_buyer_shows_its_account_and_what_its_rules_see(client):
    assert "No account to show." in client.get("/index-dip-buyer").text and "No account" in client.get("/").text
    dips()
    invalidate()
    text = client.get("/index-dip-buyer").text
    for shown in ("$2,010.00", "+0.5% since", "$698.00", "Holds 1 position", "0% won", "-1.15% on average", "At 8% of the day&#39;s range",
                  "Says hold", "1 held", "Until the next close", "No prices yet", "0.009%", "-$8.03 (-1.15%)", "Falling Monday, then Weak close"):
        assert shown in text, shown
    assert "Holds 1 position" in client.get("/").text
    index_dip_buyer.path_for().write_text("not a database")
    invalidate()
    assert "No account to show." in client.get("/index-dip-buyer").text


@pytest.mark.parametrize("changes, words, tone", [
    ({"ago_s": 600}, "Not running", "bad"), ({"stopped_ms": 5}, "Stopped for good", "bad"),
    ({"done": False, "ago_s": -600}, "No closing prices", "bad"), ({"fee": 0.0009}, "Fee too high to buy", "warn"),
    ({"done": False, "started_ms": 2**42}, "Loading prices", "neutral"),
])
def test_trouble_of_the_index_dip_buyer_is_seen_on_the_overview(client, changes, words, tone):
    dips(**changes)
    assert dip_page.snapshot(index_dip_buyer.path_for())["state"] == (words, tone)
    assert words in client.get("/").text and words in client.get("/index-dip-buyer").text


# ── Coin dip buyer ───────────────────────────────────────────────

def coin_dips(ago_s=20, **changes):
    """The account with one coin held, one sold at a loss, and three that it looks at."""
    now, path = int(time.time() * 1000), coin_dip_buyer.path_for()
    hour = now // 3_600_000
    coin_dip_buyer.CoinDipBuyer(path, 2_000.0, feed=None)
    with sqlite3.connect(path) as file:
        for name, value in {"value": 1_980, "seen_ms": now - ago_s * 1000, "done_hour": hour, "ranked_day": now // 86_400_000, **changes}.items():
            file.execute(f"UPDATE account SET {name} = ?", (value,))
        file.executemany("INSERT INTO coins VALUES (?, ?, ?, ?, ?)", [
            (coin, price, week, distance, moments.expected(moments.Moment(week, distance)) if week else None)
            for coin, price, week, distance in (("DOGE", .08, -.35, -.12), ("BTC", 90_000, .01, .002), ("ETH", 3_000, .02, .003), ("SOL", 100, None, None))])
        file.executemany("INSERT INTO trades (coin, opened_ms, due_ms, week, distance, expected, quantity, entry_mid, entry, fees, closed_ms, exit_mid, exit, net) "
                         "VALUES (?, ?, ?, ?, ?, .0231, ?, ?, ?, .05, ?, ?, ?, ?)", [
                             ("ARB", now - 9e7, now - 4e6, -.33, -.15, 100, .5, .5, now - 4e6, .4, .4, -10.1),
                             ("DOGE", now - 3e6, now + 8e7, -.35, -.12, 625, .081, .0811, None, None, None, None)])


def test_the_coin_dip_buyer_shows_its_account_and_the_table_that_it_buys_by(client):
    text = client.get("/coin-dip-buyer").text
    assert "No account to show." in text and "What a buy brought within a day" in text and "No account" in client.get("/").text
    coin_dips()
    invalidate()
    text = client.get("/coin-dip-buyer").text
    for shown in ("$1,980.00", "-1.0% since", "$50.00", "1 of at most 20 coins", "Holds 1 coin", "0% won", "-20.20% on average", "The best of 3 coins",
                  "Held until", "No buy", "-35% in a week, 12% below its average", "-$10.10 (-20.20%)", "Now: BTC, ETH\">", "<i>2</i>", "Coins that are there now"):
        assert shown in text, shown
    assert "Holds 1 coin" in client.get("/").text
    coin_dip_buyer.path_for().write_text("not a database")
    invalidate()
    assert "No account to show." in client.get("/coin-dip-buyer").text


@pytest.mark.parametrize("changes, words, tone", [
    ({"ago_s": 600}, "Not running", "bad"), ({"stopped_ms": 5}, "Stopped for good", "bad"),
    ({"done_hour": 5}, "No prices", "bad"), ({"done_hour": 0, "resumed_ms": 2**42}, "Loading prices", "neutral"),
])
def test_trouble_of_the_coin_dip_buyer_is_seen_on_the_overview(client, changes, words, tone):
    coin_dips(**changes)
    assert coin_dip_page.snapshot(coin_dip_buyer.path_for())["state"] == (words, tone)
    assert words in client.get("/").text and words in client.get("/coin-dip-buyer").text


# ── Joint account ────────────────────────────────────────────────

def joint(ago_s=20, silent=(), fall=0.0, hours=30, **changes):
    """The account 30 hours after a gain of the crash buyer, with the index dip buyer at half size."""
    now, path = int(time.time() * 1000), joint_account.path_for()
    hour = (now - joint_account.LOOK_MS) // 3_600_000
    joint_account.JointAccount(path, 2_000.0, feed=None, buyers={"crash": None, "dips": None})
    with sqlite3.connect(path) as file:
        for name, value in {"value": 2_031.5, "pool": 1_001.5, "seen_ms": now - ago_s * 1000, "hour": hour, **changes}.items():
            file.execute(f"UPDATE account SET {name} = ?", (value,))
        file.execute("UPDATE pool SET growth = ?, yearly = .0672", (1 - fall,))
        file.executemany("UPDATE buyers SET invested = ?, size = ?, seen_ms = ?, silent = ? WHERE buyer = ?", [
            (.05, 1, now, "crash" in silent, "crash"), (.66, .5, 0, "dips" in silent, "dips")])
        file.executemany("INSERT INTO equity VALUES (?, ?, ?, ?, ?)", [(hour - hours, 1_970, -30, 0, 0), *(
            (h, 2_031.5, 50 if h == hour else 0, 10 if h == hour else 0, 1.5 if h == hour else 0) for h in range(hour - hours + 1, hour + 1))])


def test_the_joint_account_shows_what_each_part_brought(client):
    assert "No account to show." in client.get("/joint-account").text and "No account" in client.get("/").text
    joint()
    invalidate()
    text = client.get("/joint-account").text
    for shown in ("$2,031.50", "+1.6% since", "Lowest -1.5%", "The server costs $20.00 a month", "$1,001.50", "49% of the account", "below 40% or above 60%",
                  "$771.97", "Carried by $1,030.00 outside the pool", "Account +$31.50", "Without the pool +$30.00", "<polyline", "Holds 5% of the account",
                  "Holds 33% of the account, at half size", "At its best value. The exchange shows 6.7% a year for it", "+$20.00", "+$10.00", "+$1.50"):
        assert shown in text, shown
    assert "+1.6% so far" in client.get("/").text and "desk-decision-empty" not in text
    lines = dict(re.findall(r'line-(\w+)" points="([^"]+)"', text))
    account, without = ([float(point.split(",")[1]) for point in lines[name].split()] for name in ("account", "without"))
    assert f'y1="{account[0]}"' in text and account[0] == without[0]             # Both begin at nothing, where the line of zero is
    assert account[1] == without[1] > account[0] > without[-1] > account[-1]     # Down at first, and the pool's gain on top at the end
    joint_account.path_for().write_text("not a database")
    invalidate()
    assert "No account to show." in client.get("/joint-account").text


@pytest.mark.parametrize("changes, badge, tone, words", [
    ({"ago_s": 600}, "Not running", "bad", "Last look: "), ({"ago_s": 600, "seen_ms": 0, "started_ms": 5}, "Not running", "bad", "Last look: never."),
    ({"stopped_ms": 5, "pool": 0}, "Stopped for good", "bad", "Taken out"), ({"hour": 5}, "Asks about the pool", "neutral", "It asks again every minute"),
    ({"fall": .025}, "The pool lost money", "warn", "The pool is 2.5% below its best value."),
    ({"silent": ("crash",)}, "No crash buyer", "warn", "install it again"),
    ({"silent": ("crash", "dips")}, "No crash buyer and no index dip buyer", "warn", "No report yet"),
    ({"hours": 5}, "+1.6% so far", "good", "Where the result comes from"),
])
def test_trouble_of_the_joint_account_is_seen_on_the_overview(client, changes, badge, tone, words):
    joint(**changes)
    assert joint_page.snapshot(joint_account.path_for())["state"] == (badge, tone)
    text = client.get("/joint-account").text
    assert badge in client.get("/").text and badge in text and words in text and ("<polyline" in text) is ("hours" not in changes)


def test_a_page_says_when_an_account_was_never_looked_after(client):
    coin_dips(seen_ms=0, started_ms=5)
    assert "Last look: never." in client.get("/coin-dip-buyer").text


def test_the_heat_map_is_the_table_that_decides():
    seen = coin_dip_page.snapshot(None)["table"]
    known = moments.table()
    assert [[cell["gain"] for cell in cells] for _, cells in seen["rows"]] == known["long"]
    assert {cell["shade"] for _, cells in seen["rows"] for cell in cells if cell["gain"] >= moments.LEAST} == {3}
    assert all(cell["shade"] < 3 for _, cells in seen["rows"] for cell in cells if cell["gain"] < moments.LEAST)
    assert [name for name, _ in seen["rows"]][:2] == ["Below −40%", "−40% to −30%"] and seen["distances"][5:8] == ["−2% to −1%", "−1% to 0%", "0% to +2%"]
    assert seen["rows"][-1][0] == "Above +60%"


@pytest.mark.parametrize("on", [True, False])
def test_the_refusals_page_says_how_rare_good_moments_are(client, monkeypatch, on):
    monkeypatch.setattr(config, "FIREWALL_MOMENT_RULE_ENABLED", on)
    assert (f"That holds in {moments.table()['good']:.1%} of all hours" in client.get("/refusals").text) is on


# ── Positions ────────────────────────────────────────────────────

def hold(coin="BTC", side="long", entry=100.0, size=2.0, leverage=2.0):
    with db.get_connection() as conn:
        conn.execute("""
            INSERT INTO paper_trades (coin, side, entry_price, size, leverage, status, opened_at, stop_loss, take_profit, metadata)
            VALUES (?, ?, ?, ?, ?, 'open', ?, 95, 110, '{"source": "options_flow"}')
        """, (coin, side, entry, size, leverage, NOW.isoformat()))


def prices(minutes_ago=1, **mids):
    db.set_bot_state("paper_mark_prices", {"observed_at": (NOW - timedelta(minutes=minutes_ago)).isoformat(), "mids": mids})


def test_open_paper_trades_are_valued_at_current_prices(client):
    hold()
    hold("ETH", "short", entry=50.0, size=1.0, leverage=3.0)
    hold("kPEPE", entry=0.0039, size=10_000.0, leverage=1.0)
    prices(BTC=103.0, ETH=51.0)
    book = open_book(now=NOW)
    seen = {t["coin"]: t for t in book["trades"]}
    assert (seen["BTC"]["result"], seen["BTC"]["share"]) == (pytest.approx(12.0), pytest.approx(0.06))
    assert (seen["ETH"]["result"], seen["ETH"]["share"]) == (pytest.approx(-3.0), pytest.approx(-0.06))
    assert seen["kPEPE"]["result"] is None and seen["kPEPE"]["exposure"] == pytest.approx(39.0)   # Without a price: at its entry
    assert book["exposure"] == pytest.approx(103 * 4 + 51 * 3 + 39)
    page = client.get("/positions").text
    assert "+$12.00 (+6.0%)" in page and "-$3.00 (-6.0%)" in page and "0.0039" in page and "No price" in page


def test_old_prices_do_not_count():
    hold()
    prices(minutes_ago=16, BTC=103.0)
    book = open_book(now=NOW)
    assert book["available"] and book["priced"] is None and book["trades"][0]["result"] is None


def test_a_ledger_that_cannot_be_read_is_not_an_empty_one(tmp_path):
    book = open_book(path=tmp_path / "missing.db", now=NOW)
    assert not book["available"] and book["trades"] == []


@pytest.mark.parametrize("value, text", [
    (None, "—"), (0, "0"), (95_123.456, "95,123.5"), (1577.55, "1,577.55"), (0.049434, "0.049434"), (0.00005, "0.00005"),
    (0.0000123456, "0.0000123456"), (1234567.8, "1,234,568"), (float("nan"), "—"),
])
def test_prices_have_enough_digits(value, text):
    assert price_text(value) == text


def test_the_daily_report_shows_the_price_of_a_cheap_coin(tmp_path, monkeypatch):
    """Two decimals made the entry, the stop and the target of a coin at 1.2 cents all the same $0.01."""
    monkeypatch.setattr(config, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(db, "get_open_paper_trades", lambda: [
        {"coin": "MON", "side": "short", "entry_price": 0.0123, "size": 7000, "leverage": 3, "stop_loss": 0.0125, "take_profit": 0.0119}])
    assert "| MON | SHORT | $0.0123 | 7000.0000 | 3x | $0.0125 | $0.0119 |" in Reporter().generate_daily_report()


# ── Traders ──────────────────────────────────────────────────────

WALLET, OTHER = "0x" + "aB" * 20, "0x" + "2" * 40


def wallet(address=WALLET, **changes):
    db.upsert_trader(**{"address": address, "total_pnl": 900.0, "roi_pct": 0.0076, "account_value": 5_000.0, "win_rate": 0.6,
                        "trade_count": 40, "metadata": {"bot_detector": {"method": "adaptive_v1", "score": 0.05, "threshold": 0.45,
                        "flagged": False, "observations": 400, "signals": {"trade_frequency": 0.05}},
                        "lifetime_pnl": 25_000.0, "lifetime_volume": 1e6, "copies": 14, "copies_result": 0.35, "raw_fill_count": 400}, **changes})


def test_the_wallets_are_counted_and_judged(client):
    wallet()
    wallet(OTHER, metadata={"copies": 3, "copies_result": 0.6})                          # too few copies to say anything
    wallet("0x" + "3" * 40, is_active=False, metadata={"status": "bot_detected"})
    wallet("0x" + "4" * 40, metadata={"copies": 20, "copies_result": -0.1})
    totals = client.get("/api/traders").json()["totals"]
    assert totals == {"active": 2, "paid": 1, "copied": 0, "known_bots": 1, "too_few": 1, "total_tracked": 4}
    text = client.get("/traders").text
    assert "+2.50%" in text and "+$350.00" in text and "+$900.00" in text and "No signs of a bot" in text
    assert text.index("+2.50%") < text.index("-0.50%") and "-$100.00" in text
    assert OTHER not in text


@pytest.mark.parametrize("meta, words", [
    ({}, "Not enough seen"),
    ({"bot_score": 2}, "Some signs of a bot"),
    ({"bot_detector": {"score": 0.1, "observations": 20}}, "Not enough seen"),
    ({"bot_detector": {"score": 0.1, "observations": 2000}, "sample_is_capped": True}, "No signs of a bot"),
    ({"bot_detector": {"score": 0.35, "observations": 90}}, "Some signs of a bot"),
    ({"bot_detector": {"score": 0.9, "flagged": True, "observations": 12}}, "Looks like a bot"),
    ({"status": "bot_detected"}, "Looks like a bot"),
])
def test_signs_of_a_bot_have_plain_names(meta, words):
    assert traders._bot(meta)[0] == words


def test_a_wallet_left_out_by_hand_stays_out_until_it_is_followed_again(client):
    wallet()
    db.save_strategy("found", "", "breakout", {"source_trader": WALLET.lower(), "coins": ["BTC"]})
    db.save_strategy("other", "", "breakout", {"source_trader": OTHER, "coins": ["BTC"]})

    assert client.post(f"/api/traders/{WALLET}/leave_out", data={"audit_reason": "no"}).status_code == 400
    assert client.post(f"/api/traders/{OTHER}/leave_out", data={"audit_reason": "it is a vault"}).status_code == 404
    assert client.post(f"/api/traders/{WALLET.lower()}/leave_out", data={"audit_reason": "it is a vault"}).json()["ok"]

    wallet(total_pnl=5_000.0)   # a search that was already running
    assert db.get_copyable_traders() == []
    assert [s["name"] for s in db.get_active_strategies(validated_only=False)] == ["other"]
    assert WALLET in db.get_known_bot_addresses()   # the search skips it
    text = client.get("/traders").text
    assert "Left out by hand" in text and "it is a vault" in text
    assert "You left this wallet out" in client.get(f"/traders/{WALLET}").text

    assert client.post(f"/api/traders/{WALLET}/follow").json()["ok"]
    assert [t["address"] for t in db.get_copyable_traders()] == [WALLET]
    assert "Left out by hand" not in client.get("/traders").text
    assert client.post(f"/api/traders/{WALLET}/follow").status_code == 404


def test_a_detected_bot_cannot_be_followed_by_hand(client):
    wallet(is_active=False, metadata={"status": "bot_detected", "bot_detector": {
        "method": "too_busy", "flagged": True, "reason": "23 positions at a time"}})
    assert client.post(f"/api/traders/{WALLET}/follow").status_code == 404
    text = client.get(f"/traders/{WALLET}").text
    assert "Skipped as a bot" in text and "Leave it out" not in text and "Follow it again" not in text
    assert "23 positions at a time. No person does that." in text


def test_a_wallet_that_the_search_no_longer_finds_is_not_called_a_bot(client):
    wallet()
    assert db.retire_traders((NOW + timedelta(days=1)).isoformat()) == 1
    text = client.get(f"/traders/{WALLET}").text
    assert "No longer found" in text and "Skipped as a bot" not in text and "Leave it out" not in text
    assert client.get("/api/traders").json()["totals"]["known_bots"] == 0


@pytest.mark.parametrize("meta, words", [
    ({"copies": 14, "copies_result": -0.35}, ["-2.50%", "14 positions finished in 60 days. With $1,000 in each: -$350.00"]),
    ({"copies": 1, "copies_result": 0.05}, ["+5.00%", "1 position finished in 60 days, too few to judge it"]),
    ({"copies": 0, "copies_result": 0}, ["Not tested", "It finished no position in 60 days"]),
    ({"copies": 0, "copies_result": 0, "status": "bot_detected"}, ["Not tested", "Only wallets that the bot may copy are tested"]),
    ({}, ["Not tested", "Only wallets that the bot may copy are tested"]),
])
def test_what_a_copy_would_have_earned_and_how_much_that_says(client, meta, words):
    wallet(metadata=meta)
    text = client.get(f"/traders/{WALLET}").text
    assert all(word in text for word in words)


def test_a_wallet_shows_its_own_record(client):
    from src.discovery import golden_wallet

    golden_wallet.init_golden_tables()
    with db.get_connection() as conn:
        conn.execute("INSERT INTO golden_wallets (address, penalised_max_drawdown_pct, evaluated_at) VALUES (?, 8.25, 'x')", (WALLET.lower(),))
    wallet()
    text = client.get(f"/traders/{WALLET}").text
    assert "From its 400 orders of the last 60 days" in text and "+$25,000.00" in text and "Since it started +$2.50." in text
    assert "Largest fall of the copies" in text and "8.2%" in text


def test_a_wallet_shows_what_it_holds_and_what_our_copies_earned(client):
    wallet()
    db.save_position_snapshot(WALLET, "OLD", "long", 1.0, 2.0)
    with db.get_connection() as conn:
        conn.execute("UPDATE position_snapshots SET timestamp = ?", ((NOW - timedelta(days=1)).isoformat(),))
        conn.execute("""INSERT INTO paper_trades (opened_at, closed_at, coin, side, entry_price, size, status, pnl, metadata)
                        VALUES (?, ?, 'ETH', 'long', 100, 1, 'closed', -3.5, ?)""",
                     (NOW.isoformat(), NOW.isoformat(), json.dumps({"source": "copy_trade", "source_trader": WALLET.lower(), "is_copy_trade": True})))
    text = client.get(f"/traders/{WALLET.lower()}").text
    assert "Nothing at that time." in text and "OLD" not in text
    assert "1 finished paper trade, 0 won, 0 open" in text and "-$3.50" in text and "Not copied" in text

    look = {WALLET.lower(): {"at": time.time(), "positions": {"SOL": {"side": "short", "size": 4.0, "entry_price": 150.0, "leverage": 3}}}}
    state.set_components(copy_trader=SimpleNamespace(looks=lambda: look))
    text = client.get(f"/traders/{WALLET}").text
    assert "Copied now" in text and "$600.00" in text and "3×" in text


def test_the_status_counts_the_wallets_that_are_copied():
    running("copy_trader", guardrail={"status": "active"})
    assert row("Copy trading")["now"].startswith("No wallet to copy now.")
    wallet()
    assert row("Copy trading")["now"] == "Knows 1 wallet worth a copy, but has not seen one in the last 15 minutes."
    state.get_components().copy_trader.looks = lambda: {OTHER: {"at": time.time(), "positions": {}}}
    assert row("Copy trading")["state"] == parts.ON and row("Copy trading")["now"] == "Copies 1 wallet."


def test_the_status_says_when_copying_lost_too_much_to_go_on():
    def copying(status, **metrics):
        running("copy_trader", guardrail={"status": status, "metrics": metrics})
        state.get_components().copy_trader.looks = lambda: {OTHER: {"at": time.time(), "positions": {}}}
        return row("Copy trading")

    seen = copying("blocked", count=40, avg_return=-0.0068)
    assert seen["state"] == parts.LIMITED
    assert seen["now"] == ("Copies 1 wallet. Its last 40 copies returned -0.68% each, so only one small copy a day may still open.")
    seen = copying("unknown")
    assert seen["state"] == parts.BROKEN and seen["now"].endswith("so nothing new opens.")
    assert copying("insufficient", count=4, avg_return=-0.02)["state"] == parts.ON    # Too few to say anything


def test_a_wallet_that_the_scan_dropped_is_no_longer_copied():
    looks = {WALLET.lower(): {"at": time.time() - 1_800, "positions": {}}}
    closing = {OTHER: {"at": time.time(), "positions": {}, "exits_only": True}}
    state.set_components(copy_trader=SimpleNamespace(looks=lambda: looks), position_monitor=SimpleNamespace(looks=lambda: closing))
    assert parts.copied_wallets() == {}


# ── Every decision ───────────────────────────────────────────────

def looked_at(coin="BTC", side="short", outcome=None, reason=None, **changes):
    """A decision written the way the bot writes it."""
    signal = {"signal_id": f"look-{coin}-{side}", "coin": coin, "side": side, "source": "options_flow", "confidence": 0.61,
              "reason": "Options flow leans down", "entry_price": 200.0, "size": 0.5, "leverage": 2.0, **changes}
    regime = {"overall_regime": "ranging", "overall_confidence": 0.7, "per_coin": {coin: {"regime": "trending_down", "confidence": 0.8}}}
    number = decision_journal.record_decision_snapshot(SimpleNamespace(**signal, context={}), raw_signal=signal, regime_data=regime)
    if outcome:
        decision_journal.finalize_decision(number, final_status=outcome, stage="firewall_execution", reason=reason)
    return number


def test_every_decision_can_be_filtered_and_paged(client):
    refuse("Low confidence 14% < 40%", hours_ago=3)
    refuse("ev_below_threshold: ev=+12.0bps <= 30.0bps", hours_ago=2, source="options_flow")
    refuse(None, hours_ago=1, trade=7)
    page = client.get("/audit").text
    assert "Too little confidence" in page and "Low confidence 14% &lt; 40%" in page
    assert "Expected gain too small" in page and 'href="/trades/7"' in page
    for query, coins in (("what=trades", 1), ("what=refused", 2), ("what=open", 0), ("source=options_flow", 1), ("coin=btc", 3),
                         ("coin=ETH", 0), ("what=nonsense", 3), ("limit=1", 1)):
        found = client.get("/api/audit?" + query).json()
        assert len(found["rows"]) == coins, query
    assert (found["count"], found["looked_at"]) == (3, 3)
    older = client.get("/api/audit", params={"before": found["rows"][0]["created_at"]}).json()
    assert [row["rule"] for row in older["rows"]] == ["Expected gain too small", "Too little confidence"]


def test_a_decision_shows_what_the_bot_knew(client):
    number = looked_at(outcome="rejected", reason="Current market read blocks short: best current read is long")
    page = " ".join(client.get(f"/audit/{number}").text.split())
    for words in ("BTC short", "Options traders", "Against the coin&#39;s trend", "This coin clearly moves the other way.",
                  "Options flow leans down", "Falling, 80% sure", "Without direction", "$100.00", "2×", "Last check"):
        assert words in page, words
    assert "Expected gain after costs" not in page   # The bot had not worked it out, so no empty line.
    assert client.get(f"/audit?decision_id={number}", follow_redirects=False).headers["location"] == f"/audit/{number}"


def test_a_decision_shows_what_its_costs_ask_of_it(client):
    signal = {"signal_id": "costly", "coin": "INIT", "side": "long", "source": "options_flow", "confidence": 0.61, "entry_price": 0.12}
    context = {"ev_breakdown": {"cost_bps": 71.0, "must_win": 0.386, "by_chance": 0.286}}
    number = decision_journal.record_decision_snapshot(SimpleNamespace(**signal, context=context), raw_signal=signal)
    why = "Costs too high: 0.71% for a stop at 2.00% and a target at 5.00%, so 39% must win instead of 29%"
    decision_journal.finalize_decision(number, final_status="rejected", stage="firewall_execution", reason=why)
    page = " ".join(client.get(f"/audit/{number}").text.split())
    for words in ("Costs too much", why, "0.71%", "Must win to pay them", "39% of the time, 29% would be chance"):
        assert words in page, words


def test_a_decision_without_details_can_be_opened(client):
    refuse("rejected_data_readiness")
    page = client.get("/audit/page0").text
    assert "BTC long" in page and "The market then" not in page


@pytest.mark.parametrize("reason, words", [
    ("Current market read blocks short: BTC is trending_up (61% sure)", "Current market read blocks short: BTC is rising (61% sure)"),
    ("Regime pauses breakout: ETH is ranging (conf 80%)", "Regime pauses breakout: ETH is without direction (conf 80%)"),
    ("copy_execution_cap", "Copy execution cap"), ("", ""), (None, ""),
])
def test_a_reason_is_shown_without_the_bots_own_names(client, reason, words):
    assert plain(reason) == words
    if reason:
        refuse(reason)
        for page in ("/refusals", "/audit", "/audit/page0"):
            assert words in client.get(page).text and reason not in client.get(page).text


def test_an_unreadable_journal_is_named(client, monkeypatch):
    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(audit.db, "get_connection", broken)
    assert "The journal cannot be read" in client.get("/audit").text
    answer = client.get("/audit/page0")
    assert answer.status_code == 503 and "The decision journal cannot be read" in answer.text


def test_a_stop_of_real_orders_is_kept_and_shown(client):
    assert "Real orders stopped" not in client.get("/audit").text
    telegram_bot.notify_kill_switch_activated("daily loss limit")
    invalidate()
    page = client.get("/audit").text
    assert "Real orders stopped" in page and "daily loss limit" in page
    assert telegram_bot.stop_log_folder().parent == telegram_bot.Path(config.DB_PATH).parent


# --- What was tested -----------------------------------------------------------------------


def test_the_tests_of_the_past_are_shown_with_their_numbers(client):
    page = client.get("/tested").text
    assert "2 of 77" in page and "12 of 31" in page and f"{moments.table()['good']:.1%}" in page and "It was 86%" in page
    for rule in tested.ENTRY_RULES["rows"]:
        assert str(rule["name"]).replace("'", "&#39;") in page, rule
        assert rule["used"] in tested.USED
    assert "-0.00%" not in page
    assert client.get("/backtest", follow_redirects=False).headers["location"] == "/tested"


def test_recorded_ideas_are_counted_by_source(client):
    signal_log.SignalLog(signal_log.path_for()).record("options_flow", [
        {"coin": coin, "side": "short", "entry_price": 100.0} for coin in ("BTC", "ETH")])
    page = client.get("/tested").text
    assert "Options traders" in page and "The recorded ideas cannot be read" not in page
    assert tested.recorded()["ideas"] == 2


def test_an_unreadable_recording_is_named(client):
    signal_log.path_for().write_text("not a database")
    assert tested.recorded() == {"broken": True, "sources": []}
    assert "cannot be read" in client.get("/tested").text


@pytest.mark.parametrize("page", ["/nothing", f"/traders/{OTHER}", "/traders/not-an-address", "/trades/99", "/audit/99"])
def test_a_page_that_does_not_exist_says_so(client, page):
    answer = client.get(page)
    assert answer.status_code == 404 and "Not found" in answer.text and "To the overview" in answer.text
    assert client.get("/api/nothing").json() == {"detail": "Not Found"}
