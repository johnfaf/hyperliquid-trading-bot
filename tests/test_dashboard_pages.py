"""The pages that say what the bot does right now: Status, Refusals, Crash Buyer and Positions."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import config
from src.core.health_registry import SubsystemHealthRegistry, SubsystemState
from src.data import database as db, refusals
from src.trading import crash_buyer
from src.ui.v2 import crash_page, parts, refusal_report, state
from src.ui.v2.app import create_app, price
from src.ui.v2.cache import invalidate
from src.ui.v2.trade_review import open_book

NOW = datetime.now(timezone.utc)
PAGES = ("/running", "/refusals", "/crash-buyer", "/positions")


@pytest.fixture(autouse=True)
def bot(tmp_path, monkeypatch):
    """A bot that has just started: an empty database and no part running."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr(crash_page, "FOLDER", tmp_path / "status")
    monkeypatch.setattr(crash_page, "path_for", lambda: tmp_path / "bot.crash_buyer.sqlite3")
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", True)
    crash_page.FOLDER.mkdir()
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


@pytest.mark.parametrize("page", PAGES)
def test_only_the_owner_sees_these_pages(page):
    stranger = TestClient(create_app(), base_url="https://testserver")
    assert stranger.get(page, follow_redirects=False).headers["location"] == "/login"


@pytest.mark.parametrize("page", ("/", *PAGES))
def test_a_bot_that_has_just_started_can_be_looked_at(client, page):
    assert client.get(page).status_code == 200


# ── Status ───────────────────────────────────────────────────────

def test_every_part_tells_how_it_is_doing(client):
    running("arena", qualified_signal_agents=0, total_agents=10)
    running("alpha_arena")
    running("llm_filter", SubsystemState.FAILED, "It did not start: no key")
    running("polymarket", SubsystemState.DISABLED, "POLYMARKET_ENABLED is false.")
    assert row("Arena") | {"what": ""} == {
        "name": "Arena", "what": "", "state": parts.WAITING, "ideas": 0, "trades": 0, "refused": None,
        "now": "None of the 10 has earned enough on past prices to trade."}
    assert row("Second look")["state"] == parts.BROKEN and row("Second look")["now"] == "It did not start: no key"
    assert row("Polymarket odds")["state"] == parts.OFF
    assert row("Large trades")["now"] == "It is not started in this mode."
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


def test_a_source_shows_what_its_ideas_became(client):
    running("options_flow")
    refuse("Low confidence 14% < 40%", source="options_flow")
    refuse("Low confidence 31% < 40%", source="options_flow")
    refuse(None, source="options_flow", trade=5)
    refuse("Low confidence 14% < 40%", source="options_flow", hours_ago=30)
    seen = row("Options traders")
    assert (seen["ideas"], seen["trades"], seen["refused"]) == (3, 1, "Too little confidence")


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
    seen = refusal_report.report(24)
    assert (seen["total"], seen["refused"], seen["executed"]) == (4, 3, 1)
    assert [(rule["title"], rule["count"]) for rule in seen["rules"]] == [("Too little confidence", 2), ("Against the coin's trend", 1)]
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
    (crash_page.FOLDER / f"{kind}.json").write_text(json.dumps(seen))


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
    (crash_page.FOLDER / "paper.json").write_text("{")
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
    (0.0000123456, "0.0000123456"), (1234567.8, "1,234,568"),
])
def test_prices_have_enough_digits(value, text):
    assert price(value) == text
