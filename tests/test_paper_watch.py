"""No network or real account. Exercise a hard stop and fail-closed admission."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
from types import SimpleNamespace

import pytest
import requests

import config
from src.core.api_manager import APIManager
from src.data import database as db
from src.notifications import paper_decisions as reports
from src.trading import paper_watch as watch, equity_risk
from src.trading.paper_risk import PaperEntryBlocked, size_for_planned_stop
from src.trading.paper_trader import PaperTrader

NOW = 1797811200


@pytest.fixture
def guarded(monkeypatch):
    monitor = watch.PaperWatch()
    monkeypatch.setattr(config, "PAPER_WATCH_ENABLED", True)
    monkeypatch.setattr(watch, "WATCH", monitor)
    monkeypatch.setattr(watch, "time", SimpleNamespace(monotonic=lambda: 80.))
    monkeypatch.setattr(watch, "clock_provider", SimpleNamespace(
        unix_ms=lambda: NOW * 1000, unix_now=lambda: NOW, utc_now=lambda: datetime.fromtimestamp(NOW, timezone.utc)))
    return monitor


def test_monitor_cold_start_stale_partial_and_new_position(guarded, monkeypatch):
    seen = []
    trader = SimpleNamespace(check_open_positions=lambda mids: seen.append(mids))
    monkeypatch.setattr(db, "get_open_paper_trades", lambda: [{"id": 1, "coin": "BTC"}, {"id": 2, "coin": "ETH"}])
    with pytest.raises(PaperEntryBlocked, match="stale"):
        guarded.require()
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setattr(watch, "quote", lambda c: (21, NOW * 1000))
        guarded.tick(trader, pool)
        guarded.require([{"id": 1}])
        with pytest.raises(PaperEntryBlocked, match="every position"):
            guarded.require([{"id": 3}])
        monkeypatch.setattr(watch, "quote", lambda c: (21, NOW * 1000 - (7000 if c == "ETH" else 0)))
        for now in (85., 95.):          # A missed price or two holds nothing up: the last full check is recent
            monkeypatch.setattr(watch.time, "monotonic", lambda: now)
            with pytest.raises(ValueError, match="partial"):
                guarded.tick(trader, pool)
            guarded.require([{"id": 1}])
        assert seen[-1] == {"BTC": 21} and guarded.failures == 2
        monkeypatch.setattr(watch.time, "monotonic", lambda: 96.)
        with pytest.raises(PaperEntryBlocked):
            guarded.require()


def test_the_log_says_why_a_price_is_missing(guarded, monkeypatch, caplog):
    monkeypatch.setattr(db, "get_open_paper_trades", lambda: [{"id": 1, "coin": "BTC"}, {"id": 2, "coin": "ETH"}])
    answers = {"BTC": requests.exceptions.ReadTimeout("slow"), "ETH": SimpleNamespace(status_code=429)}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, _, json, **__):
            answer = answers[json["coin"]]
            if isinstance(answer, Exception):
                raise answer
            return answer

    manager = APIManager()
    monkeypatch.setattr(watch, "get_manager", lambda: manager)
    monkeypatch.setattr(watch.requests, "Session", Session)
    with ThreadPoolExecutor(2) as pool, pytest.raises(ValueError, match="partial"):
        guarded.tick(SimpleNamespace(check_open_positions=lambda mids: None), pool)
    assert "BTC quote unavailable (ReadTimeout)" in caplog.text and "ETH quote unavailable (HTTP 429)" in caplog.text
    assert manager.get_stats()["bucket"]["refused"] == 1        # The whole bot slows down, and the Status page counts it


def test_guarded_stop_uses_current_quote_not_deferred_research(guarded, monkeypatch):
    trader = PaperTrader.__new__(PaperTrader)
    trade = dict(id=88, coin="BTC", side="short", entry_price=44821.10, stop_loss=45801.38,
                 take_profit=42514., leverage=2, size=.0119, metadata={"initial_stop_loss": 45801.38},
                 opened_at=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(db, "get_open_paper_trades", lambda: [trade])
    monkeypatch.setattr(db, "set_bot_state", lambda *a: True)
    monkeypatch.setattr(equity_risk, "observe_paper", lambda *a, **k: None)
    monkeypatch.setattr(config, "PAPER_TRADING_FUNDING_ENABLED", False)
    monkeypatch.setattr(trader, "_update_trade_excursion", lambda *a, **kw: None)
    monkeypatch.setattr(trader, "_resolve_trade_risk_policy", lambda t: {"stop_roe_pct": .04})
    closed = []
    monkeypatch.setattr(trader, "_close_trade", lambda t, current_price, close_reason: closed.append(
        (t["id"], current_price, close_reason)) or t)
    assert trader.check_open_positions() == []
    monkeypatch.setattr(watch, "quote", lambda c: (45805., NOW * 1000))
    with ThreadPoolExecutor(1) as pool:
        guarded.tick(trader, pool)
    assert closed == [(88, 45805., "stop_loss")]


def test_admission_stops_repeats_and_unmeasured_orders(guarded):
    guarded.last = 80.
    state = {"coin": "BTC", "long_signal": False, "boundary": NOW * 1000, "quantity": .1}
    meta = {"hourly_check": state}
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE paper_trades(id INT, status TEXT, coin TEXT, side TEXT, closed_at TEXT, pnl REAL, opened_at TEXT)")
        with pytest.raises(PaperEntryBlocked, match="sizing"):
            watch.admit(conn, "BTC", "long", .1, {})
        watch.admit(conn, "BTC", "short", .1, meta)
        state["long_signal"] = True      # A fresh rise holds no short back: such shorts did as well as the others
        watch.admit(conn, "BTC", "short", .1, meta)
        at = datetime.fromtimestamp(NOW - 7200, timezone.utc).isoformat()
        conn.execute("INSERT INTO paper_trades VALUES(1,'closed','BTC','short',?,-24.95,?)", (at, at))
        with pytest.raises(PaperEntryBlocked, match="six hours"):
            watch.admit(conn, "BTC", "short", .1, meta)
        watch.admit(conn, "BTC", "long", .1, meta)
        conn.execute("UPDATE paper_trades SET closed_at='2026-12-20T00:00:00+00:00'")
        watch.admit(conn, "BTC", "short", .1, meta)
        assert conn.execute("SELECT count(*) FROM paper_trades").fetchone()[0] == 1


def test_a_trade_that_has_just_opened_holds_no_other_back(guarded):
    """Its entry was a fresh price.  Three looks later it must have been seen, or something is wrong."""
    guarded.last = 80.
    meta = {"hourly_check": {"coin": "ETH", "boundary": NOW * 1000, "quantity": .1}}
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE paper_trades(id INT, status TEXT, opened_at TEXT)")
        conn.execute("INSERT INTO paper_trades VALUES(7, 'open', ?)", (datetime.fromtimestamp(NOW - 10, timezone.utc).isoformat(),))
        watch.admit(conn, "ETH", "long", .1, meta)
        for stored in (datetime.fromtimestamp(NOW - 20, timezone.utc).isoformat(), "no time"):
            conn.execute("UPDATE paper_trades SET opened_at=?", (stored,))
            with pytest.raises(PaperEntryBlocked, match="every position"):
                watch.admit(conn, "ETH", "long", .1, meta)
        guarded.covered = frozenset([7])
        watch.admit(conn, "ETH", "long", .1, meta)


def test_signal_conflict_and_sizing(guarded, monkeypatch):
    candidates = [{"signal": {"coin": c, "side": s}} for c, s in
                  [("ETH", "short"), ("SOL", "short"), ("ETH", "long")]]
    assert watch.conflicts(candidates) == {"ETH"}
    guarded.last = 80.
    start = NOW * 1000 - 49 * watch.HOUR
    rows = [dict(s="ETH", i="1h", t=t, T=t + watch.HOUR - 1, c=100) for t in range(start, NOW*1000, watch.HOUR)]
    rows[-1]["c"] = 120
    monkeypatch.setattr(watch, "public", lambda _: rows)
    qty, info = size_for_planned_stop(balance=10000, side="long", entry=100, stop=98, size=1,
                                      leverage=1, execution_role="taker", coin="ETH")
    assert qty == .25 and info["hourly_check"]["long_signal"]
    assert info["entry_notional_usd"] == 25
    rows[-1]["t"] += 1
    with pytest.raises(PaperEntryBlocked, match="hourly"):
        watch.context("ETH")


def test_digest_groups_rejections_and_retries_without_leaking_text():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE paper_trades(coin,side,metadata,opened_at)")
        conn.execute("CREATE TABLE decision_snapshots(final_status,rejection_reason,created_at,paper_trade_id)")
        at = "2026-12-21T00:30:00+00:00"
        conn.execute("INSERT INTO paper_trades VALUES('BTC','short','{}',?)", (at,))
        for _ in range(10):
            conn.execute("INSERT INTO decision_snapshots VALUES('risk_rejected','SMA24 private',?,NULL)", (at,))
        sent, cursor = [], {}
        fake = SimpleNamespace(get_bot_state=cursor.get, get_connection=lambda **kw: conn,
                               set_bot_state=lambda k, v: cursor.setdefault(k, v))
        now = datetime.fromisoformat("2026-12-21T01:10:00+00:00")
        reports.digest(fake, lambda text: False, now)
        assert not cursor
        for _ in range(2):
            reports.digest(fake, lambda text: sent.append(text) or True, now)
        assert len(sent) == 1 and "Accepted: 1 | Rejected: 10" in sent[0]
        assert "private" not in sent[0] and "SMA24" in sent[0]
