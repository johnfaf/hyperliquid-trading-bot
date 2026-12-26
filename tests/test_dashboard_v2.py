"""Smoke tests for the v2 dashboard.

These exercise the FastAPI app via Starlette's TestClient. We avoid
spinning up uvicorn so tests stay fast and deterministic.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("starlette")

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.signals.calibration import CalibrationTracker
from src.ui.v2 import state as v2_state
from src.ui.v2.app import create_app


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("DASHBOARD_PUBLIC_READ", raising=False)
    v2_state.reset_components()
    cal = CalibrationTracker(db_path=str(tmp_path / "cal.db"))
    # Seed enough records that the global summary returns non-None.
    for _ in range(20):
        cal.record("strategy:m", 0.7, True, side="long", regime="trend")
        cal.record("strategy:m", 0.7, False, side="short", regime="trend")
    v2_state.set_components(calibration=cal)
    return create_app()


@pytest.fixture
def client(app, operator_session):
    return operator_session(TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"}))


def test_health_open_without_auth(app):
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_decision_coverage_private_even_when_overview_is_public(monkeypatch, client):
    from src.ui.v2.cache import invalidate
    from src.ui.v2.routers import pages

    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "coverage-test-auth")
    monkeypatch.setenv("DASHBOARD_PUBLIC_READ", "true")
    monkeypatch.setattr(pages, "decision_coverage_report", lambda: {"available": False, "issue": "unavailable"})
    invalidate("decision-coverage")
    try:
        assert client.get("/decision-coverage", follow_redirects=False).status_code == 303
        assert client.post("/api/auth/login", data={"token": "coverage-test-auth"}, follow_redirects=False).status_code == 303
        response = client.get("/decision-coverage")
        assert response.status_code == 200
        assert "Decision Coverage" in response.text
        assert "Historical candidates were not counted" in response.text
    finally:
        invalidate("decision-coverage")


def test_index_serves_dashboard_with_operator_session(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Paper performance" in r.text
    assert "/static/dashboard.css" in r.text
    assert "cdn.tailwindcss.com" not in r.text
    assert 'id="page-main"' in r.text
    assert 'href="/settings"' in r.text


def test_trade_quality_stays_private_and_renders_missing_sources(app, monkeypatch, operator_session, tmp_path):
    import config

    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "missing.db"))
    monkeypatch.setenv("DASHBOARD_PUBLIC_READ", "true")
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "test-private")
    with TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"}) as browser:
        anonymous = browser.get("/trade-quality", follow_redirects=False)
        assert anonymous.status_code == 303
        assert anonymous.headers["location"] == "/login"
        operator_session(browser)
        response = browser.get("/trade-quality")
        assert response.status_code == 200
        assert "Why no trade?" in response.text
        assert "BTC scalping audit" in response.text
        assert "Paper ledger unavailable." in response.text
        assert "Unmeasured" in response.text
    assert not (tmp_path / "missing.db").exists()


def test_reward_offers_page_is_private_and_shows_the_practice_account(app, monkeypatch, operator_session, tmp_path):
    import config
    from src.trading import polymarket_rewards
    from src.ui.v2.cache import invalidate

    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setenv("DASHBOARD_PUBLIC_READ", "true")
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "test-private")
    path = polymarket_rewards.path_for()
    with TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"}) as browser:
        assert browser.get("/reward-offers", follow_redirects=False).headers["location"] == "/login"
        operator_session(browser)
        assert "No account to show" in browser.get("/reward-offers").text and not path.exists()

        polymarket_rewards.PolymarketRewards(path, 2_000.0, feed=object())
        with closing(sqlite3.connect(path)) as db, db:
            now = int(time.time() * 1000)
            db.execute("UPDATE account SET cash = 1955, value = 2001.5, seen_ms = ?, chosen_ms = ?", (now, now))
            db.execute("INSERT INTO questions VALUES ('0xa', 'Will <it> happen?', 'will-it', '1', 100, 0.05, 50, 900, 0, 0.2, "
                       "'[]', 100, 5.5, 2.25, 0.75, 0)")
            db.execute("INSERT INTO trades (condition, opened_ms, shares, entry, held, price, gross) "
                       "VALUES ('0xa', ?, 100, 0.45, 100, 0.465, 0)", (now,))
            db.executemany("INSERT INTO offers VALUES ('0xa', ?, ?, 100, 0, ?, NULL)", ((True, 0.47, now), (False, 0.53, now)))
            db.execute("INSERT INTO days VALUES (20000, 0.4, 90, 0)")
        invalidate()
        text = browser.get("/reward-offers").text
        for shown in ("Running", "$2,001.50", "+0.1% since", "+$1.50", "$94.00", "Will &lt;it&gt; happen?", "+$2.25", "0.470",
                      "Bought 100 at 0.450", "100 left", "2024-10-04", "1.5 hours",
                      'href="https://polymarket.com/event/will-it"'):
            assert shown in text, shown
        path.write_text("not a database")
        invalidate()
        assert "No account to show" in browser.get("/reward-offers").text


def test_trade_quality_renders_populated_funnels(client, monkeypatch, tmp_path):
    import config
    from src.ui.v2.routers import pages

    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "fixture.db"))
    money = {"n": 1, "net": 3.5, "without_best": 0., "without_best_day": 0.}
    monkeypatch.setattr(pages, "quality", lambda *args, **kwargs: {
        "crypto": {"cycles": 1, "late": False, "activity": {"no_signal": 2},
                   "activity_blockers": [("quote_unavailable", 3)]},
        "closes": 0, "crypto_orders": {"terminal_without_recorded_fill": 2},
        "stock": {"cycles": 3, "latest_state": "outside_entry_or_exit_window",
                  "counts": {"outside_window": 3}, "terminal_without_recorded_fill": 0},
        "stock_is_fresh": True, "stock_round_trips": 0,
        "audit": {"days": 30, "round_trip_bps": 16, "available": True,
                  "cohorts": [{"route": "Direct strategy", "side": "short", "net": money, "stress": money,
                               "verified_stress": {"n": 0}, "excluded": {"tainted": 1},
                               "evidence": "Incomplete modeled cost evidence"}],
                  "candidates": {"Direct strategy": {"total": 3, "linked_paper_open": 1, "rejected": 2}}},
    })
    response = client.get("/trade-quality")
    assert response.status_code == 200
    for label in ("Outside trading window", "Direct strategy", "+3.50 USD", "Incomplete modeled cost evidence", "Quote unavailable"):
        assert label in response.text
    assert "Unmeasured" not in response.text


def test_quote_scorecard_is_private_and_renders_unmeasured_vals(client, monkeypatch):
    from src.backtest.slow_trend_scorecard import score_coin, BAR
    from src.learning import promotion_review, strategy_evidence
    from src.ui.v2.routers import pages

    market, _ = score_coin({}, {}, BAR, 0, 50*BAR)
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "research-test")
    monkeypatch.setattr(pages, "host_status", lambda *_: {"forward_shadow": {
        "legacy_unavailable": True, "quote_scorecard": {
            "state": "Awaiting first capture", "markets": {"BTC": market, "ETH": market},
        },
    }})
    monkeypatch.setattr(strategy_evidence, "scorecard", lambda *a, **k: {"available": False})
    monkeypatch.setattr(promotion_review, "review", lambda *_: [])
    assert client.get("/research", follow_redirects=False).status_code == 303
    assert client.post("/api/auth/login", data={"token": "research-test"}, follow_redirects=False).status_code == 303
    page = client.get("/research")
    assert page.status_code == 200
    assert 'id="btc-eth-quote-scorecard"' in page.text
    assert "Unmeasured" in page.text and "Awaiting first capture" in page.text


@pytest.mark.parametrize("available", [True, False])
def test_research_distinguishes_late_funding_legacy_and_missing_ledgers(client, monkeypatch, available):
    from src.learning import strategy_evidence
    from src.ui.v2.routers import pages

    monkeypatch.setattr(strategy_evidence, "scorecard", lambda *a, **k: {"available": False})
    host = {"available": available, "state": "Evidence gaps"}
    if available:
        host.update(active=0, open_due=0, overdue_hours=0, pending_hours=0, invalid_open=0,
                    legacy_cross_hour_closes=5, cross_hour_closes=2, verified_closes=1,
                    unverified_closes=1, close_gap_hours={"rate_arrived_after_close": 1})
    monkeypatch.setattr(pages, "host_status", lambda *_: {"paper_funding": host})
    result = client.get("/research")
    assert result.status_code == 200
    if available:
        assert "Cross-hour closes outside the funding recorder: 5" in result.text
        assert "Rate arrived after close" in result.text
        assert "1 / 2" in result.text
    else:
        assert "Funding outcomes unmeasured" in result.text
        assert "Verified funded closes" not in result.text


def test_research_ledger_is_private_and_renders_rejections(client, monkeypatch):
    from src.learning import research_trials
    from src.ui.v2.routers import pages

    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "research-ledger-test")
    monkeypatch.setattr(pages,"read_progress",lambda _: {
        "completed_hours":10,"candidates":6,"quote_pairs":3,"verified_admissions":2,
        "off_still_blocked":1,"guard_disagreements":0,"unmeasured":7,"measured":3,
    })
    monkeypatch.setattr(research_trials, "recent", lambda _: {
        "available": True, "rejected_proposals": [{"batch":"copy-research","observed_at":"2026-12-07","reason":"invalid_proposal"}],
        "trials": [{"batch":"copy-research","id":"a"*64,"at":"2026-12-07","family":"copy_guard",
                    "hypothesis":"<script>blocked</script>","result":{"state":"blocked","windows":{},
                    "reasons":[["validation","unmeasured","quotes_unmeasured"]]}}],
    })
    assert client.get("/research/experiments", follow_redirects=False).status_code==303
    assert client.post("/api/auth/login", data={"token":"research-ledger-test"},follow_redirects=False).status_code==303
    response = client.get("/research/experiments")
    assert response.status_code==200 and "Invalid Proposal" in response.text
    assert "Copy guard evidence" in response.text and "Verified admissions" in response.text
    assert "quotes unmeasured" in response.text and "<script>blocked</script>" not in response.text


def test_learning_coverage_is_private_and_legacy_wallets_are_unverified(client, monkeypatch):
    from src.learning import promotion_review, strategy_evidence
    from src.ui.v2.routers import pages, traders

    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "learning-test")
    monkeypatch.setattr(pages, "host_status", lambda *_: {"forward_shadow": {
        "legacy_unavailable": True, "btc_short_learning": {
            "verdict": "Insufficient verified training evidence", "verified": 3, "closed": 8,
            "training_ready_rows": 3, "minimum_training_rows": 30, "reference_notional": 75.,
            "copy_wallet_review": {"available": True, "active": 12, "coverage": {"capped": 5}},
        },
        "copy_execution": {"window_days": 7, "events": 0, "intake": {
            "attempts": 203, "performance_guard": 203, "paper_links": 0,
        }},
    }})
    monkeypatch.setattr(strategy_evidence, "scorecard", lambda *a, **k: {"available": False})
    monkeypatch.setattr(promotion_review, "review", lambda *_: [])
    monkeypatch.setattr(traders, "_summary_payload", lambda: {"available": True, "totals": {}, "rows": [{
        "bot_tone": "human", "bot_score": 0, "address": "0x" + "1" * 40, "address_short": "0x111",
        "trade_count": 14, "win_rate": .5, "total_pnl": 10., "account_value": 100., "roi_pct": 10.,
    }]})
    assert client.get("/research", follow_redirects=False).status_code == 303
    assert client.get("/traders", follow_redirects=False).status_code == 303
    assert client.post("/api/auth/login", data={"token": "learning-test"}, follow_redirects=False).status_code == 303
    page = client.get("/research")
    assert page.status_code == 200
    assert 'id="btc-short-learning"' in page.text and 'id="copy-wallet-evidence"' in page.text
    assert "No challenger locked. Forward comparison unmeasured." in page.text
    assert 'id="copy-execution-review"' in page.text
    assert "No point-in-time wallet receipts." in page.text
    assert "Blocked by performance guard" in page.text
    directory = client.get("/traders")
    assert directory.status_code == 200 and "Automation evidence" in directory.text
    assert "Unverified" in directory.text and ">HUMAN<" not in directory.text


def test_dashboard_responses_include_timing_header(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "x-response-time-ms" in r.headers


def test_calibration_data_returns_summary(client):
    r = client.get("/api/calibration")
    assert r.status_code == 200
    payload = r.json()
    assert "global" in payload and "sources" in payload
    assert payload["global"]["n_sources"] >= 2
    assert any(row["source"] == "strategy:m" for row in payload["sources"])


def test_calibration_curve_returns_bins(client):
    r = client.get("/api/calibration/curve?key=global")
    assert r.status_code == 200
    payload = r.json()
    assert payload["key"] == "global"
    assert isinstance(payload["curve"], list)
    assert len(payload["curve"]) == 10  # N_BINS


def test_calibration_timeline_endpoint_smoke(client):
    r = client.get("/api/calibration/timeline?days=7&top_sources=3")
    assert r.status_code == 200
    payload = r.json()
    assert "sources" in payload
    assert "points" in payload


def test_calibration_page_renders(client):
    r = client.get("/calibration")
    assert r.status_code == 200
    assert "Per-source calibration" in r.text


def test_dashboard_summary_fragments_render_without_full_layout(client):
    cases = {
        "/positions?fragment=summary": 'id="positions-summary"',
        "/sources?fragment=summary": 'id="sources-summary"',
        "/calibration?fragment=summary": 'id="calibration-summary"',
    }
    for path, marker in cases.items():
        r = client.get(path)
        assert r.status_code == 200
        assert marker in r.text
        assert "<html" not in r.text


def test_microstructure_endpoint_reports_ic_and_subbook(client, tmp_path, monkeypatch):
    import sqlite3
    import time
    import config

    db = str(tmp_path / "micro.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE calibration_records (source_key TEXT, "
                 "predicted_confidence REAL, pnl REAL)")
    conn.executemany("INSERT INTO calibration_records VALUES (?,?,?)",
                     [("funding_div", i / 12.0, float(i)) for i in range(12)])
    conn.execute("CREATE TABLE wallet_fills (wallet_address TEXT, coin TEXT, "
                 "side TEXT, time_ms REAL, closed_pnl REAL)")
    now = time.time() * 1000
    conn.executemany("INSERT INTO wallet_fills VALUES (?,?,?,?,?)",
                     [("0xA", "ETH", "long", now - (i + 1) * 3_600_000, 5.0)
                      for i in range(8)])
    conn.commit()
    conn.close()

    monkeypatch.setattr(config, "DB_PATH", db, raising=False)
    monkeypatch.setattr(config, "MICROSTRUCTURE_IC_MIN_N", 10, raising=False)

    r = client.get("/api/sources/microstructure")
    assert r.status_code == 200
    data = r.json()
    assert data["available"] is True
    assert any(row["source"] == "funding_div" for row in data["ic"])
    assert any(row["coin"] == "ETH" and row["side"] == "long"
               for row in data["subbook"])


def test_microstructure_endpoint_fail_soft_on_missing_db(client, tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "nope.db"), raising=False)
    r = client.get("/api/sources/microstructure")
    assert r.status_code == 200
    # No DB -> graceful empty payload, never a 500.
    assert r.json().get("available") is False


def test_dashboard_websocket_connects_with_operator_session(client):
    with client.websocket_connect("wss://testserver/ws") as ws:
        hello = ws.receive_json()
        assert hello["kind"] == "hello"
        assert hello["ok"] is True
        assert "ts" in hello


def test_dashboard_websocket_heartbeat_interval_is_below_common_proxy_idle(monkeypatch):
    from src.ui.v2.routers import stream

    monkeypatch.delenv("DASHBOARD_V2_WS_HEARTBEAT_SECONDS", raising=False)

    assert stream._heartbeat_seconds() == 15.0


def test_dashboard_websocket_does_not_allow_public_read(monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret123")
    monkeypatch.setenv("DASHBOARD_PUBLIC_READ", "true")
    v2_state.reset_components()
    app = create_app()
    with TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"}) as authed_read_client:
        with pytest.raises(WebSocketDisconnect) as disconnected:
            with authed_read_client.websocket_connect("wss://testserver/ws"):
                pass
        assert disconnected.value.code == 4401


def test_dashboard_websocket_rejects_when_private_and_no_cookie(monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret123")
    monkeypatch.delenv("DASHBOARD_PUBLIC_READ", raising=False)
    v2_state.reset_components()
    app = create_app()
    with TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"}) as private_client:
        try:
            with private_client.websocket_connect("wss://testserver/ws") as ws:
                ws.receive_json()
        except WebSocketDisconnect as exc:
            assert exc.code == 4401
        else:  # pragma: no cover - defensive assertion clarity
            raise AssertionError("private websocket accepted without auth cookie")


def test_login_redirect_when_token_required_and_no_cookie(monkeypatch, app):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret123")
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/login"


def test_login_round_trip_sets_session_cookie(monkeypatch, app):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret123")
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    bad = client.post("/api/auth/login", data={"token": "wrong"}, follow_redirects=False)
    assert bad.status_code == 401

    ok = client.post("/api/auth/login", data={"token": "secret123"}, follow_redirects=False)
    assert ok.status_code == 303
    assert ok.headers["location"] == "/"
    assert "dashboard_v2_auth" in ok.headers.get("set-cookie", "")

    # The cookie should now grant access on the same client.
    follow = client.get("/", follow_redirects=False)
    assert follow.status_code == 200

    raw_cookie = client.cookies.get("dashboard_v2_auth")
    assert client.post("/api/auth/logout", follow_redirects=False).status_code == 303
    client.cookies.set("dashboard_v2_auth", raw_cookie)
    assert client.get("/api/health/strip").status_code == 401


def test_authenticated_requests_require_matching_origin(client):
    assert client.post("/api/auth/logout", headers={"Origin": "https://other.test"}).status_code == 403
    assert client.get("/api/health/strip").status_code == 200


def test_login_over_private_tunnel_with_https_proxy_also_configured(app, monkeypatch, operator_session):
    monkeypatch.setenv("DASHBOARD_TRUSTED_ORIGIN", "https://operator.test")
    with TestClient(app, base_url="http://127.0.0.1:18080", client=("127.0.0.1", 50321),
                    headers={"Origin": "http://127.0.0.1:18080"}) as tunnel:
        operator_session(tunnel)
        assert tunnel.get("/api/health/strip").status_code == 200
        with tunnel.websocket_connect("ws://127.0.0.1:18080/ws") as stream:
            assert stream.receive_json()["kind"] == "hello"
        assert tunnel.post("/api/auth/logout", follow_redirects=False).status_code == 303


def test_calibration_unavailable_when_component_not_set(monkeypatch, tmp_path, operator_session):
    monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
    v2_state.reset_components()
    app = create_app()
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    operator_session(client)
    r = client.get("/api/calibration")
    assert r.status_code == 503
    assert r.json()["error"] == "calibration_unavailable"


def test_subsystem_registry_imports_cleanly():
    """Regression for the missing-``import os`` bug.

    The v2 dashboard wiring lives in src.core.subsystem_registry. Even
    when v2 is disabled, simply importing the module must succeed --
    last week a typo there crash-looped every boot.
    """
    import importlib
    mod = importlib.import_module("src.core.subsystem_registry")
    assert hasattr(mod, "boot_subsystems") or hasattr(mod, "BootContext") or mod is not None


def test_positions_endpoint_no_live_trader(client):
    r = client.get("/api/positions")
    assert r.status_code == 200
    payload = r.json()
    assert payload["live_available"] is False
    assert payload["positions"] == []
    assert payload["kill_switch"]["active"] is False


def test_positions_page_renders_without_live_trader(client):
    r = client.get("/positions")
    assert r.status_code == 200
    assert "Open positions" in r.text


def test_clear_kill_switch_requires_live_trader(client):
    r = client.post(
        "/api/operator/clear_kill_switch",
        data={"audit_reason": "investigating root cause"},
    )
    assert r.status_code == 503
    assert r.json()["error"] == "live_trader_unavailable"


def test_clear_kill_switch_rejects_short_reason(client):
    # Inject a stub live_trader so we exercise the audit-reason gate
    # without pulling in the full LiveTrader stack.
    class _Stub:
        def operator_clear_kill_switch(self, *, reason, operator):
            return {"cleared": True, "previous_reason": None,
                    "ts": "0", "operator": operator, "audit_reason": reason}
    v2_state.set_components(live_trader=_Stub())
    r = client.post(
        "/api/operator/clear_kill_switch",
        data={"audit_reason": "ok"},
    )
    assert r.status_code == 400
    assert r.json()["error"] == "audit_reason_required"


def test_clear_kill_switch_calls_through_with_audit_reason(client):
    calls = []

    class _Stub:
        def operator_clear_kill_switch(self, *, reason, operator):
            calls.append({"reason": reason, "operator": operator})
            return {
                "cleared": True,
                "previous_active": True,
                "previous_reason": "daily_pnl_refresh_failed",
                "ts": "2026-05-03T00:00:00+00:00",
                "operator": operator,
                "audit_reason": reason,
            }

    v2_state.set_components(live_trader=_Stub())
    r = client.post(
        "/api/operator/clear_kill_switch",
        data={"audit_reason": "userFills API recovered, verified by hand"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["result"]["cleared"] is True
    assert calls and calls[0]["reason"].startswith("userFills")


def test_close_position_operator_override_calls_live_trader(client):
    calls = []

    class _Stub:
        def cancel_entry_orders_detailed(self, coin=None):
            calls.append(("cancel_entries", coin))
            return {"success": True, "cancelled_count": 0}

        def close_position(self, coin):
            calls.append(("close", coin))
            return {"status": "ok", "coin": coin}

        def get_positions(self, *, force_fresh=False):
            assert force_fresh
            return []

    v2_state.set_components(live_trader=_Stub())
    r = client.post(
        "/api/operator/close_position",
        data={"coin": "btc", "audit_reason": "manual stuck sltp override"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["coin"] == "BTC"
    assert calls == [("cancel_entries", "BTC"), ("close", "BTC")]


def test_operator_close_reports_unconfirmed_when_position_snapshot_is_missing(client):
    class _Stub:
        def cancel_entry_orders_detailed(self, coin=None):
            return {"success": True}

        def close_position(self, coin):
            return {"status": "ok", "coin": coin}

        def get_positions(self, *, force_fresh=False):
            return None

    v2_state.set_components(live_trader=_Stub())
    response = client.post("/api/operator/close_position", data={"coin": "BTC", "audit_reason": "verify closing"})
    assert response.status_code == 409
    assert response.json()["flat_verified"] is False


def test_sources_endpoint_no_agent_scorer(client):
    r = client.get("/api/sources")
    assert r.status_code == 200
    payload = r.json()
    assert payload["available"] is False
    assert payload["rows"] == []
    assert "strategies" in payload


def test_sources_endpoint_aggregates_calibration(monkeypatch, tmp_path, operator_session):
    """The scoreboard rolls per-(source|side|regime) calibration into a
    single source row. Verify the rollup matches the underlying
    calibrator state.
    """
    monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
    v2_state.reset_components()
    cal = CalibrationTracker(db_path=str(tmp_path / "cal.db"))
    for _ in range(20):
        cal.record("strategy:m", 0.7, True, side="long", regime="trend")
        cal.record("strategy:m", 0.7, False, side="short", regime="trend")

    class _Scorer:
        def get_scorecard(self):
            return [{
                "source_key": "strategy:m",
                "rank": 1, "status": "active",
                "completed_trades": 40, "win_rate": 0.5,
                "weighted_accuracy": 0.5, "dynamic_weight": 0.5,
                "sharpe": 0.0, "avg_return": 0.0,
                "recent_pnl": 0.0, "total_pnl": 0.0,
                "last_trade_at": None,
            }]

    v2_state.set_components(agent_scorer=_Scorer(), calibration=cal)
    app = create_app()
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    operator_session(client)
    r = client.get("/api/sources")
    assert r.status_code == 200
    payload = r.json()
    assert payload["available"] is True
    assert len(payload["rows"]) == 1
    row = payload["rows"][0]
    assert row["source"] == "strategy:m"
    assert row["calibration"]["subkeys"] == 2  # long+trend, short+trend
    assert row["calibration"]["samples"] >= 30


def test_sources_page_renders(client):
    r = client.get("/sources")
    assert r.status_code == 200
    # Renders the "agent scorer not initialised" banner when no scorer is wired.
    assert "Agent scorer is not initialised" in r.text or "Source scoreboard" in r.text


def test_traders_endpoint_smoke(client):
    r = client.get("/api/traders")
    assert r.status_code == 200
    payload = r.json()
    assert "rows" in payload
    assert "totals" in payload


def test_trader_detail_rejects_invalid_address(client):
    r = client.get("/api/traders/not-an-address")
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_address"


def test_traders_page_renders(client):
    r = client.get("/traders")
    assert r.status_code == 200
    assert "Trader directory" in r.text or "Trader database is not initialised" in r.text


def test_audit_endpoint_smoke(client):
    r = client.get("/api/audit")
    assert r.status_code == 200
    payload = r.json()
    assert "kill_switch_log" in payload
    assert "calibration_quarantines" in payload
    assert "decisions" in payload
    assert "counts" in payload


def test_audit_endpoint_accepts_filters(client):
    r = client.get("/api/audit?status=executed&decision_id=abc123&days=3&limit=10")
    assert r.status_code == 200
    payload = r.json()
    assert payload["filters"]["status"] == "executed"
    assert payload["filters"]["decision_id"] == "abc123"
    assert payload["filters"]["days"] == 3
    assert payload["filters"]["limit"] == 10


def test_audit_page_renders(client):
    r = client.get("/audit")
    assert r.status_code == 200
    assert "Audit" in r.text or "Decision snapshots" in r.text


def test_backtest_status_endpoint(client):
    r = client.get("/api/backtest/status")
    assert r.status_code == 200
    payload = r.json()
    assert "running" in payload
    assert "recent_results" in payload


def test_replay_status_endpoint(client):
    r = client.get("/api/replay/status")
    assert r.status_code == 200
    payload = r.json()
    assert "running" in payload
    assert "recent_results" in payload


def test_auto_backtest_status_endpoint(client):
    r = client.get("/api/auto-backtest/status")
    assert r.status_code == 200
    payload = r.json()
    assert "enabled" in payload
    assert "recent_results" in payload
    assert payload["safety"] == "offline_only_no_live_config_mutation"


def test_dashboard_runs_research_only_in_an_isolated_worker(client):
    for path in ("/api/replay/run", "/api/backtest/run"):
        response = client.post(path)
        assert response.status_code == 409
        assert response.json()["error"] == "isolated_research_worker_required"


def test_replay_run_requires_auth_when_token_set(monkeypatch, app):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret")
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    r = client.post("/api/replay/run", data={"coins": "BTC"})
    assert r.status_code == 401


def test_backtest_run_requires_auth_when_token_set(monkeypatch, app):
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "secret")
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    r = client.post("/api/backtest/run", data={"max_wallets": 5})
    assert r.status_code == 401


def test_backtest_page_renders(client):
    r = client.get("/backtest")
    assert r.status_code == 200
    assert "Replay validation status" in r.text
    assert 'hx-post="/api/backtest/run"' not in r.text


def test_health_strip_returns_a_tone(client):
    r = client.get("/api/health/strip")
    assert r.status_code == 200
    payload = r.json()
    assert payload["tone"] in {"green", "amber", "rose"}
    assert "label" in payload


def test_http_readiness_uses_snapshot_only(monkeypatch, client):
    from src.core import readiness
    import time

    def unexpected_probe(**kwargs):
        pytest.fail("HTTP must not probe the runtime database")

    monkeypatch.setattr(readiness, "evaluate_readiness", unexpected_probe)
    monkeypatch.setattr(readiness, "_LATEST_SNAPSHOT", (time.monotonic(), {
        "ready": True, "live_ready": False, "reasons": ["private detail"],
    }))
    assert client.get("/api/ready").json() == {"ready": True, "live_ready": False, "status": "ready"}
    assert client.get("/api/live_ready").status_code == 503
    assert client.get("/api/health/strip").json()["label"] == "paper only"


def test_why_not_trading_endpoint(monkeypatch, client):
    from src.ui.v2.routers import health as health_router

    monkeypatch.setattr(
        health_router,
        "_cached_why_not_trading",
        lambda hours: {
            "window_hours": hours,
            "total": 20,
            "executed": 3,
            "rejected": 17,
            "execution_rate": 0.15,
            "top_reasons": [{"reason": "ev_below_threshold", "count": 2}],
        },
    )
    r = client.get("/api/why_not_trading?hours=6")
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == 20 and d["executed"] == 3 and d["rejected"] == 17
    assert d["top_reasons"][0]["reason"] == "ev_below_threshold"


def test_why_not_trading_endpoint_degrades(monkeypatch, client):
    from src.ui.v2.routers import health as health_router

    def boom(hours):
        raise RuntimeError("db down")

    monkeypatch.setattr(health_router, "_cached_why_not_trading", boom)
    r = client.get("/api/why_not_trading")
    assert r.status_code == 503
    assert "error" in r.json()


def test_runtime_readiness_expires(monkeypatch, app):
    import time
    from src.core import readiness

    monkeypatch.setattr(readiness, "_LATEST_SNAPSHOT", (time.monotonic() - 999999, {
        "ready": True, "live_ready": True,
    }))
    assert TestClient(app).get("/api/ready").status_code == 503


def test_clear_quarantine_requires_audit_reason(client):
    r = client.post(
        "/api/sources/clear_quarantine",
        data={"key": "strategy:m|long|trend", "audit_reason": "x"},
    )
    assert r.status_code == 400
    assert r.json()["error"] == "audit_reason_required"


def test_clear_quarantine_requires_calibration(client):
    v2_state.reset_components()
    r = client.post(
        "/api/sources/clear_quarantine",
        data={"key": "strategy:m|long|trend", "audit_reason": "post-incident review"},
    )
    assert r.status_code == 503
    assert r.json()["error"] == "calibration_unavailable"


def test_clear_quarantine_drops_records(monkeypatch, tmp_path, operator_session):
    monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
    v2_state.reset_components()
    cal = CalibrationTracker(
        db_path=str(tmp_path / "cal.db"),
        quarantine_min_samples=15,
        quarantine_ece=0.20,
    )
    for _ in range(30):
        cal.record("strategy:m", 0.9, False, side="long", regime="trend")
    v2_state.set_components(calibration=cal)
    app = create_app()
    client = TestClient(app, base_url="https://testserver", headers={"Origin": "https://testserver"})
    operator_session(client)
    r = client.post(
        "/api/sources/clear_quarantine",
        data={"key": "strategy:m|long|trend", "audit_reason": "data quality fix"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["result"]["cleared"] is True
    # Source no longer tracked after clear.
    assert cal._source_total("strategy:m|long|trend") == 0


def test_recent_fills_endpoint_no_live_trader(client):
    r = client.get("/api/fills/recent")
    assert r.status_code == 200
    payload = r.json()
    assert payload["fills"] == []
    assert payload["count"] == 0


def test_recent_events_endpoint_replays_published_events(client):
    from src.ui.v2.events import publish_event

    publish_event("unit_test", message="hello")
    r = client.get("/api/events/recent?limit=5")
    assert r.status_code == 200
    payload = r.json()
    assert any(ev.get("kind") == "unit_test" for ev in payload["events"])
