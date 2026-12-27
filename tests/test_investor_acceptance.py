from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import sqlite3
from types import SimpleNamespace

import pytest

from scripts.drill_paper_emergency_exit import run
from scripts.paper_restore_service_probe import probe
from scripts.recovery_bundle import smoke_restored_dashboard
from scripts.recovery_bundle import REQUIRED, paper_book
from scripts.stop_flat_paper import OpenPaperBook, read_receipt, stop_if_flat
from src.analysis.frozen_holdout import evaluate
from src.trading.account_statement import read_pinned_json, reconcile, utc_risk


def mark(at, equity, unrealized):
    return {"at": at, "equity": equity, "unrealized": unrealized}


def statement():
    before = "2026-11-16T23:55:00Z"
    midnight = "2026-11-17T00:00:00Z"
    end = "2026-11-17T00:05:00Z"
    return {"version": 1, "account_sha256": "a"*64, "currency": "USD",
            "start": before, "end": end,
            "complete_categories": ["cash_in", "cash_out", "fill_pnl_gross", "fee", "funding"],
            "opening": mark(before, "1000", "125"), "closing": mark(end, "1488", "114"),
            "marks": [mark(midnight, "1000", "125")],
            "events": [
                {"id": "cash", "at": "2026-11-17T00:02:00Z", "kind": "cash_in", "amount": "500"},
                {"id": "fill", "at": end, "kind": "fill_pnl_gross", "amount": "1"},
                {"id": "fee", "at": end, "kind": "fee", "amount": "-3"},
                {"id": "fund", "at": end, "kind": "funding", "amount": "1"},
            ]}


def test_session_loss_excludes_deposit_and_prior_unrealized_profit():
    broker = statement()
    reconciled = reconcile(broker, deepcopy(broker))
    assert reconciled["reconciled"] and reconciled["bridge"]["net_performance"] == "-12"
    assert reconciled["bridge"]["net_external_flow"] == "500"
    risk = utc_risk(broker, as_of=broker["end"], daily_budget="10", peak_budget="20")
    assert risk["blocked"] and risk["daily_pnl"] == "-12" and risk["sampled_peak_drawdown"] == "12"


def test_equal_totals_do_not_hide_missing_event_ids():
    broker = statement()
    journal = deepcopy(broker)
    journal["events"][1]["id"] = "different_fill"
    comparison = reconcile(broker, journal)
    assert comparison["equity_bridge_match"] and not comparison["event_identity_match"]
    assert not comparison["reconciled"]
    assert comparison["missing"] == comparison["unexpected"] == 1


def test_unknown_mark_and_unexplained_cost_fail_closed():
    broker = statement()
    now = broker["end"]
    broker["marks"] = []
    assert utc_risk(broker, as_of=now, daily_budget="10", peak_budget="20")["state"] == "utc_midnight_mark_missing"
    broker = statement()
    broker["events"].pop()
    assert utc_risk(broker, as_of=now, daily_budget="10", peak_budget="20")["state"] == "equity_bridge_mismatch"


def test_pinned_artifact_requires_matching_bytes_and_unique_structure(tmp_path):
    path = tmp_path / "broker.json"
    raw = b'{"version":1,"version":2}'
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate"):
        read_pinned_json(path, sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="hash"):
        read_pinned_json(path, "4"*64)


def holdout(gross):
    start = datetime(2026, 7, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=35)
    plan = {"version": 1, "strategy_sha256": "a"*64, "frozen_at": (start-timedelta(days=1)).isoformat(),
            "start": start.isoformat(), "end": end.isoformat(), "starting_capital_usd": "1000",
            "extra_cost_bps": "20", "monthly_operating_usd": "20"}
    rows = [{"utc_day": (start+timedelta(days=i)).date().isoformat(), "gross_pnl": gross, "turnover": "100",
             "fees": "0.2", "slippage_cost": "0.1", "funding_cash": "-0.1"} for i in range(35)]
    return plan, {"version": 1, "strategy_sha256": "a"*64, "observed_through": end.isoformat(),
                  "starting_capital_usd": "1000", "evidence_class": "paper_forward", "days": rows}


def test_frozen_screen_distinguishes_small_gross_profit_from_robust_net_edge():
    weak = evaluate(*holdout("1"))
    viable = evaluate(*holdout("4"))
    assert not weak["passed"] and viable["passed"]
    assert viable["live_approved"] is False


def test_unfinished_holdout_never_screens():
    plan, measured = holdout("4")
    measured["observed_through"] = plan["start"]
    assert evaluate(plan, measured)["state"] == "forward_window_incomplete"
    measured["observed_through"] = plan["end"]
    measured["days"].pop()
    assert evaluate(plan, measured)["state"] == "missing_daily_evidence"


def test_independent_exit_never_reissues_after_timeout_or_partial():
    proof = run()
    assert proof["passed"] and not proof["live_approved"]
    assert proof["scenarios"]["ack_lost"]["submissions"] == 1
    assert proof["scenarios"]["partial"]["restarted_state"] == "residual_protection_retained"
    assert proof["scenarios"]["pending_entry"]["initial_state"] == "entry_inventory_unresolved"
    assert proof["scenarios"]["snapshot_failure"]["submissions"] == 0


def test_restore_launch_is_network_disabled_and_has_no_writable_ledger(tmp_path, monkeypatch):
    import scripts.recovery_bundle as bundle
    revision = "a"*40
    image = "sha256:" + "c"*64
    monkeypatch.setattr(bundle.os, "geteuid", lambda: 1234, raising=False)
    monkeypatch.setattr(bundle.os, "getegid", lambda: 1234, raising=False)

    def run_tool(args, **kw):
        assert image in args and "--pull=never" in args
        assert "--read-only" in args and "--network=none" in args
        assert f"type=bind,source={tmp_path},target=/recovery,readonly" in args
        assert "--cap-drop=ALL" in args and kw["timeout"] <= 120
        assert not any("PRIVATE_KEY" in arg for arg in args)
        return SimpleNamespace(stdout=json.dumps(
            {"passed": True, "check": "restored_dashboard_smoke", "revision": revision}))

    assert smoke_restored_dashboard(tmp_path, image, revision, run=run_tool)["image_id"] == image
    with pytest.raises(ValueError, match="immutable"):
        smoke_restored_dashboard(tmp_path, "latest", revision, run=run_tool)


def test_dashboard_probe_uses_real_restored_ledger_schema(tmp_path, monkeypatch):
    import config
    from src.data import database

    path = tmp_path / "bot.db"
    revision = "a"*40
    monkeypatch.setattr(config, "DB_PATH", str(path))
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", False)
    monkeypatch.setattr(config, "LIGHTER_LIVE_TRADING_ENABLED", False)
    database.init_db()
    database.init_paper_account(1000)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for name, value in {"BOT_RUN_MODE": "paper", "DB_BACKEND": "sqlite",
                        "BOT_BUILD_REVISION": revision, "PYTHON_DOTENV_DISABLED": "1",
                        "DASHBOARD_TRUSTED_ORIGIN": "https://restore.test"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "will-be-replaced")
    from src.core import build_info
    monkeypatch.setattr(build_info, "get_build_info", build_info.get_build_info.__wrapped__)     # Not the remembered answer
    assert probe(revision)["trade_rows"] == 0


def test_stop_requires_same_flat_book_under_the_writer_lock(tmp_path, monkeypatch):
    import config
    from src.data import database

    ledger = tmp_path / "bot.db"
    monkeypatch.setattr(config, "DB_PATH", str(ledger))
    database.init_db()
    database.init_paper_account(1000)
    with sqlite3.connect(ledger) as conn:
        fingerprint = paper_book(conn)
    assert fingerprint["open_trades"] == 0
    when = datetime(2026, 12, 1, tzinfo=timezone.utc)
    receipt = tmp_path / "proof.json"
    receipt.write_text(json.dumps({
        "verified": True, "files": sorted(REQUIRED), "snapshot_at": (when-timedelta(hours=1)).isoformat(),
        "verified_at": when.isoformat(), "encrypted_sha256": "f"*64, "paper_book": fingerprint,
    }), encoding="utf-8")
    selected = read_receipt(receipt, now=when)
    stopped = []
    stop_if_flat(ledger, lambda: stopped.append(1), expected_book=selected)
    assert stopped == [1]
    with sqlite3.connect(ledger) as conn:
        conn.execute("UPDATE paper_account SET balance=balance-1")
    with pytest.raises(OpenPaperBook, match="differs"):
        stop_if_flat(ledger, lambda: stopped.append(2), expected_book=selected)
    assert stopped == [1]
    with pytest.raises(OpenPaperBook, match="recent"):
        read_receipt(receipt, now=when+timedelta(days=2))


def test_versioned_vps_launcher_rejects_funded_mode_and_removes_signer_material():
    from deploy.vps.launch import prepare_environment

    settings = {"BOT_RUN_MODE": "paper", "DB_BACKEND": "dualwrite", "POSTGRES_DSN": "test-only",
                "DASHBOARD_AUTH_TOKEN": "t"*40, "HL_AGENT_PRIVATE_KEY": "test-only",
                "VAULT_TOKEN": "test-only", "KRAKEN_FUTURES_API_SECRET": "test-only",
                "LIVE_TRADING_ENABLED": "true"}
    env = prepare_environment(settings)
    assert env["HL_BOT_DB"] == "/data/bot.db" and env["LIVE_TRADING_ENABLED"] == "false"
    assert all(k not in env for k in ("HL_AGENT_PRIVATE_KEY", "VAULT_TOKEN", "KRAKEN_FUTURES_API_SECRET"))
    with pytest.raises(ValueError, match="paper"):
        prepare_environment({**settings, "BOT_RUN_MODE": "live"})


def test_account_capture_can_retain_cash_history_without_certifying_statement(tmp_path):
    from scripts.capture_hyperliquid_account_history import capture

    calls = []

    def venue(payload):
        calls.append(payload["type"])
        if payload["type"] == "userNonFundingLedgerUpdates":
            return [{"time": 105, "delta": {"type": "deposit", "usdc": "100"}}]
        return []

    root = tmp_path / "capture"
    manifest = capture(root, "0x"+"a"*40, 100, 110, send=venue, include_cash_movements=True)
    assert "userNonFundingLedgerUpdates" in calls and manifest["non_funding_rows"] == 1
    assert sha256((root / "non_funding_ledger.json").read_bytes()).hexdigest() == manifest["sha256"]["non_funding_ledger.json"]
    assert not manifest["statement_complete"]
