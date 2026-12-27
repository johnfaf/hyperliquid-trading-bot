import contextlib
import logging
import sqlite3

from src.data import database as db
from src.data import decision_journal
from src.learning.schema import ensure_sqlite_schema
from src.learning.source_inventory import seed_source_inventory
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal


@contextlib.contextmanager
def _sqlite_ctx(conn):
    yield conn
    conn.commit()


def _memory_db(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ensure_sqlite_schema(conn)
    monkeypatch.setattr(db, "get_connection", lambda for_read=False: _sqlite_ctx(conn))
    return conn


def test_the_needed_data_sources_are_stored(monkeypatch):
    conn = _memory_db(monkeypatch)
    assert seed_source_inventory() >= 5
    names = {row["source_name"] for row in conn.execute("SELECT source_name FROM source_inventory").fetchall()}
    assert {"polymarket", "hyperliquid_funding", "decision_journal"} <= names


def test_a_source_that_the_bot_no_longer_has_leaves_the_list(monkeypatch):
    """The price store of the old learned forecast was stored as needed, so the health report would miss it for ever."""
    conn = _memory_db(monkeypatch)
    seed_source_inventory()
    conn.execute(
        "INSERT INTO source_inventory (source_name, category, required, supports_live, supports_historical, "
        "created_at, updated_at) "
        "SELECT 'feature_store', category, 1, supports_live, supports_historical, created_at, updated_at "
        "FROM source_inventory LIMIT 1"
    )
    seed_source_inventory()
    names = {row["source_name"] for row in conn.execute("SELECT source_name FROM source_inventory").fetchall()}
    assert "feature_store" not in names and "decision_journal" in names


def test_a_mirror_without_the_table_gets_no_data_sources(monkeypatch, caplog):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ensure_sqlite_schema(conn)
    for_read_calls = []

    @contextlib.contextmanager
    def _ctx(*, for_read: bool = False):
        for_read_calls.append(for_read)
        yield conn
        conn.commit()

    monkeypatch.setattr(db.config, "DB_BACKEND", "dualwrite")
    monkeypatch.setattr(db, "_postgres_has_table", lambda name: False)
    monkeypatch.setattr(db, "get_connection", _ctx)

    with caplog.at_level(logging.WARNING):
        db._store_source_inventory()

    # A connection for reading writes to SQLite alone.
    assert for_read_calls and all(for_read_calls)
    assert "Check for migrations that did not run" in caplog.text
    assert conn.execute("SELECT COUNT(*) FROM source_inventory").fetchone()[0] >= 5


def test_decision_journal_records_updates_and_links_paper_trade(monkeypatch):
    conn = _memory_db(monkeypatch)
    signal = TradeSignal(
        coin="BTC",
        side=SignalSide.LONG,
        confidence=0.64,
        source=SignalSource.STRATEGY,
        reason="test",
        strategy_id="s1",
        strategy_type="momentum",
        entry_price=100.0,
        leverage=5.0,
        position_pct=0.02,
        risk=RiskParams(stop_loss_pct=0.05, take_profit_pct=0.25, risk_basis="roe"),
        context={"features": {"return_3": 0.01}},
    )

    decision_id = decision_journal.record_decision_snapshot(
        signal,
        account_balance=10_000,
        final_status="candidate",
    )
    assert decision_id == signal.signal_id
    assert decision_journal.update_decision_status(
        decision_id,
        final_status="approved",
        firewall_decision="approved",
        metadata={"stage": "firewall"},
    )
    assert decision_journal.link_paper_trade(decision_id, 123, metadata={"opened": True})
    assert decision_journal.record_decision_snapshot(
        signal, raw_signal={"raw_confidence": 0.99, "features": {"return_3": 0.9}},
        final_status="candidate",
    ) == decision_id
    decision_journal.update_calibrated_confidence(decision_id, 0.99)

    row = conn.execute(
        "SELECT * FROM decision_snapshots WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    assert row["final_status"] == "paper_opened"
    assert row["paper_trade_id"] == 123
    assert row["calibrated_confidence"] == 0.64
    assert '"return_3":0.01' in row["features"]
    assert row["proposed_size_usd"] == 200.0
    # 2.5:1 R:R default (May 2026 audit halved from 5:1): TP normalised
    # to stop * ratio = 0.05 * 2.5 = 0.125, not the explicit 0.25.
    assert row["proposed_tp_roe"] == 0.125


def test_decision_journal_skips_when_schema_bootstrap_fails(monkeypatch):
    signal = TradeSignal(
        coin="BTC",
        side=SignalSide.LONG,
        confidence=0.64,
        source=SignalSource.STRATEGY,
        reason="test",
        entry_price=100.0,
    )
    monkeypatch.setattr(decision_journal, "ensure_schema_ready", lambda force=False: False)
    monkeypatch.setattr(
        "src.data.database.get_connection",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("db write should be skipped")),
    )

    assert decision_journal.record_decision_snapshot(signal) is None
    assert decision_journal.update_decision_status(signal.signal_id, final_status="approved") is False
    assert decision_journal.link_paper_trade(signal.signal_id, 1) is False
