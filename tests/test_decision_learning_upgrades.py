import contextlib
import json
import sqlite3

from src.data import database as db
from src.data import decision_journal
from src.data.historical_market_data import store_funding_points, store_market_snapshot, store_open_interest_points
from src.learning.schema import ensure_sqlite_schema


@contextlib.contextmanager
def _sqlite_ctx(conn):
    yield conn
    conn.commit()


def _memory_db(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ensure_sqlite_schema(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY,
            pnl REAL,
            status TEXT,
            closed_at TEXT,
            exit_price REAL,
            entry_price REAL,
            size REAL,
            leverage REAL,
            metadata TEXT
        )
        """
    )
    monkeypatch.setattr(db, "get_connection", lambda for_read=False: _sqlite_ctx(conn))
    monkeypatch.setattr(decision_journal.config, "DB_BACKEND", "sqlite")
    decision_journal._SCHEMA_READY = False
    decision_journal._SCHEMA_WARNED = False
    return conn


def _insert_rejected_decision(conn):
    conn.execute(
        """
        INSERT INTO decision_snapshots
        (decision_id, created_at, updated_at, signal_timestamp, coin, side, source,
         source_key, strategy_type, calibrated_confidence, final_status,
         rejection_reason, entry_price, proposed_size_usd, proposed_leverage,
         features, regime, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "d_reject",
            "2026-04-21T10:00:00+00:00",
            "2026-04-21T10:00:00+00:00",
            "2026-04-21T10:00:00+00:00",
            "BTC",
            "long",
            "strategy",
            "strategy:momentum",
            "momentum",
            0.72,
            "candidate",
            "",
            100.0,
            50.0,
            3.0,
            '{"momentum":0.8}',
            '{"overall_regime":"trending_up"}',
            "{}",
        ),
    )


class _JournalSignal:
    coin = "BTC"
    side = "long"
    source = "strategy"
    strategy_type = "momentum_long"
    strategy_id = 7
    signal_id = "why_btc_long"
    confidence = 0.72
    entry_price = 100.0
    size = 0.5
    leverage = 3.0
    position_pct = 0.05
    reason = "Strategy: alpha_momentum_btc"
    context = {
        "decision_attribution": {
            "source": "strategy",
            "strategy_type": "momentum_long",
            "strategy_name": "alpha_momentum_btc",
        },
        "market_side_alignment": {
            "aligned": False,
            "direction": "short",
            "source": "global_momentum",
        },
    }


def test_decision_snapshot_records_why_entered_metadata(monkeypatch):
    conn = _memory_db(monkeypatch)

    decision_journal.record_decision_snapshot(
        _JournalSignal(),
        regime_data={
            "overall_regime": "bearish",
            "overall_confidence": 0.74,
            "per_coin": {"BTC": {"regime": "crash", "confidence": 0.72}},
        },
        final_status="firewall_validation",
        firewall_decision="pending",
    )

    row = conn.execute(
        "SELECT metadata FROM decision_snapshots WHERE decision_id = ?",
        ("why_btc_long",),
    ).fetchone()
    metadata = json.loads(row["metadata"])

    assert metadata["why_entered"]["strategy_type"] == "momentum_long"
    assert metadata["market_read"]["overall_regime"] == "bearish"
    assert metadata["market_read"]["market_side_alignment"]["direction"] == "short"


def test_a_rejected_decision_gets_its_stage_and_its_outcome(monkeypatch):
    conn = _memory_db(monkeypatch)
    _insert_rejected_decision(conn)
    conn.commit()

    assert decision_journal.finalize_decision(
        "d_reject",
        final_status="firewall_prescreen_rejected",
        stage="firewall_prescreen",
        reason="confidence_floor",
        firewall_decision="rejected",
        confidence=0.72,
    )
    assert decision_journal.record_decision_outcome(
        "d_reject",
        forward_labels={
            "forward_return_1h": 0.02,
            "would_have_won": 1,
            "side_correct": 1,
            "missed_profit_usd": 3.0,
        },
    )

    stage_count = conn.execute("SELECT COUNT(*) AS n FROM decision_stage_events").fetchone()["n"]
    outcome = conn.execute("SELECT * FROM decision_outcomes WHERE decision_id = ?", ("d_reject",)).fetchone()
    assert stage_count == 1
    assert outcome["action_taken"] == 0
    assert "confidence_floor" in outcome["explanation"]


def test_historical_market_data_batch_stores(monkeypatch):
    conn = _memory_db(monkeypatch)

    assert store_funding_points([
        {"source": "hl", "coin": "btc", "timestamp_ms": 1, "funding_rate": 0.001},
        {"source": "hl", "coin": "eth", "timestamp_ms": 1, "funding_rate": -0.002},
    ]) == 2
    assert store_open_interest_points([
        {"source": "hl", "coin": "btc", "timestamp_ms": 1, "open_interest": 100.0},
        {"source": "hl", "coin": "eth", "timestamp_ms": 1, "open_interest": 200.0},
    ]) == 2

    funding_count = conn.execute("SELECT COUNT(*) AS n FROM funding_history").fetchone()["n"]
    oi_count = conn.execute("SELECT COUNT(*) AS n FROM open_interest_history").fetchone()["n"]
    assert funding_count == 2
    assert oi_count == 2


def test_the_most_traded_coins_are_written_down(monkeypatch):
    """Nobody can ask the exchange for past open interest, so the bot keeps it for later studies."""
    conn = _memory_db(monkeypatch)
    market = {f"C{n}": {"funding": 0.0, "open_interest": 1.0, "mark_price": 1.0, "day_volume": n} for n in range(30)}
    market["kPEPE"] = {"funding": 0.0000125, "open_interest": 200.0, "mark_price": 0.5, "day_volume": 1e9}
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts", lambda: market)

    assert store_market_snapshot() == {"funding_rows": 20, "open_interest_rows": 20}

    row = conn.execute("SELECT * FROM open_interest_history WHERE coin = 'kPEPE'").fetchone()
    assert (row["source"], row["open_interest"], row["notional_usd"]) == ("hyperliquid", 200.0, 100.0)
    coins = {row["coin"] for row in conn.execute("SELECT coin FROM funding_history")}
    assert len(coins) == 20 and "C29" in coins and "C0" not in coins


def test_no_answer_from_the_exchange_writes_nothing(monkeypatch):
    conn = _memory_db(monkeypatch)
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts", lambda: None)
    assert store_market_snapshot() == {"funding_rows": 0, "open_interest_rows": 0}
    assert conn.execute("SELECT COUNT(*) FROM funding_history").fetchone()[0] == 0
