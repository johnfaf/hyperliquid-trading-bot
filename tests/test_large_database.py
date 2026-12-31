"""What the running bot does every minute or after every round, and the dashboard's pages, may not read whole tables.

On the server the database has 25 GB.  Until December 2026 the bot checked all of it every few minutes in its main loop,
which stood still for 13 minutes each time.
"""
from contextlib import closing
from functools import partial
import re
import sqlite3
from types import SimpleNamespace

import pytest

import config
from src.core import readiness
from src.core.cycles import reporting_cycle
from src.data import database as db
from src.data import db_audit, signal_log
from src.discovery.golden_wallet import init_golden_tables
from src.learning import source_inventory
from src.signals.agent_scoring import AgentScorer
from src.signals.calibration import CalibrationTracker
from src.ui.v2 import trade_quality
from src.ui.v2.routers import traders

WALLET = "0x" + "a1" * 20
# These stay below a few thousand rows.
SMALL = {"traders", "golden_wallets", "strategies", "paper_trades", "source_inventory", "sqlite_master", "recent_fills",
         "calibration_records", "recording_days", "known", "CONSTANT"}


@pytest.fixture
def asked(tmp_path, monkeypatch):
    """Everything that SQLite is asked and how to open the file it is asked about, with files as the bot makes them."""
    statements, connect = [], sqlite3.connect
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    monkeypatch.setenv("HL_BOT_BACKUP", str(tmp_path / "backup.json"))
    monkeypatch.setattr(readiness, "_DB_AUDIT_CACHE", {})
    db.init_db()
    db.init_paper_account(2000)
    db.upsert_trader(WALLET)
    init_golden_tables()
    AgentScorer()
    CalibrationTracker()
    signal_log.record("options_flow", [{"coin": "BTC", "side": "long"}])
    signal_log.beat()

    def heard(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: statements.append((sql, partial(connect, *args, **kwargs))))
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", heard)
        yield statements


def whole_tables(asked):
    """The tables of which one of these statements reads every row, and the checks of the whole file."""
    found = set()
    for sql, reopen in dict(asked).items():
        found.update(re.findall("integrity_check|foreign_key_check|quick_check", sql))
        if re.match(r"\s*(SELECT (?!1 FROM \w+ LIMIT 1$)|WITH|UPDATE|DELETE)", sql, re.I):
            with closing(reopen()) as conn:
                found.update(row[3].split()[1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql) if row[3].startswith("SCAN"))
    return found - SMALL


@pytest.mark.parametrize("work", [
    lambda: readiness.evaluate_readiness(SimpleNamespace(live_trader=None)),
    lambda: source_inventory.persist_source_health_snapshot(force=True),
    lambda: db.backup_to_json(),
    lambda: reporting_cycle._check_pipeline_health(),
    lambda: signal_log.status_line(),
    lambda: db_audit._repair_stale_pending_decisions([]),
    lambda: trade_quality.quality(config.DB_PATH),
    lambda: traders._trader_payload(WALLET),
], ids=["ready", "sources", "backup", "learning", "recorder", "unfinished ideas", "page of the decisions", "page of a wallet"])
def test_regular_work_reads_no_large_table_as_a_whole(asked, work):
    work()
    assert asked
    assert whole_tables(list(asked)) == set()


def test_the_whole_check_still_reads_everything(asked):
    db_audit.run_db_audit()
    assert whole_tables(list(asked)) >= {"integrity_check", "foreign_key_check", "decision_snapshots"}
