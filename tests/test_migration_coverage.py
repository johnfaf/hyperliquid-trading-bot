"""Regression test that prevents new on-demand `CREATE TABLE IF NOT EXISTS`
patterns in src/ from rotting the Postgres dualwrite mirror.

Background
----------
The dualwrite adapter at src/data/db/connection.py deliberately skips DDL
statements (CREATE / ALTER / DROP) from the Postgres mirror — schema is
expected to flow through migrations/. When a module creates tables on
demand at runtime via `CREATE TABLE IF NOT EXISTS ...` and forgets to add
a matching migration, the table only ever exists in SQLite. Every INSERT
into that table then fails on the Postgres side with
"UndefinedTable: relation 'X' does not exist".

That manifested as 207 dualwrite warnings in 7.5 minutes for the backtest
tables (fixed in 0015) and arena_trade_events / readiness_probe (fixed
in 0016). This test guards against the next instance.

Mechanism
---------
Walk every `CREATE TABLE IF NOT EXISTS <name>` literal in src/, then
verify each `<name>` has a matching `CREATE TABLE IF NOT EXISTS <name>`
in some file under migrations/*.sql.

If a new table needs to legitimately stay SQLite-only (rare; nothing
should), add it to ``KNOWN_SQLITE_ONLY_TABLES`` below with a comment
explaining why.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MIGRATIONS = ROOT / "migrations"

# Tables that intentionally do NOT have a Postgres migration.
# When you add an entry here, leave a comment with the *reason* so the next
# person doesn't whitelist a real schema-rot bug by mistake.
KNOWN_SQLITE_ONLY_TABLES: set[str] = {
    # Backtest experiment results — written via direct sqlite3.connect to
    # config.DB_PATH (NOT the dualwrite router). Local research artefact;
    # never mirrored to Postgres because the writes don't go through
    # src/data/db/connection.py at all. See src/backtest/backtester.py.
    "experiments",
    # Candle cache fetch log — written to data/candle_cache.db, a separate
    # SQLite file with its own dedicated connection. Same reason as above:
    # bypasses the dualwrite adapter, so there's no Postgres write to
    # mirror. See src/backtest/data_fetcher.py.
    "fetch_log",
}

# These modules use direct sqlite3 connections to separate durable files, never
# the dualwrite router. Exempt the module/table pair, not these generic names in
# every module: a new router-backed "orders" table still needs a PG migration.
SQLITE_ONLY_MODULE_TABLES = {
    "data/decision_coverage.py": {"evidence"},  # sibling .decisions.sqlite3
    "data/signal_log.py": {"signals", "watched_wallets", "wallet_rosters", "recording_days"},  # sibling .signals.sqlite3
    "data/absorption_feed.py": {"frames", "decisions"},  # independent public-feed ledger
    "learning/research_trials.py": {"trial_plans", "trial_results", "trial_rejections"},  # isolated research ledger
    "trading/order_journal.py": {"orders", "fills", "pauses"},  # per-account execution journal
    "trading/paper_emergency_exit.py": {"paper_exits"},  # independent drill SQLite file, not the bot database
    "trading/stock_evidence.py": {"stock_cycles", "stock_cycle_attempts", "stock_daily_signal_inputs"},  # stock-only journal
    "trading/crash_buyer.py": {"account", "trades", "equity"},  # sibling .crash_buyer.sqlite3
    "trading/crash_orders.py": {"orders", "outside_sales"},
    "trading/polymarket_rewards.py": {"account", "questions", "offers", "trades", "days", "equity"},  # sibling .polymarket_rewards.sqlite3
    "trading/index_dip_buyer.py": {"account", "markets", "days", "trades", "equity"},  # sibling .index_dip_buyer.sqlite3
    "trading/coin_dip_buyer.py": {"account", "coins", "prices", "trades", "equity"},  # sibling .coin_dip_buyer.sqlite3
    "trading/joint_account.py": {"account", "pool", "buyers", "equity"},  # sibling .joint_account.sqlite3
    "trading/stock_intraday_pilot.py": {"stock_orb_plans"},  # separate paper-only protection plans
    "trading/equity_risk.py": {"account_equity_samples"},  # account-scoped SQLite risk sidecar
    "trading/paper_funding.py": {"paper_oracle_samples", "paper_funding_rates"},  # public settlement sidecar
}

# Tables created by the schema_migrations machinery itself or by the
# dualwrite probes — these are bookkeeping concerns, not bot data.
INTERNAL_TABLES: set[str] = {
    "schema_migrations",       # written by src/data/db/migrations.py
    "_migration_guard",        # transient guard inside golden_wallet migration
    "_dualwrite_probe",        # dualwrite write-probe table
}

# `CREATE TABLE IF NOT EXISTS <name> (` — capture <name> only.
# Require an open paren after the name so we don't match natural-language
# fragments like "# Create table if not exists" followed by an unrelated
# identifier on the next line (e.g. ``conn``).
_CREATE_RE = re.compile(
    r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.IGNORECASE,
)


def _collect_create_table_names(root: Path, suffix: str, *, local_only=False) -> set[str]:
    names: set[str] = set()
    for path in root.rglob(f"*{suffix}"):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        exemptions = SQLITE_ONLY_MODULE_TABLES.get(path.relative_to(root).as_posix(), set()) if local_only else set()
        for match in _CREATE_RE.finditer(text):
            name = match.group(1).lower()
            if name not in exemptions:
                names.add(name)
    return names


def test_every_runtime_create_table_has_a_postgres_migration():
    src_tables = _collect_create_table_names(SRC, ".py", local_only=True)
    migration_tables = _collect_create_table_names(MIGRATIONS, ".sql")

    # Strip internal/whitelisted entries from both sides.
    src_tables -= INTERNAL_TABLES
    src_tables -= KNOWN_SQLITE_ONLY_TABLES

    missing = sorted(src_tables - migration_tables)
    assert not missing, (
        "The following tables are created on-demand in src/ but have no "
        "matching CREATE TABLE in migrations/. Each of these will spam the "
        "Postgres dualwrite mirror with UndefinedTable warnings on every "
        "INSERT. Add a migration file (or, if the table is genuinely "
        "SQLite-only, add it to KNOWN_SQLITE_ONLY_TABLES with a reason).\n"
        f"  Missing: {missing}"
    )


def test_local_journal_exemptions_do_not_hide_new_router_tables(tmp_path):
    (tmp_path / "new_runtime.py").write_text("CREATE TABLE IF NOT EXISTS orders (id TEXT)")
    assert _collect_create_table_names(tmp_path, ".py", local_only=True) == {"orders"}
