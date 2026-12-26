"""
Database layer for persisting traders, strategies, scores, and paper trades.

Supports three backends selected by ``DB_BACKEND`` env var:

  - ``sqlite``    — local SQLite file (default, original behaviour)
  - ``dualwrite`` — writes to both SQLite and Postgres; reads from SQLite
  - ``postgres``  — Postgres only

Public API is unchanged — callers keep using ``get_connection()``,
``open_paper_trade()``, etc.
"""
import json
import os
import re
import shutil
import logging
import sqlite3
import threading
import time
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Dict, Optional

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.core.coin_names import PER_THOUSAND, strategy_coins
from src.core.env_utils import safe_env_float

logger = logging.getLogger(__name__)
_TRADER_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_FIXTURE_ADDRESS_MARKERS = (
    "alpha_momentum",
    "bravo_reversion",
    "charlie_swing",
    "sample_data",
    "seed_",
)
_FIXTURE_STRATEGY_MARKERS = (
    "alpha_momentum",
    "bravo_reversion",
    "charlie_swing",
    "sample_data",
    "seed_",
    "demo",
    "fixture",
)
_LEARNING_SEED_TABLES = frozenset({
    "continuous_learning_policies",
    "source_inventory",
})
_SYNTHETIC_STRATEGY_MIN_TRADES = 1000
_SYNTHETIC_STRATEGY_MIN_WIN_RATE = 0.995
_SYNTHETIC_STRATEGY_SCORE = 0.7955
_SYNTHETIC_STRATEGY_SCORE_TOLERANCE = 0.0005

# Resolved once at import — config.py already tested writability
_DB_PATH = config.DB_PATH
os.makedirs(os.path.dirname(os.path.abspath(_DB_PATH)), exist_ok=True)
_DB_MIN_FREE_MB = safe_env_float("DB_MIN_FREE_MB", 100.0, lo=1.0, hi=100_000.0)

# Import the router — it handles backend selection internally.
from src.data.db.router import (                       # noqa: E402
    get_connection as _routed_connection,
    is_postgres_active as _is_pg,
    init_postgres_schema,
)


def get_db_path():
    return _DB_PATH


def _is_valid_trader_address(address) -> bool:
    if not isinstance(address, str):
        return False
    return bool(_TRADER_ADDRESS_RE.match(address.strip()))


def is_valid_trader_address(address) -> bool:
    """Public wrapper used by source filters outside the DB module."""
    return _is_valid_trader_address(address)


def _normalize_wallet_fill_side(side, direction="") -> str:
    raw = str(side or "").strip().lower()
    if raw in {"b", "buy", "bid"}:
        return "buy"
    if raw in {"a", "ask", "s", "sell"}:
        return "sell"
    direction_text = str(direction or "").strip().lower()
    if ">" in direction_text:
        target = direction_text.split(">")[-1].strip()
        if "long" in target:
            return "buy"
        if "short" in target:
            return "sell"
    if "open long" in direction_text or "close short" in direction_text:
        return "buy"
    if "open short" in direction_text or "close long" in direction_text:
        return "sell"
    if raw == "long":
        return "buy"
    if raw == "short":
        return "sell"
    return ""


def _loads_json_dict(raw) -> dict:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _looks_like_fixture_address(address) -> bool:
    text = str(address or "").strip().lower()
    if not text:
        return True
    return any(marker in text for marker in _FIXTURE_ADDRESS_MARKERS)


def _strategy_parameters(strategy: dict) -> dict:
    return _loads_json_dict((strategy or {}).get("parameters"))


def source_wallet(strategy) -> str:
    """The wallet whose trades a strategy was found in, in lower case."""
    params = _strategy_parameters(dict(strategy))
    return str(params.get("source_wallet") or params.get("trader_address") or params.get("source_trader") or "").strip().lower()


def _strategy_metric_float(strategy: dict, key: str, default: float = 0.0) -> float:
    try:
        return float((strategy or {}).get(key, default) or default)
    except (TypeError, ValueError):
        return default


def is_synthetic_strategy_placeholder(strategy: dict) -> bool:
    """Return True for impossible legacy seed rows that look live-eligible.

    A previous repair/import path could leave active strategy rows with a valid
    source wallet but synthetic-looking performance: thousands of trades, near
    perfect win rate, and the same rounded score across every strategy.  Those
    rows are not real trading edge and must never seed live-mode side policy.

    Detection: either the full impossible-performance pattern (high trades +
    near-perfect WR + sentinel score), OR the sentinel score alone. The
    sentinel ``_SYNTHETIC_STRATEGY_SCORE = 0.7955`` (±0.0005) is a deliberate
    seed marker; real strategy scoring is extremely unlikely to land in that
    1/1000-wide band, so a score-only hit is sufficient evidence to quarantine
    even when other fields look "live-like" (e.g. low trade count slipping
    through the older 1000-trade gate).
    """
    strategy = dict(strategy or {})
    trade_count = int(_strategy_metric_float(strategy, "trade_count", 0.0))
    win_rate = _strategy_metric_float(strategy, "win_rate", 0.0)
    if win_rate > 1.5:
        win_rate /= 100.0
    score = _strategy_metric_float(strategy, "current_score", -1.0)

    score_sentinel_hit = (
        abs(score - _SYNTHETIC_STRATEGY_SCORE) <= _SYNTHETIC_STRATEGY_SCORE_TOLERANCE
    )
    impossible_performance = (
        trade_count >= _SYNTHETIC_STRATEGY_MIN_TRADES
        and win_rate >= _SYNTHETIC_STRATEGY_MIN_WIN_RATE
    )
    return score_sentinel_hit or impossible_performance


def strategy_quarantine_reason(strategy: dict) -> Optional[str]:
    """Return why a strategy must not be used for live selection, or None."""
    strategy = dict(strategy or {})
    params = _strategy_parameters(strategy)
    name = str(strategy.get("name") or "").strip().lower()
    description = str(strategy.get("description") or "").strip().lower()
    strategy_type = str(strategy.get("strategy_type") or "").strip().lower()
    combined = " ".join([name, description, json.dumps(params, sort_keys=True).lower()])

    if strategy_type == "retired_placeholder" or params.get("auto_repaired"):
        return "auto_repaired_placeholder"
    if is_synthetic_strategy_placeholder(strategy):
        return "synthetic_placeholder_metrics"
    if any(marker in combined for marker in _FIXTURE_STRATEGY_MARKERS):
        return "fixture_or_demo_strategy"

    wallet = source_wallet(strategy)
    if not wallet:
        return "missing_source_wallet"
    if not _is_valid_trader_address(wallet):
        return "invalid_source_wallet"
    try:
        bot_score = float(params.get("source_wallet_bot_score", 0) or 0)
    except (TypeError, ValueError):
        bot_score = 0.0
    try:
        bot_threshold = float(getattr(config, "BOT_THRESHOLD", 3))
    except (TypeError, ValueError):
        bot_threshold = 3.0
    if bot_score >= bot_threshold:
        return "source_wallet_bot_like"
    if not strategy_coins(params):
        return "names_no_coin"  # it can never be traded, and would hold a place that another strategy could use
    return None


def is_strategy_live_eligible(strategy: dict) -> bool:
    return strategy_quarantine_reason(strategy) is None


def _merge_quarantine_metadata(metadata, *, reason: str) -> dict:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata or "{}")
        except Exception:
            metadata = {}
    metadata = dict(metadata or {})
    metadata["invalid_address_quarantined"] = True
    metadata["invalid_address_reason"] = str(reason or "malformed_eth_address")
    metadata["invalid_address_quarantined_at"] = datetime.now(timezone.utc).isoformat()
    return metadata


def _assert_db_disk_space() -> None:
    """Guard DB writes against low-disk conditions."""
    db_dir = os.path.dirname(os.path.abspath(_DB_PATH))
    usage = shutil.disk_usage(db_dir)
    free_mb = usage.free / (1024 * 1024)
    if free_mb < _DB_MIN_FREE_MB:
        raise RuntimeError(
            f"Insufficient disk space for DB operations: {free_mb:.1f}MB free "
            f"(minimum {_DB_MIN_FREE_MB:.1f}MB)"
        )


@contextmanager
def get_connection(*, for_read: bool = False):
    """Yield a connection for the active backend.

    In ``sqlite`` mode this behaves identically to the original implementation.
    In ``postgres`` or ``dualwrite`` mode the router transparently switches
    the underlying driver while keeping the same interface.
    """
    with _routed_connection(for_read=for_read) as conn:
        yield conn


def _insert_and_get_id(conn, sql: str, params):
    """Execute an insert and return the generated id on both backends."""
    if getattr(conn, "backend", "sqlite") == "postgres":
        cursor = conn.execute(sql.rstrip().rstrip(";") + " RETURNING id", params)
        row = cursor.fetchone()
        if not row:
            return None
        return row["id"] if isinstance(row, dict) else row[0]
    cursor = conn.execute(sql, params)
    return cursor.lastrowid


def table_exists(name: str) -> bool:
    """Check whether a table exists in the active backend."""
    with get_connection(for_read=True) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        return row is not None


def _postgres_learning_seed_schema_ready() -> bool:
    """Return True when Postgres has the tables needed by startup seeding."""
    if config.DB_BACKEND not in ("postgres", "dualwrite"):
        return True

    conn = None
    try:
        from src.data.db.postgres import (
            get_connection as get_pg_connection,
            get_postgres_config_error,
            return_connection as return_pg_connection,
        )

        config_error = get_postgres_config_error(config.DB_BACKEND, config.POSTGRES_DSN)
        if config_error:
            logger.debug("Continuous-learning Postgres schema check skipped: %s", config_error)
            return False

        table_names = tuple(sorted(_LEARNING_SEED_TABLES))
        placeholders = ", ".join(["%s"] * len(table_names))
        conn = get_pg_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' "
            f"AND table_name IN ({placeholders})",
            table_names,
        )
        rows = cur.fetchall()
        existing = {
            (row.get("table_name") if hasattr(row, "get") else row[0])
            for row in rows
        }
        return _LEARNING_SEED_TABLES.issubset(existing)
    except Exception as exc:
        logger.debug("Continuous-learning Postgres schema check failed: %s", exc)
        return False
    finally:
        if conn is not None:
            try:
                return_pg_connection(conn)
            except Exception:
                pass


def _seed_continuous_learning_defaults() -> None:
    """Seed Phase 0 policy and source inventory without blocking startup."""
    try:
        from src.learning.policy_registry import ensure_champion_policy
        from src.learning.source_inventory import seed_source_inventory

        mirror_to_postgres = True
        if config.DB_BACKEND in ("postgres", "dualwrite"):
            schema_ready = _postgres_learning_seed_schema_ready()
            if config.DB_BACKEND == "postgres" and not schema_ready:
                logger.warning(
                    "Continuous-learning default seed skipped: Postgres learning "
                    "schema is missing. Check pending migrations before trading."
                )
                return
            if config.DB_BACKEND == "dualwrite" and not schema_ready:
                mirror_to_postgres = False
                logger.warning(
                    "Continuous-learning Postgres schema unavailable; seeding "
                    "SQLite only until migrations succeed."
                )

        ensure_champion_policy(mirror_to_postgres=mirror_to_postgres)
        seed_source_inventory(mirror_to_postgres=mirror_to_postgres)
    except Exception as exc:
        logger.debug("Continuous-learning default seed skipped: %s", exc)


def init_db():
    """Create all tables if they don't exist.

    For Postgres, schema creation is handled by migrations (see
    ``migrations/0001_init_schema.sql``).  This function only runs
    the SQLite DDL when SQLite is the active backend.
    """
    if config.DB_BACKEND in ("postgres", "dualwrite"):
        # Postgres schema is managed by the migration runner.
        init_postgres_schema()

    if _is_pg():
        _seed_continuous_learning_defaults()
        quarantine_contaminated_runtime_data()
        _restore_coin_spelling()
        return

    # H5 (audit): pre-migrate an existing SQLite database to add the
    # ``client_order_id`` column before the main DDL runs.  The
    # ``CREATE UNIQUE INDEX ... ON paper_trades(client_order_id)``
    # statement inside the executescript would otherwise fail on a
    # long-lived DB because ``CREATE TABLE IF NOT EXISTS`` leaves the
    # old (column-less) paper_trades table untouched, and then the
    # index build references a non-existent column.  Running the
    # ALTER first means the index build always sees the new column.
    try:
        with get_connection() as conn:
            if table_exists("paper_trades"):
                try:
                    conn.execute(
                        "ALTER TABLE paper_trades ADD COLUMN client_order_id TEXT"
                    )
                except Exception:
                    # Column already exists — harmless.
                    pass
    except Exception as exc:
        logger.debug("paper_trades pre-migration skipped: %s", exc)

    with get_connection() as conn:
        conn.executescript("""
        -- Top traders we're tracking
        CREATE TABLE IF NOT EXISTS traders (
            address TEXT PRIMARY KEY,
            first_seen TEXT NOT NULL,
            last_updated TEXT NOT NULL,
            total_pnl REAL DEFAULT 0,
            roi_pct REAL DEFAULT 0,
            account_value REAL DEFAULT 0,
            win_rate REAL DEFAULT 0,
            trade_count INTEGER DEFAULT 0,
            active INTEGER DEFAULT 1,
            metadata TEXT DEFAULT '{}'
        );

        -- Snapshots of trader positions over time
        CREATE TABLE IF NOT EXISTS position_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trader_address TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            coin TEXT NOT NULL,
            side TEXT NOT NULL,
            size REAL NOT NULL,
            entry_price REAL NOT NULL,
            leverage REAL DEFAULT 1,
            unrealized_pnl REAL DEFAULT 0,
            margin_used REAL DEFAULT 0,
            metadata TEXT DEFAULT '{}',
            FOREIGN KEY (trader_address) REFERENCES traders(address)
        );
        CREATE INDEX IF NOT EXISTS idx_snapshots_trader ON position_snapshots(trader_address, timestamp);
        CREATE INDEX IF NOT EXISTS idx_snapshots_coin ON position_snapshots(coin, timestamp);

        -- Detected trading strategies
        CREATE TABLE IF NOT EXISTS strategies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT,
            strategy_type TEXT NOT NULL,
            parameters TEXT DEFAULT '{}',
            discovered_at TEXT NOT NULL,
            last_scored TEXT,
            current_score REAL DEFAULT 0,
            total_pnl REAL DEFAULT 0,
            trade_count INTEGER DEFAULT 0,
            win_rate REAL DEFAULT 0,
            sharpe_ratio REAL DEFAULT 0,
            active INTEGER DEFAULT 1
        );

        -- Strategy performance scores over time (for self-improvement tracking)
        CREATE TABLE IF NOT EXISTS strategy_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            score REAL NOT NULL,
            pnl_score REAL DEFAULT 0,
            win_rate_score REAL DEFAULT 0,
            sharpe_score REAL DEFAULT 0,
            consistency_score REAL DEFAULT 0,
            risk_adj_score REAL DEFAULT 0,
            notes TEXT DEFAULT '',
            FOREIGN KEY (strategy_id) REFERENCES strategies(id)
        );
        CREATE INDEX IF NOT EXISTS idx_scores_strategy ON strategy_scores(strategy_id, timestamp);

        -- Paper trading positions and history
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_id INTEGER,
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            coin TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_price REAL,
            size REAL NOT NULL,
            leverage REAL DEFAULT 1,
            pnl REAL DEFAULT 0,
            status TEXT DEFAULT 'open',
            stop_loss REAL,
            take_profit REAL,
            -- H5 (audit): idempotency key supplied by the caller so
            -- crash-retry and pipeline-level re-delivery cannot insert
            -- the same logical paper trade twice.  NULL = caller did
            -- not supply a key (always-insert legacy behavior).  The
            -- partial unique index below enforces dedup only for rows
            -- that opt in.
            client_order_id TEXT,
            metadata TEXT DEFAULT '{}',
            FOREIGN KEY (strategy_id) REFERENCES strategies(id)
        );
        CREATE INDEX IF NOT EXISTS idx_paper_trades_status ON paper_trades(status);
        -- Partial index: hot dashboard/history query filters by
        -- status='closed' and orders by closed_at DESC.  Mirrors the
        -- Postgres migration 0007; on SQLite this is the WHERE clause
        -- form of a partial index and avoids sorting every closed row
        -- when the table grows past a few thousand entries.
        CREATE INDEX IF NOT EXISTS idx_paper_trades_closed_recent
            ON paper_trades(closed_at DESC)
            WHERE status = 'closed';
        -- H5: partial unique index on the idempotency key.  Existing
        -- rows with NULL client_order_id are unaffected; only opt-in
        -- keyed rows compete for uniqueness.  Mirrors the Postgres
        -- migration 0008.
        CREATE UNIQUE INDEX IF NOT EXISTS uq_paper_trades_client_order_id
            ON paper_trades(client_order_id)
            WHERE client_order_id IS NOT NULL;

        -- Paper trading account state
        CREATE TABLE IF NOT EXISTS paper_account (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            balance REAL NOT NULL,
            total_pnl REAL DEFAULT 0,
            total_trades INTEGER DEFAULT 0,
            winning_trades INTEGER DEFAULT 0,
            last_updated TEXT NOT NULL
        );

        -- Research logs (what the bot discovered each cycle)
        CREATE TABLE IF NOT EXISTS research_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cycle_type TEXT NOT NULL,
            summary TEXT NOT NULL,
            details TEXT DEFAULT '{}',
            traders_analyzed INTEGER DEFAULT 0,
            strategies_found INTEGER DEFAULT 0,
            strategies_updated INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS bot_state (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        -- Immutable audit trail: every trading action is logged here.
        -- INSERT-only table — rows are NEVER updated or deleted.
        -- Used for forensic analysis, compliance, and debugging.
        CREATE TABLE IF NOT EXISTS audit_trail (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            action TEXT NOT NULL,
            coin TEXT,
            side TEXT,
            price REAL,
            size REAL,
            pnl REAL,
            source TEXT,
            details TEXT DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_trail(timestamp);
        CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_trail(action);
        CREATE INDEX IF NOT EXISTS idx_audit_coin ON audit_trail(coin);
        """)
        try:
            from src.learning.schema import ensure_sqlite_schema

            ensure_sqlite_schema(conn)
        except Exception as exc:
            logger.debug("Continuous-learning SQLite schema skipped: %s", exc)

    _seed_continuous_learning_defaults()
    quarantine_contaminated_runtime_data()
    _restore_coin_spelling()


# ─── Trader CRUD ───────────────────────────────────────────────

def upsert_trader(address, total_pnl=0, roi_pct=0, account_value=0,
                  win_rate=0, trade_count=0, metadata=None, is_active=True):
    now = datetime.now(timezone.utc).isoformat()
    metadata_dict = dict(metadata or {})
    active_value = bool(is_active)
    normalized_address = str(address or "").strip()
    if not _is_valid_trader_address(normalized_address):
        metadata_dict = _merge_quarantine_metadata(
            metadata_dict,
            reason="malformed_eth_address",
        )
        if active_value:
            logger.warning(
                "upsert_trader: quarantining malformed active trader address %s",
                normalized_address[:18] + "..." if len(normalized_address) > 18 else normalized_address,
            )
        active_value = False
    with get_connection() as conn:
        known = conn.execute("SELECT metadata FROM traders WHERE address = ?", (normalized_address,)).fetchone()
        by_hand = _left_out(known["metadata"]) if known else {}
        if by_hand:   # A search that was already running must not bring it back.
            metadata_dict.update(by_hand)
            active_value = False
        meta_json = json.dumps(metadata_dict)
        conn.execute("""
            INSERT INTO traders (address, first_seen, last_updated, total_pnl,
                                 roi_pct, account_value, win_rate, trade_count, metadata, active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(address) DO UPDATE SET
                last_updated = ?,
                total_pnl = ?,
                roi_pct = ?,
                account_value = ?,
                win_rate = ?,
                trade_count = ?,
                metadata = ?,
                active = ?
        """, (normalized_address, now, now, total_pnl, roi_pct, account_value,
              win_rate, trade_count, meta_json, active_value,
              now, total_pnl, roi_pct, account_value, win_rate, trade_count, meta_json, active_value))


LEFT_OUT = "excluded_by_hand"


def _left_out(metadata) -> dict:
    """What was written down when the owner left this wallet out; empty if they did not."""
    metadata = _loads_json_dict(metadata)
    if metadata.get("status") != LEFT_OUT:
        return {}
    return {key: metadata.get(key) for key in ("status", "left_out_why", "left_out_at")}


def leave_trader_out(address, why) -> bool:
    """Neither copy this wallet nor trade what was learned from it, until it is followed again.  False if unknown."""
    now, wallet = datetime.now(timezone.utc).isoformat(), str(address or "").strip().lower()
    with get_connection() as conn:
        rows = conn.execute("SELECT address, metadata FROM traders WHERE lower(address) = ?", (wallet,)).fetchall()
        for row in rows:
            metadata = {**_loads_json_dict(row["metadata"]), "status": LEFT_OUT, "left_out_why": why, "left_out_at": now}
            conn.execute("UPDATE traders SET active = ?, metadata = ? WHERE address = ?",
                         (False, json.dumps(metadata), row["address"]))
        if rows:
            found = conn.execute("SELECT id, parameters FROM strategies WHERE active = ?", (True,)).fetchall()
            for strategy in found:
                if source_wallet(strategy) == wallet:
                    conn.execute("UPDATE strategies SET active = ? WHERE id = ?", (False, strategy["id"]))
    return bool(rows)


def follow_trader_again(address) -> bool:
    """Undo :func:`leave_trader_out`.  Its strategies come back with the next search.  False if it was not left out."""
    with get_connection() as conn:
        rows = conn.execute("SELECT address, metadata FROM traders WHERE lower(address) = lower(?)",
                            (str(address or "").strip(),)).fetchall()
        rows = [row for row in rows if _left_out(row["metadata"])]
        for row in rows:
            metadata = _loads_json_dict(row["metadata"])
            for key in ("status", "left_out_why", "left_out_at"):
                metadata.pop(key, None)
            conn.execute("UPDATE traders SET active = ?, metadata = ? WHERE address = ?",
                         (True, json.dumps({**metadata, "status": "active_candidate"}), row["address"]))
    return bool(rows)


def traders_left_out() -> list[dict]:
    """The wallets that the owner left out, with why and when, the latest first."""
    with get_connection(for_read=True) as conn:
        rows = conn.execute("SELECT * FROM traders WHERE active = ?", (False,)).fetchall()
    found = [{**dict(row), **by_hand} for row in rows if (by_hand := _left_out(row["metadata"]))]
    return sorted(found, key=lambda row: row["left_out_at"] or "", reverse=True)


def quarantine_invalid_traders() -> list[str]:
    """Deactivate malformed trader addresses persisted in the runtime DB."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT address, metadata, active FROM traders WHERE active = ?",
            (True,),
        ).fetchall()
        invalid = []
        now = datetime.now(timezone.utc).isoformat()
        for row in rows:
            address = str(row["address"] or "").strip()
            if _is_valid_trader_address(address):
                continue
            metadata = _merge_quarantine_metadata(
                row["metadata"],
                reason="malformed_eth_address",
            )
            conn.execute(
                "UPDATE traders SET active = ?, last_updated = ?, metadata = ? WHERE address = ?",
                (False, now, json.dumps(metadata), address),
            )
            invalid.append(address)

    if invalid:
        logger.warning(
            "Quarantined %d malformed trader address(es) from live runtime state",
            len(invalid),
        )
    return invalid


def quarantine_invalid_golden_wallets() -> list[str]:
    """Disconnect malformed or fixture golden-wallet rows from live use."""
    if not table_exists("golden_wallets"):
        return []
    quarantined: list[str] = []
    with get_connection() as conn:
        try:
            rows = conn.execute(
                "SELECT address FROM golden_wallets "
                "WHERE is_golden = ? OR connected_to_live = ?",
                (True, True),
            ).fetchall()
        except Exception as exc:
            logger.debug("quarantine_invalid_golden_wallets skipped: %s", exc)
            return []

        for row in rows:
            address = str(row["address"] if hasattr(row, "keys") else row[0] or "").strip()
            if _is_valid_trader_address(address) and not _looks_like_fixture_address(address):
                continue
            try:
                conn.execute(
                    "UPDATE golden_wallets "
                    "SET connected_to_live = ?, is_golden = ?, bot_score = ? "
                    "WHERE address = ?",
                    (False, False, 10, address),
                )
            except Exception:
                conn.execute(
                    "UPDATE golden_wallets SET connected_to_live = ?, is_golden = ? "
                    "WHERE address = ?",
                    (False, False, address),
                )
            quarantined.append(address)

    if quarantined:
        logger.warning(
            "Quarantined %d invalid/fixture golden wallet row(s) from live use",
            len(quarantined),
        )
    return quarantined


def quarantine_invalid_strategies() -> list[dict]:
    """Deactivate active strategies that are seeded, synthetic, or untraceable."""
    if not table_exists("strategies"):
        return []
    now = datetime.now(timezone.utc).isoformat()
    quarantined: list[dict] = []
    with get_connection() as conn:
        try:
            rows = conn.execute(
                "SELECT * FROM strategies WHERE active = ?",
                (True,),
            ).fetchall()
        except Exception as exc:
            logger.debug("quarantine_invalid_strategies skipped: %s", exc)
            return []

        for row in rows:
            strategy = dict(row)
            reason = strategy_quarantine_reason(strategy)
            if not reason:
                continue
            conn.execute(
                "UPDATE strategies SET active = ?, current_score = ?, last_scored = ? "
                "WHERE id = ?",
                (False, 0.0, now, strategy.get("id")),
            )
            quarantined.append({
                "id": strategy.get("id"),
                "name": strategy.get("name"),
                "reason": reason,
            })

    if quarantined:
        logger.warning(
            "Quarantined %d invalid/fixture active strategy row(s): %s",
            len(quarantined),
            ", ".join(str(item["name"]) for item in quarantined[:5]),
        )
    return quarantined


def quarantine_contaminated_runtime_data() -> dict:
    """Run all runtime data quarantines used before strategy/live selection."""
    summary = {
        "invalid_traders": [],
        "invalid_golden_wallets": [],
        "invalid_strategies": [],
    }
    try:
        summary["invalid_traders"] = quarantine_invalid_traders()
    except Exception as exc:
        logger.debug("Invalid trader quarantine skipped: %s", exc)
    try:
        summary["invalid_golden_wallets"] = quarantine_invalid_golden_wallets()
    except Exception as exc:
        logger.debug("Invalid golden-wallet quarantine skipped: %s", exc)
    try:
        summary["invalid_strategies"] = quarantine_invalid_strategies()
    except Exception as exc:
        logger.debug("Invalid strategy quarantine skipped: %s", exc)
    return summary


def _get_sqlite_strategy_row(strategy_id):
    """Load a strategy row from the local SQLite runtime DB if it exists."""
    if strategy_id is None or not _DB_PATH or not os.path.exists(_DB_PATH):
        return None

    try:
        conn = sqlite3.connect(_DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT * FROM strategies WHERE id = ?",
                (strategy_id,),
            ).fetchone()
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("Could not load strategy %s from SQLite fallback: %s", strategy_id, exc)
        return None

    return dict(row) if row else None


def _ensure_postgres_strategy_parent(strategy_id) -> None:
    """Backfill a missing strategy row into Postgres.

    This protects child writes such as ``strategy_scores`` and ``paper_trades``
    during cutover windows where SQLite may still contain the authoritative
    parent row but Postgres has not seen it yet.
    """
    if config.DB_BACKEND not in ("dualwrite", "postgres") or strategy_id is None:
        return

    try:
        from src.data.db.postgres import get_connection as get_pg_connection
        from src.data.db.postgres import return_connection as return_pg_connection
    except Exception:
        return

    strategy = _get_sqlite_strategy_row(strategy_id)
    if not strategy and config.DB_BACKEND == "dualwrite":
        with get_connection(for_read=True) as sqlite_conn:
            row = sqlite_conn.execute(
                "SELECT * FROM strategies WHERE id = ?",
                (strategy_id,),
            ).fetchone()
        strategy = dict(row) if row else None

    if not strategy:
        return

    pg_conn = get_pg_connection()
    try:
        cur = pg_conn.cursor()
        cur.execute("SELECT 1 FROM strategies WHERE id = %s", (strategy_id,))
        if cur.fetchone():
            pg_conn.commit()
            return

        cur.execute(
            """
            INSERT INTO strategies
            (id, name, description, strategy_type, parameters, discovered_at,
             last_scored, current_score, total_pnl, trade_count, win_rate,
             sharpe_ratio, active)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                name = EXCLUDED.name,
                description = EXCLUDED.description,
                strategy_type = EXCLUDED.strategy_type,
                parameters = EXCLUDED.parameters,
                discovered_at = EXCLUDED.discovered_at,
                last_scored = EXCLUDED.last_scored,
                current_score = EXCLUDED.current_score,
                total_pnl = EXCLUDED.total_pnl,
                trade_count = EXCLUDED.trade_count,
                win_rate = EXCLUDED.win_rate,
                sharpe_ratio = EXCLUDED.sharpe_ratio,
                active = EXCLUDED.active
            """,
            (
                strategy["id"],
                strategy["name"],
                strategy["description"],
                strategy["strategy_type"],
                strategy["parameters"],
                strategy["discovered_at"],
                strategy["last_scored"],
                strategy["current_score"],
                strategy["total_pnl"],
                strategy["trade_count"],
                strategy["win_rate"],
                strategy["sharpe_ratio"],
                bool(strategy["active"]),
            ),
        )
        cur.execute(
            """
            SELECT setval(
                pg_get_serial_sequence('strategies', 'id'),
                GREATEST((SELECT COALESCE(MAX(id), 1) FROM strategies), %s),
                true
            )
            """,
            (strategy["id"],),
        )
        pg_conn.commit()
    except Exception as exc:
        try:
            pg_conn.rollback()
        except Exception:
            pass
        logger.debug("Could not backfill strategy %s into Postgres: %s", strategy_id, exc)
    finally:
        return_pg_connection(pg_conn)


def get_active_traders(*, valid_only: bool = False, quarantine_invalid: bool = False):
    if quarantine_invalid:
        quarantine_invalid_traders()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM traders WHERE active = ? ORDER BY total_pnl DESC",
            (True,),
        ).fetchall()
    traders = [dict(r) for r in rows]
    if valid_only:
        traders = [t for t in traders if _is_valid_trader_address(t.get("address"))]
    return traders


def get_trader(address):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM traders WHERE lower(address) = lower(?)", (address,)).fetchone()
    return dict(row) if row else None


def trader_meets_evidence_bar(row, min_closed_trades=None) -> bool:
    """True if a trader row has enough realized history to be actionable.

    Bar: ``trade_count >= min_closed_trades`` AND non-zero realized
    PnL/ROI.  A row that fails this is NOT a bot -- it just has too
    little (or degenerate, e.g. ``$0 pnl / 0% roi``) realized history to
    copy or to show as a meaningful source.  Used by the dashboard and
    the copy pool so the "100% winrate / 0% ROI" junk is hidden without
    branding those wallets as bots (discovery still re-evaluates them).
    """
    if min_closed_trades is None:
        try:
            min_closed_trades = int(getattr(config, "TRADER_MIN_CLOSED_TRADES", 10))
        except (TypeError, ValueError):
            min_closed_trades = 10
    try:
        trade_count = int(row.get("trade_count", 0) or 0)
    except (TypeError, ValueError):
        trade_count = 0
    if trade_count < min_closed_trades:
        return False
    try:
        total_pnl = float(row.get("total_pnl", 0) or 0)
    except (TypeError, ValueError):
        total_pnl = 0.0
    try:
        roi_pct = float(row.get("roi_pct", 0) or 0)
    except (TypeError, ValueError):
        roi_pct = 0.0
    # Degenerate $0-pnl / 0%-roi rows are junk even with a trade_count.
    if total_pnl == 0.0 and roi_pct == 0.0:
        return False
    return True


def get_copyable_traders(*, valid_only: bool = False,
                          quarantine_invalid: bool = False,
                          min_closed_trades=None):
    """Active traders that clear :func:`trader_meets_evidence_bar` and earned something.

    The copy pool draws its sources from here.  Rows that fail are not
    deactivated: discovery evaluates them again, so a trader who later
    builds a real track record returns automatically.  A wallet that lost
    money is never worth a copy, however few better ones are known.
    """
    traders = get_active_traders(
        valid_only=valid_only, quarantine_invalid=quarantine_invalid
    )
    return [t for t in traders if trader_meets_evidence_bar(t, min_closed_trades) and float(t.get("total_pnl") or 0) > 0]


def _trader_metadata_status(meta) -> str:
    """Best-effort extract of the ``status`` field from a trader row's
    metadata column (stored as JSON text)."""
    if not meta:
        return ""
    try:
        parsed = json.loads(meta) if isinstance(meta, str) else meta
    except (TypeError, ValueError):
        return ""
    if isinstance(parsed, dict):
        return str(parsed.get("status", "") or "").strip().lower()
    return ""


def get_known_bot_addresses() -> set:
    """
    Get all addresses previously detected as bots (active=0).
    Used by trader_discovery to skip known bots entirely on subsequent scans,
    persisting across redeploys since the data lives in SQLite.

    Rows deactivated purely for *insufficient evidence*
    (``metadata.status == "low_evidence"``) are NOT bots and are
    deliberately excluded here so discovery keeps re-evaluating them --
    a thin trader who later builds a real track record must be able to
    return to the active/copyable set automatically.
    """
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT address, metadata FROM traders WHERE active = ?",
            (False,),
        ).fetchall()
    bots = set()
    for r in rows:
        try:
            if _trader_metadata_status(r["metadata"]) == "low_evidence":
                continue
        except Exception:
            pass
        bots.add(r["address"])
    return bots


def get_all_traders_including_bots():
    """Get ALL traders (active and inactive) for backup purposes."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM traders ORDER BY total_pnl DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ─── Position Snapshots ───────────────────────────────────────

def save_position_snapshot(trader_address, coin, side, size, entry_price,
                           leverage=1, unrealized_pnl=0, margin_used=0, metadata=None):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO position_snapshots
            (trader_address, timestamp, coin, side, size, entry_price,
             leverage, unrealized_pnl, margin_used, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (trader_address, now, coin, side, size, entry_price,
              leverage, unrealized_pnl, margin_used, json.dumps(metadata or {})))


def get_trader_position_history(trader_address, limit=100):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM position_snapshots
            WHERE trader_address = ?
            ORDER BY timestamp DESC LIMIT ?
        """, (trader_address, limit)).fetchall()
    return [dict(r) for r in rows]


# ─── Strategy CRUD ─────────────────────────────────────────────

def save_strategy(name, description, strategy_type, parameters=None,
                  total_pnl=0, trade_count=0, win_rate=0, sharpe_ratio=0):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        return _insert_and_get_id(conn, """
            INSERT INTO strategies
            (name, description, strategy_type, parameters, discovered_at,
             total_pnl, trade_count, win_rate, sharpe_ratio)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, description, strategy_type, json.dumps(parameters or {}),
              now, total_pnl, trade_count, win_rate, sharpe_ratio))


def save_strategies_batch(strategies_data):
    """Batch insert multiple strategies in a single transaction."""
    now = datetime.now(timezone.utc).isoformat()
    saved_ids = []
    with get_connection() as conn:
        for s in strategies_data:
            saved_ids.append(_insert_and_get_id(conn, """
                INSERT INTO strategies
                (name, description, strategy_type, parameters, discovered_at,
                 total_pnl, trade_count, win_rate, sharpe_ratio)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (s["name"], s["description"], s["strategy_type"],
                  json.dumps(s.get("parameters") or {}),
                  now, s.get("total_pnl", 0), s.get("trade_count", 0),
                  s.get("win_rate", 0), s.get("sharpe_ratio", 0))))
    return saved_ids


def update_strategy_score(strategy_id, score):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            UPDATE strategies SET current_score = ?, last_scored = ? WHERE id = ?
        """, (score, now, strategy_id))


def get_active_strategies(validated_only: bool = True):
    with get_connection(for_read=True) as conn:
        rows = conn.execute(
            "SELECT * FROM strategies WHERE active = ? ORDER BY current_score DESC",
            (True,),
        ).fetchall()
    strategies = [dict(r) for r in rows]
    if not validated_only:
        return strategies

    valid = []
    rejected = []
    for strategy in strategies:
        reason = strategy_quarantine_reason(strategy)
        if reason:
            rejected.append((strategy.get("name"), reason))
            continue
        valid.append(strategy)
    if rejected:
        logger.warning(
            "Filtered %d active strategy row(s) from live selection: %s",
            len(rejected),
            ", ".join(f"{name}:{reason}" for name, reason in rejected[:5]),
        )
    return valid


def get_strategy_runtime_status() -> dict:
    """Return strategy table health without weakening live eligibility checks."""
    if not table_exists("strategies"):
        return {
            "table_exists": False,
            "total": 0,
            "active_raw": 0,
            "active_valid": 0,
            "active_invalid": 0,
            "inactive_valid": 0,
            "inactive_invalid": 0,
            "invalid_reasons": {},
        }

    with get_connection(for_read=True) as conn:
        rows = conn.execute("SELECT * FROM strategies").fetchall()

    status = {
        "table_exists": True,
        "total": 0,
        "active_raw": 0,
        "active_valid": 0,
        "active_invalid": 0,
        "inactive_valid": 0,
        "inactive_invalid": 0,
        "invalid_reasons": {},
    }
    for row in rows:
        strategy = dict(row)
        status["total"] += 1
        is_active = bool(strategy.get("active"))
        reason = strategy_quarantine_reason(strategy)
        if is_active:
            status["active_raw"] += 1
            if reason:
                status["active_invalid"] += 1
            else:
                status["active_valid"] += 1
        elif reason:
            status["inactive_invalid"] += 1
        else:
            status["inactive_valid"] += 1
        if reason:
            reasons = status["invalid_reasons"]
            reasons[reason] = int(reasons.get(reason, 0)) + 1
    return status


def recover_valid_inactive_strategies(limit: int = None) -> list[dict]:
    """Reactivate a small set of valid inactive strategies after quarantine.

    The contamination guard intentionally deactivates seeded/demo/bot-like
    strategy rows.  A separate failure mode showed up in live logs: once every
    active row is quarantined, valid rows that were inactive from a previous
    scoring pass never get rescored, leaving the strategy engine permanently
    empty.  This recovery path only reactivates rows that still pass
    ``strategy_quarantine_reason`` and therefore keeps the live-data guardrail
    intact.
    """
    if not table_exists("strategies"):
        return []
    if limit is None:
        limit = max(1, int(getattr(config, "MIN_ACTIVE_STRATEGIES", 5) or 5))
    limit = max(1, int(limit))

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM strategies
            WHERE active = ?
            ORDER BY current_score DESC, discovered_at DESC
            """,
            (False,),
        ).fetchall()

        recovered: list[dict] = []
        for row in rows:
            strategy = dict(row)
            if strategy_quarantine_reason(strategy):
                continue
            recovered.append(strategy)
            if len(recovered) >= limit:
                break

        if not recovered:
            return []

        now = datetime.now(timezone.utc).isoformat()
        for strategy in recovered:
            conn.execute(
                "UPDATE strategies SET active = ?, last_scored = ? WHERE id = ?",
                (True, now, strategy["id"]),
            )

    logger.warning(
        "Recovered %d valid inactive strategy row(s) for rescoring",
        len(recovered),
    )
    return recovered


def get_strategy(strategy_id):
    with get_connection(for_read=True) as conn:
        row = conn.execute("SELECT * FROM strategies WHERE id = ?", (strategy_id,)).fetchone()
    return dict(row) if row else None


# ─── Strategy Scores ──────────────────────────────────────────

def save_strategy_score(strategy_id, score, pnl_score=0, win_rate_score=0,
                        sharpe_score=0, consistency_score=0, risk_adj_score=0, notes=""):
    now = datetime.now(timezone.utc).isoformat()
    _ensure_postgres_strategy_parent(strategy_id)
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO strategy_scores
            (strategy_id, timestamp, score, pnl_score, win_rate_score,
             sharpe_score, consistency_score, risk_adj_score, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (strategy_id, now, score, pnl_score, win_rate_score,
              sharpe_score, consistency_score, risk_adj_score, notes))


def get_strategy_score_history(strategy_id, limit=30):
    with get_connection(for_read=True) as conn:
        rows = conn.execute("""
            SELECT * FROM strategy_scores
            WHERE strategy_id = ?
            ORDER BY timestamp DESC LIMIT ?
        """, (strategy_id, limit)).fetchall()
    return [dict(r) for r in rows]


# ─── Bot State (generic KV) ───────────────────────────────────

def get_bot_state(key: str, default=None):
    """Read a JSON-serialised value from the bot_state KV table.

    Returns the decoded value, or ``default`` if the key is missing or the
    stored payload cannot be decoded.  Safe to call before start-up
    migrations have run — a missing table is treated as "no value".
    """
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = ?", (str(key),)
            ).fetchone()
    except Exception as exc:
        logger.debug("get_bot_state(%s): read failed: %s", key, exc)
        return default
    if not row:
        return default
    try:
        raw = row["value"] if hasattr(row, "keys") else row[0]
    except (KeyError, IndexError, TypeError):
        return default
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def set_bot_state(key: str, value) -> bool:
    """Upsert a JSON-serialisable value into the bot_state KV table.

    Returns True on success, False on any error (writes are best-effort and
    must never break the hot path of the caller).
    """
    try:
        payload = json.dumps(value)
    except (TypeError, ValueError) as exc:
        logger.warning("set_bot_state(%s): value not JSON-serialisable: %s", key, exc)
        return False
    try:
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO bot_state (key, value) VALUES (?, ?)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
            """, (str(key), payload))
        return True
    except Exception as exc:
        logger.warning("set_bot_state(%s): write failed: %s", key, exc)
        return False


# ─── Paper Trading ─────────────────────────────────────────────

def init_paper_account(balance):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO paper_account (id, balance, total_pnl, total_trades, winning_trades, last_updated)
            VALUES (?, ?, 0, 0, 0, ?)
            ON CONFLICT (id) DO UPDATE SET
                balance = EXCLUDED.balance,
                total_pnl = 0,
                total_trades = 0,
                winning_trades = 0,
                last_updated = EXCLUDED.last_updated
        """, (1, balance, now))


def get_paper_account():
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    return dict(row) if row else None


def update_paper_account(balance, total_pnl, total_trades, winning_trades):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE paper_account
            SET balance = ?, total_pnl = ?, total_trades = ?, winning_trades = ?, last_updated = ?
            WHERE id = 1
        """, (balance, total_pnl, total_trades, winning_trades, now))
        if cursor.rowcount == 0:
            raise LookupError("paper_account singleton row (id=1) does not exist")


def _normalize_trade_side_value(side) -> str:
    raw = side.value if hasattr(side, "value") else side
    return str(raw or "").strip().lower()


def _normalize_coin_value(coin) -> str:
    """For comparing coins only.  Prices exist under the exchange's own spelling, e.g. kPEPE."""
    return str(coin or "").strip().upper()


def _restore_coin_spelling() -> None:
    """Older open paper trades hold these names in capitals.  No price exists under that name, so
    their stop, target and exits could never work."""
    with get_connection() as conn:
        for coin in PER_THOUSAND:
            fixed = conn.execute("UPDATE paper_trades SET coin = ? WHERE coin = ? AND status = 'open'",
                                 (coin, coin.upper())).rowcount
            if fixed > 0:
                logger.warning("%d open paper trade(s) in %s had no working stop or exit because of the coin's "
                               "spelling. Fixed: they are managed again from now on.", fixed, coin)


def _same_side_open_trade_limit() -> int:
    try:
        return max(1, int(getattr(config, "FIREWALL_MAX_SAME_SIDE_POSITIONS_PER_COIN", 2) or 2))
    except (TypeError, ValueError):
        return 2


def _trade_event_now_iso() -> str:
    """Clock-aware UTC timestamp for paper-trade lifecycle events.

    Routes through ``clock_provider`` so a sandboxed historical replay stamps
    ``opened_at`` / ``closed_at`` with *market* time rather than the wall-clock
    instant the row happens to be written.  In production the default
    clock-provider backend returns real ``datetime.now`` so live behaviour is
    byte-for-byte unchanged; the local import + fallback keep this safe even if
    the provider is unavailable at import time.
    """
    try:
        from src.core import clock_provider
        return clock_provider.utc_now().isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def open_paper_trade(strategy_id, coin, side, entry_price, size, leverage=1,
                     stop_loss=None, take_profit=None, metadata=None,
                     idempotency_key: Optional[str] = None):
    """Insert a paper trade row and return the row id.

    H5 (audit): when ``idempotency_key`` is supplied, we first look up
    an existing row by ``client_order_id``.  If one is found (e.g. the
    caller is retrying after a crash/network blip) we return the
    existing id instead of inserting a duplicate.  The unique partial
    index on ``client_order_id`` is the authoritative backstop — a
    concurrent racer that slipped past our SELECT still raises, and we
    translate that into a re-lookup so the caller never sees a phantom
    duplicate.

    New rows must pass the serialized position-admission checks. An existing
    idempotency key is returned before admission, without creating a new row.
    """
    now = _trade_event_now_iso()
    metadata = dict(metadata or {})
    captured = metadata.get("entry_decision")
    captured = dict(captured) if isinstance(captured, dict) else {}
    captured["recorded_at"] = now
    captured["initial_stop"] = stop_loss
    captured["initial_target"] = take_profit
    metadata["entry_decision"] = captured
    from src.learning.strategy_evidence import stamp_paper_entry
    stamp_paper_entry(metadata, strategy_id)
    if config.PAPER_FUNDING_LEDGER_ENABLED and config.PAPER_TRADING_FUNDING_ENABLED:
        from src.trading.paper_funding import MODEL
        metadata["paper_funding_model"] = MODEL
    _ensure_postgres_strategy_parent(strategy_id)

    key = None
    if idempotency_key is not None:
        # Normalize to a non-empty string.  Empty / whitespace-only
        # values are treated as "no key supplied" so callers that build
        # keys from optional metadata can't accidentally collide every
        # row on the empty string.
        key = str(idempotency_key).strip() or None

    with get_connection() as conn:
        # Serialize admission checks with insertion across processes, not just threads.
        if conn.backend == "postgres":
            conn.execute("SELECT pg_advisory_xact_lock(742198351)")
        else:
            conn.execute("BEGIN IMMEDIATE")
        if key is not None:
            existing = conn.execute(
                "SELECT id FROM paper_trades WHERE client_order_id = ?",
                (key,),
            ).fetchone()
            if existing is not None:
                logger.info(
                    "open_paper_trade: idempotent replay for key=%s -> trade_id=%s",
                    key[:40], existing["id"],
                )
                return int(existing["id"])

        from src.trading.equity_risk import ensure_paper_entry_risk
        from src.trading.paper_risk import PaperEntryBlocked
        ensure_paper_entry_risk(conn, coin=coin, side=_normalize_trade_side_value(side), entry=entry_price,
                                size=size, leverage=leverage, stop=stop_loss, metadata=metadata, now=now)
        normalized_coin, stored_coin = _normalize_coin_value(coin), str(coin or "").strip()
        normalized_side = _normalize_trade_side_value(side)
        if not normalized_coin or normalized_side not in {"long", "short"}:
            raise PaperEntryBlocked("invalid_asset_or_side", "Paper entry requires an asset and long/short side")
        opposing = conn.execute("""
            SELECT id FROM paper_trades
            WHERE LOWER(COALESCE(status, '')) = 'open'
              AND UPPER(TRIM(COALESCE(coin, ''))) = ?
              AND LOWER(TRIM(COALESCE(side, ''))) != ? LIMIT 1
        """, (normalized_coin, normalized_side)).fetchone()
        if opposing is not None:
            raise PaperEntryBlocked("opposing_position", f"Opposing position blocked for {normalized_coin} {normalized_side}")
        same_side_limit = _same_side_open_trade_limit()
        same_side_count_row = conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM paper_trades
            WHERE LOWER(COALESCE(status, '')) = 'open'
              AND UPPER(TRIM(COALESCE(coin, ''))) = ?
              AND LOWER(TRIM(COALESCE(side, ''))) = ?
            """,
            (normalized_coin, normalized_side),
        ).fetchone()
        same_side_count = int(
            (same_side_count_row["c"] if hasattr(same_side_count_row, "keys") else same_side_count_row[0])
            or 0
        )
        if same_side_count >= same_side_limit:
            raise PaperEntryBlocked(
                "same_side_limit",
                f"Pyramiding blocked for {normalized_coin} {normalized_side}: "
                f"{same_side_count} open positions already exist (limit={same_side_limit})"
            )

        # Observe the real pre-entry book without changing admission or sizing.
        from src.trading.trade_decision_memory import COPY_CONCENTRATION_STUDY, is_copy_metadata

        if is_copy_metadata(metadata) and normalized_side in {"long", "short"}:
            copy_peers, measured = 0, True
            if same_side_count:
                peers = conn.execute("""
                    SELECT metadata FROM paper_trades
                    WHERE LOWER(COALESCE(status, '')) = 'open'
                      AND UPPER(TRIM(COALESCE(coin, ''))) = ?
                      AND LOWER(TRIM(COALESCE(side, ''))) = ?
                """, (normalized_coin, normalized_side)).fetchall()
                for peer in peers:
                    raw = peer["metadata"]
                    try:
                        fields = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                    except (TypeError, ValueError):
                        measured = False
                        break
                    if not isinstance(fields, dict):
                        measured = False
                        break
                    copy_peers += is_copy_metadata(fields)
            if measured:
                captured["copy_concentration_study"] = {"policy": COPY_CONCENTRATION_STUDY, "peers": copy_peers}

        from src.data.decision_coverage import prepare_entry

        if config.PAPER_WATCH_ENABLED:
            from src.trading.paper_watch import admit
            admit(conn, stored_coin, normalized_side, size, metadata)
        prepare_entry(metadata, symbol=coin, side=normalized_side, price=entry_price)
        try:
            return _insert_and_get_id(conn, """
                INSERT INTO paper_trades
                (strategy_id, opened_at, coin, side, entry_price, size, leverage,
                 stop_loss, take_profit, status, client_order_id, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
            """, (strategy_id, now, stored_coin, normalized_side, entry_price, size, leverage,
                  stop_loss, take_profit, key, json.dumps(metadata or {})))
        except Exception:
            if key is None:
                raise
            # H5: when the unique-partial-index races us, re-lookup and
            # return the winner's id.  ``IntegrityError`` / psycopg
            # ``UniqueViolation`` both surface as generic Exception from
            # the adapter, so we narrow by retrying the select.
            existing = conn.execute(
                "SELECT id FROM paper_trades WHERE client_order_id = ?",
                (key,),
            ).fetchone()
            if existing is not None:
                logger.info(
                    "open_paper_trade: insert race resolved by key=%s -> trade_id=%s",
                    key[:40], existing["id"],
                )
                return int(existing["id"])
            raise


# ─────────────────────────────────────────────────────────────────
# AUDIT M3 — optimistic locking for paper_trade metadata RMW.
#
# Previously ``update_paper_trade_metadata`` did a plain SELECT-merge-UPDATE
# sequence, which loses writes under concurrent callers (e.g. a funding
# accrual thread and a close handler racing on the same trade id).
#
# Fix is two-layered:
#   (1) A per-trade-id process-local lock serializes RMW within a single
#       Python process — covers the common "multiple trading-cycle
#       threads" case without schema changes.
#   (2) A compare-and-swap on the raw metadata column catches races from
#       a second process that talks to the same DB (e.g. a stress-test
#       worker, the dashboard, dualwrite mirror).  The UPDATE only
#       commits when the stored metadata still matches what we SELECT-ed;
#       on miss we re-read, re-merge and retry up to ``max_retries``.
#
# Cross-process safety still depends on the underlying engine honoring
# row-level visibility:
#   - SQLite:   the journal/WAL serializes writers, so a concurrent
#               writer's commit is visible to the next SELECT.
#   - Postgres: JSONB stringifies deterministically for equality against
#               a TEXT parameter because we compare via ``::text``; in
#               dualwrite both backends see the same update path.
# ─────────────────────────────────────────────────────────────────

_PAPER_TRADE_METADATA_LOCKS: Dict[int, threading.Lock] = {}
_PAPER_TRADE_METADATA_LOCKS_GUARD = threading.Lock()


def _get_paper_trade_metadata_lock(trade_id: int) -> threading.Lock:
    """Return the per-trade-id lock used to serialize in-process RMW."""
    with _PAPER_TRADE_METADATA_LOCKS_GUARD:
        lock = _PAPER_TRADE_METADATA_LOCKS.get(trade_id)
        if lock is None:
            lock = threading.Lock()
            _PAPER_TRADE_METADATA_LOCKS[trade_id] = lock
        return lock


def update_paper_trade_metadata(
    trade_id: int, extra: dict, *, max_retries: int = 5
) -> None:
    """Merge ``extra`` keys into a paper trade's metadata JSON blob.

    AUDIT M3 — race-safe version.  The old implementation did a plain
    SELECT-then-UPDATE which lost writes under concurrent callers.  The
    merged value is now committed with compare-and-swap semantics: if
    another writer has changed the metadata between our SELECT and our
    UPDATE, the UPDATE matches zero rows and we re-read/re-merge up to
    ``max_retries`` times before raising :class:`RuntimeError`.

    Additionally a process-local per-trade lock serializes RMW within
    this Python process so concurrent threads do not stampede the CAS.
    """
    lock = _get_paper_trade_metadata_lock(trade_id)
    with lock:
        last_seen: Optional[str] = None
        for attempt in range(max_retries):
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT metadata FROM paper_trades WHERE id = ?", (trade_id,)
                ).fetchone()
                if not row:
                    raise LookupError(f"Paper trade {trade_id} does not exist")

                raw_metadata = row["metadata"]
                # Normalize to a string for the CAS predicate.  ``row``
                # may surface JSONB objects as dict on postgres; cast to
                # the same on-wire form we'll write back.
                if isinstance(raw_metadata, (dict, list)):
                    cas_current = json.dumps(raw_metadata)
                elif raw_metadata is None:
                    cas_current = ""
                else:
                    cas_current = str(raw_metadata)

                try:
                    existing = json.loads(cas_current or "{}")
                except Exception:
                    existing = {}
                existing.update(extra)
                new_metadata_str = json.dumps(existing)

                # CAS predicate works on both sqlite (metadata is TEXT) and
                # postgres (metadata is JSONB).  Keep the Postgres comparison
                # in JSONB space so canonicalization/key order does not break
                # equality and empty strings are never cast as JSON.
                backend = getattr(conn, "backend", "sqlite")
                if backend == "postgres":
                    cas_param = cas_current or "{}"
                    cursor = conn.execute(
                        "UPDATE paper_trades SET metadata = ?::jsonb "
                        "WHERE id = ? AND COALESCE(metadata, '{}'::jsonb) = "
                        "COALESCE(?::jsonb, '{}'::jsonb)",
                        (new_metadata_str, trade_id, cas_param),
                    )
                else:
                    cursor = conn.execute(
                        "UPDATE paper_trades SET metadata = ? "
                        "WHERE id = ? AND COALESCE(metadata, '') = COALESCE(?, '')",
                        (new_metadata_str, trade_id, cas_current),
                    )
                if cursor.rowcount == 1:
                    return
            # CAS failed — another writer raced us.  Short exponential
            # backoff before retrying the read-merge-CAS cycle.
            last_seen = cas_current
            time.sleep(0.001 * (2 ** attempt))
        raise RuntimeError(
            f"update_paper_trade_metadata(trade_id={trade_id}) CAS failed after "
            f"{max_retries} retries; last seen metadata: {last_seen!r}"
        )


def close_paper_trade(trade_id, exit_price, pnl) -> bool:
    """Close a paper trade.  Returns True on success, False if trade_id not found.

    CRIT-FIX CRIT-5: check rowcount — if the UPDATE matches 0 rows the trade was
    already closed or the ID is wrong.  The caller MUST check the return value and
    skip the account PnL credit to prevent phantom double-credit.

    NOTE: Prefer :func:`close_paper_trade_and_credit_account` for the common
    close+credit pattern — it performs both operations in a single transaction,
    eliminating the race window where a crash between close and credit would
    desync the account balance from the trades table.
    """
    now = _trade_event_now_iso()
    with get_connection() as conn:
        cursor = conn.execute("""
            UPDATE paper_trades SET closed_at = ?, exit_price = ?, pnl = ?, status = 'closed'
            WHERE id = ? AND status = 'open'
        """, (now, exit_price, pnl, trade_id))
        if cursor.rowcount == 0:
            logger.error(
                "close_paper_trade: trade_id=%s matched 0 open rows -- "
                "possible double-close or missing record. PnL NOT credited.",
                trade_id,
            )
            return False
    return True


def close_paper_trade_and_credit_account(trade_id, exit_price, pnl, *, metadata_updates=None, event_at=None) -> bool:
    """Atomically close a paper trade AND credit the paper_account balance.

    Runs both UPDATEs inside a single transaction.  If the trade is already
    closed (rowcount == 0 on the first UPDATE) the transaction is rolled back
    and the account is NOT credited — this is the key invariant that prevents
    phantom double-credits on retries.

    Returns True if both updates succeeded, False if the trade was already
    closed / not found (in which case nothing was credited).

    CRIT-FIX C2: replaces the prior two-statement pattern
    ``close_paper_trade() -> update_paper_account()`` which was non-atomic —
    a crash between the two calls could leave the account stale or, on retry
    of the caller, double-credit the PnL.
    """
    now = event_at.isoformat() if event_at is not None else _trade_event_now_iso()
    with get_connection() as conn:
        try:
            cursor = conn.execute("""
                UPDATE paper_trades SET closed_at = ?, exit_price = ?, pnl = ?, status = 'closed'
                WHERE id = ? AND status = 'open'
            """, (now, exit_price, pnl, trade_id))
            if cursor.rowcount == 0:
                try:
                    conn.rollback()
                except Exception:
                    pass
                logger.error(
                    "close_paper_trade_and_credit_account: trade_id=%s matched "
                    "0 open rows -- possible double-close. PnL NOT credited.",
                    trade_id,
                )
                return False

            if metadata_updates is not None:
                row = conn.execute("SELECT metadata FROM paper_trades WHERE id = ?", (trade_id,)).fetchone()
                raw = row["metadata"]
                try:
                    metadata = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                    metadata = dict(metadata) if isinstance(metadata, dict) else {}
                except (TypeError, ValueError):
                    metadata = {}
                metadata.update(metadata_updates)
                metadata["exit_decision"] = {
                    "version": 1,
                    "recorded_at": now,
                    "reason": metadata_updates.get("close_reason"),
                    "trigger": metadata_updates.get("stop_trigger_price"),
                    "observed_price": metadata_updates.get("intended_exit_price"),
                    "price_source": metadata_updates.get("exit_price_source"),
                    "fill_price": exit_price,
                }
                conn.execute("UPDATE paper_trades SET metadata = ? WHERE id = ?", (json.dumps(metadata), trade_id))

            # D10: Use a single relative UPDATE instead of SELECT-then-UPDATE.
            # Even inside a transaction the prior pattern left a read/modify/
            # write sequence that any concurrent writer (dashboard admin
            # console, reconciliation job) could interleave against.  An
            # atomic "balance = balance + ?" form serialises cleanly and also
            # means a failed commit never leaves stale absolute values that
            # were computed from a now-outdated read.
            pnl_delta = float(pnl)
            win_delta = 1 if pnl_delta > 0 else 0
            acct_cursor = conn.execute("""
                UPDATE paper_account
                SET balance = COALESCE(balance, 0) + ?,
                    total_pnl = COALESCE(total_pnl, 0) + ?,
                    total_trades = COALESCE(total_trades, 0) + 1,
                    winning_trades = COALESCE(winning_trades, 0) + ?,
                    last_updated = ?
                WHERE id = 1
            """, (pnl_delta, pnl_delta, win_delta, now))
            if acct_cursor.rowcount == 0:
                try:
                    conn.rollback()
                except Exception:
                    pass
                logger.error(
                    "close_paper_trade_and_credit_account: paper_account UPDATE "
                    "matched 0 rows; rolling back trade_id=%s", trade_id,
                )
                return False
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
    return True


def get_open_paper_trades():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE status = 'open'"
        ).fetchall()
    return [dict(r) for r in rows]


def get_paper_trade_history(limit=100, mode: str = "any"):
    """Return closed paper_trades rows.

    Args:
        limit: max rows to return.
        mode:
          "any"    – all closed rows (default; legacy behaviour)
          "live"   – only rows that were mirrored to live (metadata.live_mirror is true)
          "paper"  – only rows that were paper-only (metadata.live_mirror is false/missing)

    Filtering on metadata is done in Python after the SQL fetch because
    metadata is JSON in both backends and SQLite/Postgres JSON-extract
    syntaxes differ. The LIMIT is applied AFTER the filter so a small
    requested limit returns up to N rows in the chosen mode (rather than
    "fetch the most recent N globally and possibly return zero of the
    requested mode").
    """
    mode = (mode or "any").strip().lower()
    if mode not in {"any", "live", "paper"}:
        mode = "any"

    # If "any", we can take the fast path and apply the LIMIT in SQL.
    if mode == "any":
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM paper_trades WHERE status = 'closed'
                ORDER BY closed_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # For mode-filtered fetches, pull a wider window then filter in Python.
    # 5x the requested limit is enough to cover typical live/paper ratios
    # without scanning the whole history.
    fetch_limit = max(int(limit) * 5, 500)
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM paper_trades WHERE status = 'closed'
            ORDER BY closed_at DESC LIMIT ?
            """,
            (fetch_limit,),
        ).fetchall()

    out: list[dict] = []
    for r in rows:
        d = dict(r)
        meta_raw = d.get("metadata") or "{}"
        if isinstance(meta_raw, str):
            try:
                meta = json.loads(meta_raw)
            except (TypeError, ValueError, json.JSONDecodeError):
                meta = {}
        elif isinstance(meta_raw, dict):
            meta = meta_raw
        else:
            meta = {}
        is_live = bool(meta.get("live_mirror"))
        if mode == "live" and not is_live:
            continue
        if mode == "paper" and is_live:
            continue
        out.append(d)
        if len(out) >= int(limit):
            break
    return out


def _resolve_history_mode_for_runtime() -> str:
    """Pick the right history-mode for adaptive firewall checks based on the
    bot's current execution mode.

    Returns:
      "live"  – when LIVE_TRADING_ENABLED is true (firewall should evaluate
                against live-mirrored history only, since paper-only trades
                were taken under different sizing/risk and the policies
                drawn from them don't transfer to live decisions)
      "paper" – otherwise (paper-only history)
    """
    try:
        return "live" if bool(getattr(config, "LIVE_TRADING_ENABLED", False)) else "paper"
    except Exception:
        return "any"


def reset_paper_trades(initial_balance: float = None):
    """
    Wipe all paper trades and reset the paper account to fresh state.
    Returns summary of what was deleted.
    """
    if initial_balance is None:
        initial_balance = config.PAPER_TRADING_INITIAL_BALANCE

    with get_connection() as conn:
        open_count = conn.execute(
            "SELECT COUNT(*) as c FROM paper_trades WHERE status = 'open'"
        ).fetchone()["c"]
        closed_count = conn.execute(
            "SELECT COUNT(*) as c FROM paper_trades WHERE status = 'closed'"
        ).fetchone()["c"]

        conn.execute("DELETE FROM paper_trades")
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("""
            INSERT INTO paper_account (id, balance, total_pnl, total_trades, winning_trades, last_updated)
            VALUES (?, ?, 0, 0, 0, ?)
            ON CONFLICT (id) DO UPDATE SET
                balance = EXCLUDED.balance,
                total_pnl = 0,
                total_trades = 0,
                winning_trades = 0,
                last_updated = EXCLUDED.last_updated
        """, (1, initial_balance, now))

    logger.info(f"Paper trades reset: cleared {open_count} open + {closed_count} closed trades, "
               f"balance reset to ${initial_balance:,.2f}")
    return {
        "open_deleted": open_count,
        "closed_deleted": closed_count,
        "new_balance": initial_balance,
    }


# ─── Research Logs ─────────────────────────────────────────────

def log_research_cycle(cycle_type, summary, details=None,
                       traders_analyzed=0, strategies_found=0, strategies_updated=0):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO research_logs
            (timestamp, cycle_type, summary, details, traders_analyzed,
             strategies_found, strategies_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (now, cycle_type, summary, json.dumps(details or {}),
              traders_analyzed, strategies_found, strategies_updated))


# ─── Audit Trail (immutable trade journal) ────────────────────

def audit_log(action: str, coin: str = None, side: str = None,
              price: float = None, size: float = None, pnl: float = None,
              source: str = None, details: dict = None):
    """
    Append an immutable audit record. This table is INSERT-ONLY.
    Every trade signal, execution, rejection, and error gets logged here
    for forensic analysis and compliance.

    Actions: signal_generated, signal_approved, signal_rejected,
             trade_opened, trade_closed, stop_loss_hit, take_profit_hit,
             circuit_breaker_triggered, rate_limit_hit, websocket_reconnect,
             golden_wallet_connected, bot_detected, error
    """
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO audit_trail (timestamp, action, coin, side, price, size, pnl, source, details)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (now, action, coin, side, price, size, pnl, source,
              json.dumps(details or {})))


def record_live_reconciliation_snapshot(account_key: str, exceptions: list) -> list:
    """Append changed observations atomically without touching paper P&L."""
    key = f"live_reconciliation:{account_key}"
    payload = json.dumps(exceptions, sort_keys=True)
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO bot_state (key, value) VALUES (?, ?)
            ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
            WHERE bot_state.value IS DISTINCT FROM EXCLUDED.value
            """,
            (key, payload),
        )
        if cursor.rowcount == 0:
            return []
        conn.execute(
            """
            INSERT INTO audit_trail (timestamp, action, source, details)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                "live_reconciliation_snapshot",
                "live_execution",
                json.dumps({"account": account_key, "exceptions": exceptions}),
            ),
        )
    return exceptions


def get_audit_trail(limit: int = 200, action_filter: str = None,
                    coin_filter: str = None) -> list:
    """Query the audit trail with optional filters."""
    with get_connection() as conn:
        query = "SELECT * FROM audit_trail WHERE 1=1"
        params = []
        if action_filter:
            query += " AND action = ?"
            params.append(action_filter)
        if coin_filter:
            query += " AND coin = ?"
            params.append(coin_filter)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


# ─── Backup & Restore (for Railway persistence) ─────────────

def backup_to_json(filepath: str = None):
    """
    Backup critical DB state to a JSON file for Railway persistence.

    Includes golden wallets + wallet_fills so the expensive research
    data survives Railway redeploys without re-scanning.

    Set HL_BOT_BACKUP env var to a Railway volume path (e.g. /data/bot_backup.json)
    so it persists across container restarts.
    """
    if filepath is None:
        # Put backup next to the DB file (same volume / same dir)
        db_dir = os.path.dirname(os.path.abspath(_DB_PATH))
        filepath = os.environ.get("HL_BOT_BACKUP",
                                   os.path.join(db_dir, "bot_backup.json"))

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    try:
        data = {
            "version": 2,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "paper_account": get_paper_account(),
            "traders": get_active_traders()[:200],
            "bot_traders": [t for t in get_all_traders_including_bots() if not t.get("active", 1)],
            "strategies": get_active_strategies()[:500],
            "open_trades": get_open_paper_trades(),
            "closed_trades": get_paper_trade_history(limit=500),
        }

        # Golden wallets + fills (the most expensive data to regenerate)
        try:
            with get_connection() as conn:
                if table_exists("golden_wallets"):
                    include_curves = bool(
                        getattr(config, "HL_BOT_BACKUP_INCLUDE_EQUITY_CURVES", False)
                    )
                    columns = [
                        "address",
                        "bot_score",
                        "total_fills",
                        "raw_pnl",
                        "penalised_pnl",
                        "max_drawdown_pct",
                        "penalised_max_drawdown_pct",
                        "sharpe_ratio",
                        "win_rate",
                        "trades_per_day",
                        "is_golden",
                        "coins_traded",
                        "best_coin",
                        "worst_coin",
                        "evaluated_at",
                        "connected_to_live",
                    ]
                    if include_curves:
                        columns.extend([
                            "raw_equity_curve",
                            "penalised_equity_curve",
                            "equity_timestamps",
                        ])
                    max_wallets = int(
                        getattr(config, "HL_BOT_BACKUP_MAX_GOLDEN_WALLETS", 200) or 0
                    )
                    sql = (
                        "SELECT " + ", ".join(columns) +
                        " FROM golden_wallets ORDER BY penalised_pnl DESC"
                    )
                    params = ()
                    if max_wallets > 0:
                        sql += " LIMIT ?"
                        params = (max_wallets,)
                    rows = conn.execute(sql, params).fetchall()
                    data["golden_wallets"] = [dict(r) for r in rows]

                if table_exists("wallet_fills"):
                    # Only backup fills from golden wallets (not all fills).
                    # Cap newest rows by default: this file is written every
                    # reporting cycle, and unbounded wallet_fills made live
                    # backups hundreds of MB with no execution benefit.
                    max_fills = int(
                        getattr(config, "HL_BOT_BACKUP_MAX_WALLET_FILLS", 5000) or 0
                    )
                    if max_fills > 0:
                        rows = conn.execute("""
                            SELECT * FROM (
                                SELECT wf.* FROM wallet_fills wf
                                JOIN golden_wallets gw ON wf.wallet_address = gw.address
                                WHERE gw.is_golden = 1
                                ORDER BY wf.time_ms DESC
                                LIMIT ?
                            ) recent_fills
                            ORDER BY time_ms
                        """, (max_fills,)).fetchall()
                    else:
                        rows = conn.execute("""
                            SELECT wf.* FROM wallet_fills wf
                            JOIN golden_wallets gw ON wf.wallet_address = gw.address
                            WHERE gw.is_golden = 1
                            ORDER BY wf.time_ms
                        """).fetchall()
                    data["wallet_fills"] = [dict(r) for r in rows]

                if table_exists("calibration_records"):
                    rows = conn.execute(
                        "SELECT * FROM calibration_records ORDER BY timestamp DESC LIMIT 100"
                    ).fetchall()
                    data["calibration_records"] = [dict(r) for r in rows]
        except Exception as e:
            print(f"Warning: could not backup golden/calibration data: {e}")

        # Atomic write: temp file + os.replace so a crash mid-write cannot
        # corrupt the backup file that restore_from_json() reads on fresh
        # deploys.  Truncated bot_backup.json has caused real data loss.
        tmp_path = f"{filepath}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(data, f, separators=(",", ":"), default=str)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass  # fsync not supported on some FS; best-effort only
        os.replace(tmp_path, filepath)

        size_kb = os.path.getsize(filepath) / 1024
        counts = (f"{len(data.get('traders', []))} traders, "
                  f"{len(data.get('bot_traders', []))} bots, "
                  f"{len(data.get('strategies', []))} strategies, "
                  f"{len(data.get('golden_wallets', []))} golden wallets, "
                  f"{len(data.get('wallet_fills', []))} fills")
        print(f"DB backup ({size_kb:.0f} KB): {counts} -> {filepath}")
    except Exception as e:
        print(f"Backup failed: {e}")


def restore_from_json(filepath: str = None):
    """
    Restore DB state from a backup JSON file if DB is empty.

    Includes golden wallets + wallet_fills so the expensive research
    survives Railway redeploys without a full re-scan.
    """
    if filepath is None:
        # Put backup next to the DB file (same volume / same dir)
        db_dir = os.path.dirname(os.path.abspath(_DB_PATH))
        filepath = os.environ.get("HL_BOT_BACKUP",
                                   os.path.join(db_dir, "bot_backup.json"))

    if not os.path.exists(filepath):
        return False

    # Only restore if DB is empty (fresh deploy)
    account = get_paper_account()
    if account:
        return False  # DB already has data

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        print(f"Restoring from backup ({data.get('timestamp', '?')})...")

        # Restore paper account
        if data.get("paper_account"):
            acc = data["paper_account"]
            init_paper_account(acc.get("balance", 10000))
            update_paper_account(
                acc.get("balance", 10000),
                acc.get("total_pnl", 0),
                acc.get("total_trades", 0),
                acc.get("winning_trades", 0),
            )

        # Restore active traders
        for t in data.get("traders", []):
            upsert_trader(
                t["address"],
                total_pnl=t.get("total_pnl", 0),
                roi_pct=t.get("roi_pct", 0),
                account_value=t.get("account_value", 0),
                win_rate=t.get("win_rate", 0),
                trade_count=t.get("trade_count", 0),
            )

        # Restore bot traders (so they stay skipped across redeploys)
        for t in data.get("bot_traders", []):
            meta = t.get("metadata", "{}")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            upsert_trader(
                t["address"],
                total_pnl=t.get("total_pnl", 0),
                roi_pct=t.get("roi_pct", 0),
                account_value=t.get("account_value", 0),
                win_rate=t.get("win_rate", 0),
                trade_count=t.get("trade_count", 0),
                metadata=meta,
                is_active=False,
            )

        # Restore strategies
        for s in data.get("strategies", []):
            save_strategy(
                s.get("name", "restored"),
                s.get("description", ""),
                s.get("strategy_type", "unknown"),
                parameters=json.loads(s["parameters"]) if isinstance(s.get("parameters"), str) else s.get("parameters"),
                total_pnl=s.get("total_pnl", 0),
                trade_count=s.get("trade_count", 0),
                win_rate=s.get("win_rate", 0),
                sharpe_ratio=s.get("sharpe_ratio", 0),
            )

        # Restore golden wallets (v2 backup)
        golden_count = 0
        golden_failures = 0
        fills_count = 0
        if data.get("golden_wallets"):
            try:
                from src.discovery.golden_wallet import init_golden_tables
                init_golden_tables()

                _ignore_sql = (
                    "INSERT INTO golden_wallets "
                    "(address, penalised_pnl, raw_pnl, sharpe_ratio, "
                    "max_drawdown_pct, penalised_max_drawdown_pct, "
                    "win_rate, trades_per_day, is_golden, coins_traded, "
                    "best_coin, evaluated_at, connected_to_live) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (address) DO NOTHING"
                )
                with get_connection() as conn:
                    for gw in data["golden_wallets"]:
                        try:
                            conn.execute(_ignore_sql, (
                                gw["address"],
                                gw.get("penalised_pnl", 0),
                                gw.get("raw_pnl", 0),
                                gw.get("sharpe_ratio", 0),
                                gw.get("max_drawdown_pct", 0),
                                gw.get("penalised_max_drawdown_pct", 0),
                                gw.get("win_rate", 0),
                                gw.get("trades_per_day", 0),
                                gw.get("is_golden", 0),
                                gw.get("coins_traded", ""),
                                gw.get("best_coin", ""),
                                gw.get("evaluated_at", datetime.now(timezone.utc).isoformat()),
                                gw.get("connected_to_live", 0),
                            ))
                            golden_count += 1
                        except Exception as e:
                            golden_failures += 1
                            if golden_failures <= 3:
                                logger.warning(
                                    "Restore golden_wallets row failed for %s: %s",
                                    gw.get("address", "?"),
                                    e,
                                )
            except Exception as e:
                print(f"Warning: could not restore golden wallets: {e}")

        # Restore wallet fills (v2 backup)
        # Schema: wallet_address, coin, side, original_price, penalised_price,
        #         size, time_ms, delayed_time_ms, closed_pnl, penalised_pnl,
        #         fee, is_liquidation, direction
        fills_failures = 0
        if data.get("wallet_fills"):
            try:
                with get_connection() as conn:
                    for fill in data["wallet_fills"]:
                        try:
                            direction = fill.get("direction", "")
                            side = _normalize_wallet_fill_side(fill.get("side", ""), direction)
                            if side not in {"buy", "sell"}:
                                fills_failures += 1
                                if fills_failures <= 3:
                                    logger.warning(
                                        "Restore wallet_fills row skipped for %s %s: invalid side=%r direction=%r",
                                        fill.get("wallet_address", "?"),
                                        fill.get("coin", "?"),
                                        fill.get("side", ""),
                                        direction,
                                    )
                                continue
                            conn.execute("""
                                INSERT INTO wallet_fills
                                (wallet_address, coin, side, original_price,
                                 penalised_price, size, time_ms, delayed_time_ms,
                                 closed_pnl, penalised_pnl, fee, is_liquidation,
                                 direction)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                ON CONFLICT DO NOTHING
                            """, (
                                fill["wallet_address"],
                                fill.get("coin", ""),
                                side,
                                fill.get("original_price", 0),
                                fill.get("penalised_price", 0),
                                fill.get("size", 0),
                                fill.get("time_ms", 0),
                                fill.get("delayed_time_ms", 0),
                                fill.get("closed_pnl", 0),
                                fill.get("penalised_pnl", 0),
                                fill.get("fee", 0),
                                fill.get("is_liquidation", 0),
                                direction,
                            ))
                            fills_count += 1
                        except Exception as e:
                            fills_failures += 1
                            if fills_failures <= 3:
                                logger.warning(
                                    "Restore wallet_fills row failed for %s %s: %s",
                                    fill.get("wallet_address", "?"),
                                    fill.get("coin", "?"),
                                    e,
                                )
            except Exception as e:
                print(f"Warning: could not restore wallet fills: {e}")

        if golden_failures:
            logger.warning("Restore golden_wallets: %d rows failed", golden_failures)
        if fills_failures:
            logger.warning("Restore wallet_fills: %d rows failed", fills_failures)

        print(f"Restored DB from backup: {len(data.get('traders', []))} traders, "
              f"{len(data.get('bot_traders', []))} bots, "
              f"{len(data.get('strategies', []))} strategies, "
              f"{golden_count} golden wallets, {fills_count} fills")
        return True
    except Exception as e:
        print(f"Restore failed: {e}")
        return False


# ─── Backend-aware helpers for modules migrating off raw sqlite3 ──

def get_backend_name() -> str:
    """Return the active backend name: 'sqlite', 'dualwrite', or 'postgres'."""
    return config.DB_BACKEND


def get_dualwrite_stats() -> dict:
    """Return dual-write health counters.

    Returns a dict with keys:
      - ``pg_writes_ok``      — successful Postgres mirror writes
      - ``pg_writes_failed``  — failed Postgres mirror writes
      - ``pg_last_error``     — last error message (truncated)
      - ``pg_last_error_ts``  — timestamp of last error
      - ``recent_failures_5m`` — failures observed in the last 5 minutes

    Returns an empty dict if dual-write is not active.
    """
    if config.DB_BACKEND != "dualwrite":
        return {}
    from src.data.db.connection import dualwrite_stats
    return dualwrite_stats.snapshot()


def dualwrite_is_healthy(
    *, window_s: float = 300.0, max_failures: int = 5,
) -> bool:
    """Return True when the dualwrite Postgres mirror is keeping up.

    H4 (audit): readiness checks must surface sustained Postgres mirror
    failures to the live trader so scaling decisions don't ride on a
    silently-broken audit ledger.  This wrapper is backend-aware: for
    any backend other than ``dualwrite`` it short-circuits to True, so
    SQLite-only and pure-Postgres deployments are unaffected.

    Arguments match :func:`src.data.db.connection.dualwrite_is_healthy`.
    """
    if config.DB_BACKEND != "dualwrite":
        return True
    from src.data.db.connection import dualwrite_is_healthy as _dw_healthy
    return _dw_healthy(window_s=window_s, max_failures=max_failures)


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {get_db_path()}")
