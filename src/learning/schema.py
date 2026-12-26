"""The SQLite tables for stored market data and for the journal of decisions.

Postgres gets the same tables from the SQL files in ``migrations``.
"""

from __future__ import annotations

SQLITE_CONTINUOUS_LEARNING_DDL = """
CREATE TABLE IF NOT EXISTS source_inventory (
    source_name TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    required INTEGER NOT NULL DEFAULT 0,
    supports_live INTEGER NOT NULL DEFAULT 1,
    supports_historical INTEGER NOT NULL DEFAULT 0,
    point_in_time_safe INTEGER NOT NULL DEFAULT 0,
    min_history_days INTEGER NOT NULL DEFAULT 0,
    expected_freshness_seconds INTEGER NOT NULL DEFAULT 0,
    owner TEXT NOT NULL DEFAULT 'bot',
    notes TEXT NOT NULL DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS data_source_health_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at TEXT NOT NULL,
    source_name TEXT NOT NULL,
    status TEXT NOT NULL,
    freshness_seconds REAL,
    reason TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_source_health_recent
    ON data_source_health_history (source_name, observed_at DESC);

CREATE TABLE IF NOT EXISTS polymarket_price_points (
    token_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    price REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'polymarket',
    metadata TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (token_id, timestamp_ms, source)
);
CREATE INDEX IF NOT EXISTS idx_polymarket_price_points_recent
    ON polymarket_price_points (token_id, timestamp_ms DESC);
-- Old prices are deleted by their time alone, which the index above does not help.
CREATE INDEX IF NOT EXISTS idx_polymarket_price_points_ts
    ON polymarket_price_points (timestamp_ms);

CREATE TABLE IF NOT EXISTS funding_history (
    source TEXT NOT NULL,
    coin TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    funding_rate REAL NOT NULL,
    annualized REAL,
    metadata TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, coin, timestamp_ms)
);
CREATE INDEX IF NOT EXISTS idx_funding_history_lookup
    ON funding_history (coin, timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS open_interest_history (
    source TEXT NOT NULL,
    coin TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    open_interest REAL NOT NULL,
    notional_usd REAL,
    metadata TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, coin, timestamp_ms)
);
CREATE INDEX IF NOT EXISTS idx_open_interest_history_lookup
    ON open_interest_history (coin, timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS options_summary_history (
    source TEXT NOT NULL,
    coin TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    iv_rank REAL,
    iv_percentile REAL,
    skew REAL,
    call_put_ratio REAL,
    net_premium_usd REAL,
    flow_direction TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, coin, timestamp_ms)
);
CREATE INDEX IF NOT EXISTS idx_options_summary_history_lookup
    ON options_summary_history (coin, timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS decision_snapshots (
    decision_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    signal_timestamp TEXT,
    policy_id TEXT,
    model_version TEXT,
    coin TEXT,
    side TEXT,
    source TEXT,
    source_key TEXT,
    strategy_type TEXT,
    strategy_id TEXT,
    signal_id TEXT,
    raw_confidence REAL,
    calibrated_confidence REAL,
    firewall_decision TEXT,
    final_status TEXT NOT NULL DEFAULT 'candidate',
    rejection_reason TEXT,
    entry_price REAL,
    proposed_size_usd REAL,
    proposed_position_pct REAL,
    proposed_leverage REAL,
    proposed_sl_roe REAL,
    proposed_tp_roe REAL,
    proposed_sl_price REAL,
    proposed_tp_price REAL,
    paper_trade_id INTEGER,
    live_order_id TEXT,
    features TEXT NOT NULL DEFAULT '{}',
    source_health TEXT NOT NULL DEFAULT '{}',
    regime TEXT NOT NULL DEFAULT '{}',
    raw_signal TEXT NOT NULL DEFAULT '{}',
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_decision_snapshots_recent
    ON decision_snapshots (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_decision_snapshots_status
    ON decision_snapshots (final_status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_decision_snapshots_trade
    ON decision_snapshots (paper_trade_id);

CREATE TABLE IF NOT EXISTS decision_stage_events (
    event_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    confidence REAL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_decision_stage_events_decision
    ON decision_stage_events (decision_id, created_at);
CREATE INDEX IF NOT EXISTS idx_decision_stage_events_stage
    ON decision_stage_events (stage, status, created_at DESC);

CREATE TABLE IF NOT EXISTS decision_outcomes (
    decision_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    coin TEXT,
    side TEXT,
    source TEXT,
    source_key TEXT,
    strategy_type TEXT,
    final_status TEXT,
    action_taken INTEGER NOT NULL DEFAULT 0,
    paper_trade_id INTEGER,
    label_win INTEGER,
    outcome_pnl REAL,
    outcome_return_pct REAL,
    exit_reason TEXT,
    hold_minutes REAL,
    max_favorable_r REAL,
    max_adverse_r REAL,
    forward_return_15m REAL,
    forward_return_1h REAL,
    forward_return_4h REAL,
    forward_return_24h REAL,
    would_have_won INTEGER,
    side_correct INTEGER,
    missed_profit_usd REAL,
    features TEXT NOT NULL DEFAULT '{}',
    decision_metadata TEXT NOT NULL DEFAULT '{}',
    outcome_metadata TEXT NOT NULL DEFAULT '{}',
    explanation TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_source
    ON decision_outcomes (source, source_key, strategy_type);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_status
    ON decision_outcomes (final_status, action_taken);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_created
    ON decision_outcomes (created_at DESC);
"""


def ensure_sqlite_schema(conn) -> None:
    """Create continuous-learning tables on a SQLite connection."""
    conn.executescript(SQLITE_CONTINUOUS_LEARNING_DDL)
