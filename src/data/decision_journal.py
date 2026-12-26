"""Decision snapshot journal.

This records the full signal context at the point decisions are made so future
training/backtests can learn from accepted, rejected, and executed candidates.
All functions are best-effort: logging data must never block trading.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import config
from src.core.coin_names import exchange_coin
from src.data import refusals
from src.learning.policy_registry import CHAMPION_POLICY_ID

logger = logging.getLogger(__name__)
_SCHEMA_LOCK = threading.Lock()
_SCHEMA_READY = False
_SCHEMA_WARNED = False
_WRITE_FAILURE_LOCK = threading.Lock()
_WRITE_FAILURES: Counter[str] = Counter()
_WRITE_FAILURE_LAST_LOG: dict[str, float] = {}
_WRITE_FAILURE_LOG_INTERVAL_S = 60.0


def _record_write_failure(area: str, exc: Exception) -> None:
    now = time.time()
    with _WRITE_FAILURE_LOCK:
        _WRITE_FAILURES[str(area)] += 1
        count = int(_WRITE_FAILURES[str(area)])
        last_log = float(_WRITE_FAILURE_LAST_LOG.get(str(area), 0.0) or 0.0)
        should_log = now - last_log >= _WRITE_FAILURE_LOG_INTERVAL_S
        if should_log:
            _WRITE_FAILURE_LAST_LOG[str(area)] = now
    if should_log:
        logger.warning(
            "Decision journal %s failed (%d total): %s: %s",
            area,
            count,
            type(exc).__name__,
            exc,
        )


def get_write_failure_stats() -> Dict[str, Any]:
    with _WRITE_FAILURE_LOCK:
        by_area = dict(_WRITE_FAILURES)
        last_log = dict(_WRITE_FAILURE_LAST_LOG)
    return {
        "total": int(sum(by_area.values())),
        "by_area": by_area,
        "last_log_ts": last_log,
    }


POSTGRES_DECISION_SNAPSHOT_DDL = """
CREATE TABLE IF NOT EXISTS decision_snapshots (
    decision_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    signal_timestamp TIMESTAMPTZ,
    policy_id TEXT,
    model_version TEXT,
    coin TEXT,
    side TEXT,
    source TEXT,
    source_key TEXT,
    strategy_type TEXT,
    strategy_id TEXT,
    signal_id TEXT,
    raw_confidence DOUBLE PRECISION,
    calibrated_confidence DOUBLE PRECISION,
    firewall_decision TEXT,
    final_status TEXT NOT NULL DEFAULT 'candidate',
    rejection_reason TEXT,
    entry_price DOUBLE PRECISION,
    proposed_size_usd DOUBLE PRECISION,
    proposed_position_pct DOUBLE PRECISION,
    proposed_leverage DOUBLE PRECISION,
    proposed_sl_roe DOUBLE PRECISION,
    proposed_tp_roe DOUBLE PRECISION,
    proposed_sl_price DOUBLE PRECISION,
    proposed_tp_price DOUBLE PRECISION,
    paper_trade_id BIGINT,
    live_order_id TEXT,
    features JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_health JSONB NOT NULL DEFAULT '{}'::jsonb,
    regime JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_signal JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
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
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    confidence DOUBLE PRECISION,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_decision_stage_events_decision
    ON decision_stage_events (decision_id, created_at);
CREATE INDEX IF NOT EXISTS idx_decision_stage_events_stage
    ON decision_stage_events (stage, status, created_at DESC);

CREATE TABLE IF NOT EXISTS decision_outcomes (
    decision_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    coin TEXT,
    side TEXT,
    source TEXT,
    source_key TEXT,
    strategy_type TEXT,
    final_status TEXT,
    action_taken BOOLEAN NOT NULL DEFAULT FALSE,
    paper_trade_id BIGINT,
    label_win INTEGER,
    outcome_pnl DOUBLE PRECISION,
    outcome_return_pct DOUBLE PRECISION,
    exit_reason TEXT,
    hold_minutes DOUBLE PRECISION,
    max_favorable_r DOUBLE PRECISION,
    max_adverse_r DOUBLE PRECISION,
    forward_return_15m DOUBLE PRECISION,
    forward_return_1h DOUBLE PRECISION,
    forward_return_4h DOUBLE PRECISION,
    forward_return_24h DOUBLE PRECISION,
    would_have_won INTEGER,
    side_correct INTEGER,
    missed_profit_usd DOUBLE PRECISION,
    features JSONB NOT NULL DEFAULT '{}'::jsonb,
    decision_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    outcome_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    explanation TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_source
    ON decision_outcomes (source, source_key, strategy_type);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_status
    ON decision_outcomes (final_status, action_taken);
CREATE INDEX IF NOT EXISTS idx_decision_outcomes_created
    ON decision_outcomes (created_at DESC);
"""


def _enabled() -> bool:
    return str(os.environ.get("DECISION_JOURNAL_ENABLED", "true")).strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def ensure_schema_ready(force: bool = False) -> bool:
    """Ensure the journal table exists on the active mirror before writing.

    Live log 2026-04-21 showed the dual-write safety gate tripping because
    Postgres was missing ``decision_snapshots`` while SQLite already had it.
    This best-effort bootstrap prevents an observability table from poisoning
    the dual-write health window.
    """
    global _SCHEMA_READY
    if _SCHEMA_READY and not force:
        return True
    with _SCHEMA_LOCK:
        if _SCHEMA_READY and not force:
            return True
        try:
            from src.data import database as db
            from src.learning.schema import ensure_sqlite_schema

            if config.DB_BACKEND in ("sqlite", "dualwrite"):
                try:
                    with db.get_connection() as conn:
                        ensure_sqlite_schema(conn)
                except Exception as exc:
                    _record_write_failure("sqlite_schema_ensure", exc)

            if config.DB_BACKEND in ("postgres", "dualwrite"):
                from src.data.db.postgres import get_connection, return_connection

                pg_conn = get_connection()
                try:
                    cur = pg_conn.cursor()
                    for stmt in [s.strip() for s in POSTGRES_DECISION_SNAPSHOT_DDL.split(";") if s.strip()]:
                        cur.execute(stmt)
                    pg_conn.commit()
                except Exception:
                    try:
                        pg_conn.rollback()
                    except Exception:
                        pass
                    raise
                finally:
                    return_connection(pg_conn)
            _SCHEMA_READY = True
            return True
        except Exception as exc:
            _record_write_failure("schema_ensure", exc)
            return False


def _schema_or_skip() -> bool:
    """Return True when journal writes are safe; warn once when disabled."""
    global _SCHEMA_WARNED
    if ensure_schema_ready():
        return True
    if not _SCHEMA_WARNED:
        logger.warning(
            "Decision journal writes disabled because schema bootstrap failed; "
            "trading continues without optional decision snapshots."
        )
        _SCHEMA_WARNED = True
    return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value or {}, sort_keys=True, separators=(",", ":"), default=str)


def _loads(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    try:
        loaded = json.loads(value or "{}")
        return dict(loaded) if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _enum_value(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value or "")


def _float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def resolve_decision_id(signal: Any) -> str:
    """Return the stable decision id for a TradeSignal-like object."""
    context = getattr(signal, "context", None)
    if isinstance(context, dict):
        decision_id = str(context.get("decision_id") or "").strip()
        if decision_id:
            return decision_id
    return str(getattr(signal, "signal_id", "") or "").strip()


def _derive_source_key_from_signal(signal: Any, raw: Dict[str, Any]) -> Optional[str]:
    """Best-effort fallback for the ``source_key`` column.

    Mirrors ``DecisionFirewall._source_key`` so journal rows agree with
    firewall calibration buckets even when the upstream signal dict
    didn't carry an explicit ``source_key`` field. Previously this
    column was silently left NULL, breaking every per-bucket query.
    """
    source = _enum_value(getattr(signal, "source", None))
    if not source:
        source = raw.get("source", "")
    key = str(source or "").strip().lower()
    if not key:
        return None
    if key == "copy_trade":
        trader = str(
            getattr(signal, "trader_address", raw.get("trader_address", "")) or ""
        ).strip().lower()
        if trader:
            return f"{key}:{trader}"
        return key
    strategy_type = str(
        getattr(signal, "strategy_type", raw.get("strategy_type", "")) or ""
    ).strip().lower()
    if strategy_type:
        return f"{key}:{strategy_type}"
    return key


def _raw_signal(signal: Any, raw_signal: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(raw_signal, dict):
        return dict(raw_signal)
    if hasattr(signal, "to_dict"):
        try:
            value = signal.to_dict()
            return dict(value) if isinstance(value, dict) else {}
        except Exception:
            pass
    return {
        "coin": getattr(signal, "coin", None),
        "side": _enum_value(getattr(signal, "side", "")),
        "confidence": getattr(signal, "confidence", None),
        "source": _enum_value(getattr(signal, "source", "")),
        "strategy_type": getattr(signal, "strategy_type", ""),
        "signal_id": getattr(signal, "signal_id", ""),
    }


def _proposed_size_usd(signal: Any, account_balance: Optional[float]) -> Optional[float]:
    entry = _float(getattr(signal, "entry_price", None), None)
    size = _float(getattr(signal, "size", None), None)
    if entry and entry > 0 and size and size > 0:
        return abs(entry * size)
    position_pct = _float(getattr(signal, "position_pct", None), None)
    if account_balance and position_pct:
        return abs(float(account_balance) * position_pct)
    return None


def _risk_snapshot(signal: Any) -> Dict[str, Optional[float]]:
    risk = getattr(signal, "risk", None)
    entry = _float(getattr(signal, "entry_price", None), None)
    leverage = _float(getattr(signal, "leverage", None), 1.0) or 1.0
    side = _enum_value(getattr(signal, "side", ""))
    snapshot: Dict[str, Optional[float]] = {
        "sl_roe": None,
        "tp_roe": None,
        "sl_price": None,
        "tp_price": None,
    }
    if not risk:
        return snapshot
    try:
        if hasattr(risk, "resolve_roe_stop_loss_pct"):
            snapshot["sl_roe"] = float(risk.resolve_roe_stop_loss_pct(leverage))
        else:
            snapshot["sl_roe"] = _float(getattr(risk, "stop_loss_pct", None), None)
        if hasattr(risk, "resolve_roe_take_profit_pct"):
            snapshot["tp_roe"] = float(risk.resolve_roe_take_profit_pct(leverage))
        else:
            snapshot["tp_roe"] = _float(getattr(risk, "take_profit_pct", None), None)
        if entry and entry > 0 and hasattr(risk, "resolve_trigger_prices"):
            sl_price, tp_price = risk.resolve_trigger_prices(entry, side, leverage)
            snapshot["sl_price"] = float(sl_price)
            snapshot["tp_price"] = float(tp_price)
    except Exception:
        logger.debug("Could not derive risk snapshot", exc_info=True)
    return snapshot


def _decision_reason_metadata(
    signal: Any,
    raw: Dict[str, Any],
    context: Dict[str, Any],
    regime_data: Optional[Dict[str, Any]],
    source_health: Optional[Dict[str, Any]],
    *,
    firewall_decision: Optional[str],
    final_status: str,
    rejection_reason: Optional[str],
) -> Dict[str, Any]:
    """Compact "why did we enter/pass/reject?" payload for later replay."""
    coin = exchange_coin(getattr(signal, "coin", raw.get("coin", "")))
    regime_payload = regime_data if isinstance(regime_data, dict) else context.get("regime_data")
    regime_payload = regime_payload if isinstance(regime_payload, dict) else {}
    per_coin = regime_payload.get("per_coin", {}) if isinstance(regime_payload.get("per_coin"), dict) else {}
    coin_regime = per_coin.get(coin, {}) if coin else {}
    attribution = context.get("decision_attribution", {})
    if not isinstance(attribution, dict):
        attribution = {}

    return {
        "why_entered": {
            "coin": coin,
            "side": _enum_value(getattr(signal, "side", raw.get("side", ""))),
            "source": _enum_value(getattr(signal, "source", raw.get("source", ""))),
            "source_key": (
                raw.get("source_key")
                or context.get("source_key")
                or _derive_source_key_from_signal(signal, raw)
            ),
            "strategy_type": getattr(signal, "strategy_type", raw.get("strategy_type", "")),
            "strategy_id": str(getattr(signal, "strategy_id", raw.get("strategy_id", "")) or ""),
            "signal_reason": getattr(signal, "reason", raw.get("reason", "")),
            "firewall_decision": firewall_decision,
            "final_status": final_status,
            "rejection_reason": rejection_reason,
            "decision_attribution": attribution,
        },
        "market_read": {
            "overall_regime": regime_payload.get("overall_regime"),
            "overall_confidence": regime_payload.get("overall_confidence"),
            "coin_regime": coin_regime,
            "regime_override": regime_payload.get("regime_override"),
            "market_side_alignment": context.get("market_side_alignment"),
            "source_health": source_health or context.get("source_health") or {},
        },
        "risk_and_sizing": {
            "position_pct": _float(getattr(signal, "position_pct", None), None),
            "size": _float(getattr(signal, "size", None), None),
            "leverage": _float(getattr(signal, "leverage", None), None),
            "entry_price": _float(getattr(signal, "entry_price", raw.get("price")), None),
            "risk_policy": context.get("risk_policy") or raw.get("risk_policy") or {},
        },
        # EV math from the firewall's expected-value gate, when present.
        # Lets the why-enter dashboard show the post-cost edge calc that
        # actually drove the accept/reject without re-deriving it.
        "ev_breakdown": context.get("ev_breakdown") or raw.get("ev_breakdown") or {},
    }


def record_decision_snapshot(
    signal: Any,
    *,
    raw_signal: Optional[Dict[str, Any]] = None,
    regime_data: Optional[Dict[str, Any]] = None,
    source_health: Optional[Dict[str, Any]] = None,
    account_balance: Optional[float] = None,
    final_status: str = "candidate",
    firewall_decision: Optional[str] = "pending",
    rejection_reason: Optional[str] = None,
    policy_id: str = CHAMPION_POLICY_ID,
    model_version: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Insert/update a decision snapshot for a TradeSignal-like object."""
    if not _enabled():
        return None
    if not _schema_or_skip():
        return None
    try:
        from src.data import database as db

        decision_id = resolve_decision_id(signal)
        if not decision_id:
            return None
        now = _now()
        raw = _raw_signal(signal, raw_signal)
        context = getattr(signal, "context", None)
        context = context if isinstance(context, dict) else {}
        features = raw.get("features") or context.get("features") or {}
        risk = _risk_snapshot(signal)
        enriched_metadata = dict(metadata or {})
        enriched_metadata.update(
            _decision_reason_metadata(
                signal,
                raw,
                context,
                regime_data,
                source_health,
                firewall_decision=firewall_decision,
                final_status=final_status,
                rejection_reason=rejection_reason,
            )
        )
        columns = [
            "decision_id",
            "created_at",
            "updated_at",
            "signal_timestamp",
            "policy_id",
            "model_version",
            "coin",
            "side",
            "source",
            "source_key",
            "strategy_type",
            "strategy_id",
            "signal_id",
            "raw_confidence",
            "calibrated_confidence",
            "firewall_decision",
            "final_status",
            "rejection_reason",
            "entry_price",
            "proposed_size_usd",
            "proposed_position_pct",
            "proposed_leverage",
            "proposed_sl_roe",
            "proposed_tp_roe",
            "proposed_sl_price",
            "proposed_tp_price",
            "paper_trade_id",
            "live_order_id",
            "features",
            "source_health",
            "regime",
            "raw_signal",
            "metadata",
        ]
        values = {
            "decision_id": decision_id,
            "created_at": now,
            "updated_at": now,
            "signal_timestamp": getattr(signal, "timestamp", now),
            "policy_id": policy_id,
            "model_version": model_version,
            "coin": getattr(signal, "coin", None),
            "side": _enum_value(getattr(signal, "side", "")),
            "source": _enum_value(getattr(signal, "source", raw.get("source", ""))),
            "source_key": (
                raw.get("source_key")
                or context.get("source_key")
                or _derive_source_key_from_signal(signal, raw)
            ),
            "strategy_type": getattr(signal, "strategy_type", raw.get("strategy_type", "")),
            "strategy_id": str(getattr(signal, "strategy_id", raw.get("strategy_id", "")) or ""),
            "signal_id": str(raw.get("signal_id") or getattr(signal, "signal_id", "") or ""),
            "raw_confidence": _float(raw.get("raw_confidence", raw.get("confidence", None)), None),
            "calibrated_confidence": _float(getattr(signal, "confidence", raw.get("confidence", None)), None),
            "firewall_decision": firewall_decision,
            "final_status": final_status,
            "rejection_reason": rejection_reason,
            "entry_price": _float(getattr(signal, "entry_price", raw.get("price", None)), None),
            "proposed_size_usd": _proposed_size_usd(signal, account_balance),
            "proposed_position_pct": _float(getattr(signal, "position_pct", None), None),
            "proposed_leverage": _float(getattr(signal, "leverage", None), None),
            "proposed_sl_roe": risk["sl_roe"],
            "proposed_tp_roe": risk["tp_roe"],
            "proposed_sl_price": risk["sl_price"],
            "proposed_tp_price": risk["tp_price"],
            "paper_trade_id": None,
            "live_order_id": None,
            "features": _json(features),
            "source_health": _json(source_health or context.get("source_health") or {}),
            "regime": _json(regime_data or context.get("regime_data") or {}),
            "raw_signal": _json(raw),
            "metadata": _json(enriched_metadata),
        }
        placeholders = ", ".join(["?"] * len(columns))
        # Keep what was observed at the first decision separate from later outcomes.
        observed = {"decision_id", "created_at", "signal_timestamp", "raw_confidence",
                    "features", "raw_signal", "source_health", "regime", "entry_price"}
        update_columns = [c for c in columns if c not in observed]
        update_parts = []
        for column in update_columns:
            if column in {"paper_trade_id", "live_order_id"}:
                update_parts.append(
                    f"{column} = COALESCE(EXCLUDED.{column}, decision_snapshots.{column})"
                )
            else:
                update_parts.append(f"{column} = EXCLUDED.{column}")
        update_sql = ", ".join(update_parts)
        with db.get_connection() as conn:
            conn.execute(
                f"""
                INSERT INTO decision_snapshots ({", ".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(decision_id) DO UPDATE SET {update_sql}
                WHERE decision_snapshots.paper_trade_id IS NULL
                  AND decision_snapshots.live_order_id IS NULL
                """,
                tuple(values[c] for c in columns),
            )
        return decision_id
    except Exception as exc:
        _record_write_failure("snapshot_write", exc)
        return None


def update_calibrated_confidence(decision_id: str, value: float) -> bool:
    """Refresh the ``calibrated_confidence`` column on an existing snapshot.

    The snapshot is recorded at signal-generation time, before the
    calibration tracker has had a chance to adjust confidence. Without
    this update, every snapshot row carries the *raw* score in both
    the ``raw_confidence`` and ``calibrated_confidence`` columns --
    masking what the calibrator actually did. Called after the
    calibration adjustment runs in paper_trader.
    """
    if not _enabled() or not decision_id:
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        with db.get_connection() as conn:
            conn.execute(
                """
                UPDATE decision_snapshots
                SET updated_at = ?, calibrated_confidence = ?
                WHERE decision_id = ?
                  AND paper_trade_id IS NULL AND live_order_id IS NULL
                """,
                (_now(), float(value), decision_id),
            )
        return True
    except Exception as exc:
        _record_write_failure("calibrated_confidence_update", exc)
        return False


def update_decision_ev_breakdown(decision_id: str, ev_breakdown: Dict[str, Any]) -> bool:
    """Merge the firewall's EV math into the snapshot metadata.

    The snapshot is recorded at signal-generation time, before the
    firewall's EV gate runs. Without this, the why-enter dashboard
    can't show the post-cost edge calculation that actually drove the
    accept/reject. Called from paper_trader after the firewall prescreen.
    """
    if not _enabled() or not decision_id or not isinstance(ev_breakdown, dict):
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        with db.get_connection() as conn:
            row = conn.execute(
                "SELECT metadata FROM decision_snapshots WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            merged = _loads(row["metadata"] if row else None)
            merged["ev_breakdown"] = dict(ev_breakdown)
            conn.execute(
                """
                UPDATE decision_snapshots
                SET updated_at = ?, metadata = ?
                WHERE decision_id = ?
                """,
                (_now(), _json(merged), decision_id),
            )
        return True
    except Exception as exc:
        _record_write_failure("ev_breakdown_update", exc)
        return False


def update_decision_status(
    decision_id: str,
    *,
    final_status: str,
    firewall_decision: Optional[str] = None,
    rejection_reason: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Update the terminal/current status for a decision snapshot."""
    if not _enabled() or not decision_id:
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        now = _now()
        with db.get_connection() as conn:
            row = conn.execute(
                "SELECT metadata FROM decision_snapshots WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            merged_meta = _loads(row["metadata"] if row else None)
            if metadata:
                merged_meta.update(metadata)
            if row:
                conn.execute(
                    """
                    UPDATE decision_snapshots
                    SET updated_at = ?, final_status = ?, firewall_decision = ?,
                        rejection_reason = ?, metadata = ?
                    WHERE decision_id = ?
                    """,
                    (
                        now,
                        final_status,
                        firewall_decision,
                        rejection_reason,
                        _json(merged_meta),
                        decision_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO decision_snapshots
                    (decision_id, created_at, updated_at, final_status,
                     firewall_decision, rejection_reason, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        now,
                        now,
                        final_status,
                        firewall_decision,
                        rejection_reason,
                        _json(merged_meta),
                    ),
                )
        return True
    except Exception as exc:
        _record_write_failure("status_update", exc)
        return False


def link_paper_trade(
    decision_id: str,
    paper_trade_id: Any,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    close_reason: Optional[str] = None,
) -> bool:
    """Attach a paper trade and persist the corresponding execution status."""
    if not _enabled() or not decision_id or paper_trade_id is None:
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        now = _now()
        with db.get_connection() as conn:
            row = conn.execute(
                "SELECT metadata, paper_trade_id, final_status FROM decision_snapshots WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            trade_id = int(paper_trade_id)
            final_status = "paper_closed" if close_reason is not None else "paper_opened"
            if row and (
                row["paper_trade_id"] not in (None, trade_id)
                or (row["final_status"] == "paper_closed" and final_status == "paper_opened")
            ):
                return False
            merged_meta = _loads(row["metadata"] if row else None)
            if metadata:
                merged_meta.update(metadata)
            if close_reason is not None:
                merged_meta.update(paper_trade_closed=True, close_reason=close_reason)
            if row:
                conn.execute(
                    """
                    UPDATE decision_snapshots
                    SET updated_at = ?, paper_trade_id = ?, final_status = ?, metadata = ?, rejection_reason = NULL
                    WHERE decision_id = ?
                    """,
                    (now, trade_id, final_status, _json(merged_meta), decision_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO decision_snapshots
                    (decision_id, created_at, updated_at, final_status, paper_trade_id, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (decision_id, now, now, final_status, trade_id, _json(merged_meta)),
                )
        return True
    except Exception as exc:
        _record_write_failure("paper_trade_link", exc)
        return False


def record_paper_opened(decision_id: str, trade_id: int, *, confidence=None, metadata=None) -> None:
    """Record the actual execution separately from firewall approval."""
    snapshot_metadata = {"paper_trade_opened": True}
    if metadata and "paper_trade_signal_id" in metadata:
        snapshot_metadata["paper_trade_signal_id"] = metadata["paper_trade_signal_id"]
    if not link_paper_trade(decision_id, trade_id, metadata=snapshot_metadata):
        return
    record_stage_event(
        decision_id, stage="paper_execution", status="paper_opened",
        reason="paper_trade_opened", confidence=confidence,
        metadata={**(metadata or {}), "paper_trade_id": trade_id},
    )
    record_decision_outcome(decision_id)


def record_paper_closed(decision_id: str, trade_id: int, *, confidence=None, outcome: Dict[str, Any]) -> None:
    """Complete the same decision for market stops, source exits and rotations."""
    if not _enabled() or not decision_id:
        return
    reason = outcome["exit_reason"]
    # Recover the link from durable trade metadata if the open-time write failed.
    if not link_paper_trade(
        decision_id, trade_id, metadata={"paper_trade_opened": True}, close_reason=reason,
    ):
        return
    record_stage_event(
        decision_id, stage="paper_close", status="paper_closed", reason=reason,
        confidence=confidence, metadata={
            "paper_trade_id": trade_id,
            "pnl": outcome.get("outcome_pnl"),
            "return_pct": outcome.get("outcome_return_pct"),
            "exit_price": outcome.get("exit_price"),
            **((outcome.get("metadata") or {}).get("path_metrics") or {}),
        },
    )
    record_decision_outcome(decision_id, outcome=outcome)


def record_stage_event(
    decision_id: str,
    *,
    stage: str,
    status: str,
    reason: Optional[str] = None,
    confidence: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append a durable stage event for a decision.

    Stage events are the causal breadcrumb trail for later training: generated,
    feature-adjusted, rejected by a specific gate, opened, closed, and so on.
    Writes are best-effort and must never block trading.
    """
    if not _enabled() or not decision_id:
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        now = _now()
        with db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO decision_stage_events
                (event_id, decision_id, created_at, stage, status, reason,
                 confidence, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    str(decision_id),
                    now,
                    str(stage or "unknown"),
                    str(status or "unknown"),
                    reason,
                    _float(confidence, None),
                    _json(metadata or {}),
                ),
            )
        return True
    except Exception as exc:
        _record_write_failure("stage_event_write", exc)
        return False


def finalize_decision(
    decision_id: str,
    *,
    final_status: str,
    stage: str,
    reason: Optional[str] = None,
    firewall_decision: Optional[str] = None,
    confidence: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Record a terminal/current decision state and matching stage event."""
    event_ok = record_stage_event(
        decision_id,
        stage=stage,
        status=final_status,
        reason=reason,
        confidence=confidence,
        metadata=metadata,
    )
    status_ok = update_decision_status(
        decision_id,
        final_status=final_status,
        firewall_decision=firewall_decision,
        rejection_reason=reason,
        metadata=metadata,
    )
    return bool(event_ok or status_ok)


def _brief_json_items(value: Any, limit: int = 5) -> list[str]:
    data = _loads(value)
    items: list[str] = []
    for key, raw in data.items():
        if len(items) >= limit:
            break
        if raw in (None, "", {}, []):
            continue
        try:
            if isinstance(raw, float):
                rendered = f"{raw:.4g}"
            else:
                rendered = str(raw)
        except Exception:
            rendered = "?"
        items.append(f"{key}={rendered}")
    return items


def _source_health_items(value: Any, limit: int = 5) -> list[str]:
    data = _loads(value)
    if not data:
        return []
    items: list[str] = []

    def walk(prefix: str, raw: Any) -> None:
        if len(items) >= limit:
            return
        if isinstance(raw, dict):
            status = str(raw.get("status") or raw.get("state") or "").strip()
            if status:
                if status.lower() not in {"up", "healthy", "ok"}:
                    items.append(f"{prefix or raw.get('source', 'source')}={status}")
                return
            for key, child in raw.items():
                walk(f"{prefix}.{key}" if prefix else str(key), child)
            return
        status = str(raw or "").strip()
        if status and status.lower() not in {"up", "healthy", "ok"}:
            items.append(f"{prefix}={status}")

    walk("", data)
    return items[:limit]


def build_decision_explanation(
    decision: Dict[str, Any],
    *,
    outcome: Optional[Dict[str, Any]] = None,
    stage_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a compact human-readable explanation for training review."""
    outcome = outcome or {}
    stage_summary = stage_summary or {}
    parts = []
    source = decision.get("source") or "unknown"
    source_key = decision.get("source_key") or source
    side = decision.get("side") or "?"
    coin = decision.get("coin") or "?"
    confidence = _float(decision.get("calibrated_confidence"), None)
    if confidence is None:
        confidence = _float(decision.get("raw_confidence"), None)
    confidence_text = f", confidence={confidence:.2f}" if confidence is not None else ""
    parts.append(f"Opened candidate: {side} {coin} from {source_key}{confidence_text}.")

    status_bits = []
    for label, column in (
        ("firewall", "firewall_decision"),
        ("status", "final_status"),
        ("reject", "rejection_reason"),
    ):
        val = decision.get(column)
        if val not in (None, ""):
            status_bits.append(f"{label}={val}")
    if status_bits:
        parts.append("Decision: " + ", ".join(status_bits) + ".")

    risk_bits = []
    for label, column in (
        ("SL_ROE", "proposed_sl_roe"),
        ("TP_ROE", "proposed_tp_roe"),
        ("SL_price", "proposed_sl_price"),
        ("TP_price", "proposed_tp_price"),
        ("size_usd", "proposed_size_usd"),
        ("lev", "proposed_leverage"),
    ):
        val = decision.get(column)
        if val not in (None, ""):
            risk_bits.append(f"{label}={val}")
    if risk_bits:
        parts.append("Risk: " + ", ".join(str(v) for v in risk_bits) + ".")

    feature_bits = _brief_json_items(decision.get("features"), limit=4)
    if feature_bits:
        parts.append("Key features: " + ", ".join(feature_bits) + ".")

    regime_bits = _brief_json_items(decision.get("regime"), limit=3)
    if regime_bits:
        parts.append("Regime: " + ", ".join(regime_bits) + ".")

    unhealthy_sources = _source_health_items(decision.get("source_health"), limit=5)
    if unhealthy_sources:
        parts.append("Data health: " + ", ".join(unhealthy_sources) + ".")

    if stage_summary:
        last_stage = stage_summary.get("last_stage")
        last_reason = stage_summary.get("last_reason")
        if last_stage:
            parts.append(f"Decision path ended at {last_stage}: {last_reason or 'no reason'}.")

    if outcome:
        pnl = outcome.get("outcome_pnl")
        label = outcome.get("label_win")
        exit_reason = outcome.get("exit_reason") or outcome.get("close_reason")
        result = "win" if label == 1 else "loss" if label == 0 else "unlabelled"
        outcome_bits = [result]
        if pnl is not None:
            outcome_bits.append(f"pnl={pnl}")
        if exit_reason:
            outcome_bits.append(f"exit={exit_reason}")
        parts.append("Outcome: " + ", ".join(outcome_bits) + ".")

    return " ".join(parts)


def _fetch_stage_summary(conn: Any, decision_id: str) -> Dict[str, Any]:
    try:
        rows = conn.execute(
            """
            SELECT stage, status, reason, created_at
            FROM decision_stage_events
            WHERE decision_id = ?
            ORDER BY created_at ASC
            """,
            (decision_id,),
        ).fetchall()
    except Exception:
        return {}
    if not rows:
        return {}
    stages = [dict(row) for row in rows]
    last = stages[-1]
    return {
        "count": len(stages),
        "stages": [row.get("stage") for row in stages],
        "last_stage": last.get("stage"),
        "last_status": last.get("status"),
        "last_reason": last.get("reason"),
    }


_EXECUTED_STATUSES = {
    "paper_opened",
    "live_opened",
    "live_filled",
    "executed",
    "filled",
    "opened",
}


def became_trade(row: Dict[str, Any]) -> bool:
    """Whether this decision opened a trade."""
    if row.get("paper_trade_id") not in (None, "", 0):
        return True
    return str(row.get("final_status") or "").strip().lower() in _EXECUTED_STATUSES


def refusal_reason(row: Dict[str, Any]) -> str:
    """Why this decision did not become a trade, or "" when it did or is still open."""
    if became_trade(row):
        return ""
    reason = str(row.get("rejection_reason") or row.get("firewall_decision") or "").strip()
    return "" if reason.lower() in {"approved", "pending", "pass", "passed"} else reason


def _summarize_decision_rows(rows: list, *, window_hours: float) -> Dict[str, Any]:
    """What became of the decisions, and which rules turned them down.  Newest row first.

    An idea that stays true is judged again in every cycle, so ``different`` counts each source, coin and side once.
    """
    reasons, coins, sources, latest, different = Counter(), Counter(), {}, {}, {None: set()}
    for row in rows:
        name = str(row.get("source") or "unknown").strip().lower()
        idea = (row.get("source_key") or name, exchange_coin(row.get("coin") or "?"), row.get("side"))
        different[None].add(idea)
        source = sources.setdefault(name, {"source": name, "ideas": 0, "executed": 0, "reasons": Counter()})
        source["ideas"] += 1
        source["executed"] += became_trade(row)
        if reason := refusal_reason(row):
            rule, coin = refusals.name(reason), idea[1]
            reasons[rule] += 1
            different.setdefault(rule, set()).add(idea)
            coins[coin] += 1
            source["reasons"][rule] += 1
            latest.setdefault(rule, {"text": reason, "coin": coin, "side": row.get("side"), "source": name,
                                     "at": row.get("created_at")})
    executed, rejected = sum(s["executed"] for s in sources.values()), sum(reasons.values())
    return {
        "available": True,
        "window_hours": window_hours,
        "total": len(rows),
        "different": len(different.pop(None)),
        "different_by_reason": {rule: len(ideas) for rule, ideas in different.items()},
        "executed": executed,
        "rejected": rejected,
        "other": len(rows) - executed - rejected,
        "reasons": reasons.most_common(),
        "latest": latest,
        "by_source": [{**s, "reasons": s["reasons"].most_common()}
                      for s in sorted(sources.values(), key=lambda s: -s["ideas"])],
        "by_coin": coins.most_common(8),
    }


def _summary_line(summary: Dict[str, Any]) -> str:
    """Compact one-liner for the trading-cycle log."""
    if not summary.get("available"):
        return "Decision summary: unavailable"
    top = summary.get("reasons") or []
    top_txt = ", ".join(f"{r} x{c}" for r, c in top[:5]) or "none"
    return (
        f"Decision summary ({summary.get('window_hours')}h): "
        f"{summary.get('total', 0)} candidates ({summary.get('different', 0)} different) -> "
        f"{summary.get('executed', 0)} executed, "
        f"{summary.get('rejected', 0)} rejected | top blocks: {top_txt}"
    )


def summarize_recent_decisions(hours: float = 6.0, limit: int = 20000) -> Dict[str, Any]:
    """Roll up the last ``hours`` of decision_snapshots into a
    why-not-trading summary. Best-effort: returns ``{"available": False}``
    if the journal/table is absent — must never raise into a caller."""
    if not _enabled():
        return {"available": False, "reason": "journal_disabled"}
    try:
        from datetime import timedelta

        from src.data import database as db

        cutoff = (
            datetime.now(timezone.utc) - timedelta(hours=float(hours))
        ).isoformat()
        lim = max(1, min(int(limit or 20000), 100000))
        with db.get_connection(for_read=True) as conn:
            rows = conn.execute(
                """
                SELECT created_at, final_status, rejection_reason,
                       firewall_decision, source, source_key, coin, side, paper_trade_id
                FROM decision_snapshots
                WHERE created_at >= ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (cutoff, lim),
            ).fetchall()
        norm = [dict(r) if not isinstance(r, dict) else r for r in rows]
        return _summarize_decision_rows(norm, window_hours=float(hours))
    except Exception as exc:
        _record_write_failure("summary_read", exc)
        return {"available": False, "reason": str(exc)[:160]}


def _summarize_source_pnl_rows(rows: list, *, window_days: float) -> Dict[str, Any]:
    """Pure per-source realized-PnL attribution over decision_outcomes.

    Makes "which source is actually making money?" provable instead of
    inferred -- the missing half of source discipline (the evidence bar
    gates *entry*; this measures *outcome*). Pure -> unit-testable.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = str(
            row.get("source_key") or row.get("source") or "unknown"
        ).strip().lower() or "unknown"
        g = groups.setdefault(
            key,
            {"source_key": key, "trades": 0, "acted": 0, "wins": 0,
             "losses": 0, "realized_pnl": 0.0},
        )
        g["trades"] += 1
        if row.get("action_taken") not in (None, "", 0, False, "0"):
            g["acted"] += 1
        lw = row.get("label_win")
        if lw in (1, "1", True):
            g["wins"] += 1
        elif lw in (0, "0", False):
            g["losses"] += 1
        try:
            g["realized_pnl"] += float(row.get("outcome_pnl") or 0.0)
        except (TypeError, ValueError):
            pass
    out = []
    for g in groups.values():
        decided = g["wins"] + g["losses"]
        g["win_rate"] = round(g["wins"] / decided, 4) if decided else None
        g["avg_pnl"] = round(g["realized_pnl"] / g["trades"], 4) if g["trades"] else 0.0
        g["realized_pnl"] = round(g["realized_pnl"], 4)
        out.append(g)
    out.sort(key=lambda r: r["realized_pnl"], reverse=True)
    total_pnl = round(sum(r["realized_pnl"] for r in out), 4)
    return {
        "available": True,
        "window_days": window_days,
        "sources": out,
        "source_count": len(out),
        "total_realized_pnl": total_pnl,
        "net_positive_sources": sum(1 for r in out if r["realized_pnl"] > 0),
        "net_negative_sources": sum(1 for r in out if r["realized_pnl"] < 0),
    }


def summarize_source_pnl(days: float = 7.0, limit: int = 50000) -> Dict[str, Any]:
    """Roll up realized PnL by source over the last ``days`` of
    decision_outcomes. Best-effort: ``{"available": False}`` if the
    table is absent -- never raises into a caller."""
    if not _enabled():
        return {"available": False, "reason": "journal_disabled"}
    try:
        from datetime import timedelta

        from src.data import database as db

        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=float(days))
        ).isoformat()
        lim = max(1, min(int(limit or 50000), 200000))
        with db.get_connection(for_read=True) as conn:
            rows = conn.execute(
                """
                SELECT source, source_key, action_taken, label_win, outcome_pnl
                FROM decision_outcomes
                WHERE created_at >= ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (cutoff, lim),
            ).fetchall()
        norm = [dict(r) if not isinstance(r, dict) else r for r in rows]
        return _summarize_source_pnl_rows(norm, window_days=float(days))
    except Exception as exc:
        _record_write_failure("source_pnl_read", exc)
        return {"available": False, "reason": str(exc)[:160]}


def record_decision_outcome(
    decision_id: str,
    *,
    outcome: Optional[Dict[str, Any]] = None,
    forward_labels: Optional[Dict[str, Any]] = None,
    explanation: Optional[str] = None,
) -> bool:
    """Upsert the one-row training outcome for a decision snapshot."""
    if not _enabled() or not decision_id:
        return False
    if not _schema_or_skip():
        return False
    try:
        from src.data import database as db

        now = _now()
        outcome = dict(outcome or {})
        forward = dict(forward_labels or {})
        with db.get_connection() as conn:
            decision_row = conn.execute(
                "SELECT * FROM decision_snapshots WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if not decision_row:
                return False
            decision = dict(decision_row)
            paper_trade_id = decision.get("paper_trade_id")
            paper = None
            if paper_trade_id is not None:
                try:
                    paper = conn.execute(
                        "SELECT * FROM paper_trades WHERE id = ?",
                        (paper_trade_id,),
                    ).fetchone()
                except Exception:
                    paper = None
            paper_dict = dict(paper) if paper else {}
            pnl = outcome.get("outcome_pnl")
            if pnl is None and paper_dict.get("status") == "closed":
                pnl = paper_dict.get("pnl")
            pnl_float = _float(pnl, None)
            action_taken = bool(paper_trade_id is not None)
            if pnl_float is None and not action_taken:
                preferred_forward = None
                for key in ("forward_return_4h", "forward_return_1h", "forward_return_15m", "forward_return_24h"):
                    if forward.get(key) is not None:
                        preferred_forward = _float(forward.get(key), None)
                        break
                proposed_size = _float(decision.get("proposed_size_usd"), 0.0) or 0.0
                proposed_leverage = _float(decision.get("proposed_leverage"), 1.0) or 1.0
                if preferred_forward is not None and proposed_size > 0:
                    pnl_float = preferred_forward * proposed_size * max(proposed_leverage, 1.0)
            label_win = outcome.get("label_win")
            if label_win is None and pnl_float is not None:
                label_win = 1 if pnl_float > 0 else 0
            if label_win is None and not action_taken and forward.get("would_have_won") is not None:
                label_win = int(forward.get("would_have_won"))
            entry = _float(paper_dict.get("entry_price") or decision.get("entry_price"), None)
            size = _float(paper_dict.get("size"), None)
            leverage = _float(paper_dict.get("leverage") or decision.get("proposed_leverage"), 1.0) or 1.0
            notional = (entry or 0.0) * (size or 0.0) * max(leverage, 1.0)
            return_pct = outcome.get("outcome_return_pct")
            if return_pct is None and pnl_float is not None and notional > 0:
                return_pct = pnl_float / notional
            decision_meta = _loads(decision.get("metadata"))
            decision_meta.update(
                {
                    "raw_confidence": decision.get("raw_confidence"),
                    "calibrated_confidence": decision.get("calibrated_confidence"),
                    "firewall_decision": decision.get("firewall_decision"),
                    "final_status": decision.get("final_status"),
                    "proposed_size_usd": decision.get("proposed_size_usd"),
                    "proposed_position_pct": decision.get("proposed_position_pct"),
                    "proposed_leverage": decision.get("proposed_leverage"),
                    "proposed_sl_roe": decision.get("proposed_sl_roe"),
                    "proposed_tp_roe": decision.get("proposed_tp_roe"),
                    "proposed_sl_price": decision.get("proposed_sl_price"),
                    "proposed_tp_price": decision.get("proposed_tp_price"),
                    "rejection_reason": decision.get("rejection_reason"),
                    "source_health": _loads(decision.get("source_health")),
                    "regime": _loads(decision.get("regime")),
                }
            )
            outcome_meta = dict(outcome.get("metadata") or {})
            if paper_dict.get("metadata"):
                outcome_meta["paper_metadata"] = _loads(paper_dict.get("metadata"))
            forward_extra = {
                key: value
                for key, value in forward.items()
                if key
                not in {
                    "forward_return_15m",
                    "forward_return_1h",
                    "forward_return_4h",
                    "forward_return_24h",
                    "would_have_won",
                    "side_correct",
                    "missed_profit_usd",
                }
            }
            if forward_extra:
                outcome_meta["forward_label_metadata"] = forward_extra
            stage_summary = _fetch_stage_summary(conn, decision_id)
            payload = {
                "outcome_pnl": pnl_float,
                "label_win": label_win,
                "exit_reason": outcome.get("exit_reason") or outcome_meta.get("close_reason"),
                "close_reason": outcome.get("close_reason") or outcome_meta.get("close_reason"),
            }
            explanation_text = explanation or build_decision_explanation(
                decision,
                outcome=payload,
                stage_summary=stage_summary,
            )
            columns = [
                "decision_id", "created_at", "updated_at", "coin", "side",
                "source", "source_key", "strategy_type", "final_status",
                "action_taken", "paper_trade_id", "label_win", "outcome_pnl",
                "outcome_return_pct", "exit_reason", "hold_minutes",
                "max_favorable_r", "max_adverse_r", "forward_return_15m",
                "forward_return_1h", "forward_return_4h", "forward_return_24h",
                "would_have_won", "side_correct", "missed_profit_usd",
                "features", "decision_metadata", "outcome_metadata", "explanation",
            ]
            values = {
                "decision_id": decision_id,
                "created_at": decision.get("created_at") or now,
                "updated_at": now,
                "coin": decision.get("coin"),
                "side": decision.get("side"),
                "source": decision.get("source"),
                "source_key": decision.get("source_key"),
                "strategy_type": decision.get("strategy_type"),
                "final_status": decision.get("final_status"),
                "action_taken": action_taken,
                "paper_trade_id": paper_trade_id,
                "label_win": label_win,
                "outcome_pnl": pnl_float,
                "outcome_return_pct": _float(return_pct, None),
                "exit_reason": payload["exit_reason"],
                "hold_minutes": _float(outcome.get("hold_minutes"), None),
                "max_favorable_r": _float(outcome.get("max_favorable_r"), None),
                "max_adverse_r": _float(outcome.get("max_adverse_r"), None),
                "forward_return_15m": _float(forward.get("forward_return_15m"), None),
                "forward_return_1h": _float(forward.get("forward_return_1h"), None),
                "forward_return_4h": _float(forward.get("forward_return_4h"), None),
                "forward_return_24h": _float(forward.get("forward_return_24h"), None),
                "would_have_won": forward.get("would_have_won"),
                "side_correct": forward.get("side_correct"),
                "missed_profit_usd": _float(forward.get("missed_profit_usd"), None),
                "features": _json(_loads(decision.get("features"))),
                "decision_metadata": _json({**decision_meta, "stage_summary": stage_summary}),
                "outcome_metadata": _json(outcome_meta),
                "explanation": explanation_text,
            }
            placeholders = ", ".join(["?"] * len(columns))
            update_sql = ", ".join(
                f"{column} = EXCLUDED.{column}"
                for column in columns
                if column not in {"decision_id", "created_at"}
            )
            conn.execute(
                f"""
                INSERT INTO decision_outcomes ({", ".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(decision_id) DO UPDATE SET {update_sql}
                """,
                tuple(values[column] for column in columns),
            )
        return True
    except Exception as exc:
        _record_write_failure("outcome_write", exc)
        return False
