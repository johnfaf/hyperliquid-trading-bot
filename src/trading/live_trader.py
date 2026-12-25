"""
Live Trader Module
==================
Executes real trades on Hyperliquid DEX using EIP-712 signed orders.

This module:
  - Signs orders using eth_account for EIP-712
  - Places market, limit, and trigger orders on Hyperliquid
  - Enforces position limits, daily loss limits, kill switches
  - All trades routed through DecisionFirewall before execution
  - Comprehensive audit logging for every trade
  - Dry-run mode by default (must explicitly enable)

SECURITY NOTES:
  - Agent private key loaded from HL_AGENT_PRIVATE_KEY or secret manager
  - Trading account address loaded from HL_PUBLIC_ADDRESS
  - Agent signer wallet must be distinct from trading account wallet
  - dry_run=True by default — nothing executes without explicit enablement
  - Daily loss limit triggers automatic kill switch
  - Max position size enforced per order
  - All API errors caught and logged, never crash
"""

import logging
import os
import re
import time
import json
import copy
import math
import random
import sqlite3
import threading
from collections import defaultdict, deque
from contextvars import ContextVar
from datetime import datetime, timezone, timedelta
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import requests

# Hyperliquid signing + wire-format helpers live in their own module so this
# file can stay focused on the order/state-machine logic. Re-export the
# public symbols below for backward compatibility (tests and external
# callers import them from this module).
from src.trading.live_trader_signing import (
    HAS_ETH_ACCOUNT,  # noqa: F401
    HAS_KECCAK,  # noqa: F401
    HAS_MSGPACK,  # noqa: F401
    HyperliquidSigner,
    has_builder_instruction,
    OrderType,
    _hl_format_price,
    _hl_format_size,
    _hl_normalize_decimal,  # noqa: F401
)
# Re-exports for tests/callers that previously patched these on this module.
from src.trading.live_trader_signing import _encode_typed_data, _USE_TYPED_DATA  # noqa: F401

# Pure helpers / static methods extracted for clarity. Re-exported below so
# tests and downstream callers can keep importing them from this module.
from src.trading.live_trader_helpers import (
    _derive_missing_live_drawdown_cap,
    coerce_float as _helpers_coerce_float,
    extract_free_margin_from_state as _helpers_extract_free_margin,
    make_cloid as _helpers_make_cloid,
    normalize_coin_key as _helpers_normalize_coin_key,
    normalize_order_side as _helpers_normalize_order_side,
    parse_iso_timestamp as _helpers_parse_iso_timestamp,
    resolve_signal_stop_roe_pct as _helpers_resolve_signal_stop_roe_pct,
    shadow_trade_metadata as _helpers_shadow_trade_metadata,
    signal_side_value as _helpers_signal_side_value,
    signal_source_key as _helpers_signal_source_key,
    signed_position_size_for_coin as _helpers_signed_position_size,
)
from src.trading.live_trader_order_results import (
    coerce_exchange_leverage as _ord_coerce_exchange_leverage,
    extract_inner_order_statuses as _ord_extract_inner_statuses,
    extract_reported_fill_price as _ord_extract_fill_price,
    extract_reported_fill_size as _ord_extract_fill_size,
    extract_resting_order_ids as _ord_extract_resting_ids,
    is_insufficient_margin_rejection as _ord_is_insufficient_margin,
    is_order_result_success as _ord_is_success,
)
from src.trading.live_trader_protective_legs import (
    classify_protective_leg as _legs_classify,
    is_protective_order as _legs_is_protective,
    split_valid_legs as _legs_split_valid,
)
from src.trading.live_trader_state_io import (
    atomic_write_json as _state_atomic_write_json,
    kill_switch_payload as _state_kill_switch_payload,
    read_json as _state_read_json,
)

# _keccak is still used by some legacy code paths for deterministic order-id
# hashing; the helpers module also imports it independently.
try:
    from eth_utils import keccak as _keccak  # type: ignore
except ImportError:  # pragma: no cover
    _keccak = None  # type: ignore[assignment]

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.analysis.trade_analytics import evaluate_side_source_policy, normalise_hyperliquid_fill_history
from src.data import database as db
from src.core.api_manager import Priority, get_manager
from src.core.secret_manager import load_agent_private_key
from src.signals.decision_firewall import DecisionFirewall
from src.signals.risk_policy import RiskPolicyEngine
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal, signal_from_execution_dict
from src.core.env_utils import safe_env_float as _safe_env_float  # C6/C9 shared helper
from src.trading.scaling_tiers import (
    ScalingTier,
    apply_tier_caps,
    resolve_tier,
    summarize_tier,
)
from src.trading.regime_reversal_manager import RegimeReversalDecision, RegimeReversalManager

logger = logging.getLogger(__name__)
_ENTRY_ORDER_DECISION = ContextVar("entry_order_decision", default="")


class LiveTrader:
    """
    Executes real trades on Hyperliquid DEX.

    CRITICAL: dry_run=True by default — must be explicitly enabled.
    All signals routed through DecisionFirewall before execution.
    """

    def __init__(self, firewall: DecisionFirewall, dry_run: bool = True,
                 max_daily_loss: float = 500, max_position_size: float = 1000,
                 max_order_usd: Optional[float] = None,
                 regime_forecaster: Optional[object] = None,
                 risk_policy_engine: Optional[RiskPolicyEngine] = None):
        """
        Initialize live trader.

        Args:
            firewall: DecisionFirewall instance for validation
            dry_run: If True, log what WOULD happen but don't execute (default True)
            max_daily_loss: Daily loss limit in USD (default $500)
            max_position_size: Max notional per position in USD (default $1000)
            max_order_usd: Hard cap on $ notional for any single live order.
                Acts as a safety net on top of max_position_size — even if the
                computed size would be larger, nothing above this value is sent
                to the exchange.  When None, falls back to config.LIVE_MAX_ORDER_USD
                and finally to max_position_size.
            regime_forecaster: Optional PredictiveRegimeForecaster for regime-aware position sizing
        """
        self.firewall = firewall
        self.live_requested = not dry_run
        self.dry_run = dry_run or os.getenv("BOT_RUN_MODE", "").strip().lower() == "paper"
        # H3 (audit): refuse to bring up a live trader when DB_BACKEND was
        # requested as postgres/dualwrite but silently downgraded to sqlite
        # (missing POSTGRES_DSN).  An operator scaling capital believing
        # Postgres is the audit ledger while SQLite is actually active is a
        # material misconfiguration.  Tests + dry-run deploys are
        # unaffected — this only fires when live execution was requested.
        if self.live_requested and bool(getattr(config, "DB_BACKEND_DOWNGRADED", False)):
            requested = getattr(config, "_DB_BACKEND_REQUESTED", "unknown")
            raise RuntimeError(
                f"DB_BACKEND={requested!r} requested but POSTGRES_DSN is "
                f"empty -- runtime downgraded to SQLite.  Refusing to enable "
                f"live trading on SQLite-only in this state.  Either set "
                f"POSTGRES_DSN (preferred for scaled live trading) or "
                f"explicitly set DB_BACKEND=sqlite to acknowledge the "
                f"SQLite-only ledger."
            )
        # H4 (audit): dualwrite silently logs every Postgres mirror failure
        # but never surfaces the resulting loss of ledger durability to the
        # trading loop.  Capture configurable bounds here so the readiness
        # guard + periodic in-loop check can trip the kill switch when
        # Postgres mirroring is sustained-failing.  Defaults (5 failures in
        # a 5-minute window) tolerate transient blips while catching real
        # outages well within the 48-72h soak horizon the audit requires
        # before scaling past T0.
        self._dualwrite_health_window_s = _safe_env_float(
            "DUALWRITE_HEALTH_WINDOW_S", 300.0, lo=30.0, hi=3600.0,
        )
        self._dualwrite_health_max_failures = int(_safe_env_float(
            "DUALWRITE_HEALTH_MAX_FAILURES", 5.0, lo=1.0, hi=1000.0,
        ))
        # Flag so we only fire the kill-switch trip once per unhealthy
        # window (the kill switch itself is sticky, but this keeps the
        # log noise bounded to a single CRITICAL line per event).
        self._dualwrite_unhealthy_tripped: bool = False
        # C6: guard against unparseable or absurd env input.
        self.max_daily_loss = _safe_env_float(
            "HL_MAX_DAILY_LOSS", max_daily_loss, lo=0.01, hi=1e7,
        )
        max_position_env = os.environ.get("LIVE_MAX_POSITION_SIZE_USD") or os.environ.get("HL_MAX_POSITION_SIZE")
        self._max_position_size_configured = max_position_env is not None
        self.max_position_size = float(max_position_env) if max_position_env is not None else float(max_position_size)
        # Exchange-enforced minimum notional per order.  Hyperliquid silently
        # drops any order below $10 — we keep a small buffer (default $11)
        # so rounding and price drift do not push us under the floor.
        self.min_order_usd = float(
            getattr(config, "LIVE_MIN_ORDER_USD", 11.0)
        )
        # Hard per-order $ cap (safety net during live bootstrap).
        env_max_order = os.environ.get("LIVE_MAX_ORDER_USD")
        if env_max_order is not None:
            self.max_order_usd = float(env_max_order)
        elif max_order_usd is not None:
            self.max_order_usd = float(max_order_usd)
        else:
            self.max_order_usd = float(
                getattr(config, "LIVE_MAX_ORDER_USD", self.max_position_size)
            )
        # Guard: the exchange enforces a hard minimum notional, so any cap
        # below that would make live trading physically impossible (every
        # order would be dropped by the matching engine, then fail fill
        # verification).  In live mode this is a FATAL misconfiguration —
        # silently raising the cap hides the operator's typo and makes real
        # capital ride on a number they didn't intend.  H11.
        if self.max_order_usd < self.min_order_usd:
            msg = (
                f"LIVE_MAX_ORDER_USD=${self.max_order_usd:.2f} is below "
                f"LIVE_MIN_ORDER_USD=${self.min_order_usd:.2f} (Hyperliquid's "
                f"hard minimum).  With this config every order would be "
                f"dropped by the matching engine.  Fix the env var before "
                f"starting."
            )
            if not self.dry_run:
                logger.critical(msg)
                raise ValueError(msg)
            logger.warning(
                "%s  (dry-run: raising cap to min for continued simulation)",
                msg,
            )
            self.max_order_usd = self.min_order_usd
        if not self._max_position_size_configured and self.max_position_size < self.max_order_usd:
            logger.warning(
                "HL_MAX_POSITION_SIZE/LIVE_MAX_POSITION_SIZE_USD is not set and "
                "the default cap $%.2f is below LIVE_MAX_ORDER_USD=$%.2f. "
                "Raising max_position_size to the explicit order cap to avoid "
                "silently rejecting scaled orders.",
                self.max_position_size,
                self.max_order_usd,
            )
            self.max_position_size = self.max_order_usd

        # ── Scaling tier / canary guardrails ─────────────────────────────
        # Two mutually supportive mechanisms:
        #   1. LIVE_TIER (T0..T4) — graduated ramp ladder from
        #      ``src.trading.scaling_tiers``.  Tightens (downward-only)
        #      max_order_usd, max_daily_loss, max_position_size, and
        #      max_signals_per_day.  T4 = no tier override.
        #   2. LIVE_CANARY_MODE — legacy single-flip canary.  Still
        #      honoured when LIVE_TIER is unset, for backward compat.
        # If both are set, LIVE_TIER wins and canary flags are derived
        # from the tier's caps.
        self.active_tier: Optional[ScalingTier] = None
        self.kelly_dampen: float = 1.0
        tier_env = os.environ.get("LIVE_TIER") or getattr(config, "LIVE_TIER", None)
        self.active_tier = resolve_tier(tier_env)

        if self.active_tier is not None:
            caps = apply_tier_caps(
                self.active_tier,
                max_order_usd=self.max_order_usd,
                max_daily_loss=self.max_daily_loss,
                max_position_size=self.max_position_size,
                max_signals_per_day=int(
                    getattr(config, "LIVE_CANARY_MAX_SIGNALS_PER_DAY", 0) or 0
                ),
                min_order_usd=self.min_order_usd,
            )
            self.max_order_usd = float(caps["max_order_usd"])
            self.max_daily_loss = float(caps["max_daily_loss"])
            self.max_position_size = float(caps["max_position_size"])
            self.canary_max_signals_per_day = int(caps["max_signals_per_day"])
            self.canary_max_order_usd = (
                float(self.active_tier.max_order_usd)
                if self.active_tier.max_order_usd is not None
                else self.max_order_usd
            )
            # canary_mode stays True while the tier is NOT full-scale so
            # that all existing canary-gated code paths (signal-per-day
            # caps, tighter rejects) keep firing until the operator
            # explicitly moves to T4.
            self.canary_mode = self.active_tier.name != "T4"
            self.kelly_dampen = float(self.active_tier.kelly_dampen)
            logger.info(
                "LIVE_TIER=%s (%s) active: max_order_usd=$%.2f, "
                "max_daily_loss=$%.2f, max_position_size=$%.2f, "
                "max_signals_per_day=%s, kelly_dampen=%.2f",
                self.active_tier.name,
                self.active_tier.label,
                self.max_order_usd,
                self.max_daily_loss,
                self.max_position_size,
                self.canary_max_signals_per_day or "unlimited",
                self.kelly_dampen,
            )
        else:
            # Legacy canary block (unchanged behaviour when no LIVE_TIER).
            self.canary_mode = bool(getattr(config, "LIVE_CANARY_MODE", False))
            self.canary_max_order_usd = float(
                getattr(config, "LIVE_CANARY_MAX_ORDER_USD", self.max_order_usd)
            )
            self.canary_max_signals_per_day = int(
                getattr(config, "LIVE_CANARY_MAX_SIGNALS_PER_DAY", 25)
            )
            if self.canary_mode and self.canary_max_order_usd > 0:
                self.max_order_usd = max(
                    self.min_order_usd,
                    min(self.max_order_usd, self.canary_max_order_usd),
                )
                logger.warning(
                    "LIVE_CANARY_MODE enabled: max_order_usd tightened to $%.2f",
                    self.max_order_usd,
                )

        # Optional per-source/day entry cap (0 disables this guardrail).
        self.max_orders_per_source_per_day = int(
            getattr(config, "LIVE_MAX_ORDERS_PER_SOURCE_PER_DAY", 0)
        )
        self.risk_sizing_enabled = bool(
            getattr(config, "LIVE_RISK_SIZING_ENABLED", True)
        )
        self.live_risk_per_trade_pct = float(
            getattr(config, "LIVE_RISK_PER_TRADE_PCT", 0.0075)
        )
        self.live_max_margin_per_order_pct = float(
            getattr(config, "LIVE_MAX_MARGIN_PER_ORDER_PCT", 0.12)
        )
        self.live_min_margin_per_order_usd = float(
            getattr(config, "LIVE_MIN_MARGIN_PER_ORDER_USD", 0.0)
        )
        self.dynamic_source_caps_allow_static_expansion = bool(
            getattr(config, "LIVE_DYNAMIC_SOURCE_CAPS_ALLOW_STATIC_EXPANSION", False)
        )
        self.min_order_top_tier_enabled = bool(
            getattr(config, "LIVE_MIN_ORDER_TOP_TIER_ENABLED", True)
        )
        self.min_order_top_tier_min_confidence = float(
            getattr(config, "LIVE_MIN_ORDER_TOP_TIER_MIN_CONFIDENCE", 0.72)
        )
        self.min_order_top_tier_max_bump_multiplier = float(
            getattr(config, "LIVE_MIN_ORDER_TOP_TIER_MAX_BUMP_MULTIPLIER", 1.35)
        )
        self.min_order_allow_degraded_sources = bool(
            getattr(config, "LIVE_MIN_ORDER_ALLOW_DEGRADED_SOURCES", False)
        )
        self.min_order_allow_policy_error_floorup = bool(
            getattr(config, "LIVE_MIN_ORDER_ALLOW_POLICY_ERROR_FLOORUP", False)
        )
        self.min_order_short_min_confidence = float(
            getattr(config, "LIVE_MIN_ORDER_SHORT_MIN_CONFIDENCE", 0.75)
        )
        self.min_order_same_side_merge_enabled = bool(
            getattr(config, "LIVE_MIN_ORDER_SAME_SIDE_MERGE_ENABLED", True)
        )
        self.min_order_same_side_max_bump_multiplier = float(
            getattr(config, "LIVE_MIN_ORDER_SAME_SIDE_MAX_BUMP_MULTIPLIER", 2.5)
        )

        # Optional external kill-switch controls.
        self.external_kill_switch_file = str(
            getattr(config, "LIVE_EXTERNAL_KILL_SWITCH_FILE", "")
        ).strip()
        self.external_kill_switch_env = "LIVE_EXTERNAL_KILL_SWITCH"
        self.kill_switch_state_file = str(
            getattr(config, "LIVE_KILL_SWITCH_STATE_FILE", "/data/live_kill_switch_state.json")
        ).strip()
        self._kill_switch_reason: str = ""
        self.regime_forecaster = regime_forecaster
        self.risk_policy_engine = risk_policy_engine
        self.regime_reversal_manager = RegimeReversalManager.from_config(config)
        self.status_reason = "dry_run_requested" if dry_run else "initializing"

        # API endpoints (must come early since _load_* methods need these)
        self.exchange_url = config.HYPERLIQUID_EXCHANGE_URL
        self.info_url = config.HYPERLIQUID_INFO_URL
        self.api_manager = get_manager()

        # Signer (loaded from env)
        self.signer = None
        self.agent_wallet_address = None
        self.public_address = None
        if not self.dry_run:
            self._load_credentials()

        # Asset index + szDecimals mapping (BTC=0/szDecimals=5, ETH=1/4, etc.)
        # szDecimals drives price rounding: perps allow max
        # (6 - szDecimals) decimal places, so we MUST know it per-coin to
        # emit valid wire-format prices/sizes.
        self.asset_index_map: Dict[str, int] = {}
        self.sz_decimals_map: Dict[str, int] = {}
        self._load_asset_index_map()

        # State tracking
        self._state_lock = threading.RLock()
        self.daily_pnl = 0.0
        self.daily_realized_pnl = 0.0
        self.daily_unrealized_pnl = 0.0
        self.daily_fees_paid = 0.0
        self.daily_reset_date = ""
        self.kill_switch_active = False
        self.orders_today = 0
        self.fills_today = 0
        self._source_orders_today: Dict[str, int] = defaultdict(int)
        # C12: _entry_metrics is written from the trading-cycle thread and
        # snapshotted by the HTTP dashboard thread (via _get_health_dict).
        # Concurrent dict(d) during an add-key mutation can raise
        # "RuntimeError: dictionary changed size during iteration".  All
        # mutations go through _incr_entry_metric() below, which acquires
        # _state_lock (the same lock the dashboard snapshot takes).
        self._entry_metrics: Dict[str, int] = defaultdict(int)

        # Track realized PnL from closed positions for daily loss enforcement
        # coin -> normalized position from the latest successful fetch.  Used to
        # keep closing in an emergency when the info API stops answering.
        self._last_known_positions: Dict[str, Dict] = {}
        self._recent_live_fill_trades: List[Dict[str, Any]] = []
        self._live_recent_loss_guard_enabled = bool(
            getattr(config, "LIVE_RECENT_LOSS_GUARD_ENABLED", True)
        )
        self._live_recent_loss_lookback_fills = int(
            getattr(config, "LIVE_RECENT_LOSS_LOOKBACK_FILLS", 200)
        )
        self._live_recent_loss_lookback_hours = float(
            getattr(config, "LIVE_RECENT_LOSS_LOOKBACK_HOURS", 48.0)
        )
        self._live_recent_loss_side_min_closed = int(
            getattr(config, "LIVE_RECENT_LOSS_SIDE_MIN_CLOSED", 5)
        )
        self._live_recent_loss_side_block_win_rate = float(
            getattr(config, "LIVE_RECENT_LOSS_SIDE_BLOCK_WIN_RATE", 0.40)
        )
        self._live_recent_loss_side_block_net_pnl = float(
            getattr(config, "LIVE_RECENT_LOSS_SIDE_BLOCK_NET_PNL", -5.0)
        )
        self._live_recent_loss_coin_side_min_closed = int(
            getattr(config, "LIVE_RECENT_LOSS_COIN_SIDE_MIN_CLOSED", 2)
        )
        self._live_recent_loss_coin_side_block_win_rate = float(
            getattr(config, "LIVE_RECENT_LOSS_COIN_SIDE_BLOCK_WIN_RATE", 0.50)
        )
        self._live_recent_loss_coin_side_block_net_pnl = float(
            getattr(config, "LIVE_RECENT_LOSS_COIN_SIDE_BLOCK_NET_PNL", -2.0)
        )

        # Order idempotency: prevent duplicate orders from timeout/retry
        # Maps action_hash -> (timestamp, result) for recent orders
        self._recent_order_hashes: Dict[str, Tuple[float, Dict]] = {}
        # Dedicated lock — this dict is mutated from at least three paths
        # (_post_order, the cleanup sweep, and retry handlers).  Mutating a
        # plain dict concurrently can raise RuntimeError during iteration or
        # silently lose keys, either of which can let a duplicate order ship.
        self._order_dedup_lock = threading.Lock()
        self._ORDER_DEDUP_WINDOW = max(
            1.0,
            float(os.environ.get("LIVE_ORDER_DEDUP_WINDOW_S", "30")),
        )
        self._last_hash_cleanup_ts = 0.0
        self._HASH_CLEANUP_INTERVAL = 60.0  # periodic cleanup every 60s
        self._order_dedup_reconcile_required = False
        self._order_dedup_unresolved_restored = 0
        self._nonce_lock = threading.Lock()
        self._last_nonce = 0
        self._exchange_leverage_cache: Dict[str, int] = {}
        self._exchange_margin_mode_cache: Dict[str, bool] = {}
        self._default_leverage_is_cross = os.environ.get(
            "LIVE_LEVERAGE_IS_CROSS", "true"
        ).strip().lower() in {"1", "true", "yes"}
        if getattr(config, "LIVE_SCHEDULE_CANCEL_ENABLED", False):
            logger.warning(
                "LIVE_SCHEDULE_CANCEL_ENABLED is ignored: a venue-wide cancel timer removes protection"
            )
        self._last_schedule_cancel_deadline_ms = 0

        # Price sanity state (instance-level; class-level cache leaks across traders).
        self._price_history: Dict[str, float] = {}  # coin -> last known good mid
        self._price_seed_candidates: Dict[str, float] = {}  # coin -> untrusted first sample
        # coin -> (rejected price, monotonic time first seen), awaiting confirmation
        self._price_rebase_candidates: Dict[str, Tuple[float, float]] = {}

        # Daily-PnL refresh resilience: a single transient userFills failure
        # used to trip the sticky kill switch immediately, which then blocked
        # all live entries until an operator manually cleared the state file.
        # We now require a streak of consecutive failures before failing
        # closed, while still resetting the counter on the next success.
        self._daily_pnl_refresh_failure_streak = 0
        self._daily_pnl_refresh_failure_threshold = max(
            1,
            int(getattr(config, "LIVE_DAILY_PNL_REFRESH_FAILURE_THRESHOLD", 3) or 1),
        )

        # Fill verification defaults:
        # - verify_fill() API remains blocking by default for backward compatibility.
        # - execute_signal() uses a separate non-blocking default to avoid cycle stalls.
        self._fill_verify_blocking = os.environ.get(
            "LIVE_FILL_VERIFY_BLOCKING", "true"
        ).strip().lower() in {"1", "true", "yes"}
        # execute_signal uses this mode explicitly (default non-blocking).
        self._execute_fill_verify_blocking = os.environ.get(
            "LIVE_EXECUTE_FILL_VERIFY_BLOCKING", "false"
        ).strip().lower() in {"1", "true", "yes"}
        self._fill_verify_timeout_s = max(
            0.0,
            float(os.environ.get("LIVE_FILL_VERIFY_TIMEOUT_S", "10.0")),
        )
        self._fill_verify_poll_s = max(
            0.1,
            float(os.environ.get("LIVE_FILL_VERIFY_POLL_S", "1.0")),
        )
        self.entry_execution_mode = str(
            getattr(config, "LIVE_ENTRY_EXECUTION_MODE", "maker_then_market")
        ).strip().lower()
        if self.entry_execution_mode not in {"market", "maker_only", "maker_then_market"}:
            logger.warning(
                "Invalid LIVE_ENTRY_EXECUTION_MODE=%r; using maker_then_market",
                self.entry_execution_mode,
            )
            self.entry_execution_mode = "maker_then_market"
        self.maker_entry_offset_bps = float(
            getattr(config, "LIVE_MAKER_ENTRY_OFFSET_BPS", 1.0) or 0.0
        )
        self.maker_entry_timeout_s = float(
            getattr(config, "LIVE_MAKER_ENTRY_TIMEOUT_S", 2.5) or 0.0
        )
        self.maker_entry_fallback_to_market = bool(
            getattr(config, "LIVE_MAKER_ENTRY_FALLBACK_TO_MARKET", True)
        )

        # Emergency exit retries for transient API/network failures.
        self._emergency_close_retries = max(
            1,
            int(os.environ.get("LIVE_EMERGENCY_CLOSE_RETRIES", "3")),
        )
        self._emergency_close_retry_delay_s = max(
            0.1,
            float(os.environ.get("LIVE_EMERGENCY_CLOSE_RETRY_DELAY_S", "1.5")),
        )
        self._protective_order_retries = max(
            1,
            int(os.environ.get("LIVE_PROTECTIVE_ORDER_RETRIES", "3")),
        )
        self._protective_order_retry_delay_s = max(
            0.1,
            float(os.environ.get("LIVE_PROTECTIVE_ORDER_RETRY_DELAY_S", "0.5")),
        )
        self._protective_order_retry_jitter_s = max(
            0.0,
            float(os.environ.get("LIVE_PROTECTIVE_ORDER_RETRY_JITTER_S", "0.35")),
        )
        self._protective_repeat_window_s = _safe_env_float(
            "LIVE_PROTECTIVE_REPEAT_WINDOW_S", 900.0, lo=30.0, hi=86_400.0,
        )
        self._protective_repeat_max = int(_safe_env_float(
            "LIVE_PROTECTIVE_REPEAT_MAX", 1.0, lo=1.0, hi=20.0,
        ))
        self._protective_attempt_history: Dict[str, Deque[float]] = defaultdict(deque)
        self._protective_churn_quarantined_coins: Dict[str, Dict[str, Any]] = {}
        self._protective_churn_trips = 0
        self._last_orphan_protection_summary: Dict[str, Any] = {}
        self._last_order_hygiene_audit: Dict[str, Any] = {}
        self._last_sizing_explanation: Dict[str, Any] = {}
        self._last_order_visibility_status: Dict[str, Any] = {
            "source": "frontendOpenOrders",
            "ok": None,
            "order_count": None,
            "reason": "not_checked",
            "timestamp": None,
        }

        # Wallet balance tracking (last-known snapshots for dashboards/cycles).
        self._last_balance_snapshot: Dict[str, Optional[float]] = {
            "perps_margin": None,
            "free_margin": None,
            "spot_usdc": None,
            "total": None,
            "timestamp": None,
        }
        self._balance_log_interval_s = 300  # log balance at most once per 5 min
        self._last_balance_log_ts: float = 0.0
        self._last_known_free_margin: Optional[float] = None
        self._free_margin_zero_since_ts: float = 0.0
        self._last_free_margin_alert_ts: float = 0.0
        # C2: balance-snapshot / free-margin fields are touched from the fast
        # cycle, the dashboard read path, and the alert emitter.  A dedicated
        # lock prevents a torn read of _last_balance_snapshot and collapses
        # the zero-margin alert race (two concurrent callers both past the
        # cooldown check each emitting a Telegram).
        self._balance_alert_lock = threading.Lock()
        self._free_margin_alert_cooldown_s = _safe_env_float(
            "LIVE_FREE_MARGIN_ALERT_COOLDOWN_S", 900.0, lo=60.0, hi=86_400.0,
        )

        # ── S3: rolling-24h drawdown + peak-equity drawdown cap ─────────
        # LIVE_MAX_DRAWDOWN_USD: if set and > 0, enforce a kill switch trip
        # when (peak_equity_in_window - current_equity) exceeds the cap.
        # The peak is computed over a rolling window (default 24h); both the
        # peak and the entry count are derived from equity samples recorded
        # by snapshot_balance().  0 / unset disables the check.
        # C6: drawdown envs go through the same safe parser — bad input
        # must fail closed (disable the check) rather than raise.
        raw_max_drawdown = os.environ.get("LIVE_MAX_DRAWDOWN_USD")
        self._max_drawdown_usd = _safe_env_float(
            "LIVE_MAX_DRAWDOWN_USD", 0.0, lo=0.0, hi=1e8,
        )
        live_dual_control_effective = bool(
            getattr(config, "LIVE_TRADING_ENABLED", False)
            and getattr(config, "LIVE_TRADING_DUAL_CONTROL_CONFIRM", False)
        )
        if (
            self.live_requested
            and live_dual_control_effective
            and (raw_max_drawdown is None or str(raw_max_drawdown).strip() == "")
            and self._max_drawdown_usd <= 0
        ):
            derived_cap = _derive_missing_live_drawdown_cap(
                max_daily_loss=self.max_daily_loss,
                max_position_size=self.max_position_size,
                max_order_usd=self.max_order_usd,
                min_order_usd=self.min_order_usd,
            )
            if derived_cap > 0:
                self._max_drawdown_usd = derived_cap
                logger.warning(
                    "LIVE_MAX_DRAWDOWN_USD is unset; using conservative derived "
                    "rolling drawdown cap $%.2f from current tier/order limits. "
                    "Set LIVE_MAX_DRAWDOWN_USD explicitly before scaling.",
                    self._max_drawdown_usd,
                )
        if self.live_requested and live_dual_control_effective and self._max_drawdown_usd <= 0:
            logger.critical(
                "LIVE_MAX_DRAWDOWN_USD must be > 0 when live dual-control is enabled; "
                "forcing dry_run to prevent uncapped rolling drawdown exposure."
            )
            self.dry_run = True
            self.status_reason = "live_drawdown_cap_required"
        self._drawdown_window_s = _safe_env_float(
            "LIVE_DRAWDOWN_WINDOW_S", 24 * 3600.0, lo=300.0, hi=30 * 86_400.0,
        )
        self._equity_samples: Deque[Tuple[float, float]] = deque()  # (ts, equity)
        self._equity_samples_lock = threading.Lock()
        self._peak_equity_since_start: float = 0.0
        if self.public_address and self._max_drawdown_usd > 0:
            persisted_peak = db.get_bot_state(self._equity_peak_key())
            if isinstance(persisted_peak, (float, int)) and math.isfinite(persisted_peak) and persisted_peak > 0:
                self._peak_equity_since_start = float(persisted_peak)

        self._load_persisted_kill_switch_state()
        # H5: restore the per-source canary counter from the DB so a restart
        # inside the same UTC day cannot silently reset the daily order cap.
        self._load_persisted_source_orders_today()
        # E7: restore recent order-dedup hashes so a restart within the dedup
        # window doesn't re-ship an order that may have already executed.
        self._load_persisted_order_dedup_cache()
        self._load_persisted_protective_churn_quarantine()
        # Restore fallback-protection attempts too.  Without this, every
        # redeploy forgets that it already placed a rescue SL/TP bracket for
        # the same position and can stack duplicate protective orders.
        self._load_persisted_protective_attempt_history()

        if not self.signer:
            self.dry_run = True
            if self.status_reason == "initializing":
                self.status_reason = "missing_agent_wallet_signer"

        logger.info(
            f"LiveTrader initialized: dry_run={self.dry_run}, "
            f"max_daily_loss=${self.max_daily_loss:.2f}, "
            f"max_position_size=${self.max_position_size:.2f}, "
            f"max_order_usd=${self.max_order_usd:.2f}"
        )

        # Prominent, easy-to-grep banner covering every effective-state
        # combination.  Operators should be able to tail production logs
        # and immediately answer "is this bot actually live?" — previously
        # the only signal was a single `dry_run=True` token inside a config
        # dump, which made misconfigured deploys (e.g. LIVE_TRADING_ENABLED
        # set but LIVE_TRADING_DUAL_CONTROL_CONFIRM missing) hard to spot.
        live_requested_flag = bool(getattr(config, "LIVE_TRADING_ENABLED", False))
        dual_control_flag = bool(getattr(config, "LIVE_TRADING_DUAL_CONTROL_CONFIRM", False))
        if not self.dry_run:
            logger.info("=" * 60)
            logger.info("Hyperliquid signer bound; funded entries remain subject to the live-entry hold")
            logger.info("=" * 60)
        elif live_requested_flag and not dual_control_flag:
            logger.warning(
                "LIVE_TRADING_ENABLED=true but LIVE_TRADING_DUAL_CONTROL_CONFIRM=false — "
                "dual-control gate blocks live orders; running in DRY RUN"
            )
        elif live_requested_flag and dual_control_flag:
            logger.warning(
                "LIVE_TRADING_ENABLED=true and LIVE_TRADING_DUAL_CONTROL_CONFIRM=true "
                "but trader is in DRY RUN (%s)", self.status_reason
            )
        else:
            logger.warning(
                "DRY RUN MODE — LIVE_TRADING_ENABLED=%s, LIVE_TRADING_DUAL_CONTROL_CONFIRM=%s; "
                "no real orders will be sent",
                live_requested_flag,
                dual_control_flag,
            )

        if self._kill_switch_is_active():
            # Preserve persisted/manual kill-switch status across startup checks.
            self.status_reason = self.status_reason or "kill_switch_active"
        elif not self.signer:
            logger.debug("No Hyperliquid signer; remaining in dry run (%s)", self.status_reason)
        elif self.live_requested and self.dry_run:
            if self.status_reason != "live_drawdown_cap_required":
                self.status_reason = "dry_run_forced"
        elif self.live_requested:
            self.status_reason = "live_ready"
        else:
            self.status_reason = "dry_run_requested"

        # Reconcile positions on startup
        if not self.dry_run and self.signer:
            self.reconcile_positions()

    def _load_credentials(self):
        """
        Load agent-wallet signer credentials and trading account address.

        Security model:
        - Agent private key comes from secret manager or HL_AGENT_PRIVATE_KEY.
        - HL_PUBLIC_ADDRESS is the trading account (master/vault) to manage.
        - HL_AGENT_WALLET_ADDRESS, when set, is the AUTHORITATIVE expected
          address of the agent wallet approved on Hyperliquid.  The private
          key loaded from secrets MUST derive to this address.  If it does
          not, the mismatch is logged prominently and live execution is
          disabled — this prevents silently submitting orders signed by the
          wrong key (which Hyperliquid rejects with
          "User or API Wallet 0x... does not exist").
        - Agent signer address must differ from HL_PUBLIC_ADDRESS.
        """
        trading_address = os.environ.get("HL_PUBLIC_ADDRESS", "").strip()
        configured_agent_address = os.environ.get("HL_AGENT_WALLET_ADDRESS", "").strip()
        secret_provider = str(getattr(config, "SECRET_MANAGER_PROVIDER", "none")).lower().strip()

        if not re.fullmatch(r"0x[0-9a-fA-F]{40}", trading_address):
            self.status_reason = "invalid_trading_address"
            return
        if os.environ.get("HL_VAULT_ADDRESS", "").strip():
            self.status_reason = "vault_execution_not_supported"
            return
        if os.environ.get("HL_PRIVATE_KEY"):
            logger.error("HL_PRIVATE_KEY is disallowed in agent-wallet-only mode")
            self.status_reason = "legacy_private_key_blocked"
            return

        try:
            private_key = load_agent_private_key(secret_provider)
            if not private_key:
                logger.warning(
                    "No agent private key loaded (provider=%s). "
                    "Set HL_AGENT_PRIVATE_KEY or configure secret manager.",
                    secret_provider,
                )
                return

            self.signer = HyperliquidSigner(private_key)
            derived_agent_address = self.signer.address

            # HL_AGENT_WALLET_ADDRESS is authoritative when set.  Validate that
            # the private key actually corresponds to the expected wallet.
            if configured_agent_address:
                if configured_agent_address.lower() != derived_agent_address.lower():
                    logger.error(
                        "AGENT WALLET MISMATCH: HL_AGENT_WALLET_ADDRESS=%s but "
                        "HL_AGENT_PRIVATE_KEY derives address %s. The private key "
                        "does not belong to the configured agent wallet. Update "
                        "HL_AGENT_PRIVATE_KEY on Railway to the key for %s, or "
                        "update HL_AGENT_WALLET_ADDRESS to %s. Live trading DISABLED.",
                        configured_agent_address,
                        derived_agent_address,
                        configured_agent_address,
                        derived_agent_address,
                    )
                    self.signer = None
                    self.agent_wallet_address = configured_agent_address
                    self.public_address = None
                    self.status_reason = "agent_wallet_address_mismatch"
                    return
                logger.info(
                    "HL_AGENT_WALLET_ADDRESS matches signer-derived address (%s)",
                    configured_agent_address,
                )
            else:
                logger.warning(
                    "HL_AGENT_WALLET_ADDRESS not set on Railway. Using signer-derived "
                    "address %s. Set HL_AGENT_WALLET_ADDRESS to enable startup "
                    "validation and catch private-key/wallet mismatches before trading.",
                    derived_agent_address,
                )

            if derived_agent_address.lower() == trading_address.lower():
                raise RuntimeError(
                    "Agent wallet must be different from HL_PUBLIC_ADDRESS trading wallet"
                )

            self.agent_wallet_address = configured_agent_address or derived_agent_address
            self.public_address = trading_address
            self.status_reason = "credentials_loaded"
            logger.info(
                "Agent-wallet credentials loaded (provider=%s agent=%s trading=%s)",
                secret_provider,
                self.agent_wallet_address,
                self.public_address,
            )

            # Verify the agent wallet is actually approved on Hyperliquid.
            # Catches the "User or API Wallet 0x... does not exist" case at
            # startup instead of at first order placement.
            self._verify_agent_wallet_registered()
        except Exception as e:
            logger.error("Failed to load agent-wallet credentials (%s)", type(e).__name__)
            self.signer = None
            self.agent_wallet_address = None
            self.public_address = None
            self.status_reason = "credential_error"

    def _verify_agent_wallet_registered(self) -> None:
        """
        Check with Hyperliquid whether the loaded agent wallet is actually
        registered as an API wallet for HL_PUBLIC_ADDRESS.

        Queries the `extraAgents` field on the user's clearinghouse state —
        each registered API wallet appears there by address.  If the signer
        address is not in that list, log a prominent warning telling the
        operator to approve the wallet in the Hyperliquid UI before trading.
        Missing or unavailable registration is not proof of authority.
        """
        if not self.signer or not self.public_address:
            return
        try:
            data = self.api_manager.post(
                {"type": "extraAgents", "user": self.public_address},
                priority=Priority.NORMAL,
                timeout=10,
            )
            if data is None:
                raise RuntimeError("agent registration unavailable")
            agents = data if isinstance(data, list) else data.get("agents", []) if isinstance(data, dict) else []
            signer_addr = self.signer.address.lower()
            approved = [
                str(a.get("address", "")).lower()
                for a in agents
                if isinstance(a, dict) and a.get("address")
            ]
            if signer_addr in approved:
                logger.info(
                    "Agent wallet %s is registered on Hyperliquid for %s",
                    self.signer.address,
                    self.public_address,
                )
                return
            if not approved:
                logger.warning(
                    "Could not confirm agent wallet registration (empty extraAgents "
                    "response). Signer=%s. Trading account=%s. If orders fail with "
                    "'User or API Wallet does not exist', approve the agent wallet "
                    "in the Hyperliquid UI (Account -> API -> Generate/Approve).",
                    self.signer.address,
                    self.public_address,
                )
                self.signer = None
                self.status_reason = "agent_wallet_registration_unverified"
                return
            logger.error(
                "AGENT WALLET NOT APPROVED: signer %s is NOT in the approved API "
                "wallets for %s. Approved wallets: %s. Live trading DISABLED. "
                "Approve the wallet in the Hyperliquid UI (Account -> API -> Approve) "
                "or update HL_AGENT_PRIVATE_KEY to one that IS approved.",
                self.signer.address,
                self.public_address,
                approved,
            )
            self.signer = None
            self.status_reason = "agent_wallet_not_approved_on_exchange"
        except Exception as exc:
            logger.warning("Agent wallet registration unavailable (%s)", type(exc).__name__)
            self.signer = None
            self.status_reason = "agent_wallet_registration_unverified"

    def _load_asset_index_map(self):
        """Load asset index and szDecimals mapping from Hyperliquid meta endpoint.

        Capturing ``szDecimals`` is essential — it drives both price rounding
        (``max_decimals = 6 - szDecimals`` on perps) and size rounding, and
        without it we emit prices like ``"33.95015"`` that Hyperliquid rejects
        as ``{"error": "Order has invalid price."}``.
        """
        try:
            data = self.api_manager.post(
                {"type": "meta"},
                priority=Priority.LOW,
                timeout=10,
            )
            if isinstance(data, dict) and "universe" in data:
                for idx, coin_data in enumerate(data["universe"]):
                    coin_name = coin_data.get("name", "")
                    if coin_name:
                        self.asset_index_map[coin_name] = idx
                        try:
                            self.sz_decimals_map[coin_name] = int(
                                coin_data.get("szDecimals", 0) or 0
                            )
                        except (TypeError, ValueError):
                            self.sz_decimals_map[coin_name] = 0

                logger.info(
                    "Loaded %d asset indices + szDecimals from meta",
                    len(self.asset_index_map),
                )
            else:
                logger.warning("No 'universe' in meta response")
        except Exception as e:
            logger.error(f"Failed to load asset index map: {e}")

    def is_live_enabled(self) -> bool:
        """Return True when the operator explicitly requested live execution."""
        return bool(self.live_requested)

    def is_deployable(self) -> bool:
        """Return True when the trader can actually submit live orders."""
        return bool(self.live_requested and not self.dry_run and self.signer and self.public_address)

    def _persist_kill_switch_state(self, active: bool, reason: str) -> None:
        """Persist sticky kill-switch state so restarts cannot clear it."""
        _state_atomic_write_json(
            self.kill_switch_state_file,
            _state_kill_switch_payload(active, reason),
            require_dir_or_env="LIVE_KILL_SWITCH_STATE_FILE",
            component="kill-switch",
        )

    def _load_persisted_kill_switch_state(self) -> None:
        """Restore sticky kill-switch state from the previous process."""
        # When the operator has set LIVE_KILL_SWITCH_DISABLED, also clear
        # any persisted active state so a later bypass-off doesn't bring
        # back the previous trip from before the override. Without this,
        # an operator who bypasses, fixes the upstream issue, then turns
        # the bypass back off would silently re-inherit the old kill
        # state.
        if bool(getattr(config, "LIVE_KILL_SWITCH_DISABLED", False)):
            logger.warning(
                "LIVE_KILL_SWITCH_DISABLED=true -- skipping persisted kill-switch "
                "restore. Active state file (if any) will be cleared on next "
                "persist."
            )
            try:
                self._persist_kill_switch_state(False, "operator_bypass_active")
            except Exception:
                pass
            return
        path = self.kill_switch_state_file
        payload = _state_read_json(path, component="kill-switch")
        if payload is None:
            return
        try:
            if isinstance(payload, dict) and payload.get("active"):
                reason = str(payload.get("reason") or f"persisted:{path}")
                if reason.startswith("protective_order_churn:"):
                    coin = reason.split(":", 1)[1] or "UNKNOWN"
                    self._quarantine_protective_churn_coin(
                        coin,
                        key=f"legacy_persisted_kill_switch:{reason}",
                        source="legacy_kill_switch_state",
                        persist=True,
                    )
                    logger.warning(
                        "Auto-clearing legacy persisted protective-order churn "
                        "kill switch (%s). New entries for %s remain blocked, "
                        "but other coins may trade.",
                        reason,
                        self._normalize_coin_key(coin),
                    )
                    self._persist_kill_switch_state(False, f"coin_quarantine:{reason}")
                    return
                if self._should_auto_clear_persisted_kill_switch(reason):
                    if reason == "daily_pnl_refresh_failed":
                        logger.warning(
                            "Auto-clearing legacy persisted kill switch (%s). "
                            "The current code requires a sustained userFills "
                            "failure streak before failing closed; if the API "
                            "is still degraded the kill switch will re-trip.",
                            reason,
                        )
                    else:
                        logger.warning(
                            "Auto-clearing stale persisted kill switch (%s): "
                            "dualwrite is healthy in this process.",
                            reason,
                        )
                    self._persist_kill_switch_state(False, f"auto_cleared:{reason}")
                    return
                with self._state_lock:
                    self.kill_switch_active = True
                    self._kill_switch_reason = reason
                    self.status_reason = "persisted_kill_switch"
                logger.warning(
                    "Persisted kill switch restored (%s). New live entries remain "
                    "blocked until an operator clears the persisted state.",
                    reason,
                )
        except Exception as exc:
            logger.warning("Failed to load kill-switch state from %s: %s", path, exc)

    def _should_auto_clear_persisted_kill_switch(self, reason: str) -> bool:
        """Return True for healed, machine-detectable persisted kill switches.

        Two stale cases can clear themselves here:

        * ``dualwrite_unhealthy:*`` — auto-clears once the dualwrite mirror
          and Postgres are healthy again.
        * ``daily_pnl_refresh_failed`` — pre-threshold versions of this code
          tripped the sticky kill switch on a *single* transient userFills
          failure, which then permanently blocked live entries. The current
          code requires a sustained failure streak
          (``LIVE_DAILY_PNL_REFRESH_FAILURE_THRESHOLD``) before tripping, so
          a single legacy failure no longer warrants a sticky stop. If the
          underlying API is still broken, the threshold guard will re-trip
          the switch after N consecutive failures.

        Legacy ``protective_order_churn:<coin>`` states are handled in
        _load_persisted_kill_switch_state by converting the global stop into
        a coin-level quarantine. Manual, external-file and daily-loss kill
        switches stay sticky until an operator clears them.
        """
        reason = str(reason or "")
        if reason == "daily_pnl_refresh_failed":
            return True
        if not reason.startswith("dualwrite_unhealthy:"):
            return False
        try:
            if db.get_backend_name() != "dualwrite":
                return False
            if not db.dualwrite_is_healthy(
                window_s=self._dualwrite_health_window_s,
                max_failures=self._dualwrite_health_max_failures,
            ):
                return False
            from src.data.db.postgres import check_health as pg_check_health

            return bool(pg_check_health())
        except Exception as exc:
            logger.warning(
                "Could not verify stale dualwrite kill switch is healed; "
                "keeping persisted kill switch active: %s",
                exc,
            )
            return False

    # ── H5: persistent canary counters ──────────────────────────
    _SOURCE_ORDERS_TODAY_KEY = "live_source_orders_today"

    def _load_persisted_source_orders_today(self) -> None:
        """Restore today's per-source entry counts from bot_state.

        Only applies the persisted snapshot when its stored UTC date matches
        today — a stale snapshot from a prior day is discarded and the
        counter starts fresh (matching what _check_daily_reset would do at
        midnight).  H5.
        """
        try:
            snapshot = db.get_bot_state(self._SOURCE_ORDERS_TODAY_KEY)
        except Exception as exc:
            logger.debug("Failed to load persisted source_orders_today: %s", exc)
            return
        if not isinstance(snapshot, dict):
            return
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        stored_date = snapshot.get("date")
        counts = snapshot.get("counts") or {}
        if stored_date != today or not isinstance(counts, dict):
            return
        restored = 0
        with self._state_lock:
            for key, value in counts.items():
                try:
                    ival = int(value)
                except (TypeError, ValueError):
                    continue
                if ival > 0:
                    self._source_orders_today[str(key)] = ival
                    restored += ival
            self.daily_reset_date = today
        if restored:
            logger.info(
                "Restored persisted source_orders_today for %s (%d total entries)",
                today,
                restored,
            )

    def _persist_source_orders_today(self) -> None:
        """Best-effort write of the current per-source counter to bot_state.

        Called after every entry-signal increment and after the midnight
        reset so a crash/restart cannot silently reclaim burned canary
        budget within the same UTC day.  H5.
        """
        try:
            with self._state_lock:
                counts = {k: int(v) for k, v in self._source_orders_today.items() if v}
                date = self.daily_reset_date or datetime.now(timezone.utc).strftime(
                    "%Y-%m-%d"
                )
            db.set_bot_state(
                self._SOURCE_ORDERS_TODAY_KEY,
                {"date": date, "counts": counts},
            )
        except Exception as exc:
            logger.debug("Failed to persist source_orders_today: %s", exc)

    # ── H10: atomic cap check-and-reserve ───────────────────────────────
    # The old "check now, increment on success" pattern had a TOCTOU race:
    # under concurrent signals, multiple threads could all read count=N and
    # all pass max=M — then all increment at commit, overshooting the cap.
    # ``_reserve_entry_slot`` bundles the read/compare/increment under a
    # single ``_state_lock`` acquisition, and ``_release_entry_slot`` is
    # called on any failure path between reservation and commit.
    def _reserve_entry_slot(
        self,
        source_key: str,
        source_policy: Optional[Dict[str, Any]] = None,
    ):
        """Atomically check canary + per-source caps and reserve a slot.

        Returns a tuple (reserved: bool, reason: str).  When ``reserved`` is
        True the counter has been incremented *on behalf of* this signal
        and the caller MUST call ``_release_entry_slot(source_key)`` on any
        failure path that returns before commit (order confirmed success).
        """
        with self._state_lock:
            total = sum(self._source_orders_today.values())
            if self.canary_mode and self.canary_max_signals_per_day > 0:
                if total >= self.canary_max_signals_per_day:
                    self._incr_entry_metric("rejected_canary_cap")
                    return False, (
                        f"canary_cap:{total}/{self.canary_max_signals_per_day}"
                    )
            effective_source_cap = self._effective_live_source_cap(source_policy)
            if effective_source_cap > 0:
                used = self._source_orders_today.get(source_key, 0)
                if used >= effective_source_cap:
                    self._incr_entry_metric("rejected_source_cap")
                    return False, (
                        f"source_cap:{used}/{effective_source_cap}"
                    )
            # Reserve: bump counter under the lock so the next concurrent
            # signal sees the reserved slot and cannot race past the cap.
            self._source_orders_today[source_key] += 1
            return True, "reserved"

    def _release_entry_slot(self, source_key: str) -> None:
        """Release a previously reserved slot (entry failed / rejected)."""
        with self._state_lock:
            current = self._source_orders_today.get(source_key, 0)
            if current <= 1:
                self._source_orders_today.pop(source_key, None)
            else:
                self._source_orders_today[source_key] = current - 1

    # ── E7: persistent order-dedup cache ───────────────────────
    _ORDER_DEDUP_STATE_KEY = "live_order_dedup_cache"

    def _load_persisted_order_dedup_cache(self) -> None:
        """Restore recent order-dedup hashes from bot_state on startup.

        Only entries still inside the dedup window are restored.  If any
        ``in_flight`` or ``timeout`` markers are present we preserve them
        AND log a critical warning — they indicate the previous process
        crashed after sending an order but before confirming the result,
        so the operator MUST run an orphan-fill reconcile before trading.
        """
        try:
            snapshot = db.get_bot_state(self._ORDER_DEDUP_STATE_KEY)
        except Exception as exc:
            logger.debug("Failed to load persisted dedup cache: %s", exc)
            return
        if not isinstance(snapshot, dict):
            return
        now = time.time()
        suspicious = 0
        restored = 0
        with self._order_dedup_lock:
            for action_hash, entry in snapshot.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    ts = float(entry.get("ts", 0) or 0)
                except (TypeError, ValueError):
                    continue
                if ts <= 0 or now - ts > self._ORDER_DEDUP_WINDOW:
                    continue
                payload = entry.get("payload") or {"status": "restored"}
                if isinstance(payload, dict) and payload.get("status") in {
                    "in_flight",
                    "timeout",
                    "post_exception",
                }:
                    suspicious += 1
                self._recent_order_hashes[str(action_hash)] = (ts, payload)
                restored += 1
        if restored:
            logger.warning(
                "Restored %d dedup hashes from prior run (%d unresolved "
                "in-flight/timeout/exception markers)",
                restored,
                suspicious,
            )
        if suspicious:
            self._order_dedup_reconcile_required = True
            self._order_dedup_unresolved_restored = suspicious
            logger.warning(
                "%d order(s) from the prior run are in unresolved state "
                "(in_flight/timeout/post_exception). New entries will remain "
                "blocked until startup reconciliation confirms positions and "
                "open orders are safe.",
                suspicious,
            )

    @staticmethod
    def _is_unresolved_dedup_payload(payload: Any) -> bool:
        return isinstance(payload, dict) and payload.get("status") in {
            "in_flight",
            "timeout",
            "post_exception",
        }

    def _persist_order_dedup_cache(self) -> None:
        """Best-effort write of the current dedup cache to bot_state."""
        try:
            now = time.time()
            with self._order_dedup_lock:
                snapshot = {
                    h: {"ts": ts, "payload": payload}
                    for h, (ts, payload) in self._recent_order_hashes.items()
                    if now - ts <= self._ORDER_DEDUP_WINDOW
                }
            db.set_bot_state(self._ORDER_DEDUP_STATE_KEY, snapshot)
        except Exception as exc:
            logger.debug("Failed to persist dedup cache: %s", exc)

    def _resolve_startup_order_dedup_reconcile(
        self,
        *,
        positions: Optional[List[Dict[str, Any]]],
        protection_summary: Optional[Dict[str, Any]],
    ) -> None:
        """Clear restored unresolved order markers after a safe startup sweep."""
        if not self._order_dedup_reconcile_required:
            return

        summary = dict(protection_summary or {})
        if summary and (
            summary.get("status") != "ok"
            or int(summary.get("failed", 0) or 0) > 0
            or int(summary.get("cancel_failed", 0) or 0) > 0
            or int(summary.get("churn_blocked", 0) or 0) > 0
        ):
            logger.critical(
                "Startup order-dedup reconcile remains blocked: orphan "
                "protection summary is not clean: %s",
                summary,
            )
            return

        open_orders = self.get_open_orders(force_fresh=True)
        if open_orders is None:
            logger.critical(
                "Startup order-dedup reconcile remains blocked: open orders "
                "are unavailable after position reconciliation."
            )
            return

        unknown_open_orders = []
        for order in open_orders:
            if not isinstance(order, dict):
                continue
            if self._classify_protective_leg(order) is None:
                unknown_open_orders.append(order)

        if unknown_open_orders:
            logger.critical(
                "Startup order-dedup reconcile remains blocked: %d non-protective "
                "open order(s) are still resting on the exchange.",
                len(unknown_open_orders),
            )
            return

        cleared = 0
        with self._order_dedup_lock:
            unresolved_hashes = [
                action_hash
                for action_hash, (_ts, payload) in self._recent_order_hashes.items()
                if self._is_unresolved_dedup_payload(payload)
            ]
            for action_hash in unresolved_hashes:
                self._recent_order_hashes.pop(action_hash, None)
                cleared += 1

        self._persist_order_dedup_cache()
        self._order_dedup_reconcile_required = False
        self._order_dedup_unresolved_restored = 0
        logger.info(
            "Startup reconciliation cleared %d unresolved restored order dedup "
            "marker(s); positions=%d open_orders=%d.",
            cleared,
            len(positions or []),
            len(open_orders),
        )

    # ── S3: rolling drawdown tracking ──────────────────────────
    def _equity_peak_key(self) -> str:
        return f"live_equity_peak:hyperliquid:{self.public_address.lower()}"

    def _record_equity_sample(self, equity: Optional[float]) -> None:
        """Append an equity reading to the rolling window and update peak.

        Called from snapshot_balance().  Samples outside the window are
        evicted on each call; peak-since-start is tracked independently so
        a very long run doesn't lose its high water mark to window eviction.
        """
        if equity is None or self._max_drawdown_usd <= 0:
            return
        try:
            equity_f = float(equity)
        except (TypeError, ValueError):
            return
        if not math.isfinite(equity_f) or equity_f < 0:
            return
        now = time.time()
        cutoff = now - self._drawdown_window_s
        persistence_failed = False
        with self._equity_samples_lock:
            while self._equity_samples and self._equity_samples[0][0] < cutoff:
                self._equity_samples.popleft()
            self._equity_samples.append((now, equity_f))
            if equity_f > self._peak_equity_since_start:
                self._peak_equity_since_start = equity_f
                if self.public_address and not self.dry_run:
                    persistence_failed = not db.set_bot_state(self._equity_peak_key(), equity_f)
        if persistence_failed:
            self.activate_kill_switch("equity_peak_persistence_failed", status_reason="equity_peak_unavailable")

    def _current_drawdown_usd(self) -> Tuple[float, float, float]:
        """Return (drawdown_usd, rolling_peak, current_equity).

        ``drawdown_usd`` is positive when the rolling-window peak exceeds
        the latest equity; 0 otherwise.  Returns zeros when no samples are
        available.
        """
        with self._equity_samples_lock:
            if not self._equity_samples:
                return 0.0, 0.0, 0.0
            rolling_peak = max(eq for _, eq in self._equity_samples)
            current = self._equity_samples[-1][1]
        # Use the greater of rolling peak and since-start peak as the
        # reference — otherwise a gradual 30-hour slide would never trip
        # the cap because each new sample slowly becomes the window peak.
        peak = max(rolling_peak, self._peak_equity_since_start)
        return max(0.0, peak - current), peak, current

    def check_drawdown(self) -> bool:
        """Trip kill switch if rolling-window drawdown exceeds the cap.  S3.

        Returns True if the kill switch was activated (or was already
        active).  Disabled when ``LIVE_MAX_DRAWDOWN_USD`` is 0 or unset.
        """
        if self._max_drawdown_usd <= 0:
            return False
        dd, peak, current = self._current_drawdown_usd()
        if dd <= 0 or peak <= 0:
            return False
        if dd >= self._max_drawdown_usd:
            logger.critical(
                "Drawdown limit exceeded: $%.2f (peak=$%.2f, current=$%.2f) "
                ">= cap $%.2f -- tripping kill switch.",
                dd, peak, current, self._max_drawdown_usd,
            )
            self.activate_kill_switch(
                f"drawdown_limit:{dd:.2f}>={self._max_drawdown_usd:.2f}",
                status_reason="drawdown_limit_exceeded",
            )
            return True
        return False

    def _kill_switch_globally_disabled(self) -> bool:
        """Read the operator-controlled master bypass.

        Checked at every gate so flipping ``LIVE_KILL_SWITCH_DISABLED`` in
        env -> config-reload takes effect on the next cycle without a
        process restart. Defaults to False so the bypass must be opted
        into explicitly.
        """
        return bool(getattr(config, "LIVE_KILL_SWITCH_DISABLED", False))

    def activate_kill_switch(
        self,
        reason: str,
        *,
        status_reason: str = "kill_switch_active",
        persist: bool = True,
    ) -> None:
        """Set the sticky kill-switch flag and persist it by default.

        On the first state transition (``not kill_switch_active`` -> active)
        we also fire a Telegram alert so operators see the event even if
        they aren't tailing logs.  C1.  Alert failures are swallowed — the
        kill switch must remain effective even when notifications are
        misconfigured.

        When ``LIVE_KILL_SWITCH_DISABLED=true`` the activation is logged
        but the in-memory flag, the persisted state file, and the
        Telegram alert are all skipped -- live entries continue to flow.
        Operators take full responsibility for safety while the bypass is
        on.
        """
        reason = str(reason or "unspecified")
        if self._kill_switch_globally_disabled():
            logger.critical(
                "Kill switch BYPASSED (LIVE_KILL_SWITCH_DISABLED=true) -- would have "
                "tripped on (%s) status=%s; live entries continue.",
                reason, status_reason,
            )
            with self._state_lock:
                # Keep the public flag clean so all downstream gates see
                # "not active" -- the bypass is the source of truth.
                self.kill_switch_active = False
                self._kill_switch_reason = ""
                self.status_reason = "kill_switch_disabled_by_operator"
            return
        changed = False
        with self._state_lock:
            changed = (not self.kill_switch_active) or self._kill_switch_reason != reason
            self.kill_switch_active = True
            self._kill_switch_reason = reason
            self.status_reason = status_reason
        if changed:
            logger.critical("Kill switch ACTIVATED (%s)", reason)
            try:
                from src.notifications import telegram_bot as tg
                tg.notify_kill_switch_activated(reason, status_reason=status_reason)
            except Exception as alert_exc:
                logger.warning("Kill-switch Telegram alert skipped: %s", alert_exc)
            # Notify v2 dashboard subscribers so the audit + positions tabs
            # repaint without polling. No-op when v2 isn't running.
            try:
                from src.ui.v2.events import publish_event
                publish_event(
                    "kill_switch",
                    transition="activated",
                    reason=reason,
                    status_reason=status_reason,
                )
            except Exception:
                pass
        if persist:
            self._persist_kill_switch_state(True, reason)

    def _kill_switch_is_active(self) -> bool:
        if self._kill_switch_globally_disabled():
            return False
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            return bool(getattr(self, "kill_switch_active", False))
        with lock:
            return bool(self.kill_switch_active)

    def get_kill_switch_state(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of the sticky kill-switch state."""
        disabled = self._kill_switch_globally_disabled()
        lock = getattr(self, "_state_lock", None)
        if lock is None:
            return {
                "active": bool(getattr(self, "kill_switch_active", False)) and not disabled,
                "reason": getattr(self, "_kill_switch_reason", "") or None,
                "status_reason": getattr(self, "status_reason", "") or None,
                "operator_bypass": disabled,
            }
        with lock:
            return {
                "active": bool(self.kill_switch_active) and not disabled,
                "reason": self._kill_switch_reason or None,
                "status_reason": self.status_reason or None,
                "operator_bypass": disabled,
            }

    def operator_clear_kill_switch(self, *, reason: str, operator: str = "operator") -> Dict[str, Any]:
        """Clear the sticky kill switch on explicit operator command.

        Until now the only way to lift a sticky stop was deleting the
        state file out-of-band. This method gives the v2 dashboard a
        safe, audit-logged path:

        * The previous kill-switch state is captured before the clear.
        * The clear is logged at CRITICAL with the supplied reason and
          operator identity so it appears in incident reviews.
        * The persisted state file is overwritten with ``active=False``
          so the bot won't restore the kill switch on next restart.
        * If the underlying problem is still present (daily-loss limit
          exceeded, dualwrite still unhealthy, daily-PnL refresh still
          failing), the next cycle's safety checks will trip the
          switch again -- this is the intended behaviour.

        Returns a snapshot ``{cleared, previous_active, previous_reason,
        ts, operator}``.
        """
        cleared_reason = (reason or "").strip() or "operator-cleared"
        operator_id = (operator or "operator").strip() or "operator"
        previous = self.get_kill_switch_state()
        with self._state_lock:
            self.kill_switch_active = False
            self._kill_switch_reason = ""
            self.status_reason = "operator_cleared"
        logger.critical(
            "Kill switch CLEARED by %s -- previous reason=%s, audit reason=%s",
            operator_id,
            previous.get("reason") or "(none)",
            cleared_reason,
        )
        try:
            self._persist_kill_switch_state(False, f"operator_cleared:{cleared_reason}")
        except Exception as exc:
            logger.warning("Failed to persist kill-switch clear: %s", exc)
        try:
            from src.notifications import telegram_bot as tg
            tg.notify_kill_switch_cleared(
                operator=operator_id,
                previous_reason=previous.get("reason"),
                audit_reason=cleared_reason,
            )
        except Exception as alert_exc:
            logger.debug("Kill-switch clear Telegram alert skipped: %s", alert_exc)
        # Push to v2 dashboard subscribers (audit feed updates live).
        try:
            from src.ui.v2.events import publish_event
            publish_event(
                "kill_switch",
                transition="cleared",
                operator=operator_id,
                previous_reason=previous.get("reason"),
                audit_reason=cleared_reason,
            )
        except Exception:
            pass
        return {
            "cleared": True,
            "previous_active": bool(previous.get("active")),
            "previous_reason": previous.get("reason"),
            "ts": datetime.now(timezone.utc).isoformat(),
            "operator": operator_id,
            "audit_reason": cleared_reason,
        }

    def get_safety_stop_reason(self) -> str:
        """Return the active live-entry stop reason for operator logs."""
        state = self.get_kill_switch_state()
        if state.get("active"):
            reason = str(state.get("reason") or state.get("status_reason") or "active")
            return f"kill_switch_active:{reason}"
        return "daily_loss_limit_exceeded"

    def _safety_stop_rejection_code(self) -> str:
        """Map the current safety stop to the public rejection code."""
        reason = self.get_safety_stop_reason()
        if "daily_loss_limit" in reason:
            return "daily_loss_exceeded"
        return "kill_switch_active"

    def _coerce_signal(self, signal: Union[TradeSignal, Dict[str, Any]]) -> TradeSignal:
        """Accept either TradeSignal or execution dict for safer live mirroring."""
        if isinstance(signal, TradeSignal):
            return signal
        if isinstance(signal, dict):
            return signal_from_execution_dict(signal)
        raise TypeError(f"Unsupported signal type for live execution: {type(signal)}")

    def get_account_state(self, *, force_fresh: bool = False) -> Dict[str, Any]:
        """Fetch raw clearinghouse state for the trading account.

        Parameters
        ----------
        force_fresh : bool
            P0-3 (audit).  Pass True from safety-critical callers
            (fill verification, emergency close, cap/risk checks that
            must see the exchange state AFTER the triggering event).
            The default is False so the dashboard and logging hot path
            keep benefiting from the 10s clearinghouseState TTL.
        """
        if not self.public_address:
            return {}
        try:
            data = self.api_manager.post(
                {"type": "clearinghouseState", "user": self.public_address},
                priority=Priority.HIGH,
                timeout=10,
                force_fresh=force_fresh,
            )
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.error(f"Error getting account state: {e}")
            return {}

    def get_account_value(self) -> Optional[float]:
        """
        Best-effort extraction of live account value.

        Checks perps margin first (clearinghouseState), then spot wallet
        (spotClearinghouseState).  If USDC is in spot but not perps,
        logs a clear message telling the operator to transfer.
        """
        state = self.get_account_state()
        candidates = [
            state.get("marginSummary", {}).get("accountValue"),
            state.get("crossMarginSummary", {}).get("accountValue"),
            state.get("accountValue"),
        ]
        perps_value = None
        for value in candidates:
            try:
                if value is not None:
                    perps_value = float(value)
                    break
            except (TypeError, ValueError):
                continue

        if perps_value and perps_value > 0:
            return perps_value

        # Perps margin is $0 or unavailable — check spot wallet
        spot_usdc = self._get_spot_usdc_balance()
        if spot_usdc is not None and spot_usdc > 0:
            logger.warning(
                "Perps margin is $0 but spot wallet has $%.2f USDC. "
                "Transfer USDC from Spot to Perps in the Hyperliquid UI "
                "(Portfolio -> Transfer -> Spot to Perps) to enable live trading.",
                spot_usdc,
            )
            # Return 0.0 (not None) — the account exists, it's just unfunded for perps
            return 0.0

        # Both are empty/failed
        return perps_value  # 0.0 or None

    def get_wallet_balance(self) -> Optional[float]:
        """Backward-compatible alias for callers expecting wallet balance API."""
        return self.get_account_value()

    @staticmethod
    def _extract_free_margin_from_state(state: Dict[str, Any]) -> Optional[float]:
        return _helpers_extract_free_margin(state)

    def get_free_margin(self) -> Optional[float]:
        """
        Return the free/available perps margin for NEW positions.
        """
        return self._extract_free_margin_from_state(self.get_account_state())

    def _maybe_alert_zero_free_margin(
        self,
        *,
        free_margin: Optional[float],
        perps_margin: Optional[float],
        spot_usdc: Optional[float],
        now: float,
    ) -> None:
        """Emit persistent alerts while the live account has no free margin.

        All balance-alert state (``_last_known_free_margin``,
        ``_free_margin_zero_since_ts``, ``_last_free_margin_alert_ts``) is
        guarded by ``_balance_alert_lock`` so a dashboard read cannot see a
        torn write and two concurrent callers cannot both pass the cooldown
        check simultaneously.  C2.
        """
        lock = getattr(self, "_balance_alert_lock", None)
        if lock is None:
            # Backwards-compat for fake traders built via __new__ that
            # predate C2 — tests patch the attribute dict directly.
            lock = threading.Lock()
            self._balance_alert_lock = lock
        with lock:
            self._last_known_free_margin = free_margin
            if not self.live_requested or self.dry_run or not self.public_address:
                return
            if free_margin is None:
                return

            if free_margin <= 0.0:
                if self._free_margin_zero_since_ts <= 0.0:
                    self._free_margin_zero_since_ts = now
                if self.is_deployable() and not self._kill_switch_is_active():
                    self.status_reason = "no_free_margin_available"
                if (now - self._last_free_margin_alert_ts) < self._free_margin_alert_cooldown_s:
                    return

                zero_for_s = max(0.0, now - self._free_margin_zero_since_ts)
                # Claim the alert slot before releasing the lock so concurrent
                # callers fall into the cooldown branch immediately.
                self._last_free_margin_alert_ts = now

            elif self._free_margin_zero_since_ts > 0.0:
                zero_for_s = max(0.0, now - self._free_margin_zero_since_ts)
                self._free_margin_zero_since_ts = 0.0
                if self.live_requested and self.is_deployable() and self.status_reason == "no_free_margin_available":
                    self.status_reason = "live_ready"
                # Fall through to emit the recovery alert below (outside the lock).
                _emit = "recovered"
            else:
                if self.live_requested and self.is_deployable() and self.status_reason == "no_free_margin_available":
                    self.status_reason = "live_ready"
                return

            if free_margin <= 0.0:
                _emit = "blocked"
            # fallthrough: release lock, do the I/O

        if _emit == "blocked":
            logger.warning(
                "Live free margin is $0.00 - new live entries will be skipped "
                "(perps=$%s, spot=$%s, canary_cap=$%.2f, zero_for=%.0fs).",
                f"{perps_margin:.2f}" if perps_margin is not None else "n/a",
                f"{spot_usdc:.2f}" if spot_usdc is not None else "n/a",
                self.max_order_usd,
                zero_for_s,
            )
            try:
                from src.notifications import telegram_bot as tg

                if tg.is_configured():
                    tg.notify_live_margin_blocked(
                        free_margin=free_margin,
                        perps_margin=perps_margin,
                        spot_usdc=spot_usdc,
                        max_order_usd=self.max_order_usd,
                        zero_for_seconds=zero_for_s,
                    )
            except Exception as exc:
                logger.warning("Free-margin alert skipped: %s", exc)
            return

        # _emit == "recovered"
        logger.info(
            "Live free margin restored to $%.2f after %.0fs - live mirroring can resume.",
            free_margin,
            zero_for_s,
        )
        try:
            from src.notifications import telegram_bot as tg

            if tg.is_configured():
                tg.notify_live_margin_blocked(
                    free_margin=free_margin,
                    perps_margin=perps_margin,
                    spot_usdc=spot_usdc,
                    max_order_usd=self.max_order_usd,
                    zero_for_seconds=zero_for_s,
                    resolved=True,
                )
        except Exception as exc:
            logger.warning("Free-margin recovery alert skipped: %s", exc)

    def _get_spot_usdc_balance(self) -> Optional[float]:
        """Fetch USDC balance from the spot wallet."""
        if not self.public_address:
            return None
        try:
            data = self.api_manager.post(
                {"type": "spotClearinghouseState", "user": self.public_address},
                priority=Priority.HIGH,
                timeout=10,
            )
            if not isinstance(data, dict):
                return None
            for bal in data.get("balances", []):
                if bal.get("coin") == "USDC":
                    return float(bal.get("total", 0) or 0)
            return 0.0
        except Exception as e:
            logger.debug("Error checking spot balance: %s", e)
            return None

    def snapshot_balance(self, log: bool = True) -> Dict[str, Optional[float]]:
        """
        Refresh the cached wallet balance snapshot (perps + spot + total).

        This is the canonical place the bot fetches and caches the live
        wallet state.  Called periodically from the fast cycle so the
        dashboard, logs, and audit trail all see a consistent view.

        Args:
            log: When True, emit an INFO log at most once every
                 self._balance_log_interval_s (default 5 min) so operators
                 can see balance updates without spamming the log.

        Returns:
            Dict with keys: perps_margin, spot_usdc, total, timestamp.
        """
        perps = None
        free_margin = None
        try:
            if self.public_address:
                data = self.api_manager.post(
                    {"type": "clearinghouseState", "user": self.public_address},
                    priority=Priority.HIGH,
                    timeout=10,
                )
                if isinstance(data, dict):
                    margin_summary = data.get("marginSummary", {}) or {}
                    value = margin_summary.get("accountValue")
                    perps = float(value) if value is not None else None
                    free_margin = self._extract_free_margin_from_state(data)
        except Exception as e:
            logger.debug("snapshot_balance: perps fetch error: %s", e)
            perps = None
            free_margin = None

        spot = self._get_spot_usdc_balance()
        total: Optional[float]
        if perps is None and spot is None:
            total = None
        else:
            total = float(perps or 0) + float(spot or 0)

        now = time.time()
        self._last_balance_snapshot = {
            "perps_margin": perps,
            "free_margin": free_margin,
            "spot_usdc": spot,
            "total": total,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._maybe_alert_zero_free_margin(
            free_margin=free_margin,
            perps_margin=perps,
            spot_usdc=spot,
            now=now,
        )

        # S3: record equity and trip kill switch if rolling drawdown exceeds
        # LIVE_MAX_DRAWDOWN_USD.  ``total`` is the right signal here (perps +
        # spot) — an operator who drains perps to cover a loss should still
        # see the aggregate drop reflected in the drawdown calc.  Guarded by
        # the env var so dry-run/test setups without it configured are no-ops.
        if perps is not None and spot is not None and self._max_drawdown_usd > 0:
            try:
                self._record_equity_sample(total)
                self.check_drawdown()
            except Exception as dd_exc:
                logger.error("Drawdown bookkeeping failed: %s", dd_exc)
                if not self.dry_run:
                    self.activate_kill_switch("equity_tracking_failed", status_reason="equity_peak_unavailable")

        if log and (now - self._last_balance_log_ts) >= self._balance_log_interval_s:
            self._last_balance_log_ts = now
            logger.info(
                "Wallet balance: perps=$%s, free=$%s, spot=$%s, total=$%s",
                f"{perps:.2f}" if perps is not None else "n/a",
                f"{free_margin:.2f}" if free_margin is not None else "n/a",
                f"{spot:.2f}" if spot is not None else "n/a",
                f"{total:.2f}" if total is not None else "n/a",
            )

        # Periodic cleanup of stale order dedup hashes (runs during idle periods
        # when no orders trigger the at-order-time cleanup).
        if now - self._last_hash_cleanup_ts > self._HASH_CLEANUP_INTERVAL:
            self._last_hash_cleanup_ts = now
            with self._order_dedup_lock:
                stale = [h for h, (ts, _) in self._recent_order_hashes.items()
                         if now - ts > self._ORDER_DEDUP_WINDOW]
                for h in stale:
                    self._recent_order_hashes.pop(h, None)

        return self._last_balance_snapshot

    def get_balance_snapshot(self) -> Dict[str, Optional[float]]:
        """Return the most recent balance snapshot (cached, no API call)."""
        return dict(self._last_balance_snapshot)

    @staticmethod
    def _coerce_float(value: Any, default: float = 0.0) -> float:
        return _helpers_coerce_float(value, default)

    def _normalize_position(self, pos: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten Hyperliquid position payload into a consistent dict shape.

        The clearinghouseState endpoint returns positions shaped like::

            {
              "position": {
                "coin": "BTC",
                "szi": "0.001",
                "entryPx": "67000",
                "unrealizedPnl": "1.23",
                "leverage": {"type": "cross", "value": 5},  # DICT, not scalar
                "positionValue": "67",
                ...
              },
              "type": "oneWay"
            }

        Every numeric field must be coerced through ``_coerce_float`` to
        handle the string-vs-number-vs-dict polymorphism without
        crashing.
        """
        pos_info = pos.get("position", pos) if isinstance(pos, dict) else {}
        size = self._coerce_float(pos_info.get("szi", pos_info.get("size", 0)))
        entry_px = self._coerce_float(
            pos_info.get("entryPx", pos_info.get("entry_price", 0))
        )
        unrealized = self._coerce_float(
            pos_info.get("unrealizedPnl", pos_info.get("unrealized_pnl", 0))
        )
        leverage = self._coerce_float(
            pos_info.get("leverage", pos_info.get("lev", 1)),
            default=1.0,
        )
        if leverage <= 0:
            leverage = 1.0
        leverage_info = pos_info.get("leverage", {})
        is_cross = bool(getattr(self, "_default_leverage_is_cross", True))
        if isinstance(leverage_info, dict):
            leverage_type = str(leverage_info.get("type", "cross")).strip().lower()
            if leverage_type:
                is_cross = leverage_type != "isolated"
        coin = str(pos_info.get("coin", "") or "")
        leverage_cache = getattr(self, "_exchange_leverage_cache", None)
        margin_mode_cache = getattr(self, "_exchange_margin_mode_cache", None)
        if coin and isinstance(leverage_cache, dict) and isinstance(margin_mode_cache, dict):
            leverage_cache[coin] = max(1, int(math.floor(leverage + 0.5)))
            margin_mode_cache[coin] = bool(is_cross)
        return {
            "coin": coin,
            "size": abs(size),
            "szi": size,
            "side": "long" if size > 0 else "short",
            "entry_price": entry_px,
            "entryPx": entry_px,
            "unrealized_pnl": unrealized,
            "unrealizedPnl": unrealized,
            "leverage": leverage,
            "is_cross": is_cross,
            "raw": pos,
        }

    def get_firewall_positions(self) -> Optional[List[Dict[str, Any]]]:
        """Return fresh normalized live positions in the format the firewall expects."""
        try:
            return self.get_positions(force_fresh=True)
        except TypeError:
            return self.get_positions()

    def _get_asset_index(self, coin: str) -> Optional[int]:
        """Get asset index for a coin."""
        idx = self.asset_index_map.get(coin)
        if idx is None:
            logger.warning(f"Asset index not found for {coin}")
        return idx

    @staticmethod
    def _signal_source_key(signal: TradeSignal) -> str:
        return _helpers_signal_source_key(signal)

    @staticmethod
    def _signal_side_value(signal: TradeSignal) -> str:
        return _helpers_signal_side_value(signal)

    def _get_source_policy(self, signal: TradeSignal) -> Dict[str, Any]:
        source_key = self._signal_source_key(signal)
        scorer = getattr(getattr(self.firewall, "agent_scorer", None), "get_source_policy", None)
        if not scorer:
            return {
                "source_key": source_key,
                "status": "unknown",
                "blocked": False,
                "dynamic_weight": 0.0,
                "min_confidence": 0.0,
            }
        try:
            policy = scorer(source_key) or {}
        except Exception as exc:
            logger.debug("LiveTrader source policy lookup failed for %s: %s", source_key, exc)
            policy = {}
        policy = dict(policy)
        policy.setdefault("source_key", source_key)
        policy.setdefault("status", "unknown")
        policy.setdefault("blocked", False)
        return policy

    def _effective_live_source_cap(self, policy: Optional[Dict[str, Any]]) -> int:
        """Combine static live source caps with allocator-driven caps."""
        configured_cap = int(self.max_orders_per_source_per_day or 0)
        policy = dict(policy or {})
        policy_cap = int(policy.get("max_signals_per_day", 0) or 0)
        if configured_cap > 0 and policy_cap > 0:
            status = str(policy.get("status", "") or "").strip().lower()
            if (
                self.dynamic_source_caps_allow_static_expansion
                and status == "active"
                and policy_cap > configured_cap
            ):
                return policy_cap
            return min(configured_cap, policy_cap)
        return configured_cap or policy_cap

    @staticmethod
    def _resolve_signal_stop_roe_pct(signal: TradeSignal) -> float:
        return _helpers_resolve_signal_stop_roe_pct(signal)

    def _store_sizing_explanation(self, explanation: Dict[str, Any]) -> None:
        explanation = dict(explanation)
        explanation.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        with self._state_lock:
            self._last_sizing_explanation = explanation

    def _apply_risk_based_live_sizing(
        self,
        signal: TradeSignal,
        *,
        source_policy: Optional[Dict[str, Any]] = None,
    ) -> TradeSignal:
        """Size live entries from risk-at-stop instead of token price distance.

        The target notional is derived from:
          equity * LIVE_RISK_PER_TRADE_PCT / signal_stop_roe
        then bounded by free margin and the existing hard order cap.
        """
        if not self.risk_sizing_enabled:
            self._store_sizing_explanation({"enabled": False, "reason": "disabled"})
            return signal

        coin = str(getattr(signal, "coin", "") or "")
        def _fail_closed(reason: str, **extra: Any) -> TradeSignal:
            explanation = {
                "enabled": True,
                "coin": coin,
                "reason": reason,
                "blocked": True,
                **extra,
            }
            self._store_sizing_explanation(explanation)
            logger.warning(
                "Live risk sizing blocked %s entry: %s %s",
                coin or "(unknown)",
                reason,
                extra,
            )
            adjusted_signal = copy.deepcopy(signal)
            adjusted_signal.size = 0.0
            adjusted_signal.position_pct = 0.0
            context = dict(adjusted_signal.context or {})
            context["live_sizing"] = explanation
            adjusted_signal.context = context
            return adjusted_signal

        mid = self._get_mid_price(coin)
        if not mid or mid <= 0:
            if not self.dry_run:
                return _fail_closed("mid_unavailable")
            self._store_sizing_explanation({"enabled": True, "coin": coin, "reason": "mid_unavailable"})
            return signal

        equity = self.get_account_value()
        free_margin = self.get_free_margin()
        if equity is None or equity <= 0:
            equity = free_margin
        if free_margin is None or free_margin <= 0:
            if not self.dry_run:
                return _fail_closed(
                    "free_margin_unavailable",
                    equity=equity,
                    free_margin=free_margin,
                )
            free_margin = equity
        if equity is None or equity <= 0 or free_margin is None or free_margin <= 0:
            if not self.dry_run:
                return _fail_closed(
                    "margin_unavailable",
                    equity=equity,
                    free_margin=free_margin,
                )
            self._store_sizing_explanation(
                {"enabled": True, "coin": coin, "reason": "margin_unavailable", "equity": equity, "free_margin": free_margin}
            )
            return signal

        leverage = max(float(getattr(signal, "leverage", 1.0) or 1.0), 1.0)
        # ★ H33 FIX: previously the floor was 0.001 (= 0.1% ROE).  With
        # target_margin = risk_budget / stop_roe, a $100 risk_budget at the
        # 0.001 floor produces a $100,000 target margin -- 1000x the
        # intended risk.  A signal with a malformed/missing stop got sized
        # roughly that much above ceiling.  Raise the floor to 0.01 (1% ROE
        # min stop) so a corrupt signal can blow through risk-per-trade by
        # at most 10x rather than 1000x, and log loudly when the floor is
        # actually hit so the bad signals surface in production logs.
        raw_stop_roe_pct = float(self._resolve_signal_stop_roe_pct(signal))
        stop_roe_pct = max(raw_stop_roe_pct, 0.01)
        if raw_stop_roe_pct < 0.01:
            logger.warning(
                "Signal stop_roe_pct=%.6f below safety floor (0.01) for %s -- "
                "applying floor.  This usually indicates a missing or "
                "malformed risk_policy.stop_roe_pct upstream.",
                raw_stop_roe_pct, getattr(signal, "coin", "?"),
            )
        confidence = max(0.0, min(float(getattr(signal, "confidence", 0.5) or 0.5), 1.0))
        policy = dict(source_policy or {})
        source_multiplier = max(0.0, float(policy.get("size_multiplier", 1.0) or 1.0))
        confidence_multiplier = 0.50 + (0.50 * confidence)
        risk_budget_usd = (
            float(equity)
            * max(float(self.live_risk_per_trade_pct or 0.0), 0.0)
            * confidence_multiplier
            * source_multiplier
        )
        max_margin_usd = float(free_margin) * max(float(self.live_max_margin_per_order_pct or 0.0), 0.0)
        if max_margin_usd <= 0:
            max_margin_usd = float(free_margin)

        target_margin_usd = risk_budget_usd / stop_roe_pct if stop_roe_pct > 0 else 0.0
        target_margin_usd = min(target_margin_usd, max_margin_usd, float(free_margin))
        if self.live_min_margin_per_order_usd > 0:
            target_margin_usd = max(target_margin_usd, min(self.live_min_margin_per_order_usd, max_margin_usd))

        target_notional_usd = max(0.0, target_margin_usd * leverage)
        if self.max_order_usd and self.max_order_usd > 0:
            target_notional_usd = min(target_notional_usd, float(self.max_order_usd))
            target_margin_usd = target_notional_usd / leverage

        if target_notional_usd <= 0:
            self._store_sizing_explanation(
                {
                    "enabled": True,
                    "coin": coin,
                    "reason": "zero_target_notional",
                    "equity": round(float(equity), 4),
                    "free_margin": round(float(free_margin), 4),
                    "stop_roe_pct": round(stop_roe_pct, 6),
                }
            )
            return signal

        pre_size = float(getattr(signal, "size", 0.0) or 0.0)
        pre_notional = pre_size * mid
        adjusted = copy.deepcopy(signal)
        adjusted.size = target_notional_usd / mid
        adjusted.position_pct = target_margin_usd / max(float(equity), 1e-9)

        explanation = {
            "enabled": True,
            "reason": "risk_at_stop",
            "coin": coin,
            "side": self._signal_side_value(adjusted),
            "mid": round(float(mid), 6),
            "equity": round(float(equity), 4),
            "free_margin": round(float(free_margin), 4),
            "leverage": round(leverage, 4),
            "stop_roe_pct": round(stop_roe_pct, 6),
            "risk_per_trade_pct": round(float(self.live_risk_per_trade_pct or 0.0), 6),
            "risk_budget_usd": round(risk_budget_usd, 4),
            "confidence_multiplier": round(confidence_multiplier, 4),
            "source_multiplier": round(source_multiplier, 4),
            "max_margin_usd": round(max_margin_usd, 4),
            "target_margin_usd": round(target_margin_usd, 4),
            "target_notional_usd": round(target_notional_usd, 4),
            "pre_notional_usd": round(pre_notional, 4),
            "size": round(float(adjusted.size or 0.0), 10),
        }
        context = dict(adjusted.context or {})
        context["live_sizing"] = explanation
        adjusted.context = context
        self._store_sizing_explanation(explanation)
        logger.info(
            "Live risk sizing %s %s: margin=$%.2f notional=$%.2f "
            "(risk=$%.2f, stop=%.2f%% ROE, lev=%.1fx, pre=$%.2f)",
            coin,
            self._signal_side_value(adjusted),
            target_margin_usd,
            target_notional_usd,
            risk_budget_usd,
            stop_roe_pct * 100.0,
            leverage,
            pre_notional,
        )
        return adjusted

    def _find_same_side_position(
        self,
        signal: TradeSignal,
        open_positions: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        positions = open_positions
        if positions is None:
            try:
                positions = self.get_positions(force_fresh=True)
            except TypeError:
                positions = self.get_positions()
        if not positions:
            return None

        coin = str(getattr(signal, "coin", "") or "").upper()
        side = self._signal_side_value(signal)
        for pos in positions:
            if str(pos.get("coin", "") or "").upper() != coin:
                continue
            if str(pos.get("side", "") or "").strip().lower() != side:
                continue
            size = abs(self._coerce_float(pos.get("size", pos.get("szi", 0))))
            if size <= 0:
                continue
            return pos
        return None

    def _signed_position_size_from_positions(
        self,
        coin: str,
        positions: Optional[List[Dict[str, Any]]],
    ) -> Optional[float]:
        return _helpers_signed_position_size(coin, positions)

    def _refresh_external_kill_switch(self) -> bool:
        """
        External kill-switch hook.

        Triggers when either:
          - env LIVE_EXTERNAL_KILL_SWITCH is truthy (1/true/on/yes)
          - LIVE_EXTERNAL_KILL_SWITCH_FILE exists and is non-empty/truthy
        """
        reason = ""

        env_val = os.environ.get(self.external_kill_switch_env, "").strip().lower()
        if env_val in {"1", "true", "yes", "on"}:
            reason = f"env:{self.external_kill_switch_env}"

        if not reason and self.external_kill_switch_file:
            try:
                if os.path.exists(self.external_kill_switch_file):
                    with open(self.external_kill_switch_file, "r", encoding="utf-8") as handle:
                        content = handle.read().strip().lower()
                    if not content or content in {"1", "true", "yes", "on", "kill"}:
                        reason = f"file:{self.external_kill_switch_file}"
            except Exception as exc:
                logger.warning(
                    "Failed to evaluate external kill switch file %s: %s",
                    self.external_kill_switch_file,
                    exc,
                )

        if reason:
            self.activate_kill_switch(reason, status_reason="external_kill_switch")
            return True
        return False

    def _incr_entry_metric(self, key: str, n: int = 1) -> None:
        """Thread-safe increment on ``_entry_metrics`` (C12).

        The dashboard thread snapshots ``_entry_metrics`` via
        ``_get_health_dict`` while holding ``_state_lock``.  This helper
        takes the same lock on the write path so a concurrent snapshot
        cannot see the dict while a new key is being inserted.
        """
        with self._state_lock:
            self._entry_metrics[key] += n

    @staticmethod
    def _make_cloid(*salt_parts: Any) -> str:
        return _helpers_make_cloid(*salt_parts)

    def _check_daily_reset(self):
        """Reset daily counters at midnight UTC."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.daily_reset_date:
            with self._state_lock:
                self.daily_reset_date = today
                self.daily_pnl = 0.0
                self.daily_realized_pnl = 0.0
                self.daily_unrealized_pnl = 0.0
                self.orders_today = 0
                self.fills_today = 0
                self._source_orders_today.clear()
                self._entry_metrics.clear()
            logger.info("Daily counters reset")
            # H5: overwrite the persisted snapshot with the fresh (empty)
            # state so a restart right after midnight doesn't resurrect
            # yesterday's counts.
            self._persist_source_orders_today()
            # Kill-switch state is sticky across day boundaries and restarts.
            self._refresh_external_kill_switch()

    def _check_dualwrite_health(self) -> bool:
        """Trip the kill switch when dualwrite Postgres mirroring falls behind.

        H4 (audit): ``DualWriteAdapter`` swallows Postgres mirror
        failures to keep SQLite-authoritative writes going through.
        That silence is fine for a single blip, dangerous across a
        sustained outage — the operator thinks they have an audit
        ledger on Postgres while it's been drifting for hours.  This
        check converts the rolling failure window into an explicit
        kill-switch trip so scaled live trading halts instead of
        accumulating unreplicated writes.

        Returns ``True`` when the guard fired (kill switch activated)
        this call.  Returns ``False`` when the backend is healthy, when
        dualwrite isn't the active backend, or when we've already
        tripped once for the current unhealthy episode.
        """
        # Only meaningful when live execution is enabled on dualwrite.
        if not self.live_requested or self.dry_run:
            return False
        try:
            if db.get_backend_name() != "dualwrite":
                return False
        except Exception as exc:
            # If the backend can't be introspected we don't want the
            # check itself to crash the trading loop — fail open.
            # ★ M40 FIX: previously failed silently, hiding how often the
            # dualwrite health gate was disabled by an introspection bug.
            # Increment a counter and log a WARN so operators see the
            # frequency of fail-opens and can investigate before they
            # cumulatively erode the H4 protection.
            self._dualwrite_introspection_fail_count = getattr(
                self, "_dualwrite_introspection_fail_count", 0
            ) + 1
            logger.warning(
                "dualwrite backend introspection failed (fail-open count=%d): %s",
                self._dualwrite_introspection_fail_count, exc,
            )
            return False
        try:
            healthy = db.dualwrite_is_healthy(
                window_s=self._dualwrite_health_window_s,
                max_failures=self._dualwrite_health_max_failures,
            )
        except Exception as exc:
            logger.warning("dualwrite health probe failed: %s", exc)
            return False
        if healthy:
            # Reset the one-shot flag so a fresh outage trips again.
            self._dualwrite_unhealthy_tripped = False
            return False
        if self._dualwrite_unhealthy_tripped:
            return False
        self._dualwrite_unhealthy_tripped = True
        stats: dict = {}
        try:
            stats = db.get_dualwrite_stats() or {}
        except Exception:
            pass
        reason = (
            f"dualwrite_unhealthy:recent_failures="
            f"{stats.get('recent_failures_5m', '?')}:"
            f"total_failed={stats.get('pg_writes_failed', '?')}"
        )
        logger.critical(
            "H4 GATE: dualwrite Postgres mirror unhealthy (%s failures in %.0fs, "
            "threshold=%d).  Last error: %s.  Activating kill switch.",
            stats.get("recent_failures_5m", "?"),
            self._dualwrite_health_window_s,
            self._dualwrite_health_max_failures,
            (stats.get("pg_last_error") or "(unknown)")[:160],
        )
        try:
            self.activate_kill_switch(
                reason,
                status_reason="dualwrite_unhealthy",
            )
        except Exception as exc:
            logger.critical(
                "activate_kill_switch failed during dualwrite health trip: %s", exc,
            )
        return True

    def check_daily_loss(self, refresh_from_fills: bool = False) -> bool:
        """
        Check if daily loss limit exceeded.

        Returns:
            True if loss > limit (triggers kill switch)
        """
        self._check_daily_reset()
        if self._refresh_external_kill_switch():
            return True
        # H4 (audit): surface sustained dualwrite mirror failure to the
        # same safety cadence as the daily-loss circuit breaker.  A trip
        # here activates the kill switch directly; the rest of the
        # function will then see ``_kill_switch_is_active`` and bail.
        self._check_dualwrite_health()
        if refresh_from_fills:
            try:
                self.update_daily_pnl_from_fills(trigger_check=False)
            except TypeError:
                # Backward compatibility for tests/monkeypatches using the old signature.
                self.update_daily_pnl_from_fills()
        if self._kill_switch_is_active():
            return True

        with self._state_lock:
            daily_pnl = self.daily_pnl
        if daily_pnl < -self.max_daily_loss:
            logger.warning(f"⚠️  Daily loss limit exceeded: ${abs(daily_pnl):.2f} > ${self.max_daily_loss:.2f}")
            self.activate_kill_switch(
                f"daily_loss_limit:{abs(daily_pnl):.2f}>{self.max_daily_loss:.2f}",
                status_reason="daily_loss_limit_exceeded",
            )
            return True

        return False

    def reconcile_positions(self):
        """
        Compare exchange positions vs local state and protect orphans.

        Logs discrepancies so the operator knows if the bot's view
        of the world differs from reality, then places SL/TP on any
        position that lacks protective orders (e.g., positions opened
        by a previous run that crashed during verify_fill, leaving SL/TP
        un-placed).
        """
        logger.info("Reconciling positions with exchange...")
        if not self.dry_run and self.public_address:
            try:
                journal = self._durable_order_journal()
                self._recover_durable_orders(journal)
                count = len(journal.unresolved())
                if count:
                    logger.critical("New entries blocked: %d durable order submission(s) unresolved", count)
            except Exception:
                logger.exception("Could not verify durable order submissions; continuing exit reconciliation")
        try:
            exchange_positions = self.get_positions()
            if exchange_positions is None:
                logger.warning(
                    "Position reconciliation skipped: exchange positions unavailable. "
                    "Will not assume a clean state while the account snapshot is degraded."
                )
                return
            active_coins = []
            unprotected = []
            protection_summary: Optional[Dict[str, Any]] = None

            for pos in exchange_positions:
                coin = pos.get("coin", "")
                # _normalize_position already coerces everything; these
                # are safe scalars now.
                size = self._coerce_float(pos.get("szi", pos.get("size", 0)))
                entry_px = self._coerce_float(
                    pos.get("entry_price", pos.get("entryPx", 0))
                )
                unrealized_pnl = self._coerce_float(
                    pos.get("unrealized_pnl", pos.get("unrealizedPnl", 0))
                )

                if abs(size) > 0 and coin:
                    side = "long" if size > 0 else "short"
                    active_coins.append(coin)
                    logger.info(
                        f"EXISTING POSITION found: {side.upper()} {coin} "
                        f"size={abs(size)} entry=${entry_px:,.2f} "
                        f"uPnL=${unrealized_pnl:+,.2f}"
                    )
                    unprotected.append(pos)

            if active_coins:
                logger.info(
                    f"Reconciliation: {len(active_coins)} open positions found on "
                    f"exchange: {', '.join(active_coins)}. These will be tracked."
                )
                # Place SL/TP for any position that doesn't already have
                # protective reduce-only orders.  This catches the class
                # of bugs where verify_fill crashed (float(dict) leverage)
                # and SL/TP placement was skipped — leaving real money
                # on the exchange with no downside protection.
                protection_summary = self.protect_orphaned_positions(unprotected)
            else:
                logger.info("Reconciliation: no open positions on exchange (clean state)")
                protection_summary = {"status": "ok", "protected": 0, "skipped": 0, "failed": 0}

            self._resolve_startup_order_dedup_reconcile(
                positions=exchange_positions,
                protection_summary=protection_summary,
            )

        except Exception as e:
            logger.error(f"Position reconciliation failed: {e}")
            logger.warning(
                "Could not verify exchange state on startup. "
                "Proceeding with caution -- monitor positions manually."
            )

    def _store_orphan_protection_summary(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        summary = dict(summary)
        summary.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        with self._state_lock:
            self._last_orphan_protection_summary = summary
        return summary

    def _protective_attempt_key(
        self,
        coin: str,
        side: str,
        entry_price: float,
        size: float,
    ) -> str:
        return f"{str(coin).upper()}:{side}:{entry_price:.8g}:{size:.8g}"

    _PROTECTIVE_ATTEMPT_STATE_KEY = "live_protective_attempt_history"
    _PROTECTIVE_CHURN_QUARANTINE_STATE_KEY = "live_protective_churn_quarantine"

    @staticmethod
    def _normalize_coin_key(coin: Any) -> str:
        return _helpers_normalize_coin_key(coin)

    def _persist_protective_churn_quarantine(self) -> None:
        """Persist coin-level protective churn quarantine across restarts."""
        try:
            with self._state_lock:
                quarantined = dict(getattr(self, "_protective_churn_quarantined_coins", {}) or {})
            db.set_bot_state(
                self._PROTECTIVE_CHURN_QUARANTINE_STATE_KEY,
                {
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "coins": quarantined,
                },
            )
        except Exception as exc:
            logger.debug("Failed to persist protective churn quarantine: %s", exc)

    def _load_persisted_protective_churn_quarantine(self) -> None:
        """Restore coin-level quarantine without globally stopping live trading."""
        try:
            snapshot = db.get_bot_state(self._PROTECTIVE_CHURN_QUARANTINE_STATE_KEY)
        except Exception as exc:
            logger.debug("Failed to load protective churn quarantine: %s", exc)
            return
        if not isinstance(snapshot, dict):
            return
        raw = snapshot.get("coins", snapshot)
        if not isinstance(raw, dict):
            return
        restored = {}
        for coin, payload in raw.items():
            coin_key = self._normalize_coin_key(coin)
            if not coin_key:
                continue
            restored[coin_key] = dict(payload or {}) if isinstance(payload, dict) else {}
        if not restored:
            return
        with self._state_lock:
            self._protective_churn_quarantined_coins.update(restored)
            self._protective_churn_trips = max(
                int(getattr(self, "_protective_churn_trips", 0) or 0),
                len(restored),
            )
        logger.warning(
            "Restored protective-order churn quarantine for coin(s): %s. "
            "Those coins are blocked from new live entries until protection is healthy.",
            ", ".join(sorted(restored)),
        )

    def _quarantine_protective_churn_coin(
        self,
        coin: str,
        key: str,
        *,
        source: str = "orphan_protection",
        persist: bool = True,
    ) -> bool:
        coin_key = self._normalize_coin_key(coin)
        if not coin_key:
            return False
        now = datetime.now(timezone.utc).isoformat()
        with self._state_lock:
            quarantined = getattr(self, "_protective_churn_quarantined_coins", {})
            already = coin_key in quarantined
            quarantined[coin_key] = {
                "reason": f"protective_order_churn:{coin_key}",
                "attempt_key": key,
                "source": source,
                "updated_at": now,
            }
            self._protective_churn_quarantined_coins = quarantined
            if not already:
                self._protective_churn_trips = int(getattr(self, "_protective_churn_trips", 0) or 0) + 1
        if persist:
            self._persist_protective_churn_quarantine()
        return not already

    def _clear_protective_churn_quarantine(self, coin: str, reason: str) -> None:
        coin_key = self._normalize_coin_key(coin)
        if not coin_key:
            return
        with self._state_lock:
            quarantined = getattr(self, "_protective_churn_quarantined_coins", {})
            removed = quarantined.pop(coin_key, None)
        if removed is None:
            return
        logger.warning(
            "Cleared protective-order churn quarantine for %s: %s",
            coin_key,
            reason,
        )
        self._persist_protective_churn_quarantine()

    def _is_protective_churn_quarantined(self, coin: Any) -> bool:
        coin_key = self._normalize_coin_key(coin)
        if not coin_key:
            return False
        with self._state_lock:
            return coin_key in getattr(self, "_protective_churn_quarantined_coins", {})

    def _release_absent_protective_churn_quarantines(self, positions: List[Dict[str, Any]]) -> None:
        active = {self._normalize_coin_key(pos.get("coin")) for pos in positions if pos.get("coin")}
        with self._state_lock:
            quarantined = set(getattr(self, "_protective_churn_quarantined_coins", {}).keys())
        for coin in sorted(quarantined - active):
            self._clear_protective_churn_quarantine(coin, "position_absent")

    def _load_persisted_protective_attempt_history(self) -> None:
        """Restore recent fallback SL/TP attempts from bot_state.

        This is the restart-safe half of the protective churn guard.  If a
        fresh process cannot classify existing exchange orders, it must not
        blindly stack another fallback bracket for the same unchanged position.
        """
        try:
            snapshot = db.get_bot_state(self._PROTECTIVE_ATTEMPT_STATE_KEY)
        except Exception as exc:
            logger.debug("Failed to load protective attempt history: %s", exc)
            return
        if not isinstance(snapshot, dict):
            return

        raw_attempts = snapshot.get("attempts", snapshot)
        if not isinstance(raw_attempts, dict):
            return

        now = time.time()
        cutoff = now - self._protective_repeat_window_s
        restored_keys = 0
        restored_attempts = 0
        with self._state_lock:
            for key, values in raw_attempts.items():
                if not isinstance(key, str):
                    continue
                if isinstance(values, dict):
                    values = values.get("timestamps", [])
                if not isinstance(values, list):
                    continue
                filtered: List[float] = []
                for value in values:
                    try:
                        ts = float(value)
                    except (TypeError, ValueError):
                        continue
                    # Keep only plausible timestamps inside the current guard
                    # window.  A small future allowance tolerates clock skew.
                    if cutoff <= ts <= now + 60.0:
                        filtered.append(ts)
                if not filtered:
                    continue
                self._protective_attempt_history[key] = deque(sorted(filtered))
                restored_keys += 1
                restored_attempts += len(filtered)
        if restored_attempts:
            logger.warning(
                "Restored %d recent protective fallback attempt(s) across %d "
                "position key(s); duplicate fallback brackets will be blocked.",
                restored_attempts,
                restored_keys,
            )

    def _persist_protective_attempt_history(self) -> None:
        """Best-effort persistence for restart-safe protective churn guard."""
        try:
            now = time.time()
            cutoff = now - self._protective_repeat_window_s
            with self._state_lock:
                attempts = {
                    key: [float(ts) for ts in history if ts >= cutoff]
                    for key, history in self._protective_attempt_history.items()
                    if any(ts >= cutoff for ts in history)
                }
            db.set_bot_state(
                self._PROTECTIVE_ATTEMPT_STATE_KEY,
                {
                    "window_s": self._protective_repeat_window_s,
                    "max_attempts": self._protective_repeat_max,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "attempts": attempts,
                },
            )
        except Exception as exc:
            logger.debug("Failed to persist protective attempt history: %s", exc)

    def _protective_repeat_blocked(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self._protective_repeat_window_s
        with self._state_lock:
            history = self._protective_attempt_history[key]
            while history and history[0] < cutoff:
                history.popleft()
            return len(history) >= self._protective_repeat_max

    def _record_protective_attempt(self, key: str) -> None:
        now = time.time()
        cutoff = now - self._protective_repeat_window_s
        with self._state_lock:
            history = self._protective_attempt_history[key]
            while history and history[0] < cutoff:
                history.popleft()
            history.append(now)
        self._persist_protective_attempt_history()

    def _trip_protective_churn_guard(self, coin: str, key: str) -> None:
        first_trip = self._quarantine_protective_churn_coin(coin, key)
        logger.critical(
            "PROTECTIVE ORDER CHURN GUARD: %s still appears unprotected after "
            "%d fallback placement(s) in %.0fs (key=%s). Refusing to stack "
            "another SL/TP pair. New live entries for this coin are quarantined; "
            "other coins may continue trading.",
            coin,
            self._protective_repeat_max,
            self._protective_repeat_window_s,
            key,
        )
        if first_trip:
            logger.critical(
                "Protective churn quarantine active for %s. Manual intervention "
                "is required unless a later hygiene sweep sees valid SL + TP "
                "or the position disappears.",
                self._normalize_coin_key(coin),
            )

    def protect_orphaned_positions(
        self,
        positions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Place SL/TP on any open position that lacks reduce-only orders.

        Designed to be safe to call repeatedly — checks open-order state
        first and skips positions that already have protective orders.
        Uses conservative fallback SL/TP percentages (3% SL / 15% TP) when
        no signal context is available.

        Args:
            positions: Optional pre-fetched list of normalized positions.
                When omitted, fetches via ``get_positions()``.

        Returns:
            Summary dict with counts of protected / skipped / failed.
        """
        if self.dry_run:
            return self._store_orphan_protection_summary(
                {"status": "skipped", "reason": "dry_run"}
            )

        if positions is None:
            # P0-3: orphan protection decides whether to *place SL/TP orders*
            # based on which positions lack them.  A cached positions view
            # could hide a freshly-opened position and lead us to skip
            # protecting it.  Always force fresh.
            positions = self.get_positions(force_fresh=True)

        if positions is None:
            logger.warning(
                "protect_orphaned_positions: positions unavailable - aborting protection sweep"
            )
            return self._store_orphan_protection_summary({
                "status": "degraded",
                "reason": "positions_unavailable",
                "protected": 0,
                "skipped": 0,
                "failed": 0,
            })

        if not positions:
            self._release_absent_protective_churn_quarantines([])
            return self._store_orphan_protection_summary(
                {"status": "ok", "protected": 0, "skipped": 0, "failed": 0}
            )
        self._release_absent_protective_churn_quarantines(positions)

        # One fetch of open orders, then index by coin for O(1) lookup.
        # P0-3: orphan protection also reasons about WHICH legs (SL vs TP)
        # are already resting; a stale open-order snapshot could claim a position
        # is protected when the order was cancelled seconds ago.
        open_orders = self.get_open_orders(force_fresh=True)
        if open_orders is None:
            logger.warning(
                "protect_orphaned_positions: open-orders unavailable - aborting protection sweep"
            )
            return self._store_orphan_protection_summary({
                "status": "degraded",
                "reason": "open_orders_unavailable",
                "protected": 0,
                "skipped": 0,
                "failed": 0,
            })

        # P0-4 (audit): per-leg validation.  The legacy index treated
        # "this coin has *some* reduce-only order" as fully protected, so
        # a lone SL (or a wrong-side / wrong-direction / stale order)
        # could make us leave a live position unprotected on the TP side.
        # We now classify every open order into an SL leg and/or a TP
        # leg, validated against the specific position's side, trigger
        # direction, and size, and only treat the position as protected
        # when BOTH legs check out.  If only one leg is present we
        # place the missing one without cancelling the valid one.
        _MAX_PROTECTIVE_ORDERS_PER_LEG = 1  # 1 SL + 1 TP per coin
        # coin → {"sl": [ClassifiedLeg, ...], "tp": [ClassifiedLeg, ...]}
        legs_by_coin: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for order in open_orders:
            classified = self._classify_protective_leg(order)
            if classified is None:
                continue
            coin = classified["coin"]
            legs_by_coin.setdefault(coin, {"sl": [], "tp": []})
            legs_by_coin[coin][classified["leg"]].append(classified)

        protected = 0
        skipped = 0
        failed = 0
        stale_cancelled = 0
        cancel_failed = 0
        placed_sl_only = 0
        placed_tp_only = 0
        churn_blocked = 0
        for pos in positions:
            coin = pos.get("coin", "")
            size = abs(self._coerce_float(pos.get("size", pos.get("szi", 0))))
            szi = self._coerce_float(pos.get("szi", pos.get("size", 0)))
            entry_price = self._coerce_float(
                pos.get("entry_price", pos.get("entryPx", 0))
            )
            if not coin or size <= 0 or entry_price <= 0:
                continue

            side = "long" if szi > 0 else "short"
            protect_side = "sell" if side == "long" else "buy"
            # Conservative fallback defaults when only the raw position survives.
            sl_pct = 0.03
            tp_pct = sl_pct * 5.0
            if side == "long":
                sl_price = entry_price * (1 - sl_pct)
                tp_price = entry_price * (1 + tp_pct)
            else:
                sl_price = entry_price * (1 + sl_pct)
                tp_price = entry_price * (1 - tp_pct)

            coin_legs = legs_by_coin.get(coin, {"sl": [], "tp": []})
            # A break-even or trailing stop sits beyond entry, so only the market
            # can say whether it still protects.  Look the price up only then.
            locks_profit = any(
                leg["trigger_px"] is not None
                and (leg["trigger_px"] >= entry_price if side == "long" else leg["trigger_px"] <= entry_price)
                for leg in coin_legs["sl"]
            )
            valid_sl, invalid_sl = self._split_valid_legs(
                coin_legs["sl"],
                leg_kind="sl",
                position_side=side,
                protect_side=protect_side,
                entry_price=entry_price,
                position_size=size,
                market_price=self._get_mid_price(coin) if locks_profit else None,
            )
            valid_tp, invalid_tp = self._split_valid_legs(
                coin_legs["tp"],
                leg_kind="tp",
                position_side=side,
                protect_side=protect_side,
                entry_price=entry_price,
                position_size=size,
            )

            # Cancel wrong-side / wrong-direction / undersized legs.
            for bad in invalid_sl + invalid_tp:
                oid = bad.get("oid")
                if oid is None:
                    continue
                try:
                    if self.cancel_order(coin, int(oid)):
                        stale_cancelled += 1
                        logger.warning(
                            "Cancelled invalid protective leg on %s: "
                            "kind=%s reason=%s oid=%s",
                            coin, bad.get("leg"), bad.get("invalid_reason"), oid,
                        )
                    else:
                        cancel_failed += 1
                        logger.warning(
                            "Failed to cancel invalid protective leg on %s: "
                            "kind=%s reason=%s oid=%s",
                            coin, bad.get("leg"), bad.get("invalid_reason"), oid,
                        )
                except Exception as exc:
                    cancel_failed += 1
                    logger.warning(
                        "Failed to cancel invalid protective leg %s/%s: %s",
                        coin, oid, exc,
                    )

            # Cancel duplicates beyond the first valid leg in each bucket.
            for bucket in (valid_sl, valid_tp):
                if len(bucket) > _MAX_PROTECTIVE_ORDERS_PER_LEG:
                    # Keep the tightest stop, or the newest (highest oid) among
                    # equals and for targets, as canonical.  Cancel the rest.
                    direction = 0 if bucket is valid_tp else (1 if side == "long" else -1)
                    bucket.sort(key=lambda leg: (direction * leg["trigger_px"], int(leg.get("oid") or 0)))
                    excess = bucket[:-_MAX_PROTECTIVE_ORDERS_PER_LEG]
                    for dup in excess:
                        oid = dup.get("oid")
                        if oid is None:
                            continue
                        try:
                            if self.cancel_order(coin, int(oid)):
                                stale_cancelled += 1
                            else:
                                cancel_failed += 1
                                logger.warning(
                                    "Failed to cancel duplicate protective leg %s/%s",
                                    coin, oid,
                                )
                        except Exception as exc:
                            cancel_failed += 1
                            logger.warning(
                                "Failed to cancel duplicate protective leg %s/%s: %s",
                                coin, oid, exc,
                            )
                    del bucket[:-_MAX_PROTECTIVE_ORDERS_PER_LEG]

            has_sl = bool(valid_sl)
            has_tp = bool(valid_tp)

            if has_sl and has_tp:
                self._clear_protective_churn_quarantine(coin, "valid_sl_tp_detected")
                logger.info(
                    "protect_orphaned_positions: %s already has valid SL + TP "
                    "(sl_oid=%s tp_oid=%s), skipping",
                    coin,
                    valid_sl[0].get("oid"),
                    valid_tp[0].get("oid"),
                )
                skipped += 1
                continue

            sl_result: Dict[str, Any] = {"status": "verified", "pre_existing": True}
            tp_result: Dict[str, Any] = {"status": "verified", "pre_existing": True}
            need_sl = not has_sl
            need_tp = not has_tp
            protective_record_key: Optional[str] = None

            if need_sl and need_tp:
                attempt_key = self._protective_attempt_key(coin, side, entry_price, size)
                if self._protective_repeat_blocked(attempt_key):
                    churn_blocked += 1
                    failed += 1
                    self._trip_protective_churn_guard(coin, attempt_key)
                    continue
                protective_record_key = attempt_key
                logger.warning(
                    "UNPROTECTED POSITION: %s %s size=%.6f entry=$%.6f -- "
                    "placing fallback 3%%/15%% SL/TP (SL=$%.6f TP=$%.6f)",
                    side.upper(), coin, size, entry_price, sl_price, tp_price,
                )
            elif need_sl:
                attempt_key = self._protective_attempt_key(coin, side, entry_price, size)
                if self._protective_repeat_blocked(f"{attempt_key}:sl"):
                    churn_blocked += 1
                    failed += 1
                    self._trip_protective_churn_guard(coin, f"{attempt_key}:sl")
                    continue
                protective_record_key = f"{attempt_key}:sl"
                placed_sl_only += 1
                logger.warning(
                    "PARTIAL PROTECTION: %s %s has TP but missing SL -- "
                    "placing 3%% SL at $%.6f",
                    side.upper(), coin, sl_price,
                )
            elif need_tp:
                attempt_key = self._protective_attempt_key(coin, side, entry_price, size)
                if self._protective_repeat_blocked(f"{attempt_key}:tp"):
                    churn_blocked += 1
                    failed += 1
                    self._trip_protective_churn_guard(coin, f"{attempt_key}:tp")
                    continue
                protective_record_key = f"{attempt_key}:tp"
                placed_tp_only += 1
                logger.warning(
                    "PARTIAL PROTECTION: %s %s has SL but missing TP -- "
                    "placing 15%% TP at $%.6f",
                    side.upper(), coin, tp_price,
                )

            if need_sl:
                sl_result = self.place_trigger_order(
                    coin, protect_side, size, sl_price, tp_or_sl="sl"
                )
            if need_tp:
                tp_result = self.place_trigger_order(
                    coin, protect_side, size, tp_price, tp_or_sl="tp"
                )

            sl_ok = self._is_order_result_success(sl_result)
            tp_ok = self._is_order_result_success(tp_result)
            if protective_record_key and (sl_ok or tp_ok):
                self._record_protective_attempt(protective_record_key)
            if sl_ok and tp_ok:
                self._clear_protective_churn_quarantine(coin, "fallback_protection_verified")
                protected += 1
                logger.info(
                    "Orphan protection complete for %s: "
                    "SL_placed=%s TP_placed=%s (SL=$%.6f TP=$%.6f)",
                    coin, need_sl, need_tp, sl_price, tp_price,
                )
            else:
                failed += 1
                logger.error(
                    "Orphan protection FAILED for %s: "
                    "needed_sl=%s needed_tp=%s sl_result=%s tp_result=%s -- "
                    "position remains partially or fully unprotected, "
                    "MANUAL INTERVENTION REQUIRED",
                    coin, need_sl, need_tp, sl_result, tp_result,
                )

        summary = {
            "status": "degraded" if cancel_failed else "ok",
            "protected": protected,
            "skipped": skipped,
            "failed": failed,
            "stale_cancelled": stale_cancelled,
            "cancel_failed": cancel_failed,
            "placed_sl_only": placed_sl_only,
            "placed_tp_only": placed_tp_only,
            "churn_blocked": churn_blocked,
        }
        if (
            protected or failed or stale_cancelled or cancel_failed
            or placed_sl_only or placed_tp_only or churn_blocked
        ):
            logger.warning("Orphan protection summary: %s", summary)
        return self._store_orphan_protection_summary(summary)

    def audit_live_order_hygiene(self, *, repair: bool = True) -> Dict[str, Any]:
        """Audit live protective orders and optionally repair drift.

        The repair path intentionally reuses ``protect_orphaned_positions`` so
        the audit cannot disagree with the actual safety mechanism.  The
        returned summary is stored separately for dashboard/runtime visibility.
        """
        if repair:
            summary = self.protect_orphaned_positions()
        else:
            positions = self.get_positions(force_fresh=True)
            open_orders = self.get_open_orders(force_fresh=True)
            if positions is None or open_orders is None:
                summary = {
                    "status": "degraded",
                    "reason": "positions_or_orders_unavailable",
                    "positions": None if positions is None else len(positions),
                    "open_orders": None if open_orders is None else len(open_orders),
                }
            else:
                protective_orders = [
                    order for order in open_orders
                    if self._classify_protective_leg(order) is not None
                ]
                summary = {
                    "status": "ok",
                    "positions": len(positions),
                    "open_orders": len(open_orders),
                    "protective_orders": len(protective_orders),
                }

        summary = dict(summary or {})
        summary["audit"] = "live_order_hygiene"
        summary["repair"] = bool(repair)
        summary["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self._state_lock:
            self._last_order_hygiene_audit = summary
        if (
            str(summary.get("status", "")).lower() not in {"ok", "skipped"}
            or int(summary.get("failed", 0) or 0) > 0
            or int(summary.get("cancel_failed", 0) or 0) > 0
            or int(summary.get("stale_cancelled", 0) or 0) > 0
        ):
            logger.warning("Live order hygiene audit: %s", summary)
        else:
            logger.info("Live order hygiene audit: %s", summary)
        return summary

    @staticmethod
    def _shadow_trade_metadata(trade: Dict[str, Any]) -> Dict[str, Any]:
        return _helpers_shadow_trade_metadata(trade)

    @staticmethod
    def _parse_timestamp(value: Any) -> Optional[datetime]:
        return _helpers_parse_iso_timestamp(value)

    def _fallback_shadow_risk_policy(
        self,
        trade: Dict[str, Any],
        live_position: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        entry_price = self._coerce_float(
            (live_position or {}).get("entry_price", trade.get("entry_price", 0)),
            0.0,
        )
        leverage = max(
            self._coerce_float((live_position or {}).get("leverage", trade.get("leverage", 1)), 1.0),
            1.0,
        )
        stop_loss = self._coerce_float(trade.get("stop_loss"), 0.0)
        take_profit = self._coerce_float(trade.get("take_profit"), 0.0)
        if entry_price > 0 and stop_loss > 0:
            stop_price_pct = abs(stop_loss - entry_price) / entry_price
        else:
            stop_price_pct = 0.03
        if entry_price > 0 and take_profit > 0:
            take_price_pct = abs(take_profit - entry_price) / entry_price
        else:
            take_price_pct = stop_price_pct * 3.0
        stop_roe_pct = stop_price_pct * leverage
        take_roe_pct = take_price_pct * leverage
        reward_multiple = (
            take_roe_pct / stop_roe_pct if stop_roe_pct > 0 and take_roe_pct > 0 else 3.0
        )
        return self._normalize_shadow_risk_policy(
            {
            "stop_roe_pct": stop_roe_pct,
            "take_profit_roe_pct": take_roe_pct,
            "reward_multiple": reward_multiple,
            "time_limit_hours": 18.0,
            "breakeven_at_r": 0.85,
            "breakeven_buffer_roe_pct": 0.005,
            "trail_after_r": 1.35,
            "trailing_enabled": True,
            "trailing_distance_roe_pct": max(stop_roe_pct * 0.65, 0.01),
            "policy_version": "fallback_v1",
            },
            leverage=leverage,
        )

    def _normalize_shadow_risk_policy(
        self,
        policy: Dict[str, Any],
        *,
        leverage: float,
    ) -> Dict[str, float]:
        normalized = dict(policy or {})
        leverage = max(self._coerce_float(leverage, 1.0), 1.0)
        engine = self.risk_policy_engine
        min_stop_price_pct = float(
            getattr(engine, "min_stop_price_pct", config.RISK_POLICY_MIN_STOP_PRICE_PCT)
        )
        max_stop_price_pct = float(
            getattr(engine, "max_stop_price_pct", config.RISK_POLICY_MAX_STOP_PRICE_PCT)
        )
        max_take_profit_price_pct = float(
            getattr(
                engine,
                "max_take_profit_price_pct",
                config.RISK_POLICY_MAX_TAKE_PROFIT_PRICE_PCT,
            )
        )
        min_reward_multiple = float(
            getattr(engine, "min_reward_multiple", config.RISK_POLICY_MIN_REWARD_MULTIPLE)
        )

        stop_roe_pct = max(self._coerce_float(normalized.get("stop_roe_pct"), 0.0), 0.0)
        take_profit_roe_pct = max(
            self._coerce_float(normalized.get("take_profit_roe_pct"), 0.0), 0.0
        )
        if stop_roe_pct <= 0:
            stop_roe_pct = min_stop_price_pct * leverage

        stop_price_pct = min(
            max(stop_roe_pct / leverage, min_stop_price_pct),
            max_stop_price_pct,
        )
        take_profit_price_pct = max(take_profit_roe_pct / leverage, 0.0)
        take_profit_price_pct = min(
            max(take_profit_price_pct, stop_price_pct * min_reward_multiple),
            max_take_profit_price_pct,
        )

        normalized["stop_roe_pct"] = stop_price_pct * leverage
        normalized["take_profit_roe_pct"] = take_profit_price_pct * leverage
        normalized["reward_multiple"] = (
            normalized["take_profit_roe_pct"] / normalized["stop_roe_pct"]
            if normalized["stop_roe_pct"] > 0
            else min_reward_multiple
        )
        normalized["time_limit_hours"] = min(
            self._coerce_float(normalized.get("time_limit_hours"), 18.0) or 18.0,
            18.0,
        )
        normalized["breakeven_at_r"] = min(
            max(self._coerce_float(normalized.get("breakeven_at_r"), 0.85), 0.5),
            1.0,
        )
        normalized["trail_after_r"] = min(
            max(self._coerce_float(normalized.get("trail_after_r"), 1.35), 0.75),
            1.75,
        )
        normalized["trailing_distance_roe_pct"] = min(
            max(
                self._coerce_float(normalized.get("trailing_distance_roe_pct"), 0.0),
                normalized["stop_roe_pct"] * 0.5,
            ),
            normalized["stop_roe_pct"],
        )
        return normalized

    def _aggregate_shadow_risk_policy(
        self,
        trades: List[Dict[str, Any]],
        live_position: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not trades:
            return None

        weighted_fields = [
            "stop_roe_pct",
            "take_profit_roe_pct",
            "reward_multiple",
            "breakeven_buffer_roe_pct",
        ]
        min_fields = ["breakeven_at_r", "trail_after_r", "time_limit_hours"]
        sums = {field: 0.0 for field in weighted_fields}
        weight_total = 0.0
        min_values: Dict[str, Optional[float]] = {field: None for field in min_fields}
        trailing_enabled = False
        trailing_distance_roe_pct = None
        earliest_opened_at: Optional[datetime] = None
        earliest_deadline_at: Optional[datetime] = None
        live_state: Dict[str, Any] = {}
        live_state_ts: Optional[datetime] = None
        rationale: List[str] = []

        for trade in trades:
            metadata = self._shadow_trade_metadata(trade)
            policy = metadata.get("risk_policy", {})
            if not isinstance(policy, dict) or not policy.get("stop_roe_pct"):
                policy = self._fallback_shadow_risk_policy(trade, live_position=live_position)
            else:
                policy = self._normalize_shadow_risk_policy(
                    policy,
                    leverage=self._coerce_float(
                        (live_position or {}).get("leverage", trade.get("leverage", 1)),
                        1.0,
                    ),
                )

            weight = max(
                self._coerce_float(trade.get("size"), 0.0)
                * max(self._coerce_float(trade.get("entry_price"), 0.0), 1.0),
                1.0,
            )
            weight_total += weight

            for field in weighted_fields:
                sums[field] += self._coerce_float(policy.get(field), 0.0) * weight

            for field in min_fields:
                value = self._coerce_float(policy.get(field), 0.0)
                if value <= 0:
                    continue
                current = min_values[field]
                min_values[field] = value if current is None else min(current, value)

            policy_trailing_distance = self._coerce_float(policy.get("trailing_distance_roe_pct"), 0.0)
            if policy_trailing_distance > 0:
                trailing_distance_roe_pct = (
                    policy_trailing_distance
                    if trailing_distance_roe_pct is None
                    else min(trailing_distance_roe_pct, policy_trailing_distance)
                )
            trailing_enabled = trailing_enabled or bool(policy.get("trailing_enabled", True))

            opened_at = self._parse_timestamp(trade.get("opened_at"))
            if opened_at and (earliest_opened_at is None or opened_at < earliest_opened_at):
                earliest_opened_at = opened_at
            if opened_at and min_values["time_limit_hours"]:
                deadline = opened_at.timestamp() + (self._coerce_float(policy.get("time_limit_hours"), 24.0) * 3600.0)
                deadline_dt = datetime.fromtimestamp(deadline, tz=timezone.utc)
                if earliest_deadline_at is None or deadline_dt < earliest_deadline_at:
                    earliest_deadline_at = deadline_dt

            state = metadata.get("live_risk_state", {})
            state_ts = self._parse_timestamp((state or {}).get("updated_at"))
            if isinstance(state, dict) and state:
                if live_state_ts is None or (state_ts and state_ts >= live_state_ts):
                    live_state = dict(state)
                    live_state_ts = state_ts

            policy_rationale = policy.get("rationale", [])
            if isinstance(policy_rationale, list):
                rationale.extend(str(item) for item in policy_rationale if item)

        if weight_total <= 0:
            return None

        aggregated: Dict[str, Any] = {
            field: sums[field] / weight_total for field in weighted_fields
        }
        for field in min_fields:
            aggregated[field] = (
                min_values[field]
                if min_values[field] is not None
                else self._fallback_shadow_risk_policy(trades[0], live_position=live_position).get(field)
            )
        aggregated["trailing_enabled"] = trailing_enabled
        aggregated["trailing_distance_roe_pct"] = (
            trailing_distance_roe_pct
            if trailing_distance_roe_pct is not None
            else max(aggregated["stop_roe_pct"] * 0.75, 0.01)
        )
        aggregated["opened_at"] = earliest_opened_at.isoformat() if earliest_opened_at else ""
        aggregated["deadline_at"] = earliest_deadline_at.isoformat() if earliest_deadline_at else ""
        aggregated["live_risk_state"] = live_state
        aggregated["rationale"] = rationale
        aggregated["trade_count"] = len(trades)
        return aggregated

    @staticmethod
    def _is_protective_order(order: Dict[str, Any], coin: Optional[str] = None) -> bool:
        return _legs_is_protective(order, coin=coin)

    @classmethod
    def _classify_protective_leg(cls, order: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return _legs_classify(order)

    @staticmethod
    def _split_valid_legs(
        legs: List[Dict[str, Any]],
        *,
        leg_kind: str,
        position_side: str,
        protect_side: str,
        entry_price: float,
        position_size: float,
        market_price: Optional[float] = None,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        return _legs_split_valid(
            legs,
            leg_kind=leg_kind,
            position_side=position_side,
            protect_side=protect_side,
            entry_price=entry_price,
            position_size=position_size,
            market_price=market_price,
        )

    def _cancel_protective_orders(self, coin: str) -> int:
        # P0-3: the caller (protective-retry flow) needs to see all live
        # protective orders right now, including any just placed by
        # another retry thread.  The 2 s open-order TTL could hide them.
        open_orders = self.get_open_orders(force_fresh=True)
        if open_orders is None:
            raise RuntimeError("open_orders_unavailable")
        cancelled = 0
        for order in open_orders:
            if not self._is_protective_order(order, coin=coin):
                continue
            oid = order.get("oid") or order.get("order_id") or order.get("id")
            if oid is None:
                continue
            if self.cancel_order(coin, int(oid)):
                cancelled += 1
        return cancelled

    def _protective_order_oids(self, coin: str) -> set[int]:
        """Return currently visible protective order ids for a coin."""
        open_orders = self.get_open_orders(force_fresh=True)
        if open_orders is None:
            raise RuntimeError("open_orders_unavailable")
        oids: set[int] = set()
        for order in open_orders:
            if not self._is_protective_order(order, coin=coin):
                continue
            oid = order.get("oid") or order.get("order_id") or order.get("id")
            if oid is None:
                continue
            try:
                oids.add(int(oid))
            except (TypeError, ValueError):
                logger.warning("Skipping protective order with non-integer oid for %s: %s", coin, order)
        return oids

    @staticmethod
    def _tightest_stop(side: str, *stops: Optional[float]) -> Optional[float]:
        """The stop closest to locking in profit: highest for a long, lowest for a short."""
        usable = [stop for stop in stops if stop and stop > 0]
        if not usable:
            return None
        return max(usable) if side == "long" else min(usable)

    def _resting_stop_price(self, coin: str, side: str) -> Optional[float]:
        """Tightest stop now resting on the exchange for this position, if any.

        Raises when open orders cannot be read: replacing a stop without knowing
        the current one could loosen it.
        """
        # The caller has just force-refreshed this view; reuse it.
        open_orders = self.get_open_orders()
        if open_orders is None:
            raise RuntimeError("open_orders_unavailable")
        protect_side = "sell" if side == "long" else "buy"
        legs = (self._classify_protective_leg(order) for order in open_orders)
        return self._tightest_stop(side, *(
            leg["trigger_px"] for leg in legs
            if leg and leg["leg"] == "sl" and leg["reduce_only"]
            and leg["side"] == protect_side and leg["coin"].upper() == coin.upper()
        ))

    def _cancel_protective_order_oids(self, coin: str, oids: set[int]) -> int:
        """Cancel a known set of protective orders without touching newly placed replacements."""
        cancelled = 0
        for oid in sorted(oids):
            if self.cancel_order(coin, int(oid)):
                cancelled += 1
        if cancelled < len(oids):
            logger.warning(
                "Cancelled %d/%d stale protective order(s) for %s",
                cancelled,
                len(oids),
                coin,
            )
        return cancelled

    def _update_shadow_trade_risk_levels(
        self,
        trades: List[Dict[str, Any]],
        *,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        metadata_updates: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record live risk levels on the shadow trades, best effort.

        The exchange orders are already placed or cancelled by now.  A database
        failure here must not abort exits for the remaining positions.
        """
        metadata_updates = dict(metadata_updates or {})
        if not trades:
            return
        try:
            self._write_shadow_trade_risk_levels(trades, stop_loss, take_profit, metadata_updates)
        except Exception as exc:
            logger.error("Could not record live risk levels; continuing risk management: %s", exc)

    def _write_shadow_trade_risk_levels(
        self,
        trades: List[Dict[str, Any]],
        stop_loss: Optional[float],
        take_profit: Optional[float],
        metadata_updates: Dict[str, Any],
    ) -> None:
        with db.get_connection() as conn:
            for trade in trades:
                trade_id = trade.get("id")
                if trade_id is None:
                    continue
                updates = []
                params: List[Any] = []
                if stop_loss is not None:
                    updates.append("stop_loss = ?")
                    params.append(round(stop_loss, 8))
                if take_profit is not None:
                    updates.append("take_profit = ?")
                    params.append(round(take_profit, 8))
                if metadata_updates:
                    existing = self._shadow_trade_metadata(trade)
                    existing.update(metadata_updates)
                    updates.append("metadata = ?")
                    params.append(json.dumps(existing))
                if not updates:
                    continue
                params.append(trade_id)
                conn.execute(
                    f"UPDATE paper_trades SET {', '.join(updates)} WHERE id = ? AND status = 'open'",
                    tuple(params),
                )

    def _publish_regime_reversal_event(
        self,
        decision: RegimeReversalDecision,
        **payload: Any,
    ) -> None:
        """Best-effort dashboard notification for regime-reversal actions."""
        try:
            from src.ui.v2.events import publish_event
            publish_event(
                "regime_reversal",
                action=decision.action,
                coin=decision.coin,
                side=decision.side,
                reverse_side=decision.reverse_side,
                regime=decision.regime,
                confidence=decision.confidence,
                reason=decision.reason,
                confirmed_cycles=decision.confirmed_cycles,
                **payload,
            )
        except Exception:
            pass

    def _position_still_open_same_side(
        self,
        coin: str,
        side: str,
        *,
        min_size: float = 1e-12,
    ) -> bool:
        positions = self.get_positions(force_fresh=True)
        if positions is None:
            return True
        for pos in positions:
            pos_coin = str(pos.get("coin", "") or "").upper()
            pos_side = str(pos.get("side", "") or "").strip().lower()
            pos_size = abs(self._coerce_float(pos.get("size", pos.get("szi", 0)), 0.0))
            if pos_coin == coin.upper() and pos_side == side and pos_size > min_size:
                return True
        return False

    def _execute_regime_reversal_decision(
        self,
        *,
        position: Dict[str, Any],
        shadow_trades: List[Dict[str, Any]],
        policy: Dict[str, Any],
        decision: RegimeReversalDecision,
        current_price: float,
        leverage: float,
        now_utc: datetime,
    ) -> Dict[str, Any]:
        """Close, and optionally reverse, a position after a confirmed regime flip."""
        coin = str(position.get("coin") or decision.coin)
        side = decision.side
        result: Dict[str, Any] = {
            "closed": False,
            "reversed": False,
            "failed": False,
            "reverse_result": None,
        }

        close_result = self._close_position_with_retries(coin, "regime_reversal")
        close_ok = self._is_order_result_success(close_result)
        if not close_ok:
            logger.error(
                "Regime reversal close failed for %s %s: %s",
                coin,
                side,
                close_result,
            )
            result["failed"] = True
            self._update_shadow_trade_risk_levels(
                shadow_trades,
                metadata_updates={
                    "risk_event": "regime_reversal_close_failed",
                    "regime_reversal": decision.to_dict(),
                    "live_risk_state": {
                        "event": "regime_reversal_close_failed",
                        "close_result": close_result,
                        "updated_at": now_utc.isoformat(),
                    },
                },
            )
            self._publish_regime_reversal_event(decision, status="close_failed")
            return result

        result["closed"] = True
        try:
            self.regime_reversal_manager.mark_action(coin, now=now_utc)
        except Exception:
            pass

        cancelled_protective = 0
        try:
            cancelled_protective = self._cancel_protective_orders(coin)
        except Exception as exc:
            logger.warning(
                "Regime reversal close succeeded for %s but protective cancel sweep failed: %s",
                coin,
                exc,
            )

        metadata_updates = {
            "risk_event": decision.action,
            "regime_reversal": decision.to_dict(),
            "live_close_requested_at": now_utc.isoformat(),
            "live_close_reason": decision.reason,
            "live_risk_state": {
                "event": decision.action,
                "close_result": close_result,
                "protective_cancelled_after_close": cancelled_protective,
                "updated_at": now_utc.isoformat(),
            },
        }

        if decision.action != "close_and_reverse":
            self._update_shadow_trade_risk_levels(
                shadow_trades,
                metadata_updates=metadata_updates,
            )
            self._publish_regime_reversal_event(
                decision,
                status="closed",
                protective_cancelled=cancelled_protective,
            )
            return result

        if self._position_still_open_same_side(coin, side):
            logger.warning(
                "Regime reversal close for %s %s did not flatten on fresh position check; "
                "skipping reverse entry.",
                coin,
                side,
            )
            result["failed"] = True
            metadata_updates["live_risk_state"]["reverse_skipped"] = "close_not_flat"
            self._update_shadow_trade_risk_levels(
                shadow_trades,
                metadata_updates=metadata_updates,
            )
            self._publish_regime_reversal_event(decision, status="reverse_skipped_close_not_flat")
            return result

        stop_roe_pct = max(self._coerce_float(policy.get("stop_roe_pct"), 0.0), 0.0)
        take_profit_roe_pct = max(self._coerce_float(policy.get("take_profit_roe_pct"), 0.0), 0.0)
        reward_multiple = (
            take_profit_roe_pct / stop_roe_pct
            if stop_roe_pct > 0 and take_profit_roe_pct > 0
            else float(getattr(config, "RISK_POLICY_FIXED_R_TARGET", 5.0))
        )
        reverse_signal = TradeSignal(
            coin=coin,
            side=SignalSide(decision.reverse_side),
            confidence=min(max(decision.confidence, 0.0), 1.0),
            source=SignalSource.STRATEGY,
            reason=(
                f"Regime reversal from {side} to {decision.reverse_side}: "
                f"{decision.regime} confidence={decision.confidence:.2f}"
            ),
            risk=RiskParams(
                stop_loss_pct=stop_roe_pct or float(getattr(config, "RISK_POLICY_MIN_STOP_ROE_PCT", 0.01)),
                take_profit_pct=take_profit_roe_pct or 0.0,
                max_leverage=max(float(leverage or 1.0), 1.0),
                trailing_stop=bool(policy.get("trailing_enabled", True)),
                trailing_pct=max(self._coerce_float(policy.get("trailing_distance_roe_pct"), stop_roe_pct * 0.75), 0.0),
                time_limit_hours=max(self._coerce_float(policy.get("time_limit_hours"), 18.0), 0.25),
                risk_basis="roe",
                reward_to_risk_ratio=max(reward_multiple, 1.0),
                enforce_reward_to_risk=bool(stop_roe_pct > 0),
                break_even_at_r=max(self._coerce_float(policy.get("breakeven_at_r"), 1.0), 0.0),
                break_even_buffer_pct=max(self._coerce_float(policy.get("breakeven_buffer_roe_pct"), 0.005), 0.0),
                trail_activate_at_r=max(self._coerce_float(policy.get("trail_after_r"), 2.0), 0.0),
            ),
            position_pct=min(
                max(float(getattr(self.regime_reversal_manager.cfg, "reverse_position_pct", 0.03)), 0.001),
                0.50,
            ),
            leverage=max(float(leverage or 1.0), 1.0),
            size=0.0,
            context={
                "regime_reversal": decision.to_dict(),
                "closed_position": {
                    "coin": coin,
                    "side": side,
                    "entry_price": position.get("entry_price") or position.get("entryPx"),
                    "closed_at": now_utc.isoformat(),
                },
            },
            entry_price=float(current_price),
            strategy_type="regime_reversal",
            regime=decision.regime,
        )

        reverse_result = self.execute_signal(reverse_signal, bypass_firewall=False)
        result["reverse_result"] = reverse_result
        reverse_ok = self._is_order_result_success(reverse_result)
        result["reversed"] = reverse_ok
        metadata_updates["live_risk_state"]["reverse_result"] = reverse_result
        metadata_updates["live_risk_state"]["reverse_status"] = "submitted" if reverse_ok else "rejected_or_failed"
        self._update_shadow_trade_risk_levels(
            shadow_trades,
            metadata_updates=metadata_updates,
        )
        self._publish_regime_reversal_event(
            decision,
            status="reversed" if reverse_ok else "reverse_failed",
            protective_cancelled=cancelled_protective,
        )
        if not reverse_ok:
            logger.warning(
                "Regime reversal closed %s %s but reverse entry was rejected/failed: %s",
                coin,
                side,
                reverse_result,
            )
        return result

    def manage_open_positions(self) -> Dict[str, Any]:
        """Apply dynamic time-stop, breakeven, and trailing updates to live positions."""
        if self.dry_run:
            return {"status": "skipped", "reason": "dry_run"}

        positions = self.get_positions()
        if positions is None:
            logger.warning("manage_open_positions: positions unavailable")
            return {"status": "degraded", "reason": "positions_unavailable"}

        open_trades = db.get_open_paper_trades() or []
        if not positions or not open_trades:
            return {"status": "ok", "managed": 0, "updated": 0, "closed": 0, "skipped": 0, "failed": 0}

        grouped_trades: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for trade in open_trades:
            coin = str(trade.get("coin", "") or "").upper()
            side = str(trade.get("side", "") or "").strip().lower()
            if coin and side in {"long", "short"}:
                grouped_trades[(coin, side)].append(trade)

        now_utc = datetime.now(timezone.utc)
        managed = updated = closed = skipped = failed = 0
        reversal_tightened = reversal_closed = reversal_reversed = reversal_failed = 0

        for position in positions:
            # Keep the exchange's spelling: orders and prices for kPEPE are not
            # found under KPEPE.  Compare in upper case only.
            coin = str(position.get("coin", "") or "")
            side = str(position.get("side", "") or "").strip().lower()
            position_size = abs(self._coerce_float(position.get("size", position.get("szi", 0))))
            entry_price = self._coerce_float(position.get("entry_price", position.get("entryPx", 0)), 0.0)
            leverage = max(self._coerce_float(position.get("leverage", 1), 1.0), 1.0)
            if not coin or side not in {"long", "short"} or position_size <= 0 or entry_price <= 0:
                continue

            shadow_trades = grouped_trades.get((coin.upper(), side), [])
            if not shadow_trades:
                continue
            managed += 1

            policy = self._aggregate_shadow_risk_policy(shadow_trades, live_position=position)
            if not policy:
                skipped += 1
                continue

            current_price = self._get_mid_price(coin) or entry_price
            stop_roe_pct = max(self._coerce_float(policy.get("stop_roe_pct"), 0.0), 0.0)
            take_profit_roe_pct = max(self._coerce_float(policy.get("take_profit_roe_pct"), 0.0), 0.0)
            if stop_roe_pct <= 0 or take_profit_roe_pct <= 0:
                fallback = self._fallback_shadow_risk_policy(shadow_trades[0], live_position=position)
                stop_roe_pct = max(stop_roe_pct, self._coerce_float(fallback.get("stop_roe_pct"), 0.0))
                take_profit_roe_pct = max(
                    take_profit_roe_pct,
                    self._coerce_float(fallback.get("take_profit_roe_pct"), 0.0),
                )

            stop_price_pct = stop_roe_pct / leverage
            take_profit_price_pct = take_profit_roe_pct / leverage
            if side == "long":
                desired_sl = entry_price * (1 - stop_price_pct)
                desired_tp = entry_price * (1 + take_profit_price_pct)
                close_side = "sell"
            else:
                desired_sl = entry_price * (1 + stop_price_pct)
                desired_tp = entry_price * (1 - take_profit_price_pct)
                close_side = "buy"

            current_r = RiskPolicyEngine.current_r_multiple(
                entry_price,
                current_price,
                side,
                leverage,
                stop_roe_pct,
            )
            risk_event = "static"
            reversal_metadata: Optional[Dict[str, Any]] = None
            reversal_tighten_pending = False

            reversal_manager = getattr(self, "regime_reversal_manager", None)
            if reversal_manager is not None:
                try:
                    reversal_decision = reversal_manager.evaluate(
                        position=position,
                        shadow_trades=shadow_trades,
                        policy={
                            **dict(policy),
                            "stop_roe_pct": stop_roe_pct,
                            "take_profit_roe_pct": take_profit_roe_pct,
                        },
                        current_price=current_price,
                        current_r=current_r,
                        forecaster=self.regime_forecaster,
                        now=now_utc,
                    )
                except Exception as exc:
                    logger.warning("Regime reversal evaluation failed for %s: %s", coin, exc)
                    reversal_decision = None

                if reversal_decision is not None:
                    if reversal_decision.action == "tighten_stop" and reversal_decision.stop_price:
                        if side == "long":
                            desired_sl = max(desired_sl, float(reversal_decision.stop_price))
                        else:
                            desired_sl = min(desired_sl, float(reversal_decision.stop_price))
                        risk_event = "regime_reversal_tighten"
                        reversal_tighten_pending = True
                        reversal_metadata = reversal_decision.to_dict()
                    elif reversal_decision.action in {"close_only", "close_and_reverse"}:
                        action_result = self._execute_regime_reversal_decision(
                            position=position,
                            shadow_trades=shadow_trades,
                            policy={
                                **dict(policy),
                                "stop_roe_pct": stop_roe_pct,
                                "take_profit_roe_pct": take_profit_roe_pct,
                            },
                            decision=reversal_decision,
                            current_price=current_price,
                            leverage=leverage,
                            now_utc=now_utc,
                        )
                        if action_result.get("closed"):
                            closed += 1
                            reversal_closed += 1
                        if action_result.get("reversed"):
                            reversal_reversed += 1
                        if action_result.get("failed"):
                            failed += 1
                            reversal_failed += 1
                        continue

            breakeven_at_r = self._coerce_float(policy.get("breakeven_at_r"), 1.0)
            breakeven_buffer_price_pct = self._coerce_float(
                policy.get("breakeven_buffer_roe_pct"),
                0.005,
            ) / leverage
            trail_after_r = self._coerce_float(policy.get("trail_after_r"), 2.0)
            trailing_enabled = bool(policy.get("trailing_enabled", True))
            trailing_distance_price_pct = self._coerce_float(
                policy.get("trailing_distance_roe_pct"),
                stop_roe_pct * 0.75,
            ) / leverage

            if current_r >= breakeven_at_r:
                if side == "long":
                    desired_sl = max(desired_sl, entry_price * (1 + breakeven_buffer_price_pct))
                else:
                    desired_sl = min(desired_sl, entry_price * (1 - breakeven_buffer_price_pct))
                risk_event = "breakeven"

            if trailing_enabled and current_r >= trail_after_r:
                if side == "long":
                    desired_sl = max(desired_sl, current_price * (1 - trailing_distance_price_pct))
                else:
                    desired_sl = min(desired_sl, current_price * (1 + trailing_distance_price_pct))
                risk_event = "trailing"

            deadline_at = self._parse_timestamp(policy.get("deadline_at"))
            if deadline_at and now_utc >= deadline_at:
                close_result = self.close_position(coin)
                if self._is_order_result_success(close_result):
                    closed += 1
                    self._update_shadow_trade_risk_levels(
                        shadow_trades,
                        metadata_updates={
                            "risk_event": "time_limit",
                            "live_close_requested_at": now_utc.isoformat(),
                            "live_close_reason": "time_limit",
                            "live_risk_state": {
                                "event": "time_limit",
                                "current_r": round(current_r, 4),
                                "updated_at": now_utc.isoformat(),
                            },
                        },
                    )
                else:
                    failed += 1
                    logger.error("manage_open_positions: failed to close %s on time limit: %s", coin, close_result)
                continue

            live_state = dict(policy.get("live_risk_state", {}) or {})
            prior_sl = self._coerce_float(live_state.get("stop_loss"), 0.0)
            prior_tp = self._coerce_float(live_state.get("take_profit"), 0.0)
            # desired_sl is recomputed from entry every cycle, so on its own it
            # follows price back down.  A stop may only tighten.  The record is
            # trusted only for this position; an older one can share the trade.
            if math.isclose(
                self._coerce_float(live_state.get("entry_price"), 0.0), entry_price, rel_tol=1e-4,
            ):
                held_sl = self._tightest_stop(side, desired_sl, prior_sl)
                if held_sl != desired_sl:
                    desired_sl = held_sl
                    risk_event = str(live_state.get("event") or risk_event)
            sl_unchanged = prior_sl > 0 and math.isclose(prior_sl, desired_sl, rel_tol=0.0, abs_tol=max(entry_price * 0.0005, 1e-8))
            tp_unchanged = prior_tp > 0 and math.isclose(prior_tp, desired_tp, rel_tol=0.0, abs_tol=max(entry_price * 0.0005, 1e-8))
            if sl_unchanged and tp_unchanged:
                skipped += 1
                continue

            try:
                stale_protective_oids = self._protective_order_oids(coin)
                # The exchange is the authority on the stop we are about to replace.
                desired_sl = self._tightest_stop(side, desired_sl, self._resting_stop_price(coin, side))
                sl_result, tp_result, attempts = self._place_protective_orders_with_retries(
                    coin,
                    close_side,
                    position_size,
                    desired_sl,
                    desired_tp,
                )
            except Exception as exc:
                logger.error("manage_open_positions: protective update failed for %s: %s", coin, exc)
                failed += 1
                continue

            if self._is_order_result_success(sl_result) and self._is_order_result_success(tp_result):
                cancelled_stale = 0
                if stale_protective_oids:
                    cancelled_stale = self._cancel_protective_order_oids(
                        coin,
                        stale_protective_oids,
                    )
                updated += 1
                if reversal_tighten_pending:
                    reversal_tightened += 1
                self._update_shadow_trade_risk_levels(
                    shadow_trades,
                    stop_loss=desired_sl,
                    take_profit=desired_tp,
                    metadata_updates={
                        "risk_policy": {
                            **dict(policy),
                            "stop_roe_pct": stop_roe_pct,
                            "take_profit_roe_pct": take_profit_roe_pct,
                        },
                        **({"regime_reversal": reversal_metadata} if reversal_metadata else {}),
                        "risk_event": risk_event,
                        "live_risk_state": {
                            "event": risk_event,
                            "entry_price": round(entry_price, 8),
                            "stop_loss": round(desired_sl, 8),
                            "take_profit": round(desired_tp, 8),
                            "current_r": round(current_r, 4),
                            "attempts": attempts,
                            "stale_protective_cancelled": cancelled_stale,
                            "stale_protective_seen": len(stale_protective_oids),
                            "updated_at": now_utc.isoformat(),
                        },
                    },
                )
                if reversal_metadata:
                    self._publish_regime_reversal_event(
                        RegimeReversalDecision(**{
                            k: v for k, v in reversal_metadata.items()
                            if k in RegimeReversalDecision.__dataclass_fields__
                        }),
                        status="tightened",
                        stop_loss=round(desired_sl, 8),
                    )
            else:
                failed += 1
                logger.error(
                    "manage_open_positions: %s protective update failed after %d attempts: sl=%s tp=%s",
                    coin,
                    attempts,
                    sl_result,
                    tp_result,
                )
                if stale_protective_oids:
                    logger.warning(
                        "manage_open_positions: keeping %d existing protective order(s) "
                        "for %s because replacement failed",
                        len(stale_protective_oids),
                        coin,
                    )
                    self._update_shadow_trade_risk_levels(
                        shadow_trades,
                        metadata_updates={
                            "risk_event": "protective_update_failed_existing_retained",
                            "live_risk_state": {
                                "event": "protective_update_failed_existing_retained",
                                "existing_protective_oids": sorted(stale_protective_oids),
                                "updated_at": now_utc.isoformat(),
                            },
                        },
                    )
                    continue
                close_result = self.close_position(coin)
                self._update_shadow_trade_risk_levels(
                    shadow_trades,
                    metadata_updates={
                        "risk_event": "protective_update_failed",
                        "live_close_requested_at": now_utc.isoformat(),
                        "live_close_reason": "protective_update_failed",
                        "live_risk_state": {
                            "event": "protective_update_failed",
                            "updated_at": now_utc.isoformat(),
                        },
                    },
                )
                if self._is_order_result_success(close_result):
                    closed += 1
                else:
                    logger.error("manage_open_positions: close_position also failed for %s: %s", coin, close_result)

        return {
            "status": "ok",
            "managed": managed,
            "updated": updated,
            "closed": closed,
            "skipped": skipped,
            "failed": failed,
            "regime_reversal_tightened": reversal_tightened,
            "regime_reversal_closed": reversal_closed,
            "regime_reversal_reversed": reversal_reversed,
            "regime_reversal_failed": reversal_failed,
        }

    _PROTECTIVE_RESIZE_DELAY_S = 30.0  # Wait for remaining fills before resizing

    def _deferred_protective_resize(
        self,
        coin: str,
        protect_side: str,
        original_protective_size: float,
        sl_price: float,
        tp_price: float,
        tp_or_sl_type: tuple = ("sl", "tp"),
    ) -> None:
        """Background task: after a delay, check actual position size and resize
        SL/TP if they're oversized relative to the real position.

        This handles the case where a market order partially fills (e.g. 140 of
        1902 units) and we initially place SL/TP for the full requested size.
        After the delay, if the remaining quantity never filled, we cancel and
        re-place protective orders sized to the actual position.
        """
        try:
            time.sleep(self._PROTECTIVE_RESIZE_DELAY_S)

            # Check actual position size.
            # P0-3: this decides whether to cancel + re-place protective
            # orders; a cached position could make us re-size against a
            # stale picture and leave the position under- or over-hedged.
            positions = self.get_positions(force_fresh=True)
            if positions is None:
                logger.warning(
                    "Deferred resize for %s skipped: positions unavailable during verification",
                    coin,
                )
                return
            actual_size = 0.0
            for pos in positions:
                if pos.get("coin") == coin:
                    actual_size = abs(self._coerce_float(pos.get("size", pos.get("szi", 0))))
                    break

            if actual_size <= 0:
                logger.info(
                    "Deferred resize for %s: position gone (closed or liquidated), skipping",
                    coin,
                )
                return

            # Only resize if the protective orders are significantly oversized (>10%)
            if original_protective_size <= actual_size * 1.10:
                logger.debug(
                    "Deferred resize for %s: protective size %.4f within 10%% of actual %.4f, no action",
                    coin, original_protective_size, actual_size,
                )
                return

            logger.warning(
                "PROTECTIVE RESIZE %s: actual position=%.4f but SL/TP sized at %.4f (%.0f%% over). "
                "Cancelling and re-placing at correct size.",
                coin, actual_size, original_protective_size,
                (original_protective_size / actual_size - 1) * 100,
            )

            # Cancel all existing protective orders for this coin.
            # P0-3: force fresh so we don't miss orders placed in the
            # last 2 s by another worker.
            try:
                open_orders = self.get_open_orders(force_fresh=True)
                if open_orders is None:
                    logger.warning(
                        "Deferred resize cancel phase skipped for %s: open orders unavailable",
                        coin,
                    )
                    return
                for order in open_orders:
                    if not isinstance(order, dict):
                        continue
                    if order.get("coin") != coin:
                        continue
                    if self._is_protective_order(order, coin=coin):
                        oid = order.get("oid") or order.get("order_id") or order.get("id")
                        if oid is not None:
                            self.cancel_order(coin, int(oid))
            except Exception as exc:
                logger.warning("Deferred resize cancel phase failed for %s: %s", coin, exc)
                return

            # Re-place SL and TP at correct actual size
            sl_result = self.place_trigger_order(coin, protect_side, actual_size, sl_price, tp_or_sl="sl")
            tp_result = self.place_trigger_order(coin, protect_side, actual_size, tp_price, tp_or_sl="tp")

            sl_ok = self._is_order_result_success(sl_result)
            tp_ok = self._is_order_result_success(tp_result)
            if sl_ok and tp_ok:
                logger.info(
                    "Deferred resize for %s complete: SL/TP resized from %.4f to %.4f",
                    coin, original_protective_size, actual_size,
                )
            else:
                logger.error(
                    "Deferred resize for %s FAILED: sl=%s tp=%s -- position may be unprotected!",
                    coin, sl_result, tp_result,
                )

        except Exception as exc:
            logger.error("Deferred protective resize error for %s: %s", coin, exc)

    @staticmethod
    def _fill_row_closed_dt(row: Dict[str, Any]) -> Optional[datetime]:
        """Parse a normalized fill row's close time to a tz-aware datetime."""
        if not isinstance(row, dict):
            return None
        raw = row.get("closed_at") or row.get("timestamp")
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _drop_stale_fill_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop closed-fill rows older than the recent-loss lookback window.

        The fills window is count-based, so when live trading goes quiet the
        guard would keep treating weeks-old fills as "recent" forever -- after
        a freeze/bug-fix it would judge the FIXED system on pre-fix fills.  This
        time bound makes the guard reflect current performance and re-engage
        only on fresh losses.  Rows with an unparseable close time are kept
        (fail-safe: don't silently discard loss evidence).  Uses clock_provider
        so it remains clock-injectable for tests/replay.
        """
        try:
            hours = float(self._live_recent_loss_lookback_hours or 0)
        except (TypeError, ValueError):
            hours = 0.0
        if hours <= 0 or not rows:
            return rows
        from src.core import clock_provider

        cutoff = clock_provider.utc_now() - timedelta(hours=hours)
        kept: List[Dict[str, Any]] = []
        dropped = 0
        for row in rows:
            ts = self._fill_row_closed_dt(row)
            if ts is None or ts >= cutoff:
                kept.append(row)
            else:
                dropped += 1
        if dropped:
            logger.info(
                "Recent-loss guard: aged out %d fill(s) older than %.0fh (kept %d) "
                "so the guard reflects current performance, not stale trades",
                dropped, hours, len(kept),
            )
        return kept

    def _refresh_recent_live_fill_history(self, fills: List[Dict[str, Any]]) -> None:
        limit = max(1, int(self._live_recent_loss_lookback_fills or 1))
        try:
            rows = normalise_hyperliquid_fill_history(
                fills,
                limit=limit,
                subtract_fees=bool(getattr(config, "LIVE_SUBTRACT_FEES_FROM_PNL", True)),
            )
        except Exception as exc:
            logger.debug("Could not normalize recent live fills: %s", exc)
            rows = []

        rows = self._drop_stale_fill_rows(rows)

        with self._state_lock:
            self._recent_live_fill_trades = rows

        if hasattr(self.firewall, "set_live_fill_history"):
            try:
                subtract_fees = bool(getattr(config, "LIVE_SUBTRACT_FEES_FROM_PNL", True))
                try:
                    self.firewall.set_live_fill_history(
                        fills,
                        limit=limit,
                        subtract_fees=subtract_fees,
                    )
                except TypeError as type_exc:
                    if "subtract_fees" not in str(type_exc):
                        raise
                    self.firewall.set_live_fill_history(fills, limit=limit)
            except Exception as exc:
                logger.debug("Could not inject live fill history into firewall: %s", exc)

    def _passes_live_recent_loss_guard(self, signal: TradeSignal) -> Tuple[bool, str]:
        """Block fresh live entries after recent real-money losses.

        This lives in ``LiveTrader`` as well as the firewall so paper-to-live
        mirrors, which intentionally bypass firewall cooldowns, still respect
        the exchange's actual losing streaks.
        """
        if not self._live_recent_loss_guard_enabled:
            return True, ""

        side = self._signal_side_value(signal)
        if side not in {"long", "short"}:
            return True, ""

        coin = str(getattr(signal, "coin", "") or "").strip().upper()
        with self._state_lock:
            trades = list(self._recent_live_fill_trades or [])
        if not trades:
            return True, ""

        def _net_loss_breached(policy: Dict[str, Any], min_trades: int, block_net_pnl: float) -> Tuple[bool, str]:
            metrics = policy.get("metrics", {}) or {}
            try:
                count = int(metrics.get("count", 0) or 0)
            except Exception:
                count = 0
            try:
                net_pnl = float(metrics.get("net_pnl", 0.0) or 0.0)
            except Exception:
                net_pnl = 0.0
            threshold = float(block_net_pnl)
            if count >= int(min_trades) and net_pnl <= threshold:
                return True, (
                    f"{count} closed trades net {net_pnl:.2f} breached "
                    f"loss floor {threshold:.2f}"
                )
            return False, ""

        coin_policy = evaluate_side_source_policy(
            trades,
            side=side,
            coin=coin,
            min_trades=self._live_recent_loss_coin_side_min_closed,
            degrade_win_rate=self._live_recent_loss_coin_side_block_win_rate,
            block_win_rate=self._live_recent_loss_coin_side_block_win_rate,
            block_net_pnl=self._live_recent_loss_coin_side_block_net_pnl,
        )
        if str(coin_policy.get("status", "")).lower() == "blocked":
            return False, f"recent_live_coin_side_loss:{coin_policy.get('reason')}"
        breached, reason = _net_loss_breached(
            coin_policy,
            self._live_recent_loss_coin_side_min_closed,
            self._live_recent_loss_coin_side_block_net_pnl,
        )
        if breached:
            return False, f"recent_live_coin_side_net_loss:{reason}"

        side_policy = evaluate_side_source_policy(
            trades,
            side=side,
            min_trades=self._live_recent_loss_side_min_closed,
            degrade_win_rate=self._live_recent_loss_side_block_win_rate,
            block_win_rate=self._live_recent_loss_side_block_win_rate,
            block_net_pnl=self._live_recent_loss_side_block_net_pnl,
        )
        if str(side_policy.get("status", "")).lower() == "blocked":
            return False, f"recent_live_side_loss:{side_policy.get('reason')}"
        breached, reason = _net_loss_breached(
            side_policy,
            self._live_recent_loss_side_min_closed,
            self._live_recent_loss_side_block_net_pnl,
        )
        if breached:
            return False, f"recent_live_side_net_loss:{reason}"

        return True, ""

    def update_daily_pnl_from_fills(self, trigger_check: bool = True):
        """
        Fetch recent fills from the exchange and update daily_pnl.

        This is the CRITICAL missing piece: without this, the daily loss
        circuit breaker never fires. Call this after every trade and
        periodically from the trading cycle.
        """
        self._check_daily_reset()

        try:
            if not self.public_address:
                return False

            # P0-3 / H7: userFills drives the daily-loss circuit breaker.
            # A 30 s cached response can show "$0 realized" for the entire
            # window after a loss, suppressing the daily-loss guard.  Force
            # fresh so every check sees the newest exchange-acknowledged
            # fill set.
            fills = self.api_manager.post(
                {"type": "userFills", "user": self.public_address},
                priority=Priority.NORMAL,
                timeout=10,
                force_fresh=True,
            )
            if not isinstance(fills, list):
                raise RuntimeError(f"userFills returned {type(fills).__name__}, expected list")
            self._refresh_recent_live_fill_history(fills)

            # Sum realized closed PnL from today's fills.  Hyperliquid exposes
            # fees separately; include them so the circuit breaker reacts to
            # true net live bleed, not closedPnl-only.
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            today_realized_gross = 0.0
            today_fees = 0.0
            for fill in fills:
                fill_time = fill.get("time", "")
                if isinstance(fill_time, (int, float)):
                    fill_date = datetime.fromtimestamp(
                        fill_time / 1000, tz=timezone.utc
                    ).strftime("%Y-%m-%d")
                elif isinstance(fill_time, str):
                    fill_date = fill_time[:10]
                else:
                    continue

                if fill_date == today:
                    closed_pnl = self._coerce_float(
                        fill.get("closedPnl", fill.get("closed_pnl", 0)),
                        0.0,
                    )
                    fee = abs(self._coerce_float(fill.get("fee", 0), 0.0))
                    today_realized_gross += closed_pnl
                    today_fees += fee

            if bool(getattr(config, "LIVE_SUBTRACT_FEES_FROM_PNL", True)):
                today_realized = today_realized_gross - today_fees
            else:
                today_realized = today_realized_gross

            # Include current unrealized PnL so daily loss controls react to
            # open-position drawdowns, not only realized closes.
            try:
                positions = self.get_positions(force_fresh=True)
            except TypeError:
                positions = self.get_positions()
            if positions is None:
                raise RuntimeError("Position snapshot unavailable for loss check")
            else:
                unrealized = 0.0
                for pos in positions:
                    unrealized += self._coerce_float(
                        pos.get("unrealized_pnl", pos.get("unrealizedPnl", 0))
                    )

            today_pnl = today_realized + unrealized

            with self._state_lock:
                old_pnl = self.daily_pnl
                self.daily_realized_pnl = today_realized
                self.daily_unrealized_pnl = unrealized
                self.daily_fees_paid = today_fees
                self.daily_pnl = today_pnl
                current_daily_pnl = self.daily_pnl
                current_realized = self.daily_realized_pnl
                current_unrealized = self.daily_unrealized_pnl

            if abs(current_daily_pnl) > 0 and abs(current_daily_pnl - old_pnl) > 0.01:
                logger.info(
                    "Daily PnL updated: total=%+.2f (realized=%+.2f, unrealized=%+.2f)",
                    current_daily_pnl,
                    current_realized,
                    current_unrealized,
                )

            # Keep the firewall on the same realized-loss snapshot instead of
            # re-adding the full day's losses on every refresh.
            if hasattr(self.firewall, "set_daily_losses"):
                self.firewall.set_daily_losses(abs(min(current_daily_pnl, 0.0)))

            # A successful refresh resets the failure streak so a later
            # transient blip does not jump straight to the threshold.
            if self._daily_pnl_refresh_failure_streak:
                logger.info(
                    "Daily PnL refresh recovered after %d consecutive failure(s)",
                    self._daily_pnl_refresh_failure_streak,
                )
                self._daily_pnl_refresh_failure_streak = 0

            # Check if kill switch should trigger
            if trigger_check:
                self.check_daily_loss(refresh_from_fills=False)
            return True

        except Exception as e:
            self._daily_pnl_refresh_failure_streak += 1
            streak = self._daily_pnl_refresh_failure_streak
            threshold = self._daily_pnl_refresh_failure_threshold
            should_trip = (
                self.live_requested
                and not self.dry_run
                and streak >= threshold
            )
            if should_trip:
                logger.error(
                    "Failed to update daily PnL from fills (%d consecutive failures, threshold=%d): %s",
                    streak, threshold, e, exc_info=True,
                )
                self.activate_kill_switch(
                    "daily_pnl_refresh_failed",
                    status_reason="daily_pnl_unavailable",
                )
            else:
                logger.warning(
                    "Daily PnL refresh failed (%d/%d consecutive); will retry next cycle: %s",
                    streak, threshold, e,
                )
            return False

    def _get_mid_price(self, coin: str) -> Optional[float]:
        """Get mid price from Hyperliquid.

        ★ M7 FIX: previously returned the raw price without invoking
        ``_validate_price`` (which sits right below).  A corrupt API response
        — zero, NaN, Inf, or a price that deviates >10% from the last
        confirmed baseline — would flow straight into sizing and order
        placement.  Now every price is validated before return; rejected
        prices yield ``None`` so callers fall through their no-price paths
        instead of submitting an order against bad data.
        """
        try:
            mids = self.api_manager.post(
                {"type": "allMids"},
                priority=Priority.HIGH,
                timeout=10,
            )
            if not isinstance(mids, dict):
                return None

            price = mids.get(coin)
            if price:
                try:
                    price_f = float(price)
                except (TypeError, ValueError):
                    logger.error("Invalid mid price for %s: %r", coin, price)
                    return None
                if not self._validate_price(coin, price_f):
                    return None
                return price_f
        except Exception as e:
            logger.error(f"Failed to get mid price for {coin}: {e}")

        return None

    def _exit_reference_price(self, coin: str, side: str) -> Optional[float]:
        """Price for a reduce-only close, available whenever any price is.

        The sanity check protects entries from corrupt data.  It must not block
        an exit: a reduce-only IOC cannot add exposure and fills at the book, so
        the worst a wrong reference can do is miss or loosen the slippage cap.
        When the price is rejected we therefore use whichever of the fresh price
        and the last accepted one is more likely to fill for this side.
        """
        mid = self._get_mid_price(coin)
        if mid:
            return mid

        candidates = []
        try:
            mids = self.api_manager.post(
                {"type": "allMids"}, priority=Priority.CRITICAL, retries=1, timeout=5, force_fresh=True,
            )
            candidates.append(float((mids or {}).get(coin) or 0))
        except Exception as exc:
            logger.error("Fresh exit price unavailable for %s: %s", coin, exc)
        candidates.append(float(self._price_history.get(coin) or 0))
        candidates = [price for price in candidates if math.isfinite(price) and price > 0]
        if not candidates:
            return None
        price = max(candidates) if self._normalize_order_side(side) == "buy" else min(candidates)
        logger.critical(
            "Closing %s with unconfirmed reference price %.6f (candidates=%s); exits are not "
            "blocked by the price sanity check.",
            coin, price, candidates,
        )
        return price

    # A rejected price becomes the new level only when a second sample agrees.
    # The gap must exceed the 5s allMids cache, or one bad response could
    # confirm itself; the maximum age keeps unrelated glitches from pairing up.
    _PRICE_REBASE_MIN_GAP_S = 10.0
    _PRICE_REBASE_MAX_AGE_S = 900.0

    def _confirm_price_rebase(self, coin: str, price: float) -> bool:
        """True once two independent samples agree on a level the guard rejected."""
        now = time.monotonic()
        candidate = self._price_rebase_candidates.get(coin)
        if candidate:
            first_price, seen_at = candidate
            age = now - seen_at
            if abs(price - first_price) / first_price <= 0.05 and age <= self._PRICE_REBASE_MAX_AGE_S:
                if age < self._PRICE_REBASE_MIN_GAP_S:
                    return False
                self._price_rebase_candidates.pop(coin, None)
                return True
        self._price_rebase_candidates[coin] = (price, now)
        return False

    def _validate_price(self, coin: str, price: float) -> bool:
        """
        Validate that a price is reasonable.

        Rejects:
        - Zero, negative, NaN, Infinity
        - Prices that deviate >10% from the last known good price
          (protects against corrupt API responses), until a second,
          independent sample confirms the new level
        - First-sample baseline poisoning after restart (requires two
          reasonably-close samples before trusting the initial baseline)

        Returns True if price is sane.
        """
        if not price or price <= 0:
            logger.error(f"PRICE REJECTED: {coin} price={price} (zero/negative)")
            return False

        import math
        if math.isnan(price) or math.isinf(price):
            logger.error(f"PRICE REJECTED: {coin} price={price} (NaN/Inf)")
            return False

        last_good = self._price_history.get(coin)
        if last_good and last_good > 0:
            deviation = abs(price - last_good) / last_good
            if deviation > 0.10:  # >10% move since last check
                if self._confirm_price_rebase(coin, price):
                    logger.warning(
                        "Price level for %s moved %.1f%% and was confirmed by a second sample: %.6f -> %.6f",
                        coin, deviation * 100.0, last_good, price,
                    )
                    self._price_history[coin] = price
                    return True
                logger.error(
                    f"PRICE REJECTED: {coin} price=${price:,.2f} deviates "
                    f"{deviation:.1%} from last known ${last_good:,.2f}. "
                    f"Possible corrupt data -- blocking order."
                )
                return False
            self._price_history[coin] = price
            self._price_rebase_candidates.pop(coin, None)
            return True

        # No trusted baseline yet: require two close samples.
        seed = self._price_seed_candidates.get(coin)
        if not seed or seed <= 0:
            self._price_seed_candidates[coin] = price
            logger.info(
                "Price sanity baseline warm-up for %s: captured first sample %.6f; "
                "waiting for confirmation sample before strict deviation checks.",
                coin,
                price,
            )
            return True

        seed_deviation = abs(price - seed) / seed
        if seed_deviation > 0.05:
            logger.error(
                "PRICE REJECTED during baseline warm-up: %s second sample %.6f "
                "deviates %.1f%% from initial %.6f. Re-seeding baseline.",
                coin,
                price,
                seed_deviation * 100.0,
                seed,
            )
            self._price_seed_candidates[coin] = price
            return False

        # Promote the confirmed baseline.
        confirmed = (seed + price) / 2.0
        self._price_history[coin] = confirmed
        self._price_seed_candidates.pop(coin, None)
        logger.info(
            "Price sanity baseline established for %s at %.6f (seed %.6f / %.6f).",
            coin,
            confirmed,
            seed,
            price,
        )
        return True

    def _apply_market_slippage(self, mid_price: float, side: str, slippage_pct: float = 0.05) -> float:
        """
        Apply slippage to mid price for market execution.

        Args:
            mid_price: Current mid price
            side: "buy" or "sell"
            slippage_pct: Slippage percentage (default 5%)

        Returns:
            Adjusted price
        """
        normalized_side = self._normalize_order_side(side)
        if normalized_side == "buy":
            return mid_price * (1 + slippage_pct)
        else:
            return mid_price * (1 - slippage_pct)

    @staticmethod
    def _normalize_order_side(side: str) -> str:
        return _helpers_normalize_order_side(side)

    @staticmethod
    def _extract_inner_order_statuses(result: Optional[Dict]) -> List[Dict[str, Any]]:
        return _ord_extract_inner_statuses(result)

    @classmethod
    def _extract_reported_fill_size(cls, result: Optional[Dict]) -> Optional[float]:
        return _ord_extract_fill_size(result)

    @classmethod
    def _extract_reported_fill_price(cls, result: Optional[Dict]) -> Optional[float]:
        return _ord_extract_fill_price(result)

    @classmethod
    def _extract_resting_order_ids(cls, result: Optional[Dict]) -> List[int]:
        return _ord_extract_resting_ids(result)

    @classmethod
    def _is_order_result_success(cls, result: Optional[Dict]) -> bool:
        return _ord_is_success(result)

    @classmethod
    def _is_insufficient_margin_rejection(cls, result: Optional[Dict]) -> bool:
        return _ord_is_insufficient_margin(result)

    def _durable_order_journal(self):
        from pathlib import Path
        from src.trading.order_journal import OrderJournal

        address = getattr(self, "public_address", None)
        if not address:
            return None
        return OrderJournal(
            Path(config.DB_PATH).with_suffix(".orders.sqlite3"),
            f"hyperliquid:{self.info_url}:{address.lower()}",
        )

    def _recover_durable_orders(self, journal) -> None:
        from src.trading.hyperliquid_order_recovery import recover_submissions

        def lookup(cid):
            return self.api_manager.post(
                {"type": "orderStatus", "user": self.public_address, "oid": cid},
                priority=Priority.CRITICAL, retries=1, endpoint_url=self.info_url,
                cache_response=False, req_type="orderStatus", timeout=8,
            )

        def fetch_fills():
            return self.api_manager.post(
                {"type": "userFills", "user": self.public_address, "aggregateByTime": False},
                priority=Priority.CRITICAL, retries=1, endpoint_url=self.info_url,
                cache_response=False, req_type="userFills", timeout=8,
            )

        recover_submissions(journal, lookup, fetch_fills)

    def _post_order(self, action: Dict, dry_run_override: Optional[bool] = None) -> Dict:
        """
        Post an order to Hyperliquid exchange.

        Args:
            action: The action dict (order, cancel, etc.)
            dry_run_override: Override dry_run for this call (default None = use self.dry_run)

        Returns:
            Response dict
        """
        if has_builder_instruction(action):
            return {"status": "rejected", "reason": "builder_instruction_blocked"}
        is_dry_run = dry_run_override if dry_run_override is not None else self.dry_run

        with self._nonce_lock:
            nonce = max(int(time.time() * 1000), self._last_nonce + 1)
            self._last_nonce = nonce
        action_hash = HyperliquidSigner.get_action_hash(action)

        if is_dry_run:
            logger.info(f"[DRY RUN] Would post order: {json.dumps(action, indent=2)}")
            return {
                "dry_run": True,
                "action_hash": action_hash,
                "status": "simulated",
                "message": "This is a dry run"
            }

        # ── Idempotency check: reject duplicate orders within dedup window ──
        # All read/mutate on _recent_order_hashes happens under _order_dedup_lock
        # so concurrent posters can't both observe "no prior hash" and both ship
        # the same order.
        now = time.time()
        with self._order_dedup_lock:
            # Evict expired entries
            expired = [h for h, (ts, _) in self._recent_order_hashes.items()
                       if now - ts > self._ORDER_DEDUP_WINDOW]
            for h in expired:
                self._recent_order_hashes.pop(h, None)

            if action_hash in self._recent_order_hashes:
                prev_ts, prev_result = self._recent_order_hashes[action_hash]
                age = now - prev_ts
                logger.warning(
                    f"DUPLICATE ORDER blocked: action_hash={action_hash[:16]}... "
                    f"(identical order placed {age:.1f}s ago)"
                )
                return {
                    "status": "rejected",
                    "reason": "duplicate_order",
                    "original_result": prev_result,
                    "age_seconds": round(age, 1),
                }
            # Claim the slot pre-emptively so a concurrent poster with the same
            # action_hash sees "duplicate" and backs off.  We overwrite on
            # success below with the real result.
            self._recent_order_hashes[action_hash] = (now, {"status": "in_flight"})
        # E7: persist the dedup cache so a crash/restart inside the window
        # doesn't re-ship an order that may have executed.
        self._persist_order_dedup_cache()

        journal = None
        cid = None
        entry = False
        durable = False

        def exit_unjournaled(stage: str, exc: Exception) -> None:
            # The journal guards against duplicate entries.  An exit is reduce-only
            # and must reach the exchange even when local storage is failing.
            logger.critical(
                "Exit order continuing without a journal record (%s failed: %s): cid=%s order=%s",
                stage, exc, cid, action["orders"][0],
            )

        def journal_outcome(status: str, venue_id: Optional[str] = None) -> None:
            if journal is None:
                return
            try:
                journal.observe(cid, status, venue_id)
            except (sqlite3.Error, OSError) as exc:
                if entry:
                    raise
                exit_unjournaled("observe", exc)

        # ``request_dispatched`` starts False and flips True just before we
        # hand the payload off to api_manager.post().  If a generic exception
        # fires after dispatch we MUST keep the dedup slot to block retries
        # because the exchange may have already accepted the order.
        request_dispatched = False
        try:
            if not self.signer:
                logger.error("No signer available - cannot post order")
                # Release the in-flight slot so future retries aren't blocked
                with self._order_dedup_lock:
                    self._recent_order_hashes.pop(action_hash, None)
                self._persist_order_dedup_cache()
                return {"status": "error", "message": "No signer available"}

            # Credentials were verified for this master account at boot.
            signature = self.signer.sign_action(action, nonce, vault_address=None)
            payload = {"action": action, "nonce": nonce, "signature": signature}

            if action.get("type") == "order" and getattr(self, "public_address", None):
                orders = action.get("orders") or []
                if len(orders) != 1 or not orders[0].get("c"):
                    raise ValueError("durable submission requires exactly one order with a client ID")
                durable = True
                cid = orders[0]["c"]
                entry = orders[0].get("r") is not True
                try:
                    journal = self._durable_order_journal()
                    reserved = entry or journal.reserve(cid, action, entry=False)
                except (sqlite3.Error, OSError) as exc:
                    if entry:
                        raise
                    exit_unjournaled("reserve", exc)
                    journal, reserved = None, True
                if entry:
                    from src.data.decision_coverage import entry_allowed

                    if not entry_allowed():
                        with self._order_dedup_lock:
                            self._recent_order_hashes.pop(action_hash, None)
                        return {"status": "rejected", "reason": "decision_coverage_unavailable"}
                    self._recover_durable_orders(journal)
                    reserved = journal.reserve(cid, action, entry=True)
                if not reserved:
                    with self._order_dedup_lock:
                        self._recent_order_hashes.pop(action_hash, None)
                    return {"status": "rejected", "reason": "durable_order_blocked"}

            logger.debug(f"Posting order to {self.exchange_url}: action_hash={action_hash}")

            # Flag that the HTTP request is being dispatched — from this
            # point on, a generic exception must keep the dedup slot.
            request_dispatched = True
            result = self.api_manager.post(
                payload,
                priority=Priority.CRITICAL,
                retries=1,
                endpoint_url=self.exchange_url,
                cache_response=False,
                req_type="exchange",
                timeout=30,
                raise_on_timeout=True,
            )
            if result is None:
                logger.error("Exchange request failed for action_hash=%s", action_hash[:16])
                with self._order_dedup_lock:
                    self._recent_order_hashes[action_hash] = (now, {"status": "timeout"})
                self._persist_order_dedup_cache()
                return {"status": "error", "reason": "submission_unknown", "message": "exchange request failed"}

            logger.info(f"Order posted: {json.dumps(result)}")

            # Hyperliquid wraps per-order errors under an outer
            # ``status: ok`` response.  Promote any inner-error into a
            # clear rejection so downstream callers stop waiting on
            # verify_fill for a fill that will never come.
            inner_statuses = self._extract_inner_order_statuses(result)
            if durable:
                if inner_statuses and all("error" in status for status in inner_statuses):
                    journal_outcome("rejected")
                elif len(inner_statuses) == 1:
                    details = inner_statuses[0].get("resting") or inner_statuses[0].get("filled")
                    if isinstance(details, dict) and details.get("oid") is not None:
                        journal_outcome("accepted", str(details["oid"]))
                    else:
                        result = {"status": "error", "reason": "submission_unknown"}
                        journal_outcome("unknown")
                elif result.get("status") == "err":
                    journal_outcome("rejected")
                else:
                    result = {"status": "error", "reason": "submission_unknown"}
                    journal_outcome("unknown")
            if inner_statuses and any("error" in s for s in inner_statuses):
                errors = [s["error"] for s in inner_statuses if "error" in s]
                rejection_payload = {
                    "status": "rejected",
                    "reason": "exchange_inner_error",
                    "errors": errors,
                    "raw_response": result,
                }
                if self._is_insufficient_margin_rejection(rejection_payload):
                    logger.warning(
                        "Exchange rejected order for insufficient margin: %s (action_hash=%s)",
                        errors,
                        action_hash[:16],
                    )
                else:
                    logger.error(
                        "Exchange rejected order at inner level: %s (action_hash=%s)",
                        errors, action_hash[:16],
                    )
                # Do NOT cache inner-error rejections — the order did not
                # execute, so retries (e.g. from the next orphan-protection
                # sweep after the caller has fixed the price) must be
                # allowed to reach the exchange instead of being silently
                # swallowed by the dedup cache.  Release the in-flight slot.
                with self._order_dedup_lock:
                    self._recent_order_hashes.pop(action_hash, None)
                self._persist_order_dedup_cache()
                return rejection_payload

            # Only cache successfully accepted orders.  Rejected orders
            # are not "placed" and must remain retryable.
            with self._order_dedup_lock:
                self._recent_order_hashes[action_hash] = (now, result)
            self._persist_order_dedup_cache()
            return result

        except requests.exceptions.Timeout:
            # CRITICAL: On timeout, the order may have been accepted on-chain.
            # Overwrite the in-flight slot with a timeout marker to BLOCK
            # retries — caller must verify via fills.
            with self._order_dedup_lock:
                self._recent_order_hashes[action_hash] = (now, {"status": "timeout"})
            self._persist_order_dedup_cache()
            logger.error(
                f"Order TIMEOUT: action_hash={action_hash[:16]}... "
                f"Order may have executed on-chain. Blocking retries. "
                f"Verify position via get_positions() before retrying."
            )
            return {"status": "error", "message": "timeout — order may have executed, check positions"}

        except Exception as e:
            logger.error(f"Error posting order: {e}")
            now_err = time.time()
            with self._order_dedup_lock:
                if request_dispatched:
                    # We handed the payload off to api_manager.post() before
                    # the exception fired.  The exchange may have accepted it
                    # even though our client-side processing blew up.  Keep
                    # the dedup slot (convert to a failure marker) so a naïve
                    # retry with the same action_hash is blocked and the
                    # caller is forced to verify fills before resubmitting.
                    self._recent_order_hashes[action_hash] = (
                        now_err,
                        {"status": "post_exception", "error": str(e)},
                    )
                else:
                    # Pre-dispatch failure (signing / payload build) — the
                    # exchange never saw anything, so release the slot so a
                    # retry after fixing the underlying problem can proceed.
                    self._recent_order_hashes.pop(action_hash, None)
            self._persist_order_dedup_cache()
            return {"status": "error", "message": str(e)}

    @staticmethod
    def _coerce_exchange_leverage(leverage: float) -> int:
        return _ord_coerce_exchange_leverage(leverage)

    def ensure_exchange_leverage(
        self,
        coin: str,
        leverage: float,
        *,
        is_cross: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Ensure new entries use the leverage we sized against locally."""
        target_leverage = self._coerce_exchange_leverage(leverage)
        margin_is_cross = self._default_leverage_is_cross if is_cross is None else bool(is_cross)
        cached_leverage = self._exchange_leverage_cache.get(coin)
        cached_margin_mode = self._exchange_margin_mode_cache.get(coin)
        if cached_leverage == target_leverage and (
            cached_margin_mode is None or cached_margin_mode == margin_is_cross
        ):
            return {
                "status": "success",
                "cached": True,
                "leverage": target_leverage,
                "isCross": margin_is_cross,
            }

        asset_idx = self._get_asset_index(coin)
        if asset_idx is None:
            return {"status": "error", "message": f"Unknown coin: {coin}"}

        if self.dry_run:
            self._exchange_leverage_cache[coin] = target_leverage
            self._exchange_margin_mode_cache[coin] = margin_is_cross
            return {
                "status": "simulated",
                "leverage": target_leverage,
                "isCross": margin_is_cross,
            }

        action = {
            "type": "updateLeverage",
            "asset": asset_idx,
            "isCross": margin_is_cross,
            "leverage": target_leverage,
        }
        logger.info(
            "Setting %s leverage to %sx (%s)",
            coin,
            target_leverage,
            "cross" if margin_is_cross else "isolated",
        )
        result = self._post_order(action)
        if self._is_order_result_success(result):
            self._exchange_leverage_cache[coin] = target_leverage
            self._exchange_margin_mode_cache[coin] = margin_is_cross
            return {
                "status": "success",
                "leverage": target_leverage,
                "isCross": margin_is_cross,
                "raw_result": result,
            }
        logger.error(
            "Failed to set leverage for %s to %sx (%s): %s",
            coin,
            target_leverage,
            "cross" if margin_is_cross else "isolated",
            result,
        )
        return {
            "status": "error",
            "message": "leverage_update_failed",
            "leverage": target_leverage,
            "isCross": margin_is_cross,
            "raw_result": result,
        }

    def schedule_dead_man_cancel(self, timeout_s: Optional[float] = None, *, reason: str = "order") -> Dict[str, Any]:
        """Reject account-wide cancellation: an entry timeout must not remove exit orders."""
        return {"status": "rejected", "reason": "account_wide_cancel_would_remove_protection"}

    def clear_dead_man_cancel(self) -> Dict[str, Any]:
        """Remove a pending Hyperliquid scheduleCancel deadline."""
        result = self._post_order({"type": "scheduleCancel"})
        if self._is_order_result_success(result):
            self._last_schedule_cancel_deadline_ms = 0
        return result

    def place_market_order(self, coin: str, side: str, size: float,
                           leverage: float = 1, reduce_only: bool = False) -> Dict:
        """
        Place a market order on Hyperliquid.

        Args:
            coin: Coin symbol (e.g., "BTC")
            side: "buy" or "sell"
            size: Size in coins
            leverage: Leverage multiplier (default 1)
            reduce_only: Only reduce position (default False)

        Returns:
            Order result dict
        """
        side = self._normalize_order_side(side)
        self._refresh_external_kill_switch()

        # Kill switch and daily loss only block NEW positions (not closes).
        # reduce_only orders MUST always go through so the bot can exit
        # positions during emergencies and when protective orders fail.
        if not reduce_only:
            if self._kill_switch_is_active():
                logger.warning(f"Kill switch active - rejecting market order {coin} {side}")
                return {"status": "rejected", "reason": "kill_switch_active"}

            if self.check_daily_loss(refresh_from_fills=True):
                reason = self.get_safety_stop_reason()
                logger.warning(
                    "Live safety stop (%s) - rejecting market order %s %s",
                    reason,
                    coin,
                    side,
                )
                return {"status": "rejected", "reason": self._safety_stop_rejection_code()}

        # Get asset index
        asset_idx = self._get_asset_index(coin)
        if asset_idx is None:
            return {"status": "error", "message": f"Unknown coin: {coin}"}

        # Get mid price.  Exits get one even when the sanity check rejects it.
        mid = self._exit_reference_price(coin, side) if reduce_only else self._get_mid_price(coin)
        if not mid:
            return {"status": "error", "message": f"Could not get mid price for {coin}"}

        # Validate price sanity before proceeding
        if not reduce_only and not self._validate_price(coin, mid):
            return {"status": "rejected", "reason": "price_sanity_failed",
                    "message": f"Price ${mid} for {coin} failed sanity check"}

        # Apply slippage
        price = self._apply_market_slippage(mid, side)
        requested_size = float(size)

        # Position size limit only applies to new positions, not closes.
        # A reduce_only order can never increase exposure, so blocking it
        # would leave the position stuck open (un-closeable).
        notional = size * price
        if not reduce_only:
            if notional > self.max_position_size:
                logger.warning(f"Position size ${notional:.2f} exceeds limit ${self.max_position_size:.2f}")
                return {"status": "rejected", "reason": "position_size_exceeded"}
            # Hard $ cap on any single live order (bootstrap safety net).
            if self.max_order_usd and notional > self.max_order_usd:
                capped_size = self.max_order_usd / price
                logger.warning(
                    "place_market_order: capping %s %s size %.6f -> %.6f "
                    "to honor LIVE_MAX_ORDER_USD=$%.2f (was $%.2f notional)",
                    coin, side, size, capped_size, self.max_order_usd, notional,
                )
                size = capped_size
                notional = size * price
                if size <= 0:
                    return {"status": "rejected", "reason": "order_cap_zero_size"}
            # Exchange-enforced minimum notional: Hyperliquid silently drops
            # orders below $10.  Reject here with a clear reason instead of
            # sending a no-op order and waiting for fill verification to
            # time out.
            if self.min_order_usd and notional < self.min_order_usd:
                # Tiny price drift between _rescale_size_for_live (signal
                # entry price) and here (live mid) can leave us a few cents
                # below the $11 floor.  Floor UP to ~min*1.02 in-place as
                # long as the bump stays under max_order_usd.  This is
                # cheaper than rejecting the order: the caller has already
                # paid for signal generation, firewall, rescale, and
                # signing.
                bumped = False
                if self.max_order_usd and self.min_order_usd > 0:
                    target_notional = min(
                        self.max_order_usd,
                        self.min_order_usd * 1.02,
                    )
                    candidate_size = target_notional / price if price > 0 else 0
                    candidate_notional = candidate_size * price
                    # Only bump if the new size is within 25% of the
                    # original — anything larger means the rescale
                    # computed the wrong size entirely and should fail
                    # loudly instead of silently scaling up.
                    if (
                        candidate_notional >= self.min_order_usd
                        and candidate_notional <= self.max_order_usd
                        and candidate_size <= size * 1.25
                    ):
                        self._incr_entry_metric("min_notional_floorups")
                        logger.info(
                            "place_market_order: floor-up %s %s %.6f -> "
                            "%.6f (notional $%.2f -> $%.2f) to clear "
                            "Hyperliquid's $%.2f minimum after price drift",
                            coin, side, size, candidate_size,
                            notional, candidate_notional, self.min_order_usd,
                        )
                        size = candidate_size
                        notional = candidate_notional
                        bumped = True
                if not bumped:
                    self._incr_entry_metric("rejected_below_min_notional")
                    logger.warning(
                        "place_market_order: rejecting %s %s size %.6f -- "
                        "notional $%.2f is below Hyperliquid's $%.2f "
                        "minimum.  Raise LIVE_MAX_ORDER_USD or fund the "
                        "live wallet so rescaling produces a larger order.",
                        coin, side, size, notional, self.min_order_usd,
                    )
                    return {
                        "status": "rejected",
                        "reason": "below_exchange_minimum_notional",
                        "notional": round(notional, 4),
                        "min_notional": self.min_order_usd,
                    }

            leverage_result = self.ensure_exchange_leverage(coin, leverage)
            if leverage_result.get("status") not in {"success", "simulated"}:
                self._incr_entry_metric("rejected_exchange")
                return {
                    "status": "rejected",
                    "reason": "leverage_update_failed",
                    "coin": coin,
                    "leverage": self._coerce_exchange_leverage(leverage),
                    "leverage_result": leverage_result,
                }

        # Format price and size for Hyperliquid's strict wire protocol
        # (5 sig figs, (6 - szDecimals) decimals for perps, no trailing
        # zeros).  Emitting plain ``round(x, 8)`` produces strings like
        # ``"33.95015"`` which the exchange rejects as "Order has invalid
        # price." — outer response is still ``status:ok`` so the order
        # looks accepted but silently never fills.
        sz_decimals = self.sz_decimals_map.get(coin, 0)
        wire_price = _hl_format_price(price, sz_decimals)
        wire_size = _hl_format_size(size, sz_decimals)
        if wire_size == "0":
            logger.warning(
                "place_market_order: %s %s rounds to zero at szDecimals=%d "
                "(raw size %.10f). Rejecting.",
                coin, side, sz_decimals, size,
            )
            return {"status": "rejected", "reason": "size_rounds_to_zero"}

        # Build order.
        # H1 (audit): attach an exchange-level ``cloid`` derived
        # deterministically from the order's canonical wire form.  Retries
        # of the same logical order reproduce the same cloid and benefit
        # from Hyperliquid's server-side dedup, but genuinely-different
        # orders get distinct cloids.  The time-bucket salt (1 s) keeps
        # the cloid stable across retry jitter while guaranteeing a new
        # cloid if the caller intentionally re-submits the exact same
        # order ~seconds apart.
        time_bucket = int(time.time())
        decision_id = _ENTRY_ORDER_DECISION.get()
        cloid = self._make_cloid("entry", decision_id) if decision_id and not reduce_only else self._make_cloid(
            "market", coin, side.lower(), wire_size, wire_price,
            bool(reduce_only), time_bucket,
        )
        order = {
            "a": asset_idx,
            "b": side.lower() == "buy",
            "p": wire_price,
            "s": wire_size,
            "r": reduce_only,
            "t": {"limit": {"tif": OrderType.LIMIT_IOC.value}},
            "c": cloid,
        }

        action = {
            "type": "order",
            "orders": [order],
            "grouping": "na"
        }

        logger.info(
            "Placing market order: %s %s %.8f with worst_px=$%.2f "
            "(cap_ref_notional=$%.2f) cloid=%s...",
            coin,
            side,
            size,
            price,
            notional,
            cloid[:10],
        )
        result = self._post_order(action)
        if isinstance(result, dict):
            result = dict(result)
            result["requested_size"] = requested_size
            result["submitted_size"] = float(size)
            result["submitted_notional"] = float(notional)
            result["wire_size"] = wire_size
            result["wire_price"] = wire_price
            reported_fill_size = self._extract_reported_fill_size(result)
            if reported_fill_size is not None:
                result["exchange_reported_fill_size"] = reported_fill_size
            reported_fill_price = self._extract_reported_fill_price(result)
            if reported_fill_price is not None:
                result["exchange_reported_fill_price"] = reported_fill_price

        if self._is_order_result_success(result) and not self.dry_run:
            self.orders_today += 1

        return result

    def verify_fill(self, coin: str, expected_side: str, expected_size: float,
                    timeout: float = 10.0, poll_interval: float = 1.0,
                    blocking: Optional[bool] = None,
                    baseline_position_size: float = 0.0) -> Optional[Dict]:
        """
        Verify an order fill against exchange positions.

        Non-blocking by default (single snapshot poll) to avoid stalling
        trading-cycle threads. Set ``blocking=True`` to keep the legacy
        poll-with-timeout behavior.

        Args:
            coin: Expected coin
            expected_side: "buy" or "sell"
            expected_size: Expected position size change
            timeout: Max seconds to wait
            poll_interval: Seconds between polls
            blocking: Override instance default verification mode
            baseline_position_size: Signed position size before order submission.
                Fill verification checks the delta from this baseline, not the
                total position, so pre-existing positions cannot falsely verify
                a rejected order.

        Returns:
            Position dict if verified, None if not found after timeout
        """
        if self.dry_run:
            return {"status": "verified", "dry_run": True}

        expected_side = self._normalize_order_side(expected_side)
        blocking_mode = self._fill_verify_blocking if blocking is None else bool(blocking)
        baseline_position_size = float(baseline_position_size or 0.0)

        def _poll_once(attempt: int) -> Optional[Dict]:
            # P0-3: fill verification MUST see fresh exchange state.  The
            # cached clearinghouseState TTL is 10 s — long enough to accept
            # a position that never actually filled if a previous tick
            # was cached right before our order was placed.
            positions = self.get_positions(force_fresh=True)
            if positions is None:
                raise RuntimeError("positions_unavailable")
            for pos in positions:
                pos_coin = pos.get("coin", "")
                pos_size = float(pos.get("szi", 0) or 0)

                if pos_coin != coin or abs(pos_size) == 0:
                    continue

                # Verify side matches (buy → positive szi, sell → negative)
                if expected_side == "buy" and pos_size < 0:
                    continue
                if expected_side == "sell" and pos_size > 0:
                    continue

                signed_delta = pos_size - baseline_position_size
                fill_size = signed_delta if expected_side == "buy" else -signed_delta
                if fill_size <= 0:
                    continue
                if fill_size < expected_size * 0.5:
                    logger.warning(
                        f"Fill partial: {coin} got delta {fill_size:.6f} "
                        f"vs expected {expected_size:.6f}"
                    )
                    continue

                matched_size = min(fill_size, expected_size)
                partial_fill = matched_size < (expected_size * 0.99)
                position_entry_price = self._coerce_float(
                    pos.get("entry_price", pos.get("entryPx", 0)),
                    0.0,
                )

                logger.info(
                    "Fill VERIFIED: %s delta=%.6f protected_size=%.6f "
                    "(total_position=%.6f, baseline=%.6f, expected=%.6f, attempt %d)",
                    coin,
                    fill_size,
                    matched_size,
                    pos_size,
                    baseline_position_size,
                    expected_size,
                    attempt,
                )
                return {
                    "status": "verified",
                    "coin": coin,
                    "size": matched_size,
                    "position_size": pos_size,
                    "position_delta": fill_size,
                    "baseline_position_size": baseline_position_size,
                    "partial_fill": partial_fill,
                    "attempt": attempt,
                    "entry_price": position_entry_price if position_entry_price > 0 else None,
                }
            return None

        if not blocking_mode:
            try:
                return _poll_once(attempt=1)
            except Exception as e:
                logger.debug(f"Fill verification snapshot error: {e}")
                return None

        deadline = time.time() + timeout
        attempt = 0

        while time.time() < deadline:
            attempt += 1
            try:
                match = _poll_once(attempt=attempt)
                if match:
                    match["elapsed_s"] = round(time.time() - (deadline - timeout), 2)
                    return match
            except Exception as e:
                logger.debug(f"Fill verification poll error: {e}")

            time.sleep(poll_interval)

        logger.warning(
            f"Fill NOT verified after {timeout}s: {coin} {expected_side} {expected_size}"
        )
        return None

    def place_limit_order(self, coin: str, side: str, size: float, price: float,
                          leverage: float = 1, reduce_only: bool = False,
                          post_only: bool = False) -> Dict:
        """
        Place a limit order on Hyperliquid.

        Args:
            coin: Coin symbol
            side: "buy" or "sell"
            size: Size in coins
            price: Limit price
            leverage: Leverage (default 1)
            reduce_only: Only reduce position (default False)
            post_only: Use add-liquidity-only tif for maker entries

        Returns:
            Order result dict
        """
        side = self._normalize_order_side(side)
        self._refresh_external_kill_switch()

        # Kill switch and position size limit only block NEW positions.
        # reduce_only orders MUST go through so the bot can exit positions.
        if not reduce_only:
            if self._kill_switch_is_active():
                logger.warning(f"Kill switch active - rejecting limit order {coin}")
                return {"status": "rejected", "reason": "kill_switch_active"}
            if self.check_daily_loss(refresh_from_fills=True):
                reason = self.get_safety_stop_reason()
                logger.warning(
                    "Live safety stop (%s) - rejecting limit order %s %s",
                    reason,
                    coin,
                    side,
                )
                return {"status": "rejected", "reason": self._safety_stop_rejection_code()}

        asset_idx = self._get_asset_index(coin)
        if asset_idx is None:
            return {"status": "error", "reason": "maker_asset_not_resolved", "message": f"Unknown coin: {coin}"}

        # Position size check only for new positions
        notional = size * price
        if not reduce_only:
            if notional > self.max_position_size:
                logger.warning(f"Position size ${notional:.2f} exceeds limit")
                return {"status": "rejected", "reason": "position_size_exceeded"}
            # Hard $ cap on any single live order (bootstrap safety net).
            if self.max_order_usd and notional > self.max_order_usd:
                capped_size = self.max_order_usd / price
                logger.warning(
                    "place_limit_order: capping %s %s size %.6f -> %.6f "
                    "to honor LIVE_MAX_ORDER_USD=$%.2f (was $%.2f notional)",
                    coin, side, size, capped_size, self.max_order_usd, notional,
                )
                size = capped_size
                notional = size * price
                if size <= 0:
                    return {"status": "rejected", "reason": "order_cap_zero_size"}
            # Exchange-enforced minimum notional — Hyperliquid silently
            # drops orders below $10.  Reject here with a clear reason.
            if self.min_order_usd and notional < self.min_order_usd:
                logger.warning(
                    "place_limit_order: rejecting %s %s size %.6f -- notional "
                    "$%.2f is below Hyperliquid's $%.2f minimum.",
                    coin, side, size, notional, self.min_order_usd,
                )
                return {
                    "status": "rejected",
                    "reason": "below_exchange_minimum_notional",
                    "notional": round(notional, 4),
                    "min_notional": self.min_order_usd,
                }

            leverage_result = self.ensure_exchange_leverage(coin, leverage)
            if leverage_result.get("status") not in {"success", "simulated"}:
                return {
                    "status": "rejected",
                    "reason": "leverage_update_failed",
                    "coin": coin,
                    "leverage": self._coerce_exchange_leverage(leverage),
                    "leverage_result": leverage_result,
                }

        # Format for Hyperliquid wire protocol — see place_market_order
        # for the full rationale.  Without szDecimals-aware rounding the
        # exchange returns "Order has invalid price" under a
        # ``status: ok`` wrapper and our fill verification times out.
        sz_decimals = self.sz_decimals_map.get(coin, 0)
        wire_price = _hl_format_price(price, sz_decimals)
        wire_size = _hl_format_size(size, sz_decimals)
        if wire_size == "0":
            logger.warning(
                "place_limit_order: %s %s rounds to zero at szDecimals=%d "
                "(raw size %.10f). Rejecting.",
                coin, side, sz_decimals, size,
            )
            return {"status": "rejected", "reason": "size_rounds_to_zero"}

        # H1: exchange-level cloid for retry idempotency.
        tif = OrderType.LIMIT_ALO.value if post_only else OrderType.LIMIT_GTC.value
        time_bucket = int(time.time())
        decision_id = _ENTRY_ORDER_DECISION.get()
        cloid = self._make_cloid("entry", decision_id) if decision_id and not reduce_only else self._make_cloid(
            "limit", coin, side.lower(), wire_size, wire_price,
            bool(reduce_only), tif, time_bucket,
        )
        order = {
            "a": asset_idx,
            "b": side.lower() == "buy",
            "p": wire_price,
            "s": wire_size,
            "r": reduce_only,
            "t": {"limit": {"tif": tif}},
            "c": cloid,
        }

        action = {
            "type": "order",
            "orders": [order],
            "grouping": "na"
        }

        logger.info(
            "Placing %s limit order: %s %s %.6f @ $%.2f (notional: $%.2f) cloid=%s",
            "post-only" if post_only else "GTC",
            coin, side, size, price, notional, cloid[:10],
        )
        result = self._post_order(action)
        if isinstance(result, dict):
            result = dict(result)
            result["requested_size"] = float(size)
            result["submitted_size"] = float(size)
            result["submitted_notional"] = float(notional)
            result["wire_size"] = wire_size
            result["wire_price"] = wire_price
            result["entry_order_type"] = "post_only_limit" if post_only else "limit"
            result["resting_oids"] = self._extract_resting_order_ids(result)
            reported_fill_size = self._extract_reported_fill_size(result)
            if reported_fill_size is not None:
                result["exchange_reported_fill_size"] = reported_fill_size
            reported_fill_price = self._extract_reported_fill_price(result)
            if reported_fill_price is not None:
                result["exchange_reported_fill_price"] = reported_fill_price

        if self._is_order_result_success(result) and not self.dry_run:
            self.orders_today += 1

        return result

    def place_trigger_order(self, coin: str, side: str, size: float,
                            trigger_price: float, tp_or_sl: str = "sl") -> Dict:
        """
        Place a trigger order (stop loss or take profit).

        Args:
            coin: Coin symbol
            side: "buy" or "sell"
            size: Size in coins
            trigger_price: Price to trigger at
            tp_or_sl: "sl" for stop loss, "tp" for take profit

        Returns:
            Order result dict
        """
        side = self._normalize_order_side(side)

        # Validate trigger price
        import math
        if not trigger_price or trigger_price <= 0 or math.isnan(trigger_price) or math.isinf(trigger_price):
            logger.error("Invalid trigger price for %s %s: %s", coin, tp_or_sl, trigger_price)
            return {"status": "error", "message": f"Invalid trigger price: {trigger_price}"}

        asset_idx = self._get_asset_index(coin)
        if asset_idx is None:
            return {"status": "error", "message": f"Unknown coin: {coin}"}

        # Hyperliquid's trigger orders need BOTH a trigger price AND a
        # limit price in the ``p`` field.  ``p="0"`` was wrong — the
        # exchange rejects it with "Order has invalid price" under a
        # ``status: ok`` wrapper, and the position sits unprotected.
        #
        # ``p`` is the limit cap applied once the trigger fires, so we
        # pad the trigger_price by a slippage buffer in the direction
        # that lets the resulting market order match:
        #   buy  (closing short) → p = trigger * (1 + slippage)
        #   sell (closing long)  → p = trigger * (1 - slippage)
        # 5% slippage is the Hyperliquid SDK default for market_close.
        slippage = 0.05
        if side.lower() == "buy":
            limit_px = trigger_price * (1 + slippage)
        else:
            limit_px = trigger_price * (1 - slippage)

        sz_decimals = self.sz_decimals_map.get(coin, 0)
        wire_size = _hl_format_size(size, sz_decimals)
        wire_trigger_px = _hl_format_price(trigger_price, sz_decimals)
        wire_limit_px = _hl_format_price(limit_px, sz_decimals)
        if wire_size == "0":
            logger.warning(
                "place_trigger_order: %s %s rounds to zero at szDecimals=%d "
                "(raw size %.10f). Rejecting.",
                coin, side, sz_decimals, size,
            )
            return {"status": "rejected", "reason": "size_rounds_to_zero"}
        if wire_trigger_px == "0" or wire_limit_px == "0":
            logger.error(
                "place_trigger_order: formatted price rounded to 0 for %s "
                "(trigger=%s, limit=%s, raw_trigger=%s, raw_limit=%s). Rejecting.",
                coin, wire_trigger_px, wire_limit_px, trigger_price, limit_px,
            )
            return {
                "status": "rejected",
                "reason": "price_rounds_to_zero",
            }

        # H1: exchange-level cloid for retry idempotency.  Trigger orders
        # get re-placed when protective-update cycles run, so a stable
        # cloid per (coin, leg, trigger) tuple lets the exchange reject
        # a redundant second submission instead of letting us stack
        # duplicate SL/TP legs.
        time_bucket = int(time.time())
        cloid = self._make_cloid(
            "trigger", tp_or_sl, coin, side.lower(), wire_size,
            wire_trigger_px, wire_limit_px, time_bucket,
        )
        order = {
            "a": asset_idx,
            "b": side.lower() == "buy",
            "p": wire_limit_px,
            "s": wire_size,
            "r": True,  # SL/TP must be reduce_only to close the position
            "t": {
                "trigger": {
                    "isMarket": True,
                    "triggerPx": wire_trigger_px,
                    "tpsl": tp_or_sl,
                }
            },
            "c": cloid,
        }

        action = {
            "type": "order",
            "orders": [order],
            "grouping": "na"
        }

        logger.info(
            "Placing %s trigger: %s %s size=%s trigger=%s limit=%s cloid=%s",
            tp_or_sl, coin, side, wire_size, wire_trigger_px, wire_limit_px,
            cloid[:10] + "…",
        )
        result = self._post_order(action)

        return result

    def _place_protective_orders_with_retries(
        self,
        coin: str,
        close_side: str,
        size: float,
        sl_price: float,
        tp_price: float,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
        """
        Place SL/TP with bounded retries.

        AUDIT M2 — selective leg retry.  Previously, ANY per-attempt
        failure triggered ``cancel_all_orders(coin=coin)`` which wiped
        BOTH legs even when one succeeded — leaving the position
        completely unprotected in the retry window and wasting the good
        leg's slippage cost.  Now we:
          * Track per-leg success across attempts.
          * Only re-place legs that haven't yet succeeded (cloid
            idempotency from H1 prevents accidental duplicate placement
            if a previous request silently made it through).
          * Do NOT cancel the successful leg between retries — it stays
            live and provides partial protection.
        """
        sl_result: Dict[str, Any] = {"status": "error", "message": "not_attempted"}
        tp_result: Dict[str, Any] = {"status": "error", "message": "not_attempted"}
        sl_ok = False
        tp_ok = False

        for attempt in range(1, self._protective_order_retries + 1):
            if not sl_ok:
                sl_result = self.place_trigger_order(
                    coin,
                    close_side,
                    size,
                    sl_price,
                    tp_or_sl="sl",
                )
                sl_ok = self._is_order_result_success(sl_result)

            if not tp_ok:
                tp_result = self.place_trigger_order(
                    coin,
                    close_side,
                    size,
                    tp_price,
                    tp_or_sl="tp",
                )
                tp_ok = self._is_order_result_success(tp_result)

            if sl_ok and tp_ok:
                return sl_result, tp_result, attempt

            # Which specific leg(s) still need to retry?  Log precisely so
            # on-call can tell whether the position is partially protected
            # during the backoff window.
            missing = []
            if not sl_ok:
                missing.append("sl")
            if not tp_ok:
                missing.append("tp")
            logger.error(
                "Protective order placement incomplete for %s on attempt %d/%d: "
                "missing=%s sl=%s tp=%s",
                coin,
                attempt,
                self._protective_order_retries,
                ",".join(missing) or "none",
                sl_result,
                tp_result,
            )

            if attempt >= self._protective_order_retries:
                break

            # AUDIT M2 — do NOT call ``cancel_all_orders`` here.  The old
            # code wiped the good leg (if any) before retrying, creating
            # an unprotected window.  The failed leg produced no resting
            # order (it failed placement), so there is nothing to cancel;
            # and the good leg is already protecting the position and
            # must stay live across the retry delay.

            delay = (self._protective_order_retry_delay_s * attempt) + random.uniform(
                0.0,
                self._protective_order_retry_jitter_s,
            )
            logger.warning(
                "Retrying protective orders for %s in %.2fs (attempt %d/%d, "
                "still needed: %s)",
                coin,
                delay,
                attempt + 1,
                self._protective_order_retries,
                ",".join(missing) or "none",
            )
            time.sleep(delay)

        return sl_result, tp_result, self._protective_order_retries

    def cancel_order(self, coin: str, order_id: int) -> bool:
        """
        Cancel a specific order.

        Args:
            coin: Coin symbol
            order_id: Order ID from exchange

        Returns:
            True if cancelled successfully
        """
        asset_idx = self._get_asset_index(coin)
        if asset_idx is None:
            logger.warning(f"Cannot cancel order for unknown coin: {coin}")
            return False

        action = {
            "type": "cancel",
            "cancels": [{"a": asset_idx, "o": order_id}]
        }

        result = self._post_order(action)
        ok = self._is_order_result_success(result)
        if not ok:
            logger.warning(
                "Cancel rejected for %s oid=%s: %s",
                coin,
                order_id,
                result,
            )
        return ok

    def cancel_all_orders(self, coin: Optional[str] = None) -> int:
        """
        Cancel all open orders (optionally for a specific coin).

        Returns the count of confirmed cancellations.  Prefer
        :meth:`cancel_all_orders_detailed` (P0-2) when the caller needs to
        distinguish "fetch failed" from "fetched and found zero orders".
        """
        result = self.cancel_all_orders_detailed(coin=coin)
        return int(result.get("cancelled_count", 0))

    def cancel_entry_orders_detailed(self, coin: Optional[str] = None) -> Dict[str, Any]:
        """Cancel identifiable entries without touching protection."""
        return self.cancel_all_orders_detailed(coin=coin, entries_only=True)

    def cancel_all_orders_detailed(
        self, coin: Optional[str] = None, *, entries_only: bool = False,
    ) -> Dict[str, Any]:
        """Cancel all open orders and return a structured result.

        P0-2 (audit): the legacy ``cancel_all_orders()`` returns ``0`` on BOTH
        "fetch failed" and "no open orders" — so shutdown code was marking
        cancellation complete even when exchange state was unknown.  This
        variant separates those cases so the emergency path can tell the
        difference and retry on failure.

        Returns
        -------
        dict with keys:
            ``success``         : True iff open-order fetch succeeded AND
                                  every attempt returned an exchange ack
            ``fetch_succeeded`` : True iff ``get_open_orders()`` returned a
                                  list (possibly empty)
            ``open_orders_seen``: int count from the fetch (0 if fetch_failed)
            ``cancelled_count`` : confirmed cancellations
            ``failed_count``    : attempts that did not return success
            ``reason``          : human-readable short tag
        """
        logger.info(f"Cancelling all orders{f' for {coin}' if coin else ''}")

        try:
            # P0-3: a cancel-all sweep MUST NOT be satisfied by a cached
            # open-order response.  If the cache is stale it could miss
            # an order that was placed in the last 2 s and we would mark
            # shutdown_orders_cancelled=True while that order stays live.
            orders = self.get_open_orders(force_fresh=True)
            if orders is None:
                logger.warning(
                    "cancel_all_orders: open orders unavailable - refusing to assume there are none"
                )
                return {
                    "success": False,
                    "fetch_succeeded": False,
                    "open_orders_seen": 0,
                    "cancelled_count": 0,
                    "failed_count": 0,
                    "reason": "fetch_failed",
                }
            if not orders:
                return {
                    "success": True,
                    "fetch_succeeded": True,
                    "open_orders_seen": 0,
                    "cancelled_count": 0,
                    "failed_count": 0,
                    "reason": "no_open_orders",
                }

            if coin:
                wanted_coin = str(coin).upper()
                orders = [
                    o for o in orders
                    if str(o.get("coin", "") or "").upper() == wanted_coin
                ]

            cancelled = 0
            failed = 0
            preserved = 0
            for order in orders:
                if entries_only:
                    if self._is_protective_order(order) or (
                        isinstance(order.get("t"), dict) and "trigger" in order["t"]
                    ):
                        preserved += 1
                        continue
                    if order.get("reduceOnly", order.get("reduce_only")) is not False or (
                        order.get("isTrigger", order.get("is_trigger")) is not False
                    ):
                        # The fallback openOrders view may omit protection fields.
                        failed += 1
                        continue
                order_id = order.get("oid") or order.get("order_id") or order.get("id")
                if order_id is None:
                    logger.warning("cancel_all_orders: open order missing oid/order_id/id: %s", order)
                    failed += 1
                    continue
                if self.cancel_order(order.get("coin"), order_id):
                    cancelled += 1
                else:
                    failed += 1

            if failed:
                logger.warning(
                    "cancel_all_orders: confirmed %d/%d cancellations%s",
                    cancelled,
                    len(orders) - preserved,
                    f" for {coin}" if coin else "",
                )
            return {
                "success": failed == 0,
                "fetch_succeeded": True,
                "open_orders_seen": len(orders),
                "cancelled_count": cancelled,
                "failed_count": failed,
                "preserved_count": preserved,
                "reason": "ok" if failed == 0 else "partial_cancel",
            }
        except Exception as e:
            logger.error(f"Error cancelling orders: {e}")
            return {
                "success": False,
                "fetch_succeeded": False,
                "open_orders_seen": 0,
                "cancelled_count": 0,
                "failed_count": 0,
                "reason": f"exception:{type(e).__name__}",
            }

    def close_position(self, coin: str) -> Dict:
        """
        Close entire position on a coin with market order.

        Args:
            coin: Coin symbol

        Returns:
            Order result dict
        """
        logger.info(f"Closing position on {coin}")

        try:
            # P0-3: closing a position is a safety decision; the cached
            # 10-s clearinghouseState could claim size=0 for a position we
            # just opened, making this a silent no-op.  Force fresh.
            positions = self.get_positions(force_fresh=True)
            if positions is None:
                logger.warning("close_position(%s): positions unavailable", coin)
                return {"status": "error", "reason": "positions_unavailable", "message": "Positions unavailable"}
            pos = next((p for p in positions if str(p.get("coin", "")).upper() == coin.upper()), None)

            if not pos:
                logger.warning(f"No position found for {coin}")
                return {"status": "error", "message": "No position found"}
            coin = pos["coin"]  # The exchange's own spelling, e.g. kPEPE.

            size = abs(pos.get("size", 0))
            if size <= 0:
                logger.warning("close_position(%s): position size is zero -- may have been closed concurrently", coin)
                return {"status": "error", "message": "Position size is zero (may have been closed by SL/TP)"}
            side = "sell" if pos.get("szi", 0) > 0 else "buy"

            return self.place_market_order(coin, side, size, reduce_only=True)

        except Exception as e:
            logger.error(f"Error closing position on {coin}: {e}")
            return {"status": "error", "message": str(e)}

    def _close_position_with_retries(self, coin: str, reason: str) -> Dict:
        """Emergency close helper used when a fresh entry is unprotected."""
        last_result: Dict[str, Any] = {"status": "error", "message": "not_attempted"}
        for attempt in range(1, self._emergency_close_retries + 1):
            last_result = self.close_position(coin)
            if self._is_order_result_success(last_result):
                logger.warning(
                    "Closed %s after %s (attempt %d/%d)",
                    coin,
                    reason,
                    attempt,
                    self._emergency_close_retries,
                )
                return last_result
            if attempt >= self._emergency_close_retries:
                break
            delay = (self._emergency_close_retry_delay_s * attempt) + random.uniform(
                0.0,
                self._protective_order_retry_jitter_s,
            )
            logger.error(
                "Close retry for %s after %s failed on attempt %d/%d: %s. Retrying in %.2fs",
                coin,
                reason,
                attempt,
                self._emergency_close_retries,
                last_result,
                delay,
            )
            time.sleep(delay)
        # Terminal failure: naked live position cannot be left sitting open.
        # Escalate to emergency_close_all() which will cancel every resting
        # order AND activate the sticky kill switch so no further entries are
        # placed until an operator resolves the incident manually.
        logger.critical(
            "Failed to close %s after %s (%d attempts); escalating to "
            "emergency_close_all + kill switch: %s",
            coin,
            reason,
            self._emergency_close_retries,
            last_result,
        )
        try:
            self.activate_kill_switch(
                f"close_retry_exhausted:{coin}:{reason}",
                status_reason="close_retry_exhausted",
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.critical("activate_kill_switch failed during escalation: %s", exc)
        try:
            self.emergency_close_all()
        except Exception as exc:  # pragma: no cover - defensive
            logger.critical(
                "emergency_close_all failed during %s escalation: %s", reason, exc
            )
        return last_result

    # Each positions request already retries internally and can take most of a
    # minute when the API hangs, so attempts alone do not bound the wait.
    _EMERGENCY_FETCH_BUDGET_S = 15.0

    def _emergency_positions(self) -> Tuple[List[Dict[str, Any]], bool]:
        """Return ``(positions, confirmed)`` for an emergency close.

        Retries the exchange first.  If it never answers, falls back to the last
        positions it did report: the closes are reduce-only, so an outdated entry
        is rejected by the exchange instead of opening something new.
        """
        started = time.monotonic()
        for attempt in range(1, self._emergency_close_retries + 1):
            # P0-3: must be exchange truth, not a cached snapshot that could omit
            # a position opened right before the emergency trigger.
            positions = self.get_positions(force_fresh=True)
            if positions is not None:
                return positions, True
            logger.critical(
                "Emergency close: positions unavailable (attempt %d/%d)",
                attempt, self._emergency_close_retries,
            )
            if time.monotonic() - started >= self._EMERGENCY_FETCH_BUDGET_S:
                break
            if attempt < self._emergency_close_retries:
                time.sleep(self._emergency_close_retry_delay_s * attempt)
        fallback = list(self._last_known_positions.values())
        logger.critical(
            "Emergency close: using last known positions: %s",
            [(pos.get("coin"), pos.get("szi")) for pos in fallback] or "none",
        )
        return fallback, False

    def _emergency_close_position(self, pos: Dict[str, Any], confirmed: bool) -> Dict:
        """Close one position with retries, from the snapshot when it cannot be refreshed."""
        coin = pos["coin"]
        result: Dict[str, Any] = {"status": "error", "message": "not_attempted"}
        for attempt in range(1, self._emergency_close_retries + 1):
            if confirmed:
                result = self.close_position(coin)
                confirmed = result.get("reason") != "positions_unavailable"
            if not confirmed:
                signed_size = self._coerce_float(pos.get("szi"), 0.0)
                result = self.place_market_order(
                    coin, "sell" if signed_size > 0 else "buy", abs(signed_size), reduce_only=True,
                )
            if self._is_order_result_success(result):
                logger.warning(
                    "Close acknowledged for %s (attempt %d/%d); checking venue position",
                    coin, attempt, self._emergency_close_retries,
                )
                return result
            if attempt < self._emergency_close_retries:
                wait = self._emergency_close_retry_delay_s * attempt
                logger.warning(
                    "Emergency close retry for %s in %.1fs (attempt %d/%d): %s",
                    coin, wait, attempt, self._emergency_close_retries, result,
                )
                time.sleep(wait)
        logger.error(
            "FAILED to close %s after %d attempts. Manual intervention required.",
            coin, self._emergency_close_retries,
        )
        return result

    def emergency_close_all(self) -> List[Dict]:
        """
        Stop entries and request reduce-only closes without removing protection.

        No single failed step stops the closes.  If the account cannot be
        confirmed flat afterwards, the operator is alerted.

        Returns:
            List of close results
        """
        logger.critical("🔴 EMERGENCY CLOSE ALL TRIGGERED")
        try:
            self.activate_kill_switch("emergency_close_all", status_reason="emergency_close_all")
        except Exception as exc:
            logger.critical("Kill switch activation failed during emergency close; closing anyway: %s", exc)
        try:
            sweep = self.cancel_entry_orders_detailed()
            if not sweep["success"]:
                logger.critical("Entry cancellation incomplete: %s; operator verification required", sweep)
        except Exception as exc:
            logger.critical("Entry cancellation failed during emergency close; closing anyway: %s", exc)

        results = []
        positions, confirmed = self._emergency_positions()
        for pos in positions:
            if not pos.get("coin"):
                continue
            try:
                results.append(self._emergency_close_position(pos, confirmed))
            except Exception as exc:
                logger.error("Error in emergency close of %s: %s", pos["coin"], exc)
                results.append({"status": "error", "message": str(exc)})

        if positions or not confirmed:
            remaining = self.get_positions(force_fresh=True)
            if remaining is None or remaining:
                detail = (
                    "Still open: " + ", ".join(f"{pos['coin']} {pos['szi']}" for pos in remaining)
                    if remaining else "The exchange did not report positions, so nothing confirms the account is flat."
                )
                logger.critical("Emergency close not confirmed flat; operator verification required. %s", detail)
                try:
                    from src.notifications import telegram_bot as tg
                    tg.notify_emergency_close_incomplete(detail)
                except Exception as exc:
                    logger.warning("Emergency close alert skipped: %s", exc)

        return results

    def get_positions(self, *, force_fresh: bool = False) -> Optional[List[Dict]]:
        """
        Get current open positions from exchange.

        Parameters
        ----------
        force_fresh : bool
            P0-3 (audit).  When True the clearinghouseState request bypasses
            the 10s TTL cache so safety-critical callers (fill verification,
            emergency close, orphan-protection sweeps) see the exchange
            state as it is NOW rather than up to 10 s stale.

        Returns:
            List of position dicts, or None when exchange state is unavailable
        """
        try:
            if not self.public_address:
                logger.warning("No public address configured")
                return None

            data = self.get_account_state(force_fresh=force_fresh)
            positions = data.get("assetPositions") if isinstance(data, dict) else None
            if not isinstance(positions, list):
                return None
            normalized = []
            for row in positions:
                pos = row.get("position", row) if isinstance(row, dict) else None
                if not isinstance(pos, dict) or not isinstance(pos.get("coin"), str) or not pos["coin"].strip():
                    return None
                size = self._coerce_float(pos.get("szi", pos.get("size")), default=math.nan)
                if not math.isfinite(size):
                    return None
                if size:
                    normalized.append(self._normalize_position(row))
            self._last_known_positions = {pos["coin"]: dict(pos) for pos in normalized}
            return normalized

        except Exception as e:
            logger.error(f"Error getting positions: {e}")
            return None

    @staticmethod
    def _extract_open_orders_response(data: Any) -> Optional[List[Dict[str, Any]]]:
        """Normalize Hyperliquid open-order responses to a list of dicts."""
        if data is None:
            return None
        if isinstance(data, list):
            return [dict(order) for order in data if isinstance(order, dict)]
        if isinstance(data, dict):
            if data.get("error"):
                return None
            for key in ("orders", "data", "result", "response"):
                value = data.get(key)
                if isinstance(value, list):
                    return [dict(order) for order in value if isinstance(order, dict)]
                if isinstance(value, dict):
                    nested = LiveTrader._extract_open_orders_response(value)
                    if nested is not None:
                        return nested
        return None

    def _record_order_visibility_status(
        self,
        *,
        ok: bool,
        order_count: Optional[int],
        reason: str,
    ) -> None:
        status = {
            "source": "frontendOpenOrders",
            "ok": bool(ok),
            "order_count": order_count,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self._state_lock:
            self._last_order_visibility_status = status

    def get_open_orders(self, *, force_fresh: bool = False) -> Optional[List[Dict]]:
        """
        Get current open orders from exchange, including trigger TP/SL orders.

        Parameters
        ----------
        force_fresh : bool
            P0-3 (audit). When True the frontendOpenOrders request bypasses
            cache so safety-critical callers (cancel-all sweeps,
            orphan-protection legs, emergency close) see every order the
            exchange thinks is live, not a stale cached value.

        Returns:
            List of open order dicts, or None when exchange state is unavailable.
        """
        try:
            if not self.public_address:
                logger.warning("No public address configured")
                return None

            # Plain openOrders can omit frontend trigger metadata. The
            # frontendOpenOrders endpoint includes the fields needed to
            # recognize TP/SL legs and cancel duplicates safely.
            data = self.api_manager.post(
                {"type": "frontendOpenOrders", "user": self.public_address},
                priority=Priority.HIGH,
                timeout=10,
                force_fresh=force_fresh,
            )

            orders = self._extract_open_orders_response(data)
            if orders is None:
                self._record_order_visibility_status(
                    ok=False,
                    order_count=None,
                    reason="malformed_or_unavailable",
                )
                logger.error(
                    "Error getting open orders: frontendOpenOrders returned "
                    "unusable response type=%s",
                    type(data).__name__,
                )
                return None
            if not orders:
                try:
                    fallback_data = self.api_manager.post(
                        {"type": "openOrders", "user": self.public_address},
                        priority=Priority.HIGH,
                        timeout=10,
                        force_fresh=force_fresh,
                    )
                    fallback_orders = self._extract_open_orders_response(fallback_data)
                    if fallback_orders:
                        logger.warning(
                            "frontendOpenOrders returned 0 orders but openOrders "
                            "returned %d; using fallback order view for safety.",
                            len(fallback_orders),
                        )
                        orders = fallback_orders
                except Exception as exc:
                    logger.debug("openOrders fallback after empty frontend view failed: %s", exc)
            self._record_order_visibility_status(
                ok=True,
                order_count=len(orders),
                reason="ok",
            )
            return orders

        except Exception as e:
            self._record_order_visibility_status(
                ok=False,
                order_count=None,
                reason=f"exception:{type(e).__name__}",
            )
            logger.error(f"Error getting open orders: {e}")
            return None
    def apply_regime_overlay(self, signal: TradeSignal, regime_data: Optional[Dict] = None) -> TradeSignal:
        """
        Apply regime-based position sizing and risk adjustments to a signal.

        Fetches regime prediction from self.regime_forecaster if available,
        or uses provided regime_data. Applies dynamic sizing and stop loss adjustments.

        Args:
            signal: TradeSignal to modify
            regime_data: Optional pre-computed regime data dict with 'regime' and 'confidence' keys

        Returns:
            Modified signal with adjusted size and risk parameters
        """
        regime_info = None

        # Fetch regime data from forecaster if available
        if self.regime_forecaster and not regime_data:
            try:
                regime_info = self.regime_forecaster.predict_regime(signal.coin)
            except Exception as e:
                logger.debug(f"Failed to fetch regime data for {signal.coin}: {e}")
        elif regime_data:
            regime_info = regime_data

        if not regime_info:
            return signal

        # Avoid mutating caller-owned signal objects in-place. This keeps
        # upstream audit logs and strategy traces immutable.
        adjusted = copy.deepcopy(signal)

        regime = regime_info.get("regime", "neutral")
        confidence = regime_info.get("confidence", 0.0)

        # CRIT-FIX CRIT-4 (continued): remove the position_pct * effective_size fallback.
        # execute_signal now guarantees signal.size > 0 before calling this method.
        # Use signal.size directly; log an error if somehow it's still unset here.
        base_size = adjusted.size or 0.0
        if base_size <= 0:
            logger.error(
                f"apply_regime_overlay: signal.size not set for {adjusted.coin} -- "
                f"skipping size adjustment (execute_signal should have computed it first)"
            )
            return adjusted

        # 1. CRASH regime: reduce size 60%, tighten stop loss to 3% ROE.
        if regime == "crash" and confidence > 0.4:
            adjusted.size = base_size * 0.4  # 60% reduction = multiply by 0.4
            adjusted.position_pct *= 0.4
            adjusted.risk.stop_loss_pct = 0.03
            adjusted.risk.sync_reward_to_risk()
            logger.warning(
                f"REGIME OVERLAY: crash detected (conf={confidence:.2f}), "
                f"reducing size 60%, tightening SL to 3% ROE for {adjusted.coin}"
            )

        # 2. VOLATILE regime: reduce size 30%, widen stop loss to 8% ROE.
        elif regime == "volatile":
            adjusted.size = base_size * 0.7  # 30% reduction = multiply by 0.7
            adjusted.position_pct *= 0.7
            adjusted.risk.stop_loss_pct = 0.08
            adjusted.risk.sync_reward_to_risk()
            logger.info(
                f"REGIME OVERLAY: volatile detected, "
                f"reducing size 30%, widening SL to 8% ROE for {adjusted.coin}"
            )

        # 3. BULLISH regime: allow full size, boost by 10%
        elif regime == "bullish" and confidence > 0.6:
            adjusted.size = base_size * 1.1  # 10% boost
            adjusted.position_pct *= 1.1
            logger.info(
                f"REGIME OVERLAY: bullish confirmed (conf={confidence:.2f}), "
                f"boosting size 10% for {adjusted.coin}"
            )

        return adjusted

    def _apply_order_usd_cap(
        self,
        signal: TradeSignal,
        open_positions: Optional[List[Dict[str, Any]]] = None,
        source_policy: Optional[Dict[str, Any]] = None,
        allow_live_mirror_floorup: bool = False,
    ) -> Optional[TradeSignal]:
        """
        Clamp signal.size so its notional never exceeds self.max_order_usd.

        This is a *hard* safety net for the live-trading bootstrap phase.
        Even when paper sizing, rescaling, or regime overlay produce a larger
        size, nothing above max_order_usd ($3 by default) is sent to the
        exchange.  If the required minimum coin quantity would round to zero,
        the trade is dropped entirely (returns None).

        Args:
            signal: TradeSignal with signal.size already computed.
            open_positions: Optional normalized live positions for same-side
                merge detection.
            source_policy: Optional allocator policy for the signal source.

        Returns:
            Same signal (possibly with shrunken size), or None if the cap
            would require a zero-sized order.
        """
        if self.max_order_usd is None or self.max_order_usd <= 0:
            return signal

        size = float(signal.size or 0)
        if size <= 0:
            return signal

        mid = self._get_mid_price(signal.coin)
        if not mid or mid <= 0:
            # Cannot evaluate notional — err on the side of caution and drop
            logger.warning(
                "Cannot apply $%.2f cap to %s: mid price unavailable -- dropping trade",
                self.max_order_usd,
                signal.coin,
            )
            return None

        notional = size * mid
        if notional > self.max_order_usd:
            capped_size = self.max_order_usd / mid
            if capped_size <= 0:
                logger.warning(
                    "Order cap $%.2f produces zero size for %s @ $%.4f -- dropping trade",
                    self.max_order_usd,
                    signal.coin,
                    mid,
                )
                return None

            logger.info(
                "Capping %s size to honor LIVE_MAX_ORDER_USD=$%.2f: "
                "%.6f -> %.6f (notional $%.2f -> $%.2f)",
                signal.coin,
                self.max_order_usd,
                size,
                capped_size,
                notional,
                capped_size * mid,
            )
            signal.size = capped_size
            notional = capped_size * mid

        # Reject anything below the exchange minimum — Hyperliquid silently
        # drops sub-$10 orders and fill verification times out.
        if self.min_order_usd and notional < self.min_order_usd:
            target_notional = min(self.max_order_usd, self.min_order_usd * 1.02)
            target_size = (target_notional / mid) if target_notional > 0 else 0.0
            bump_multiplier = (target_notional / notional) if notional > 0 else float("inf")
            policy = dict(source_policy or {})
            policy_status = str(policy.get("status", "unknown") or "unknown").lower()
            same_side_position = self._find_same_side_position(signal, open_positions)

            floor_reason = ""
            floor_metric = ""
            if (
                same_side_position
                and self.min_order_same_side_merge_enabled
                and bump_multiplier <= self.min_order_same_side_max_bump_multiplier
            ):
                floor_reason = (
                    f"same-side merge into existing {signal.coin} {self._signal_side_value(signal)}"
                )
                floor_metric = "min_notional_same_side_merges"
            else:
                allowed_source_status = {"active", "unknown"}
                if self.min_order_allow_policy_error_floorup:
                    allowed_source_status.add("policy_error")
                if self.min_order_allow_degraded_sources:
                    allowed_source_status.update({"warmup", "degraded"})
                side_value = self._signal_side_value(signal)
                confidence = float(signal.confidence or 0.0)
                side_floor_ok = (
                    side_value != "short"
                    or confidence >= self.min_order_short_min_confidence
                )
                if (
                    self.min_order_top_tier_enabled
                    and confidence >= self.min_order_top_tier_min_confidence
                    and side_floor_ok
                    and policy_status in allowed_source_status
                    and bump_multiplier <= self.min_order_top_tier_max_bump_multiplier
                ):
                    floor_reason = (
                        f"top-tier signal (confidence {confidence:.0%}, "
                        f"source status {policy_status})"
                    )
                    floor_metric = "min_notional_top_tier_floorups"
                elif allow_live_mirror_floorup:
                    floor_reason = "paper-to-live mirror final minimum floor"
                    floor_metric = "min_notional_mirror_floorups"

            if floor_reason and target_size > 0:
                self._incr_entry_metric("min_notional_floorups")
                self._incr_entry_metric(floor_metric)
                logger.info(
                    "Flooring %s to exchange minimum via %s: %.6f -> %.6f "
                    "(notional $%.2f -> $%.2f, bump %.2fx)",
                    signal.coin,
                    floor_reason,
                    size,
                    target_size,
                    notional,
                    target_notional,
                    bump_multiplier,
                )
                signal.size = target_size
                return signal

            self._incr_entry_metric("rejected_below_min_notional")
            self._incr_entry_metric("approved_but_not_executable")
            logger.warning(
                "Approved %s signal is not executable: notional $%.2f is below "
                "Hyperliquid's $%.2f minimum and no safe floor-up path applied "
                "(confidence %.0f%%, source=%s, source_status=%s, same_side=%s, bump %.2fx).",
                signal.coin,
                notional,
                self.min_order_usd,
                float(signal.confidence or 0.0) * 100,
                self._signal_source_key(signal),
                policy_status,
                "yes" if same_side_position else "no",
                bump_multiplier,
            )
            return None

        return signal

    def _maker_entry_price(self, coin: str, side: str) -> Optional[float]:
        """Return a non-crossing maker price near mid for an entry order."""
        mid = self._get_mid_price(coin)
        if not mid or mid <= 0:
            return None
        offset = max(0.0, float(self.maker_entry_offset_bps or 0.0)) / 10_000.0
        if self._normalize_order_side(side) == "buy":
            return mid * (1.0 - offset)
        return mid * (1.0 + offset)

    def _place_entry_order(
        self,
        coin: str,
        side: str,
        size: float,
        *,
        leverage: float,
        baseline_position_size: float = 0.0,
    ) -> Dict[str, Any]:
        """Place a live entry using maker-first policy when configured."""
        mode = self.entry_execution_mode
        if mode == "market":
            result = self.place_market_order(
                coin, side, size, leverage=leverage, reduce_only=False,
            )
            if isinstance(result, dict):
                result = dict(result)
                result.setdefault("entry_order_type", "market")
            return result

        limit_price = self._maker_entry_price(coin, side)
        if not limit_price or limit_price <= 0:
            logger.warning(
                "Maker entry price unavailable for %s %s; %s",
                coin,
                side,
                "falling back to market" if mode == "maker_then_market" else "rejecting",
            )
            if mode == "maker_then_market" and self.maker_entry_fallback_to_market:
                fallback = self.place_market_order(
                    coin, side, size, leverage=leverage, reduce_only=False,
                )
                if isinstance(fallback, dict):
                    fallback = dict(fallback)
                    fallback["entry_order_type"] = "maker_fallback_market"
                return fallback
            return {"status": "rejected", "reason": "maker_price_unavailable"}

        self._incr_entry_metric("maker_entry_attempts")
        maker_result = self.place_limit_order(
            coin,
            side,
            size,
            limit_price,
            leverage=leverage,
            reduce_only=False,
            post_only=True,
        )
        if not self._is_order_result_success(maker_result):
            self._incr_entry_metric("maker_entry_rejected")
            if (
                mode == "maker_then_market" and self.maker_entry_fallback_to_market
                and (maker_result or {}).get("reason") == "maker_asset_not_resolved"
            ):
                # No maker order could have been submitted on this local validation path.
                fallback = self.place_market_order(coin, side, size, leverage=leverage, reduce_only=False)
                if isinstance(fallback, dict):
                    return {**fallback, "entry_order_type": "maker_fallback_market"}
                return fallback
            # A second entry is unsafe after a submission, even if its response was lost.
            return maker_result

        if self.dry_run:
            return maker_result

        maker_fill_size = self._coerce_float(
            (maker_result or {}).get("exchange_reported_fill_size"), 0.0
        )
        submitted_size = self._coerce_float(
            (maker_result or {}).get("submitted_size"),
            size,
        )
        if maker_fill_size > 0:
            self._incr_entry_metric("maker_entry_immediate_fills")
            return maker_result

        resting_oids = self._extract_resting_order_ids(maker_result)
        if resting_oids and self.maker_entry_timeout_s > 0:
            logger.info(
                "Maker entry resting for %s %s oid(s)=%s; waiting %.2fs before fallback policy",
                coin, side, resting_oids, self.maker_entry_timeout_s,
            )
            time.sleep(self.maker_entry_timeout_s)

        if resting_oids and not self.dry_run:
            fill_check = self.verify_fill(
                coin,
                side,
                submitted_size,
                timeout=max(0.1, min(1.0, self._fill_verify_poll_s)),
                poll_interval=max(0.1, min(1.0, self._fill_verify_poll_s)),
                blocking=False,
                baseline_position_size=baseline_position_size,
            )
            if fill_check:
                self._incr_entry_metric("maker_entry_resting_fills")
                maker_result = dict(maker_result)
                maker_result["maker_fill_check"] = fill_check
                maker_result["exchange_reported_fill_size"] = fill_check.get("size", submitted_size)
                if fill_check.get("entry_price"):
                    maker_result["exchange_reported_fill_price"] = fill_check.get("entry_price")
                return maker_result

        # Record uncertainty before requesting a cancellation.
        decision_id = _ENTRY_ORDER_DECISION.get()
        if resting_oids and decision_id and self.public_address:
            journal = self._durable_order_journal()
            journal.observe(self._make_cloid("entry", decision_id), "cancel_pending")
        for oid in resting_oids:
            try:
                self.cancel_order(coin, oid)
            except Exception as exc:
                logger.warning("Failed to cancel resting maker entry %s %s oid=%s: %s", coin, side, oid, exc)

        # Cancel intent is not proof the order did not fill while being canceled.
        self._incr_entry_metric("maker_entry_unfilled")
        return {
            "status": "cancel_requested",
            "reason": "maker_entry_unfilled_or_unconfirmed",
            "coin": coin,
            "side": side,
            "maker_entry_result": maker_result,
            "entry_order_type": "post_only_limit",
        }

    def execute_signal(
        self,
        signal: Union[TradeSignal, Dict[str, Any]],
        bypass_firewall: bool = False,
    ) -> Optional[Dict]:
        """
        Main entry point: execute a trade signal through firewall.

        Pipeline:
          1. Validate signal through DecisionFirewall (unless bypassed)
          2. Check kill switch and daily loss
          3. Place entry order (maker-first by default, market for fallback/emergency)
          4. Place stop loss trigger
          5. Place take profit trigger
          6. Return execution result

        Args:
            signal: TradeSignal object
            bypass_firewall: If True, skip DecisionFirewall validation.  This
                is used by the paper→live mirror path — the paper trade has
                already passed the firewall, so re-running it would always
                fail on the cooldown check ("COIN traded Ns ago") because the
                paper execution just happened.  Kill-switch, daily loss, and
                per-order caps still apply.

        Returns:
            Execution result dict or None if rejected
        """
        if not self.dry_run:
            from src.learning.strategy_evidence import live_entry_hold
            if reason := live_entry_hold():
                logger.warning("Live entry blocked: %s", reason)
                return None
        signal = self._coerce_signal(signal)
        source_key = self._signal_source_key(signal)
        self._incr_entry_metric("attempted_entry_signals")
        live_positions: Optional[List[Dict[str, Any]]] = None
        source_policy = self._get_source_policy(signal)

        # External kill-switch takes precedence over any other gate.
        self._refresh_external_kill_switch()
        if self.check_daily_loss(refresh_from_fills=True):
            reason = self.get_safety_stop_reason()
            if self._safety_stop_rejection_code() == "daily_loss_exceeded":
                self._incr_entry_metric("rejected_daily_loss")
            else:
                self._incr_entry_metric("rejected_kill_switch")
            logger.warning("Live safety stop (%s) - rejecting signal", reason)
            return None

        live_loss_ok, live_loss_reason = self._passes_live_recent_loss_guard(signal)
        if not live_loss_ok:
            self._incr_entry_metric("rejected_recent_live_loss")
            logger.warning(
                "Recent live loss guard - rejecting %s %s (%s)",
                signal.coin,
                self._signal_side_value(signal),
                live_loss_reason,
            )
            return None

        # Soft calibration pause: not sticky, just blocks live entries
        # while global ECE is above the live-pause threshold. Set by
        # the trading cycle (or any caller that touches calibration).
        if getattr(self, "_calibration_live_paused_this_cycle", False):
            self._incr_entry_metric("rejected_calibration_live_paused")
            logger.warning(
                "Live calibration pause - rejecting %s %s (global ECE above pause threshold)",
                signal.side, signal.coin,
            )
            return None

        if not self.dry_run and self._order_dedup_reconcile_required:
            self._incr_entry_metric("rejected_order_dedup_reconcile_required")
            logger.critical(
                "Startup order-dedup reconcile is still required (%d unresolved "
                "marker(s)); rejecting new live entry for %s until exchange "
                "positions/open orders are reconciled.",
                self._order_dedup_unresolved_restored,
                signal.coin,
            )
            return None

        if self.is_deployable():
            live_positions = self.get_firewall_positions()
            if live_positions is None:
                self._incr_entry_metric("rejected_positions_unavailable")
                logger.warning(
                    "Live positions unavailable - rejecting signal rather than trading blind"
                )
                return None

        if not bypass_firewall:
            live_account_value = self.get_account_value() if self.is_deployable() else None

            # Validate through firewall
            passed, reason = self.firewall.validate(
                signal,
                open_positions=live_positions,
                account_balance=live_account_value,
                # Genuine live entry (mirror path bypasses this block
                # entirely). When deployable, the exposure/margin caps must
                # use the real live wallet and reject if it is unavailable,
                # consistent with the live_positions-None guard above —
                # never silently fall back to the ~$10k paper balance.
                require_live_balance=self.is_deployable(),
            )
            if not passed:
                self._incr_entry_metric("rejected_firewall")
                logger.info(f"Signal rejected by firewall: {reason}")
                return None
        else:
            logger.debug(
                "Firewall bypass active for %s (mirror path -- paper trade already validated)",
                signal.coin,
            )

        # Check kill switch
        if self._kill_switch_is_active():
            self._incr_entry_metric("rejected_kill_switch")
            logger.warning("Kill switch active - rejecting signal")
            return None
        if not self.dry_run and self._is_protective_churn_quarantined(signal.coin):
            self._incr_entry_metric("rejected_protective_churn_coin")
            logger.critical(
                "Protective-order churn quarantine active for %s - rejecting "
                "new live entry for this coin while allowing other coins to trade",
                signal.coin,
            )
            return None

        # H10 (audit): Canary/source caps apply to NEW live entries only.
        # The read-compare-increment sequence is executed atomically in
        # ``_reserve_entry_slot`` so concurrent signals cannot race past
        # the cap.  Dry-run signals never consume real budget — matching
        # the prior behavior where only successful live entries counted.
        # The outer try/finally below guarantees the reservation is
        # released on any non-commit exit path (early return, exception,
        # order rejection) — the commit flips ``_slot_reserved`` to False
        # at the success point to keep the counter incremented.
        _slot_reserved = False
        if not self.dry_run:
            reserved, reserve_reason = self._reserve_entry_slot(
                source_key,
                source_policy=source_policy,
            )
            if not reserved:
                logger.info(
                    "Entry cap reached (%s) - rejecting %s (source=%s)",
                    reserve_reason,
                    signal.coin,
                    source_key,
                )
                return None
            _slot_reserved = True

        try:
            # CRIT-FIX CRIT-4: resolve canonical coin quantity BEFORE the regime overlay
            # so the overlay can apply a correct proportional multiplier.  The original
            # fallback `position_pct * effective_size` = `position_pct²` which produced
            # micro-orders (~0.48% of intended size) silently posted to the exchange.
            coin = signal.coin
            signal_side = signal.side.value.lower()
            entry_side = self._normalize_order_side(signal_side)
            side = entry_side

            if not (signal.size and signal.size > 0):
                # Compute coin quantity from USD notional: position_pct × max_position_size / mid
                mid = self._get_mid_price(coin)
                if not mid or mid <= 0:
                    self._incr_entry_metric("rejected_no_mid_price")
                    logger.warning(
                        f"Cannot compute order size for {coin}: no mid price available -- skipping"
                    )
                    return None
                position_usd = signal.position_pct * self.max_position_size
                import copy as _copy
                signal = _copy.deepcopy(signal)  # Avoid mutating caller's reference
                signal.size = position_usd / mid
                logger.debug(
                    f"Computed size for {coin}: ${position_usd:.2f} / ${mid:.4f} = {signal.size:.6f} coins"
                )

            # Tier soft-sizing dampener (H2): ScalingTier.kelly_dampen tightens
            # position_pct + size inside the tier's hard caps so each rung is
            # not only smaller-capped but also less aggressive at the same cap.
            # Applied BEFORE regime overlay so regime modifiers compose on top of
            # the dampened base, and BEFORE the hard $-cap so the floor-up logic
            # in _apply_order_usd_cap can still salvage viable orders.
            if self.kelly_dampen and self.kelly_dampen < 1.0 and signal.size and signal.size > 0:
                pre_pct = float(signal.position_pct or 0.0)
                pre_size = float(signal.size)
                signal.position_pct = pre_pct * self.kelly_dampen
                signal.size = pre_size * self.kelly_dampen
                self._incr_entry_metric("kelly_dampen_applied")
                logger.debug(
                    "Tier %s kelly_dampen=%.2f applied to %s: position_pct %.4f -> %.4f, size %.6f -> %.6f",
                    self.active_tier.name if self.active_tier else "(no tier)",
                    self.kelly_dampen,
                    coin,
                    pre_pct,
                    signal.position_pct,
                    pre_size,
                    signal.size,
                )

            # Apply regime overlay for dynamic position sizing (signal.size is now set)
            signal = self.apply_regime_overlay(signal)
            if self.risk_policy_engine and not dict((signal.context or {}).get("risk_policy", {}) or {}):
                signal = self.risk_policy_engine.apply(
                    signal,
                    regime_data={"regime": signal.regime} if signal.regime else None,
                    source_policy=source_policy,
                )

            signal = self._apply_risk_based_live_sizing(
                signal,
                source_policy=source_policy,
            )

            # Hard per-order $ cap — applied AFTER regime overlay and any paper→live
            # rescaling so nothing above max_order_usd ever hits the exchange.
            signal_context = signal.context if isinstance(signal.context, dict) else {}
            capped_signal = self._apply_order_usd_cap(
                signal,
                open_positions=live_positions,
                source_policy=source_policy,
                allow_live_mirror_floorup=bool(
                    bypass_firewall and signal_context.get("live_mirror")
                ),
            )
            if capped_signal is None:
                return None
            signal = capped_signal

            size = signal.size
            requested_entry_size = float(size)

            if not size or size <= 0:
                self._incr_entry_metric("rejected_invalid_size")
                logger.warning(f"Calculated size is 0 or negative for {coin} -- skipping")
                return None

            baseline_position_size = 0.0
            if not self.dry_run:
                positions_before_entry = live_positions if live_positions is not None else self.get_positions()
                if positions_before_entry is None:
                    self._incr_entry_metric("rejected_positions_unavailable")
                    logger.warning(
                        "Live positions unavailable before %s entry - rejecting rather "
                        "than verifying fill against an unknown baseline",
                        coin,
                    )
                    return None
                baseline_position_size = self._signed_position_size_from_positions(
                    coin,
                    positions_before_entry,
                ) or 0.0

            logger.info(f"Executing signal: {coin} {signal_side} {size:.4f} "
                       f"(confidence={signal.confidence:.0%}, "
                       f"leverage={signal.leverage}x)")

            # ── A6 shadow: log MakerExecutionPolicy.decide() recommendation
            # against a synthesized BBO (mid ± spread/2). PURE TELEMETRY:
            # the entry order placement below is unchanged. Two layers of
            # try/except guarantee the shadow can never break entry
            # execution on a live-money code path.
            #
            # Mid sourcing: prefer signal.entry_price (already computed
            # upstream by sizing/firewall) over a fresh API call. The
            # original implementation called self._get_mid_price(coin),
            # which issues an extra allMids HTTP round-trip per entry --
            # doubling per-entry API cost when the flag was ON, for pure
            # telemetry. We fall back to a fresh fetch ONLY if the
            # signal has no entry_price stamped (rare, but covered).
            try:
                import config as _cfg
                if getattr(_cfg, "MAKER_FIRST_SHADOW_ENABLED", False):
                    # datetime / timezone are already imported at module level;
                    # do NOT re-import here -- Python's local-scope rule would
                    # shadow them across the entire enclosing function and
                    # break unrelated datetime usage earlier in execute_signal.
                    from src.trading.maker_first_executor import (
                        BookState,
                        decide,
                        policy_for_source,
                    )
                    _mid = float(getattr(signal, "entry_price", 0.0) or 0.0)
                    if _mid <= 0:
                        # Fallback (rare): no upstream mid available. Only
                        # then do we issue the extra API call.
                        _mid = self._get_mid_price(coin) or 0.0
                    if _mid and _mid > 0:
                        _spread_bps = float(getattr(
                            _cfg, "MAKER_FIRST_SHADOW_SPREAD_BPS", 1.0,
                        ))
                        _half = _mid * _spread_bps / 20000.0
                        _book = BookState(bid=_mid - _half, ask=_mid + _half)
                        _src_key = self._signal_source_key(signal)
                        _policy = policy_for_source(_src_key)
                        _sig_age_s = 0.0
                        try:
                            _ts = getattr(signal, "timestamp", "")
                            if _ts:
                                _sig_dt = datetime.fromisoformat(
                                    str(_ts).replace("Z", "+00:00"),
                                )
                                _sig_age_s = max(
                                    0.0,
                                    (datetime.now(timezone.utc) - _sig_dt).total_seconds(),
                                )
                        except Exception:
                            pass
                        _decision = decide(
                            side=entry_side,
                            book=_book,
                            order=None,
                            policy=_policy,
                            signal_age_s=_sig_age_s,
                        )
                        _target_str = (
                            f"{_decision.target_price:.6f}"
                            if _decision.target_price else "-"
                        )
                        logger.info(
                            "MAKER_SHADOW [%s %s] src=%s age=%.1fs mid=%.6f "
                            "action=%s reason=%r target=%s",
                            coin, entry_side, _src_key, _sig_age_s, _mid,
                            _decision.action.value, _decision.reason,
                            _target_str,
                        )
            except Exception as _e:
                logger.debug("MAKER_SHADOW outer guard caught: %s", _e)

            # 1. Place entry order.  Non-urgent entries use maker-first
            # execution by default to reduce fee drag; emergency exits still
            # use market/reduce-only paths elsewhere.
            token = _ENTRY_ORDER_DECISION.set(str((signal.context or {}).get("decision_id") or signal.signal_id or ""))
            try:
                entry_result = self._place_entry_order(
                    coin, entry_side, size, leverage=signal.leverage,
                    baseline_position_size=baseline_position_size,
                )
            finally:
                _ENTRY_ORDER_DECISION.reset(token)

            if not self._is_order_result_success(entry_result):
                if self._is_insufficient_margin_rejection(entry_result):
                    self._incr_entry_metric("rejected_insufficient_margin")
                    logger.warning(
                        "Skipping %s %s entry due to insufficient margin: %s",
                        coin,
                        signal_side,
                        entry_result,
                    )
                else:
                    reason = ""
                    if isinstance(entry_result, dict):
                        reason = str(entry_result.get("reason", "") or "")
                    if reason != "below_exchange_minimum_notional":
                        self._incr_entry_metric("rejected_exchange")
                    logger.error(f"Failed to place entry order: {entry_result}")
                return entry_result

            # Update daily PnL after every execution to keep loss tracking current
            self.update_daily_pnl_from_fills()

            submitted_entry_size = float(entry_result.get("submitted_size", size) or size)
            expected_fill_size = submitted_entry_size
            exchange_reported_fill_size = self._coerce_float(
                entry_result.get("exchange_reported_fill_size"),
                0.0,
            )
            exchange_reported_fill_price = self._coerce_float(
                entry_result.get("exchange_reported_fill_price"),
                0.0,
            )
            if exchange_reported_fill_size > 0:
                expected_fill_size = exchange_reported_fill_size
            actual_fill_size = expected_fill_size
            verified_fill_price = 0.0
            fill_check = None

            # 1b. Verify the fill actually happened before placing SL/TP
            if not self.dry_run:
                try:
                    fill_check = self.verify_fill(
                        coin,
                        entry_side,
                        expected_fill_size,
                        timeout=self._fill_verify_timeout_s,
                        poll_interval=self._fill_verify_poll_s,
                        blocking=self._execute_fill_verify_blocking,
                        baseline_position_size=baseline_position_size,
                    )
                except TypeError:
                    # Backward-compatibility for monkeypatched/tests that still
                    # use the legacy verify_fill signature.
                    fill_check = self.verify_fill(
                        coin,
                        entry_side,
                        expected_fill_size,
                        timeout=self._fill_verify_timeout_s,
                        poll_interval=self._fill_verify_poll_s,
                    )
                if not fill_check:
                    if self._execute_fill_verify_blocking:
                        logger.error(
                            f"FILL NOT VERIFIED for {coin} {side} {expected_fill_size} -- "
                            f"skipping SL/TP placement. Manual intervention required."
                        )
                        return {
                            "status": "warning",
                            "message": "order posted but fill not verified",
                            "coin": coin,
                            "expected_fill_size": expected_fill_size,
                            "submitted_size": submitted_entry_size,
                            "entry_result": entry_result,
                        }
                    # P0-5 (audit): in non-blocking mode the legacy path
                    # went on to place reduce-only SL/TP orders using the
                    # *intended* size even though neither the fill poll
                    # nor the exchange response confirmed a position.
                    # A silently-rejected or 0-fill entry would leave
                    # naked reduce-only orders that (a) wait as ghosts
                    # until triggered by a later fill on the same coin,
                    # or (b) close an unrelated later position.  Before
                    # committing protective orders we do a *single* fresh
                    # position snapshot as a gate — if it still doesn't
                    # confirm the position we skip SL/TP and return a
                    # pending status so the caller / next cycle can
                    # reconcile properly.
                    gated_ok = False
                    gate_position_size = 0.0
                    gate_entry_price = 0.0
                    if exchange_reported_fill_size > 0:
                        gated_ok = True
                        gate_position_size = exchange_reported_fill_size
                        gate_entry_price = exchange_reported_fill_price
                    else:
                        try:
                            fresh_positions = self.get_positions(force_fresh=True)
                        except Exception as exc:
                            logger.warning(
                                "Fresh position gate fetch failed for %s: %s",
                                coin, exc,
                            )
                            fresh_positions = None
                        if fresh_positions:
                            for pos in fresh_positions:
                                if pos.get("coin") != coin:
                                    continue
                                raw_size = self._coerce_float(
                                    pos.get("size", pos.get("szi", 0)), 0.0
                                )
                                signed_delta = raw_size - baseline_position_size
                                delta_in_side = (
                                    signed_delta if entry_side == "buy" else -signed_delta
                                )
                                if delta_in_side > 0:
                                    gated_ok = True
                                    gate_position_size = abs(delta_in_side)
                                    gate_entry_price = self._coerce_float(
                                        pos.get("entry_price", pos.get("entryPx", 0)),
                                        0.0,
                                    )
                                    break

                    if not gated_ok:
                        logger.critical(
                            "P0-5 GATE: %s %s fill unconfirmed after entry "
                            "(exchange_reported=0, fresh position unchanged). "
                            "Skipping SL/TP placement so no naked reduce-only "
                            "orders are left behind.  Reconciliation sweep "
                            "will re-evaluate on the next cycle.",
                            coin, side,
                        )
                        self._incr_entry_metric("p0_5_gate_fill_unconfirmed")
                        return {
                            "status": "pending_fill",
                            "message": "fill_unconfirmed_sltp_deferred",
                            "coin": coin,
                            "expected_fill_size": expected_fill_size,
                            "submitted_size": submitted_entry_size,
                            "entry_result": entry_result,
                        }
                    actual_fill_size = gate_position_size
                    if gate_entry_price > 0 and verified_fill_price <= 0:
                        verified_fill_price = gate_entry_price
                    logger.info(
                        "Fill gated via %s for %s: confirmed size=%.6f; "
                        "proceeding with protective placement.",
                        ("exchange_reported" if exchange_reported_fill_size > 0
                         else "fresh_positions_gate"),
                        coin, actual_fill_size,
                    )
                else:
                    actual_fill_size = float(
                        fill_check.get("size", expected_fill_size) or expected_fill_size
                    )
                    verified_fill_price = self._coerce_float(fill_check.get("entry_price"), 0.0)
                    if actual_fill_size <= 0:
                        logger.error(
                            "Fill verification returned invalid size for %s: %s",
                            coin,
                            fill_check,
                        )
                        close_result = self._close_position_with_retries(coin, "invalid_fill_size")
                        return {
                            "status": "error",
                            "message": "invalid_fill_size",
                            "coin": coin,
                            "entry_result": entry_result,
                            "close_result": close_result,
                        }
                    if fill_check.get("partial_fill"):
                        logger.warning(
                            "Partial fill accepted for %s: protecting at least %.6f of requested %.6f",
                            coin,
                            actual_fill_size,
                            submitted_entry_size,
                        )

            # Protective sizing:
            # - If we verified a concrete position, protect the new fill delta.
            # - If verification is pending/non-blocking, protect intended size.
            # Same-side add-ons are deliberately not protected as total size
            # here; existing SL/TP remains live and manage_open_positions
            # consolidates once the new delta has protection.
            observed_position_size = 0.0
            if fill_check:
                observed_position_size = abs(
                    self._coerce_float(fill_check.get("position_size"), 0.0)
                )
                if observed_position_size > actual_fill_size * 1.01 and not self.dry_run:
                    logger.warning(
                        "Existing same-side %s position detected. Fresh fill "
                        "delta=%.6f, total_position=%.6f. Placing protection "
                        "for the new delta only; total-position consolidation "
                        "is deferred to manage_open_positions.",
                        coin,
                        actual_fill_size,
                        observed_position_size,
                    )
                    protective_size = actual_fill_size
                else:
                    protective_size = max(actual_fill_size, observed_position_size)
            else:
                protective_size = max(expected_fill_size, submitted_entry_size)
            if protective_size <= 0:
                logger.error(
                    "Cannot place protective orders for %s: computed size is invalid "
                    "(actual=%.6f expected=%.6f submitted=%.6f)",
                    coin,
                    actual_fill_size,
                    expected_fill_size,
                    submitted_entry_size,
                )
                close_result = self._close_position_with_retries(coin, "invalid_protective_size") if not self.dry_run else None
                return {
                    "status": "error",
                    "message": "invalid_protective_size",
                    "coin": coin,
                    "entry_result": entry_result,
                    "close_result": close_result,
                }
            if protective_size > actual_fill_size * 1.01:
                logger.info(
                    "Protective size for %s expanded from %.6f to %.6f to cover potential "
                    "partial-fill remainders.",
                    coin,
                    actual_fill_size,
                    protective_size,
                )

            # 2. Calculate stop loss and take profit prices from actual fill price when available.
            entry_anchor_price = exchange_reported_fill_price or verified_fill_price
            if entry_anchor_price <= 0:
                mid = self._get_mid_price(coin)
                if not mid:
                    logger.error(
                        "Cannot place SL/TP for %s: neither fill price nor mid price is available. "
                        "Position is UNPROTECTED -- closing immediately.",
                        coin,
                    )
                    close_result = None
                    if not self.dry_run:
                        close_result = self._close_position_with_retries(coin, "missing_entry_price_for_protection")
                    return {
                        "status": "error",
                        "message": "entry_price_unavailable_for_sl_tp",
                        "coin": coin,
                        "entry_result": entry_result,
                        "close_result": close_result,
                    }
                entry_anchor_price = mid
                logger.warning(
                    "SL/TP for %s falling back to mid price %.6f (fill price unavailable).",
                    coin,
                    entry_anchor_price,
                )

            # A1: pass atr_pct from signal context so the ATR-floor
            # (config.ATR_STOP_FLOOR_ENABLED) can widen tight production
            # stops that would otherwise trip on intra-bar noise.
            sl_price, tp_price = signal.risk.resolve_trigger_prices(
                entry_anchor_price,
                side,
                signal.leverage,
                atr_pct=(signal.context or {}).get("atr_pct"),
            )

            close_side = "sell" if side == "buy" else "buy"
            sl_result, tp_result, protective_attempts = self._place_protective_orders_with_retries(
                coin,
                close_side,
                protective_size,
                sl_price,
                tp_price,
            )

            sl_ok_final = self._is_order_result_success(sl_result)
            tp_ok_final = self._is_order_result_success(tp_result)
            if not sl_ok_final or not tp_ok_final:
                # AUDIT M2 — per-leg reporting + orphan cleanup.
                # With selective retry (see _place_protective_orders_with_retries)
                # we may reach this branch with ONE leg resting on the exchange
                # (e.g. SL succeeded, TP failed).  If we simply close the
                # position with a reduce-only market order the surviving
                # trigger will fire later against empty inventory and open a
                # brand-new (orphan) position on the opposite side.  Cancel
                # every resting order on the coin FIRST so the subsequent
                # close leaves no protective tripwire behind.
                missing_legs = []
                surviving_legs = []
                if sl_ok_final:
                    surviving_legs.append("sl")
                else:
                    missing_legs.append("sl")
                if tp_ok_final:
                    surviving_legs.append("tp")
                else:
                    missing_legs.append("tp")
                logger.error(
                    "Protective order placement failed for %s after %d attempts "
                    "(missing=%s, surviving=%s)",
                    coin,
                    protective_attempts,
                    ",".join(missing_legs) or "none",
                    ",".join(surviving_legs) or "none",
                )
                close_result = None
                if not self.dry_run:
                    if surviving_legs:
                        try:
                            self.cancel_all_orders(coin=coin)
                            logger.warning(
                                "Cancelled surviving protective leg(s) for %s "
                                "before emergency close: %s",
                                coin,
                                ",".join(surviving_legs),
                            )
                        except Exception as exc:
                            logger.error(
                                "Failed to cancel surviving protective legs for "
                                "%s before close (%s): %s",
                                coin,
                                ",".join(surviving_legs),
                                exc,
                            )
                    close_result = self._close_position_with_retries(coin, "protective_order_failed")
                return {
                    "status": "error",
                    "message": "protective_order_failed",
                    "coin": coin,
                    "protective_order_attempts": protective_attempts,
                    "protective_legs_missing": missing_legs,
                    "protective_legs_surviving": surviving_legs,
                    "entry_result": entry_result,
                    "stop_loss_result": sl_result,
                    "take_profit_result": tp_result,
                    "close_result": close_result,
                }

            logger.info(f"Placed SL @ ${sl_price:.2f}, TP @ ${tp_price:.2f}")

            # Schedule deferred protective order resize if we over-protected
            # due to pending fill verification (protective_size >> actual_fill).
            if protective_size > actual_fill_size * 1.10 and not self.dry_run:
                import threading as _threading
                _protect_side = "sell" if side == "buy" else "buy"
                _threading.Thread(
                    target=self._deferred_protective_resize,
                    args=(coin, _protect_side, protective_size, sl_price, tp_price),
                    kwargs={"tp_or_sl_type": ("sl", "tp")},
                    daemon=True,
                    name=f"protect-resize-{coin}",
                ).start()

            # Return summary
            if self._is_order_result_success(entry_result) and not self.dry_run:
                # H10: the slot was already reserved atomically at the top
                # of this function; commit it by clearing the release flag.
                # The counter stays at its reserved value.
                _slot_reserved = False
                self._incr_entry_metric("executed_entry_signals")
                # H5: persist so a restart inside this UTC day cannot silently
                # reset canary budget that has already been consumed.
                self._persist_source_orders_today()
            return {
                "status": "success",
                "coin": coin,
                "side": signal_side,
                "size": actual_fill_size,
                "protected_size": protective_size,
                "entry_fill_price": entry_anchor_price,
                "requested_size": requested_entry_size,
                "submitted_size": submitted_entry_size,
                "exchange_reported_fill_size": (
                    exchange_reported_fill_size if exchange_reported_fill_size > 0 else None
                ),
                "exchange_reported_fill_price": (
                    exchange_reported_fill_price if exchange_reported_fill_price > 0 else None
                ),
                "fill_verified": bool(fill_check),
                "protective_order_attempts": protective_attempts,
                "leverage": signal.leverage,
                "entry_result": entry_result,
                "dry_run": self.dry_run,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }

        except Exception as e:
            logger.error(f"Error executing signal: {e}")
            return {"status": "error", "message": str(e)}
        finally:
            # H10: release the reservation on any non-commit exit path
            # (early returns, exception, order rejection).  If _slot_reserved
            # was set back to False at the success point, the counter stays
            # incremented and the budget tracks committed entries only.
            if _slot_reserved:
                self._release_entry_slot(source_key)

    def get_stats(self) -> Dict:
        """
        Get current trader statistics.

        Returns:
            Stats dict with orders, fills, PnL, kill switch status
        """
        self._check_daily_reset()
        with self._state_lock:
            state_snapshot = {
                "status_reason": self.status_reason,
                "kill_switch_active": self.kill_switch_active,
                "kill_switch_reason": self._kill_switch_reason or None,
                "daily_pnl": round(self.daily_pnl, 2),
                "daily_realized_pnl": round(self.daily_realized_pnl, 2),
                "daily_unrealized_pnl": round(self.daily_unrealized_pnl, 2),
                "orders_today": self.orders_today,
                "fills_today": self.fills_today,
                "source_orders_today": dict(self._source_orders_today),
                "total_entry_signals_today": int(sum(self._source_orders_today.values())),
                "entry_metrics": dict(self._entry_metrics),
                "orphan_protection": dict(self._last_orphan_protection_summary),
                "order_hygiene_audit": dict(self._last_order_hygiene_audit),
                "live_sizing": dict(self._last_sizing_explanation),
                "order_visibility": dict(self._last_order_visibility_status),
                "protective_churn_trips": self._protective_churn_trips,
                "protective_churn_quarantined_coins": dict(
                    getattr(self, "_protective_churn_quarantined_coins", {}) or {}
                ),
            }

        return {
            "live_enabled": self.live_requested,
            "deployable": self.is_deployable(),
            "dry_run": self.dry_run,
            "signer_available": self.signer is not None,
            "agent_wallet_address": self.agent_wallet_address,
            "public_address": self.public_address,
            "status_reason": state_snapshot["status_reason"],
            "kill_switch_active": state_snapshot["kill_switch_active"],
            "kill_switch_reason": state_snapshot["kill_switch_reason"],
            "daily_pnl": state_snapshot["daily_pnl"],
            "daily_realized_pnl": state_snapshot["daily_realized_pnl"],
            "daily_unrealized_pnl": state_snapshot["daily_unrealized_pnl"],
            "daily_pnl_limit": self.max_daily_loss,
            "orders_today": state_snapshot["orders_today"],
            "fills_today": state_snapshot["fills_today"],
            "source_orders_today": state_snapshot["source_orders_today"],
            "total_entry_signals_today": state_snapshot["total_entry_signals_today"],
            "max_orders_per_source_per_day": self.max_orders_per_source_per_day,
            "canary_mode": self.canary_mode,
            "canary_max_order_usd": self.canary_max_order_usd,
            "canary_max_signals_per_day": self.canary_max_signals_per_day,
            "active_tier": (
                summarize_tier(self.active_tier) if self.active_tier is not None else None
            ),
            "kelly_dampen": self.kelly_dampen,
            "external_kill_switch_file": self.external_kill_switch_file or None,
            "kill_switch_state_file": self.kill_switch_state_file or None,
            "max_position_size": self.max_position_size,
            "max_position_size_configured": self._max_position_size_configured,
            "max_order_usd": self.max_order_usd,
            "order_dedup_window_s": self._ORDER_DEDUP_WINDOW,
            "order_visibility": state_snapshot["order_visibility"],
            "orphan_protection": state_snapshot["orphan_protection"],
            "order_hygiene_audit": state_snapshot["order_hygiene_audit"],
            "live_sizing": state_snapshot["live_sizing"],
            "risk_sizing": {
                "enabled": bool(self.risk_sizing_enabled),
                "risk_per_trade_pct": float(self.live_risk_per_trade_pct),
                "max_margin_per_order_pct": float(self.live_max_margin_per_order_pct),
                "min_margin_per_order_usd": float(self.live_min_margin_per_order_usd),
            },
            "entry_execution": {
                "mode": self.entry_execution_mode,
                "maker_offset_bps": float(self.maker_entry_offset_bps),
                "maker_timeout_s": float(self.maker_entry_timeout_s),
                "fallback_to_market": bool(self.maker_entry_fallback_to_market),
            },
            "dynamic_source_caps_allow_static_expansion": bool(
                self.dynamic_source_caps_allow_static_expansion
            ),
            "protective_churn_trips": int(state_snapshot["protective_churn_trips"]),
            "protective_churn_quarantined_coins": state_snapshot[
                "protective_churn_quarantined_coins"
            ],
            "protective_repeat_window_s": self._protective_repeat_window_s,
            "protective_repeat_max": self._protective_repeat_max,
            "fill_verify_blocking": self._fill_verify_blocking,
            "execute_fill_verify_blocking": self._execute_fill_verify_blocking,
            "source_policies": (
                self.firewall.get_stats().get("source_policies", [])
                if self.firewall and hasattr(self.firewall, "get_stats")
                else []
            ),
            "short_side_policy": (
                self.firewall.get_stats().get("short_side_policy", {})
                if self.firewall and hasattr(self.firewall, "get_stats")
                else {}
            ),
            "entry_metrics": state_snapshot["entry_metrics"],
            "min_order_rejects_today": int(state_snapshot["entry_metrics"].get("rejected_below_min_notional", 0)),
            "min_order_floorups_today": int(state_snapshot["entry_metrics"].get("min_notional_floorups", 0)),
            "min_order_top_tier_floorups_today": int(
                state_snapshot["entry_metrics"].get("min_notional_top_tier_floorups", 0)
            ),
            "min_order_same_side_merges_today": int(
                state_snapshot["entry_metrics"].get("min_notional_same_side_merges", 0)
            ),
            "min_order_mirror_floorups_today": int(
                state_snapshot["entry_metrics"].get("min_notional_mirror_floorups", 0)
            ),
            "approved_but_not_executable_today": int(
                state_snapshot["entry_metrics"].get("approved_but_not_executable", 0)
            ),
            "attempted_entry_signals": int(state_snapshot["entry_metrics"].get("attempted_entry_signals", 0)),
            "executed_entry_signals": int(state_snapshot["entry_metrics"].get("executed_entry_signals", 0)),
            "canary_headroom_ratio": round(
                (self.max_order_usd / self.min_order_usd), 2
            ) if self.min_order_usd else None,
            "crash_safe_canary_order_usd": round(
                self.min_order_usd / max(getattr(self.firewall, "crash_size_multiplier", 1.0), 1e-6),
                2,
            ) if self.firewall and self.min_order_usd else None,
            "free_margin": self._last_known_free_margin,
            "free_margin_blocked_since": (
                datetime.fromtimestamp(self._free_margin_zero_since_ts, timezone.utc).isoformat()
                if self._free_margin_zero_since_ts > 0
                else None
            ),
            "wallet_balance": dict(self._last_balance_snapshot),
            "asset_indices_loaded": len(self.asset_index_map),
            # H4 (audit): surface dualwrite mirror health alongside the
            # other liveness signals so the dashboard / readiness probe
            # can react to a degraded Postgres audit ledger before the
            # next safety cycle trips the kill switch.
            "db_backend": self._safe_db_backend_name(),
            "dualwrite_health": self._dualwrite_health_snapshot(),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def _safe_db_backend_name(self) -> str:
        try:
            return db.get_backend_name()
        except Exception:
            return "unknown"

    def _dualwrite_health_snapshot(self) -> dict:
        """Return a dashboard-friendly view of dualwrite mirror health."""
        try:
            stats = db.get_dualwrite_stats() or {}
        except Exception:
            stats = {}
        try:
            healthy = db.dualwrite_is_healthy(
                window_s=self._dualwrite_health_window_s,
                max_failures=self._dualwrite_health_max_failures,
            )
        except Exception:
            healthy = True
        snapshot = {
            "healthy": bool(healthy),
            "window_s": float(self._dualwrite_health_window_s),
            "max_failures": int(self._dualwrite_health_max_failures),
            "unhealthy_kill_switch_tripped": bool(self._dualwrite_unhealthy_tripped),
        }
        if stats:
            snapshot.update(stats)
        return snapshot
