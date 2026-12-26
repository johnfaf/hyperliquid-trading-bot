"""
Copy Trading Engine (V2)
========================
Monitors top traders' live positions on Hyperliquid and mirrors their new trades
as paper trades. Detects when top traders open/close positions and generates signals.

V2: Signals routed through DecisionFirewall and tracked by AgentScorer.
"""
import logging
import json
import math
import re
from datetime import datetime, timezone
from typing import List, Dict, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.core import clock_provider
from src.data import database as db
from src.data import decision_journal
from src.data import decision_coverage
from src.data import hyperliquid_client as hl
from src.discovery.wallet_automation_evidence import COPY_OBSERVATION, copy_wallet_receipt
from src.analysis.trade_analytics import evaluate_side_source_policy, evaluate_source_policy, may_try_again
from src.backtest.copy_risk_replay import STAGE as COPY_RISK_SNAPSHOT, code_digest as copy_risk_code
from src.backtest.research_counterfactual import HOUR, SYMBOLS as COPY_RESEARCH_COINS
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal, signal_from_copy_trade
from src.signals.decision_firewall import DecisionFirewall, release
from src.signals.agent_scoring import AgentScorer
from src.signals.kelly_sizing import KellySizer
from src.trading.trade_memory import TradeMemory
from src.trading.portfolio_rotation import PortfolioRotationManager
from src.trading.paper_risk import PaperEntryBlocked, size_for_planned_stop
from src.trading.trade_decision_memory import COPY_REASONS, entry_memory, number
from src.signals.calibration import (
    CalibrationTracker,
    bucket_regime as _calibration_bucket_regime,
)
from src.signals.risk_policy import RiskPolicyEngine

logger = logging.getLogger(__name__)

_TRUNCATED_ETH_ADDRESS_RE = re.compile(r"^0x[0-9a-f]{1,39}$", re.IGNORECASE)

_CRASH_COPY_CONFIDENCE_MULTIPLIER = 0.60
_NEUTRAL_COPY_CONFIDENCE_MULTIPLIER = 0.70
_BULLISH_COPY_CONFIDENCE_MULTIPLIER = 1.20
# Mirror of the bullish boost. Previously the if/elif chain in
# _apply_regime_weight had no `bearish` branch at all, so a confirmed
# downtrend gave SHORT copy signals zero size advantage while LONG copy
# signals in a bullish regime got a 1.20x size boost. Adding the symmetric
# bearish branch removes one of the structural reasons the bot ran 88-90%
# long.
_BEARISH_COPY_CONFIDENCE_MULTIPLIER = 1.20
_COUNTERTREND_COPY_BLOCK_MIN_CONFIDENCE = float(
    getattr(config, "COPY_TRADER_COUNTERTREND_BLOCK_MIN_CONFIDENCE", 0.58)
)
_SYNTHETIC_REGIME_CONFIDENCE_CAP = float(
    getattr(config, "COPY_TRADER_SYNTHETIC_REGIME_CONFIDENCE_CAP", 0.50)
)
# Threshold above which a synthetic regime forecast is still used as a one-way
# *safety brake*: when synthetic confidently flags a countertrend direction we
# block the entry rather than just capping confidence. Asymmetric on purpose —
# synthetic data never confirms or boosts a trade, but a high-confidence
# bearish/crash synthetic read is better than ignoring it entirely (this is the
# pattern that allowed the 2026-05 HYPE long during a trending_down regime).
_SYNTHETIC_REGIME_DIRECTIONAL_BLOCK_MIN_CONFIDENCE = float(
    getattr(
        config,
        "COPY_TRADER_SYNTHETIC_REGIME_DIRECTIONAL_BLOCK_MIN_CONFIDENCE",
        0.70,
    )
)

# Signal confidence model — explicit baselines and caps per signal type.
# Rationale:
#   copy_open:    base 0.50 — new unconfirmed position, moderate conviction
#   copy_scale_in: base 0.40 — adding to existing position is cautious (less info)
#   copy_flip:    base 0.60 — reversal implies strong directional conviction
#   golden_copy:  base 0.55 — golden wallet signal, slightly elevated base
# Win-rate contribution: +0 to +0.50 depending on trader quality.
_SIGNAL_CONFIDENCE_MODEL: Dict[str, Dict[str, float]] = {
    "copy_open":    {"base": 0.50, "max": 0.90},
    "copy_scale_in": {"base": 0.40, "max": 0.85},
    "copy_scale_out": {"base": 1.00, "max": 1.00},
    "copy_flip":    {"base": 0.60, "max": 0.95},
    "golden_copy":  {"base": 0.55, "max": 0.90},
    "copy_close":   {"base": 1.00, "max": 1.00},   # Exit is always full conviction
}

# How long to keep cached positions for a trader that is no longer in the top N.
_POSITION_CACHE_TTL_SECONDS = 3600  # 1 hour


class CopyTrader:
    """Monitors top traders and mirrors their position changes."""

    def __init__(self, firewall: Optional[DecisionFirewall] = None,
                 agent_scorer: Optional[AgentScorer] = None,
                 kelly_sizer: Optional[KellySizer] = None,
                 rl_sizer: Optional[object] = None,
                 trade_memory: Optional[TradeMemory] = None,
                 calibration: Optional[CalibrationTracker] = None,
                 regime_forecaster: Optional[object] = None,
                 risk_policy_engine: Optional[RiskPolicyEngine] = None,
                 shadow_tracker: Optional[object] = None):
        # Cache of last-known positions per trader: {address: {coin: position_dict}}
        self._position_cache: Dict[str, Dict[str, Dict]] = {}
        # TTL tracking so stale entries for dropped traders don't accumulate forever
        self._position_cache_ts: Dict[str, float] = {}
        self._copy_count = 0
        self.firewall = firewall
        self.agent_scorer = agent_scorer
        self.kelly_sizer = kelly_sizer
        self.rl_sizer = rl_sizer
        self.trade_memory = trade_memory
        self.calibration = calibration
        self.regime_forecaster = regime_forecaster
        self.risk_policy_engine = risk_policy_engine
        self.shadow_tracker = shadow_tracker
        self.rotation_manager = PortfolioRotationManager()
        self._closed_events: List[Dict] = []
        self._sizer_fallback_count = 0
        self._risk_snapshot_hour = None
        self._risk_snapshot_count = 0
        self.enabled = bool(getattr(config, "COPY_TRADER_ENABLED", True))
        self.max_concurrent_trades = max(
            0, int(getattr(config, "COPY_TRADER_MAX_CONCURRENT_TRADES", 5))
        )
        self.max_new_trades_per_cycle = max(
            0, int(getattr(config, "COPY_TRADER_MAX_NEW_TRADES_PER_CYCLE", 1))
        )
        self.auto_pause_min_closed_trades = max(
            1, int(getattr(config, "COPY_TRADER_AUTO_PAUSE_MIN_CLOSED_TRADES", 6))
        )
        self.auto_pause_degrade_win_rate = float(
            getattr(config, "COPY_TRADER_AUTO_PAUSE_DEGRADE_WIN_RATE", 0.40)
        )
        self.auto_pause_block_win_rate = float(
            getattr(config, "COPY_TRADER_AUTO_PAUSE_BLOCK_WIN_RATE", 0.25)
        )
        self.auto_pause_block_net_pnl = float(
            getattr(config, "COPY_TRADER_AUTO_PAUSE_BLOCK_NET_PNL", -25.0)
        )
        self.source_side_guard_enabled = bool(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_GUARD_ENABLED", True)
        )
        self.source_side_min_closed_trades = max(
            1, int(getattr(config, "COPY_TRADER_SOURCE_SIDE_MIN_CLOSED_TRADES", 3))
        )
        self.source_side_degrade_win_rate = float(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_DEGRADE_WIN_RATE", 0.45)
        )
        self.source_side_block_win_rate = float(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_BLOCK_WIN_RATE", 0.35)
        )
        self.source_side_block_net_pnl = float(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_BLOCK_NET_PNL", -0.25)
        )
        self.source_side_confidence_multiplier = float(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_CONFIDENCE_MULTIPLIER", 0.75)
        )
        self.source_side_size_multiplier = float(
            getattr(config, "COPY_TRADER_SOURCE_SIDE_SIZE_MULTIPLIER", 0.50)
        )
        self._source_side_policy_cache: Dict[str, object] = {"ts": 0.0, "closed": [], "policies": {}}
        self._source_side_policy_cache_ttl_s = 300.0
        # Static blocklist (e.g., "0x350e33a7") and aggregate per-source hard cutoff.
        self.blocked_sources: frozenset[str] = frozenset(
            (addr or "").strip().lower()
            for addr in getattr(config, "COPY_TRADER_BLOCKED_SOURCES", ()) or ()
            if (addr or "").strip()
        )
        self.hard_cutoff_enabled = bool(
            getattr(config, "COPY_TRADER_HARD_CUTOFF_ENABLED", True)
        )
        self.hard_cutoff_min_trades = max(
            1, int(getattr(config, "COPY_TRADER_HARD_CUTOFF_MIN_TRADES", 30))
        )
        self.hard_cutoff_win_rate = float(
            getattr(config, "COPY_TRADER_HARD_CUTOFF_WIN_RATE", 0.50)
        )
        self._copy_guardrail_status: Dict[str, object] = {
            "status": "healthy" if self.enabled else "paused",
            "reason": (
                "Copy trader enabled by config"
                if self.enabled
                else "Copy trader disabled by config"
            ),
            "metrics": {"count": 0, "win_rate": 0.0, "net_pnl": 0.0},
            "source": "copy_trade",
            "max_concurrent_trades": self.max_concurrent_trades,
            "max_new_trades_per_cycle": self.max_new_trades_per_cycle,
        }

    @staticmethod
    def _source_key(payload: Dict) -> str:
        trader = str(payload.get("source_trader", "") or "").strip().lower()
        return f"copy_trade:{trader}" if trader else "copy_trade"

    def _source_address(self, signal: Dict) -> str:
        return str(signal.get("source_trader", "") or "").strip().lower()

    @staticmethod
    def _is_truncated_eth_address(value: object) -> bool:
        """True for the historical bug shape: `0x` + a hex prefix < 40 chars."""
        text = str(value or "").strip().lower()
        return bool(_TRUNCATED_ETH_ADDRESS_RE.fullmatch(text))

    @staticmethod
    def _normalise_win_rate(value: object) -> float:
        try:
            rate = float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0
        if rate > 1.5:
            rate /= 100.0
        return max(0.0, min(rate, 1.0))

    @staticmethod
    def _entry_source_issue(signal: Dict) -> str:
        """Reject only the known-dangerous truncated-address source shape.

        Fixture-like values such as ``0xtest`` are left alone for tests and
        local dry-runs, but a hex prefix like ``0x1ee7a73c`` is exactly the
        production bug that fragmented scorer state and caused the 0.43 loop.
        """
        if str(signal.get("type", "") or "") not in {
            "copy_open",
            "copy_scale_in",
            "copy_flip",
            "golden_copy",
        }:
            return ""
        source_trader = str(signal.get("source_trader", "") or "").strip().lower()
        if CopyTrader._is_truncated_eth_address(source_trader):
            return "truncated_source_trader_address"
        return ""

    def _is_source_blocklisted(self, signal: Dict) -> tuple[bool, str]:
        """Static blocklist check — runs before all guards/policies."""
        if not self.blocked_sources:
            return False, ""
        addr = self._source_address(signal)
        if not addr:
            return False, ""
        for blocked in self.blocked_sources:
            # Allow short prefix matches (e.g. "0x350e33a7") or full addresses.
            if addr == blocked or addr.startswith(blocked):
                return True, f"source {addr[:10]} on COPY_TRADER_BLOCKED_SOURCES"
        return False, ""

    def _is_source_hard_cutoff(self, signal: Dict) -> tuple[bool, str]:
        """Stop copying a wallet that lost money over many closed copies, on both sides together."""
        if not self.hard_cutoff_enabled:
            return False, ""
        source_key = self._source_key(signal)
        policy = self._wallet_policy(
            f"{source_key}:cutoff", source_key=source_key, side="", min_trades=self.hard_cutoff_min_trades,
            degrade_win_rate=0.0, block_win_rate=self.hard_cutoff_win_rate, block_net_pnl=0.0,
        )
        if policy["status"] != "blocked" or self._on_trial(signal, source=source_key):
            return False, ""
        metrics = policy["metrics"]
        return True, (f"hard cutoff: {source_key} lost {abs(metrics['net_pnl']):.2f} over {metrics['count']} trades "
                      f"with {metrics['win_rate']:.0%} wins (cutoff {self.hard_cutoff_win_rate:.0%} "
                      f"@ {self.hard_cutoff_min_trades}+ trades)")

    def _wallet_policy(self, cache_key: str, **rule) -> Dict:
        """What the closed copies of one wallet say, kept for a few minutes."""
        closed = self._get_source_side_closed_trades()  # drops old results together with the old trades
        policies = self._source_side_policy_cache["policies"]
        if cache_key not in policies:
            policies[cache_key] = evaluate_side_source_policy(closed, **rule)
        return policies[cache_key]

    def _on_trial(self, signal: Dict, **kind) -> bool:
        """One reduced paper copy a day may test a block that rests on past losses."""
        if not may_try_again(db, self._get_source_side_closed_trades(), **kind):
            return False
        signal["copy_source_size_multiplier"] = min(
            float(signal.get("copy_source_size_multiplier", 1.0)), self.source_side_size_multiplier,
        )
        return True

    def _get_source_side_closed_trades(self) -> List[Dict]:
        now = clock_provider.unix_now()
        cache_ts = float(self._source_side_policy_cache.get("ts", 0.0) or 0.0)
        if (now - cache_ts) < self._source_side_policy_cache_ttl_s:
            return list(self._source_side_policy_cache.get("closed") or [])
        try:
            closed = db.get_paper_trade_history(
                limit=250, mode=db._resolve_history_mode_for_runtime()
            )
        except Exception as exc:
            logger.debug("Copy source/side policy lookup failed: %s", exc)
            closed = []
        self._source_side_policy_cache = {
            "ts": now,
            "closed": list(closed or []),
            "policies": {},
        }
        return list(closed or [])

    def _apply_source_side_guard(self, signal: Dict) -> tuple[bool, str]:
        if not self.source_side_guard_enabled:
            return True, ""
        side = str(signal.get("side", "") or "").strip().lower()
        if not side:
            return True, ""
        source_key = self._source_key(signal)
        policy = self._wallet_policy(
            f"{source_key}:{side}",
            side=side,
            source_key=source_key,
            min_trades=self.source_side_min_closed_trades,
            degrade_win_rate=self.source_side_degrade_win_rate,
            block_win_rate=self.source_side_block_win_rate,
            block_net_pnl=self.source_side_block_net_pnl,
        )
        status = str(policy.get("status", "") or "").lower()
        if status == "blocked":
            if self._on_trial(signal, side=side, source=source_key):
                return True, ""
            return False, policy.get("reason", "copy source/side policy blocked signal")
        if status == "degraded":
            original_confidence = float(signal.get("confidence", 0.5) or 0.5)
            signal["confidence"] = original_confidence * self.source_side_confidence_multiplier
            signal["copy_source_size_multiplier"] = min(
                float(signal.get("copy_source_size_multiplier", 1.0)),
                self.source_side_size_multiplier,
            )
            signal["copy_source_side_policy"] = dict(policy)
            logger.warning(
                "Copy source/side guard de-risked %s %s from %s: confidence %.0f%% -> %.0f%%, size *= %.2f (%s)",
                signal.get("coin", "?"),
                side,
                source_key,
                original_confidence * 100,
                float(signal.get("confidence", 0.0) or 0.0) * 100,
                self.source_side_size_multiplier,
                policy.get("reason", "recent source/side underperformance"),
            )
        return True, ""

    @staticmethod
    def _calculate_signal_confidence(signal_type: str, trader_win_rate: float) -> float:
        """
        Calculate copy signal confidence using the explicit model in
        _SIGNAL_CONFIDENCE_MODEL.

        The win-rate contribution is capped at 0.5 (a perfect trader at 100% WR
        adds 0.5 to the base). This avoids inflating confidence to near-1.0 based
        solely on historical data that may not generalise.

        Defensive unit normalisation: the codebase has two conventions for
        win_rate -- some modules store it as a fraction [0, 1] and some as a
        percent [0, 100]. trader_discovery.py:800 writes it as a fraction, so
        that's the contract here -- but if a future code path ever writes a
        percent, we want this function to do the right thing instead of
        silently clamping at the cap. The defensive pattern matches the
        idiom already used in src/data/database.py:150 and
        src/analysis/strategy_scorer.py:176.
        """
        model = _SIGNAL_CONFIDENCE_MODEL.get(signal_type, {"base": 0.50, "max": 0.90})
        base = model["base"]
        cap = model["max"]
        rate = CopyTrader._normalise_win_rate(trader_win_rate)
        win_contribution = rate * 0.5
        return min(cap, base + win_contribution)

    def _resolve_copy_trade_risk(
        self,
        signal: Dict,
        leverage: float,
        regime_data: Optional[Dict] = None,
    ) -> tuple[float, float, Dict[str, object]]:
        price = float(signal.get("price", 0.0) or 0.0)
        # Default-to-long fallback removed. A copy signal without a side is
        # malformed and should be normalised by the caller, not silently
        # coerced to long.
        raw_side = str(signal.get("side", "") or "").strip().lower()
        if raw_side in {"buy", "long"}:
            side = "long"
        elif raw_side in {"sell", "short"}:
            side = "short"
        else:
            raise ValueError(
                "_resolve_copy_trade_risk: copy signal has no usable side "
                f"(got {signal.get('side')!r})"
            )
        source_trader = str(signal.get("source_trader", "") or "").strip().lower()
        trade_signal = TradeSignal(
            coin=str(signal.get("coin", "")),
            side=SignalSide(side),
            confidence=float(signal.get("confidence", 0.5) or 0.5),
            source=SignalSource.COPY_TRADE,
            reason=f"Copy trade from {source_trader or '?'}",
            trader_address=source_trader,
            entry_price=price,
            leverage=leverage,
            risk=RiskParams(stop_loss_pct=0.04, take_profit_pct=0.20, risk_basis="roe"),
            context={
                "features": {},
                "atr_pct": signal.get("atr_pct"),
                "volatility": signal.get("volatility"),
                "confidence_inputs": signal.get("confidence_inputs") or {},
            },
            regime=str(signal.get("regime", "")),
            source_accuracy=float(signal.get("source_accuracy", 0.0) or 0.0),
        )
        if self.risk_policy_engine:
            try:
                modified = self.risk_policy_engine.apply(trade_signal, regime_data=regime_data)
                if modified is not None:
                    trade_signal = modified
                else:
                    logger.warning("risk_policy_engine.apply() returned None; using original signal")
            except Exception as e:
                logger.warning("Risk policy apply failed (%s); proceeding with original signal", e)
        # A1: pass atr_pct through so the ATR-floor (if enabled in config)
        # can widen the stop on noisy/high-leverage entries instead of
        # tripping on intra-bar noise.
        atr_pct_for_stop = (trade_signal.context or {}).get("atr_pct")
        stop_loss, take_profit = trade_signal.risk.resolve_trigger_prices(
            price, side, leverage, atr_pct=atr_pct_for_stop,
        )
        return stop_loss, take_profit, dict((trade_signal.context or {}).get("risk_policy", {}) or {})

    @staticmethod
    def _is_copy_trade(trade: Dict) -> bool:
        meta = trade.get("metadata", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta or "{}")
            except (json.JSONDecodeError, TypeError):
                meta = {}
        meta = dict(meta or {})
        source = str(meta.get("source") or trade.get("source") or "").strip().lower()
        return bool(meta.get("is_copy_trade")) or source.startswith("copy_trade")

    @staticmethod
    def _copy_trade_metadata(trade: Dict) -> Dict:
        meta = trade.get("metadata", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta or "{}")
            except (json.JSONDecodeError, TypeError):
                meta = {}
        return dict(meta or {})

    def _has_open_copy_from_source(
        self,
        open_trades: List[Dict],
        *,
        source_trader: str,
        coin: str,
        side: str,
    ) -> bool:
        source_norm = str(source_trader or "").strip().lower()
        coin_norm = str(coin or "").strip().upper()
        side_norm = str(side or "").strip().lower()
        if not source_norm or not coin_norm or not side_norm:
            return False
        for trade in open_trades or []:
            if not self._is_copy_trade(trade):
                continue
            meta = self._copy_trade_metadata(trade)
            trade_source = str(
                meta.get("source_trader") or trade.get("trader_address") or ""
            ).strip().lower()
            trade_coin = str(trade.get("coin") or "").strip().upper()
            trade_side = str(trade.get("side") or "").strip().lower()
            if trade_source == source_norm and trade_coin == coin_norm and trade_side == side_norm:
                return True
        return False

    def _open_copy_trade_count(self, trades: List[Dict]) -> int:
        return sum(1 for trade in (trades or []) if self._is_copy_trade(trade))

    @staticmethod
    def _drawdown_from_initial_balance(account_balance: float) -> float:
        baseline = max(float(getattr(config, "PAPER_TRADING_INITIAL_BALANCE", 10_000.0)), 1.0)
        return max(0.0, (baseline - max(float(account_balance), 0.0)) / baseline)

    def _get_position_sizing(self, signal: Dict, account_balance: float):
        strategy_key = self._source_key(signal)
        if self.rl_sizer:
            regime = "unknown"
            if self.regime_forecaster:
                try:
                    pred = self.regime_forecaster.predict_regime(signal.get("coin", "BTC"))
                    regime = str(pred.get("regime", "unknown"))
                except Exception:
                    regime = "unknown"
            return self.rl_sizer.get_sizing(
                strategy_key=strategy_key,
                account_balance=account_balance,
                signal_confidence=signal.get("confidence", 0.5),
                regime=regime,
                recent_volatility=float(signal.get("volatility", 0.02) or 0.02),
                drawdown_from_peak=self._drawdown_from_initial_balance(account_balance),
            )
        if self.kelly_sizer:
            return self.kelly_sizer.get_sizing(
                strategy_key=strategy_key,
                account_balance=account_balance,
                signal_confidence=signal.get("confidence", 0.5),
            )
        return None

    def _refresh_copy_guardrail_status(self) -> Dict[str, object]:
        if not self.enabled:
            self._copy_guardrail_status = {
                "status": "paused",
                "reason": "Copy trader disabled by config",
                "metrics": {"count": 0, "win_rate": 0.0, "net_pnl": 0.0},
                "source": "copy_trade",
                "max_concurrent_trades": self.max_concurrent_trades,
                "max_new_trades_per_cycle": self.max_new_trades_per_cycle,
            }
            return dict(self._copy_guardrail_status)

        try:
            closed = db.get_paper_trade_history(
                limit=250, mode=db._resolve_history_mode_for_runtime()
            )
            policy = evaluate_source_policy(
                closed,
                source_label="copy_trade",
                min_trades=self.auto_pause_min_closed_trades,
                degrade_win_rate=self.auto_pause_degrade_win_rate,
                block_win_rate=self.auto_pause_block_win_rate,
                block_net_pnl=self.auto_pause_block_net_pnl,
            )
        except Exception as exc:
            policy = {
                "status": "unknown",
                "reason": f"Copy guardrail unavailable: {exc}",
                "metrics": {"count": 0, "win_rate": 0.0, "net_pnl": 0.0},
                "source": "copy_trade",
            }

        policy["max_concurrent_trades"] = self.max_concurrent_trades
        policy["max_new_trades_per_cycle"] = self.max_new_trades_per_cycle
        self._copy_guardrail_status = dict(policy)
        return dict(self._copy_guardrail_status)

    def get_stats(self) -> Dict:
        status = self._refresh_copy_guardrail_status()
        try:
            open_copy_trades = self._open_copy_trade_count(db.get_open_paper_trades())
        except Exception:
            open_copy_trades = 0
        return {
            "enabled": self.enabled,
            "total_executed": self._copy_count,
            "open_copy_trades": open_copy_trades,
            "guardrail": status,
            "max_concurrent_trades": self.max_concurrent_trades,
            "max_new_trades_per_cycle": self.max_new_trades_per_cycle,
            "sizer_fallback_count": self._sizer_fallback_count,
        }

    @staticmethod
    def _shrunk_edge(win_rate, trade_count) -> float:
        """Beta-binomial shrunk win-rate edge for trader ranking (algo #4).

        Pulls a wallet's win rate toward 0.5 by its trade count, so a 3/3
        wallet (raw 1.0) ranks below a 45/60 (raw 0.75) once shrunk -- robust
        trader selection on thin samples. Returns a value in [0, 1]."""
        k = float(getattr(config, "COPY_TRADER_EDGE_SHRINKAGE", 20.0))
        wr = CopyTrader._normalise_win_rate(win_rate)
        try:
            n = max(0.0, float(trade_count or 0))
        except (TypeError, ValueError):
            n = 0.0
        return (wr * n + k * 0.5) / (n + k)

    @staticmethod
    def _copy_lag_bps(our_price, source_entry, side) -> float:
        """Replication-lag cost in bps: how much worse our copy entry is than the
        source trader's entry, signed so positive = adverse (we chased the move).
        Observe-only telemetry to measure copy-edge decay per wallet (signal #2).
        """
        try:
            our_price = float(our_price)
            source_entry = float(source_entry)
        except (TypeError, ValueError):
            return 0.0
        if source_entry <= 0 or our_price <= 0:
            return 0.0
        raw = (our_price - source_entry) / source_entry * 10_000.0
        return round(-raw if str(side).strip().lower() in ("short", "sell") else raw, 2)

    @staticmethod
    def _subbook_passes(address, coin, side) -> bool:
        """Per-(wallet, side, coin) sub-book gate (signal #5, default OFF).

        Returns False only when the sub-book has enough recent evidence AND a
        sub-breakeven recency-weighted edge -- so proven-flat/negative sub-books
        (e.g. a wallet's copy-shorts) are dropped while unmeasured sub-books pass
        (bootstrap). Fail-open."""
        if not getattr(config, "COPY_SUBBOOK_EDGE_ENABLED", False):
            return True
        try:
            from src.core import clock_provider
            from src.learning.forward_edge import (
                recency_weighted_edge, wallet_subbook_outcomes,
            )
            outs = wallet_subbook_outcomes(
                config.DB_PATH, address, coin, side, clock_provider.unix_ms(),
                lookback_days=float(getattr(config, "COPY_SUBBOOK_LOOKBACK_DAYS", 90.0)),
            )
            min_n = float(getattr(config, "COPY_SUBBOOK_MIN_SAMPLES", 8))
            min_edge = float(getattr(config, "COPY_SUBBOOK_MIN_EDGE", 0.50))
            if len(outs) >= min_n:
                edge, _ = recency_weighted_edge(
                    outs,
                    half_life_days=float(getattr(config, "COPY_FORWARD_EDGE_HALF_LIFE_DAYS", 14.0)),
                )
                if edge < min_edge:
                    return False
        except Exception:
            return True  # fail-open
        return True

    def _rank_traders_by_edge(self, traders: List[Dict], top_n: int) -> List[Dict]:
        """Re-rank copyable wallets by shrunk all-time win-rate edge (algo #4),
        or by a recency-weighted FORWARD edge from recent fills when
        COPY_FORWARD_EDGE_ENABLED (signal #8 PR-B) -- survivorship-resistant, a
        wallet must keep winning to stay promoted. Drops wallets below
        COPY_TRADER_MIN_SHRUNK_EDGE, then takes the top N."""
        min_edge = float(getattr(config, "COPY_TRADER_MIN_SHRUNK_EDGE", 0.50))
        fwd = bool(getattr(config, "COPY_FORWARD_EDGE_ENABLED", False))
        now_ms = None
        if fwd:
            try:
                from src.core import clock_provider
                now_ms = clock_provider.unix_ms()
            except Exception:
                fwd = False
        scored = []
        for t in traders:
            edge = None
            if fwd:
                # Forward (recency-weighted) edge from the wallet's own recent
                # closed fills; falls back to the all-time shrunk edge when there
                # isn't recent evidence. Defensive -- never breaks ranking.
                try:
                    from src.learning.forward_edge import (
                        recency_weighted_edge, wallet_recent_outcomes,
                    )
                    outs = wallet_recent_outcomes(
                        config.DB_PATH, t.get("address", ""), now_ms,
                        lookback_days=float(getattr(config, "COPY_FORWARD_EDGE_LOOKBACK_DAYS", 60.0)),
                    )
                    if outs:
                        edge, _ = recency_weighted_edge(
                            outs,
                            half_life_days=float(getattr(config, "COPY_FORWARD_EDGE_HALF_LIFE_DAYS", 14.0)),
                        )
                except Exception:
                    edge = None
            if edge is None:
                n = t.get("trade_count", t.get("count", t.get("total_trades", 0)))
                edge = self._shrunk_edge(t.get("win_rate", 0), n)
            scored.append((edge, t))
        scored.sort(key=lambda x: x[0], reverse=True)
        kept = [t for edge, t in scored if edge >= min_edge]
        logger.info(
            "Copy edge-rank (%s): %d/%d wallets clear edge >= %.2f (keeping top %d)",
            "forward" if fwd else "shrunk", len(kept), len(traders), min_edge,
            min(len(kept), top_n),
        )
        return kept[:top_n]

    def scan_top_traders(self, top_n: int = 10) -> List[Dict]:
        """
        Scan the top N traders by PnL, detect new/changed positions,
        and return copy-trade signals.

        Stale position-cache entries for traders that have dropped out of the
        top-N are evicted after _POSITION_CACHE_TTL_SECONDS so memory doesn't
        grow unboundedly over long run times.
        """
        # Copy sources must clear the minimum-evidence bar (>= N realized
        # closed trades AND non-zero realized PnL/ROI).  This excludes the
        # thin/degenerate "100% winrate / 0% ROI" rows from ever becoming
        # live copy sources -- they are not branded bots, just not yet
        # actionable, and re-enter automatically once they have a real
        # track record.
        traders = db.get_copyable_traders(
            valid_only=True, quarantine_invalid=True
        )
        if getattr(config, "COPY_TRADER_EDGE_RANK_ENABLED", False):
            # algo #4: re-rank by shrunk realized edge instead of raw PnL order.
            traders = self._rank_traders_by_edge(traders, top_n)
        else:
            traders = traders[:top_n]
        if not traders:
            return []

        # Evict stale cache entries
        now = clock_provider.unix_now()
        active_addrs = {t["address"] for t in traders}
        stale = [
            addr for addr, ts in self._position_cache_ts.items()
            if now - ts > _POSITION_CACHE_TTL_SECONDS and addr not in active_addrs
        ]
        for addr in stale:
            self._position_cache.pop(addr, None)
            self._position_cache_ts.pop(addr, None)
        if stale:
            logger.debug("Evicted %d stale position-cache entries", len(stale))

        signals = []
        mids = hl.get_all_mids() or {}

        for trader in traders:
            try:
                addr = trader["address"]
                if not hl._is_valid_eth_address(addr):
                    logger.debug("CopyTrader skipping invalid trader address %s", addr)
                    continue
                state = hl.get_user_state(addr)
                if not state:
                    continue

                current_positions = {}
                for pos in state["positions"]:
                    if float(pos.get("size", 0)) > 0:
                        current_positions[pos["coin"]] = pos

                # Compare with cached positions to find changes
                cached = self._position_cache.get(addr, {})
                new_signals = self._detect_position_changes(
                    addr, cached, current_positions, trader, mids
                )
                signals.extend(new_signals)

                # Update cache + timestamp
                self._position_cache[addr] = current_positions
                self._position_cache_ts[addr] = now

            except Exception as e:
                logger.debug(f"Error scanning trader {trader.get('address', '?')[:10]}: {e}")

        if signals:
            logger.info(f"Copy-trader detected {len(signals)} signals from top {top_n} traders")

        return signals

    def _detect_position_changes(
        self,
        address: str,
        old_positions: Dict[str, Dict],
        new_positions: Dict[str, Dict],
        trader: Dict,
        mids: Dict,
    ) -> List[Dict]:
        """Detect new, closed, or significantly changed positions."""
        signals = []
        old_coins = set(old_positions.keys())
        new_coins = set(new_positions.keys())

        win_rate = trader.get("win_rate", 0)
        normalised_win_rate = self._normalise_win_rate(win_rate)
        normalized_address = str(address or "").strip().lower()

        # Observability: stamp the inputs that produced this confidence so the
        # firewall's rejection logs can surface "why 43%" without needing to
        # reverse-engineer the math. Persisted on every emitted signal below.
        try:
            trade_count = int(trader.get("trade_count", 0) or 0)
        except (TypeError, ValueError):
            trade_count = 0
        confidence_inputs = {
            "win_rate": normalised_win_rate,
            "raw_win_rate": win_rate,
            "trade_count": trade_count,
        }

        # New positions opened by the trader
        for coin in new_coins - old_coins:
            pos = new_positions[coin]
            price = float(mids.get(coin, pos["entry_price"]))
            if price <= 0:
                continue
            # Per-(wallet,side,coin) sub-book gate (signal #5, default OFF): only
            # copy a wallet's coin+side if that sub-book is proven (or not yet
            # measured). Drops proven-flat/negative sub-books (e.g. copy-short).
            if not self._subbook_passes(normalized_address, coin, pos.get("side")):
                continue

            signals.append({
                "type": "copy_open",
                "coin": coin,
                "side": pos["side"],
                "price": price,
                "leverage": min(pos["leverage"], config.PAPER_TRADING_MAX_LEVERAGE),
                "source_trader": normalized_address,
                "source_pnl": trader.get("total_pnl", 0),
                "source_entry_price": float(pos.get("entry_price", 0) or 0),
                "copy_lag_bps": self._copy_lag_bps(price, pos.get("entry_price", 0), pos["side"]),
                "confidence": self._calculate_signal_confidence("copy_open", win_rate),
                "confidence_inputs": {**confidence_inputs, "signal_type": "copy_open"},
            })
            try:
                prior_poll = self._position_cache_ts.get(address)
                detected = clock_provider.utc_now()
                signals[-1]["copy_observation"] = {
                    "observed_utc": detected.isoformat(),
                    "wallet": copy_wallet_receipt(trader.get("metadata")),
                    "source_ref": number(pos.get("entry_price")),
                    "observed_mid": number(mids.get(coin)),
                    "recent_poll": prior_poll is not None and 0 <= detected.timestamp() - prior_poll <= 600,
                }
            except Exception:
                logger.warning("Copy decision observation unavailable", exc_info=True)

        # Positions closed by the trader (they exited)
        for coin in old_coins - new_coins:
            signals.append({
                "type": "copy_close",
                "coin": coin,
                "source_trader": normalized_address,
            })

        # Existing-position deltas. Emit exactly one signal per coin: flips take
        # precedence because they already imply a full directional re-think.
        for coin in old_coins & new_coins:
            old_size = float(old_positions[coin].get("size", 0))
            new_size = float(new_positions[coin].get("size", 0))
            old_side = old_positions[coin].get("side")
            new_side = new_positions[coin].get("side")
            if old_side != new_side:
                pos = new_positions[coin]
                price = float(mids.get(coin, pos["entry_price"]))
                if price <= 0:
                    continue
                signals.append({
                    "type": "copy_flip",
                    "coin": coin,
                    "side": pos["side"],
                    "price": price,
                    "leverage": min(pos["leverage"], config.PAPER_TRADING_MAX_LEVERAGE),
                    "source_trader": normalized_address,
                    "source_pnl": trader.get("total_pnl", 0),
                    "confidence": self._calculate_signal_confidence("copy_flip", win_rate),
                    "confidence_inputs": {**confidence_inputs, "signal_type": "copy_flip"},
                })
            elif old_size > 0 and new_size > old_size * 1.5:  # 50%+ increase
                pos = new_positions[coin]
                price = float(mids.get(coin, pos["entry_price"]))
                if price <= 0:
                    continue
                signals.append({
                    "type": "copy_scale_in",
                    "coin": coin,
                    "side": pos["side"],
                    "price": price,
                    "leverage": min(pos["leverage"], config.PAPER_TRADING_MAX_LEVERAGE),
                    "source_trader": normalized_address,
                    "source_pnl": trader.get("total_pnl", 0),
                    "confidence": self._calculate_signal_confidence("copy_scale_in", win_rate),
                    "confidence_inputs": {**confidence_inputs, "signal_type": "copy_scale_in"},
                })
            elif old_size > 0 and new_size <= old_size * 0.5:  # 50%+ decrease
                signals.append({
                    "type": "copy_scale_out",
                    "coin": coin,
                    "source_trader": normalized_address,
                    "old_size": old_size,
                    "new_size": new_size,
                    "reduction_pct": 1.0 - (new_size / old_size),
                    "confidence": self._calculate_signal_confidence("copy_scale_out", win_rate),
                    "confidence_inputs": {**confidence_inputs, "signal_type": "copy_scale_out"},
                })

        closing = {s["coin"].upper() for s in signals if s["type"] in ("copy_close", "copy_scale_out")}
        for coin in self._copies_no_longer_held(normalized_address, new_positions, trader.get("looked_ms")):
            if coin.upper() not in closing:
                signals.append({"type": "copy_close", "coin": coin, "source_trader": normalized_address})
        return signals

    def _copies_no_longer_held(self, address: str, positions: Dict[str, Dict], looked_ms: Optional[int]) -> List[str]:
        """Coins of our open copies that their source does not hold on the side we copied.

        Comparing two looks at a wallet misses an exit made while the bot was down, or whose close
        failed, and a flip only says what the wallet holds now.  So compare our copies themselves.
        ``looked_ms`` is when the positions were looked up, if not just now.
        """
        held = {(coin.upper(), str(pos.get("side") or "").lower()) for coin, pos in positions.items()}
        gone = set()
        try:
            for trade in db.get_open_paper_trades():
                meta = self._copy_trade_metadata(trade)
                if not meta.get("is_copy_trade") or str(meta.get("source_trader") or "").strip().lower() != address:
                    continue
                if (trade["coin"].upper(), str(trade["side"]).lower()) in held:
                    continue
                # A look says nothing about a copy opened after it.
                if looked_ms is None or datetime.fromisoformat(trade["opened_at"]).timestamp() * 1000 < looked_ms:
                    gone.add(trade["coin"])
        except Exception as exc:
            logger.warning("Could not compare open copies with %s: %s", address[:10], exc)
        return sorted(gone)

    def _apply_regime_weight(
        self,
        signal: Dict,
        coin: str,
        regime_data: Optional[Dict] = None,
    ) -> Dict:
        """
        Apply regime-aware copy-trade policy.

        The trading-cycle regime/global-momentum view is authoritative for
        hard countertrend blocks. The XGBoost warm-start forecaster is only a
        weak hint; synthetic output may cap confidence but cannot hard-veto or
        boost size as if it were an observed-label model.
        """
        original_confidence = float(signal.get("confidence", 0.5) or 0.5)
        side_raw = str(signal.get("side", "") or "").strip().lower()
        signal_side = "long" if side_raw in {"long", "buy"} else (
            "short" if side_raw in {"short", "sell"} else ""
        )
        regime_data = regime_data or {}

        block_side = str(regime_data.get("countertrend_block_side", "") or "").strip().lower()
        overall_regime = str(regime_data.get("overall_regime", "") or "").strip().lower()
        try:
            overall_conf = float(regime_data.get("overall_confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            overall_conf = 0.0

        if signal_side and block_side == signal_side:
            signal["regime_block_reason"] = f"cycle_countertrend_block:{block_side}"
            return signal
        if overall_conf >= _COUNTERTREND_COPY_BLOCK_MIN_CONFIDENCE:
            if signal_side == "long" and overall_regime in {"trending_down", "bearish", "crash"}:
                signal["regime_block_reason"] = f"detector_{overall_regime}_blocks_long"
                return signal
            if signal_side == "short" and overall_regime in {"trending_up", "bullish"}:
                signal["regime_block_reason"] = f"detector_{overall_regime}_blocks_short"
                return signal

        if not self.regime_forecaster:
            return signal

        try:
            regime_info = self.regime_forecaster.predict_regime(coin)
        except Exception as e:
            logger.debug("Failed to fetch regime data for %s: %s", coin, e)
            return signal

        regime = str(regime_info.get("regime", "neutral") or "neutral").strip().lower()
        try:
            regime_conf = float(regime_info.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            regime_conf = 0.0
        training_source = str(regime_info.get("training_source", "") or "").strip().lower()
        synthetic_regime = bool(regime_info.get("synthetic_warm_start", False)) or (
            "synthetic" in training_source
        )

        if synthetic_regime:
            # Asymmetric safety brake: synthetic data never confirms or boosts a
            # trade, but at high forecaster confidence a countertrend synthetic
            # read is treated as a one-way block. Symmetric to the cycle-regime
            # block at lines above, but with a stricter confidence floor since
            # the underlying data is warm-start synthetic.
            if regime_conf >= _SYNTHETIC_REGIME_DIRECTIONAL_BLOCK_MIN_CONFIDENCE:
                if signal_side == "long" and regime in {"trending_down", "bearish", "crash"}:
                    signal["regime_block_reason"] = (
                        f"synthetic_forecaster_{regime}_blocks_long:{regime_conf:.2f}"
                    )
                    signal["regime_data_quality"] = "synthetic_warm_start"
                    return signal
                if signal_side == "short" and regime in {"trending_up", "bullish"}:
                    signal["regime_block_reason"] = (
                        f"synthetic_forecaster_{regime}_blocks_short:{regime_conf:.2f}"
                    )
                    signal["regime_data_quality"] = "synthetic_warm_start"
                    return signal

            capped = min(original_confidence, _SYNTHETIC_REGIME_CONFIDENCE_CAP)
            if capped < original_confidence:
                logger.info(
                    "REGIME WEIGHT: %s synthetic regime for %s is non-authoritative; "
                    "capping copy confidence %.2f -> %.2f",
                    regime,
                    coin,
                    original_confidence,
                    capped,
                )
                signal["confidence"] = capped
            signal["regime_data_quality"] = "synthetic_warm_start"
            return signal

        if regime == "crash":
            if signal_side == "long" and regime_conf >= _COUNTERTREND_COPY_BLOCK_MIN_CONFIDENCE:
                signal["regime_block_reason"] = f"forecaster_crash_blocks_long:{regime_conf:.2f}"
                return signal
            if signal_side == "short":
                existing_mod = float(signal.get("regime_size_modifier", 1.0))
                signal["regime_size_modifier"] = max(
                    0.0, min(existing_mod * _BEARISH_COPY_CONFIDENCE_MULTIPLIER, 2.0)
                )
                return signal
            adjusted_confidence = original_confidence * _CRASH_COPY_CONFIDENCE_MULTIPLIER
            logger.info(
                "REGIME WEIGHT: crash detected for %s, reducing copy confidence %.2f -> %.2f",
                coin,
                original_confidence,
                adjusted_confidence,
            )
            signal["confidence"] = adjusted_confidence
        elif regime == "neutral":
            adjusted_confidence = original_confidence * _NEUTRAL_COPY_CONFIDENCE_MULTIPLIER
            logger.debug(
                "REGIME WEIGHT: neutral regime for %s, reducing copy confidence %.2f -> %.2f",
                coin,
                original_confidence,
                adjusted_confidence,
            )
            signal["confidence"] = adjusted_confidence
        elif regime == "bullish":
            if signal_side == "short" and regime_conf >= _COUNTERTREND_COPY_BLOCK_MIN_CONFIDENCE:
                signal["regime_block_reason"] = f"forecaster_bullish_blocks_short:{regime_conf:.2f}"
                return signal
            if signal_side == "long":
                existing_mod = float(signal.get("regime_size_modifier", 1.0))
                new_mod = max(0.0, min(existing_mod * _BULLISH_COPY_CONFIDENCE_MULTIPLIER, 2.0))
                signal["regime_size_modifier"] = new_mod
                logger.info(
                    "REGIME WEIGHT: bullish detected for %s, boosting LONG regime size modifier %.2fx -> %.2fx "
                    "(confidence held at %.2f to keep calibration honest)",
                    coin,
                    existing_mod,
                    new_mod,
                    original_confidence,
                )
            elif signal_side == "short":
                adjusted_confidence = original_confidence * _NEUTRAL_COPY_CONFIDENCE_MULTIPLIER
                logger.info(
                    "REGIME WEIGHT: bullish regime for %s but signal is short, "
                    "reducing copy confidence %.2f -> %.2f (counter-trend)",
                    coin,
                    original_confidence,
                    adjusted_confidence,
                )
                signal["confidence"] = adjusted_confidence
        elif regime == "bearish":
            if signal_side == "long" and regime_conf >= _COUNTERTREND_COPY_BLOCK_MIN_CONFIDENCE:
                signal["regime_block_reason"] = f"forecaster_bearish_blocks_long:{regime_conf:.2f}"
                return signal
            if signal_side == "short":
                existing_mod = float(signal.get("regime_size_modifier", 1.0))
                new_mod = max(0.0, min(existing_mod * _BEARISH_COPY_CONFIDENCE_MULTIPLIER, 2.0))
                signal["regime_size_modifier"] = new_mod
                logger.info(
                    "REGIME WEIGHT: bearish detected for %s, boosting SHORT regime size modifier %.2fx -> %.2fx "
                    "(confidence held at %.2f to keep calibration honest)",
                    coin,
                    existing_mod,
                    new_mod,
                    original_confidence,
                )
            elif signal_side == "long":
                adjusted_confidence = original_confidence * _NEUTRAL_COPY_CONFIDENCE_MULTIPLIER
                logger.info(
                    "REGIME WEIGHT: bearish regime for %s but signal is long, "
                    "reducing copy confidence %.2f -> %.2f (counter-trend)",
                    coin,
                    original_confidence,
                    adjusted_confidence,
                )
                signal["confidence"] = adjusted_confidence

        return signal

    def _journal_entry_result(self, signal: TradeSignal, stage: str, status: str, reason: str,
                              firewall_decision: Optional[str] = None) -> None:
        """This signal ends here without a position."""
        release(self.firewall, signal)
        decision_id = decision_journal.resolve_decision_id(signal)
        if decision_journal.finalize_decision(
            decision_id, final_status=status, stage=stage, reason=reason,
            confidence=signal.confidence, firewall_decision=firewall_decision,
        ):
            decision_journal.record_decision_outcome(decision_id)

    def _capture_research_inputs(self, signal, trade_signal, guard, account, paper_book, risk_book, regime, single):
        """Record bounded paper-only evidence; no extra policy or broker calls."""
        observation = signal.get("copy_observation")
        coin, side = trade_signal.coin, trade_signal.side.value
        if (signal["type"]!="copy_open" or coin not in COPY_RESEARCH_COINS or not isinstance(observation,dict)
                or observation.get("recent_poll") is not True
                or os.getenv("BOT_RUN_MODE","").strip().lower()!="paper"
                or config.LIVE_TRADING_ENABLED or config.LIGHTER_LIVE_TRADING_ENABLED):
            return
        wall = int(clock_provider.utc_now().timestamp())
        hour, offset = divmod(wall,HOUR)
        if offset>=600:
            return
        if self._risk_snapshot_hour != hour:
            self._risk_snapshot_hour, self._risk_snapshot_count = hour, 0
        if self._risk_snapshot_count>=24:
            return
        self._risk_snapshot_count += 1
        source_gate = ("truncated_source" if self._entry_source_issue(signal)
                       else "source_blocklist" if self._is_source_blocklisted(signal)[0] else "clear")
        same_coin = [position for position in paper_book if position.get("coin")==coin]
        opposite = sum(
            str(getattr(p.get("side"),"value",p.get("side")) or "").strip().lower() not in ("",side)
            for p in same_coin
        )
        metrics = guard.get("metrics") or {}
        run_regime = (regime or {}).get("overall_regime")
        labels = {"bullish","bearish","crash","trending_up","trending_down","ranging","neutral","volatile"}
        decision_journal.record_stage_event(
            signal["decision_id"], stage=COPY_RISK_SNAPSHOT, status="captured",
            metadata={
                "code":copy_risk_code(),"paper_only":True,"status":guard.get("status"),
                "signal":{"coin":coin,"side":side,"price":number(signal.get("price")),
                          "confidence":number(trade_signal.confidence),"source_gate":source_gate},
                "metrics":{key:metrics.get(key) for key in ("count","win_rate","net_pnl","win_rate_pvalue")},
                "settings":{"min_trades":self.auto_pause_min_closed_trades,
                            "degrade_win_rate":self.auto_pause_degrade_win_rate,
                            "block_win_rate":self.auto_pause_block_win_rate,
                            "block_net_pnl":self.auto_pause_block_net_pnl},
                "account_balance":number(account.get("balance")),
                "regime":run_regime if isinstance(run_regime,str) and run_regime in labels else "unclassified",
                "single_signal":single,"rotation_enabled":bool(config.ROTATION_ENGINE_ENABLED),
                "book":{"total":len(paper_book),"risk_total":len(risk_book),"coin_count":len(same_coin),
                        "opposite_count":opposite,"copy_count":self._open_copy_trade_count(paper_book),
                        "copy_cap":self.max_concurrent_trades,"same_copy":self._has_open_copy_from_source(
                            paper_book,source_trader=signal.get("source_trader",""),coin=coin,side=side)},
            },
        )

    def execute_copy_signals(self, signals: List[Dict],
                              regime_data: Optional[Dict] = None,
                              execution_open_positions: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Execute copy-trade signals as paper trades.
        V2: Routes open signals through DecisionFirewall before execution.
        Returns list of executed trades.
        """
        if not signals:
            return []

        refs = decision_coverage.expect("copy", signals)
        account = db.get_paper_account()
        if not account:
            for ref in refs:
                decision_coverage.resolve(ref, "blocked", reason="paper_account_unavailable")
            return []

        open_trades = db.get_open_paper_trades()
        risk_open_positions = (
            list(execution_open_positions)
            if execution_open_positions is not None
            else list(open_trades)
        )
        mids = hl.get_all_mids() or {}
        executed = []
        pending_entries = []
        self._annotate_open_trades(open_trades, mids)
        guardrail = self._refresh_copy_guardrail_status()
        # Blocked for past losses: one reduced copy a day may show whether that still holds.
        trial = guardrail.get("status") == "blocked" and may_try_again(
            db, self._get_source_side_closed_trades(), source="copy_trade",
        )
        if trial:
            guardrail["status"] = "trial"  # the research replays the guard's own verdicts, and this is an exception
            logger.info("Copy trader opens one trial: %s", guardrail.get("reason"))
        allow_new_entries = guardrail.get("status") not in {"blocked", "paused"}
        if not allow_new_entries:
            logger.warning(
                "Copy trader open signals paused: %s",
                guardrail.get("reason", "copy guardrail blocked"),
            )
        blocklisted_summary: Dict[str, Dict[str, object]] = {}
        entry_cap = 1 if trial else self.max_new_trades_per_cycle
        candidate_cap = 0
        if self.max_new_trades_per_cycle > 0:
            # The execution cap must apply to successful opens, not merely to
            # candidates that pass the early pre-screen. Live logs showed the
            # first pending candidate failing execution-time firewall checks,
            # while the old counter had already blocked every later candidate.
            # Keep a generous prefilter cap so one bad candidate cannot starve
            # the cycle, but candidate collection is still bounded.
            candidate_cap = max(10, self.max_new_trades_per_cycle * 10)

        for signal, ref in zip(signals, refs):
            trade_signal = None
            try:
                if signal["type"] in ("copy_close", "copy_scale_out"):
                    reason = "source_reduce" if signal["type"] == "copy_scale_out" else "source_exit"
                    closed = self._close_copy_trades(signal, open_trades, mids, close_reason=reason)
                    closed_ids = {trade["trade_id"] for trade in closed}
                    open_trades = [trade for trade in open_trades if trade.get("id") not in closed_ids]
                    risk_open_positions = [
                        trade for trade in risk_open_positions if trade.get("id") not in closed_ids
                    ]
                    decision_coverage.resolve(ref, "exit_applied" if closed else "blocked",
                                              reason=reason if closed else "source_exit_not_executed")
                    continue

                if signal["type"] in ("copy_open", "copy_scale_in", "copy_flip", "golden_copy"):
                    signal = dict(signal)
                    signal["evaluation_ref"] = ref
                    trade_signal = signal_from_copy_trade(
                        trader_address=str(signal.get("source_trader") or ""),
                        coin=signal["coin"], side=signal["side"], entry_price=signal["price"],
                        confidence=signal.get("confidence", 0.5),
                    )
                    trade_signal.leverage = signal.get("leverage", 2)
                    trade_signal.regime = (regime_data or {}).get("overall_regime", "")
                    trade_signal.context["confidence_inputs"] = signal.get("confidence_inputs") or {}
                    signal["decision_id"] = decision_journal.resolve_decision_id(trade_signal)
                    decision_journal.record_decision_snapshot(
                        trade_signal, regime_data=regime_data, account_balance=account.get("balance"),
                        metadata={"copy_signal_type": signal["type"]},
                    )
                    if signal["type"] == "copy_open" and isinstance(signal.get("copy_observation"), dict):
                        try:
                            decision_journal.record_stage_event(
                                signal["decision_id"], stage=COPY_OBSERVATION, status="observed",
                                metadata=signal["copy_observation"],
                            )
                        except Exception:
                            logger.warning("Copy decision observation could not be journaled", exc_info=True)
                    try:
                        self._capture_research_inputs(signal,trade_signal,guardrail,account,open_trades,
                                                      risk_open_positions,regime_data,len(signals)==1)
                    except Exception:
                        logger.warning("Copy research snapshot could not be journaled", exc_info=True)
                    decision_coverage.bind_signal(ref, trade_signal)

                    def reject(reason):
                        self._journal_entry_result(trade_signal, "copy_prescreen", "copy_prescreen_rejected", reason)

                    if not allow_new_entries:
                        reject(str(guardrail.get("reason") or "copy_guardrail_blocked"))
                        continue
                    if trial:
                        signal["copy_source_size_multiplier"] = self.source_side_size_multiplier
                    source_issue = self._entry_source_issue(signal)
                    if source_issue:
                        logger.warning(
                            "  Copy signal rejected before firewall: %s %s from %r (%s)",
                            signal.get("side", "?"),
                            signal.get("coin", "?"),
                            signal.get("source_trader", ""),
                            source_issue,
                        )
                        reject(source_issue)
                        continue
                    blocklisted, blocklist_reason = self._is_source_blocklisted(signal)
                    if blocklisted:
                        summary = blocklisted_summary.setdefault(
                            blocklist_reason,
                            {"count": 0, "coins": set(), "sides": set()},
                        )
                        summary["count"] = int(summary["count"]) + 1
                        summary["coins"].add(str(signal.get("coin", "?")).upper())
                        summary["sides"].add(str(signal.get("side", "?")).lower())
                        reject(blocklist_reason)
                        continue
                    cutoff, cutoff_reason = self._is_source_hard_cutoff(signal)
                    if cutoff:
                        logger.warning(
                            "  Copy source hard cutoff: %s %s rejected (%s)",
                            signal["side"],
                            signal["coin"],
                            cutoff_reason,
                        )
                        reject(cutoff_reason)
                        continue
                    if (
                        candidate_cap > 0
                        and len(pending_entries) >= candidate_cap
                    ):
                        logger.info(
                            "  Copy-trader candidate cap reached (%d/%d); skipping %s %s",
                            len(pending_entries),
                            candidate_cap,
                            signal["side"],
                            signal["coin"],
                        )
                        reject("copy_candidate_cap")
                        continue
                    signal = self._apply_regime_weight(signal, signal["coin"], regime_data=regime_data)
                    if signal.get("regime_block_reason"):
                        logger.info(
                            "  Copy regime blocked %s %s: %s",
                            signal["side"],
                            signal["coin"],
                            signal["regime_block_reason"],
                        )
                        reject(signal["regime_block_reason"])
                        continue
                    source_side_ok, source_side_reason = self._apply_source_side_guard(signal)
                    if not source_side_ok:
                        logger.info(
                            "  Copy source/side guard rejected %s %s: %s",
                            signal["side"],
                            signal["coin"],
                            source_side_reason,
                        )
                        reject(source_side_reason)
                        continue
                    trade_signal.confidence = signal.get("confidence", 0.5)
                    if not math.isfinite(float(signal["price"])) or float(signal["price"]) <= 0:
                        reject("invalid_entry_price")
                        continue

                    if self.firewall:
                        if self.agent_scorer:
                            source_key = self._source_key(signal)
                            weight = self.agent_scorer.get_weight(source_key)
                            trade_signal.confidence = trade_signal.confidence * 0.6 + weight * 0.4

                        # Rotation needs to see candidates even when the book is
                        # full.  Pre-screen only signal-level checks here; final
                        # execution-time validation still runs against the real
                        # post-rotation portfolio state.
                        checked = trade_signal.copied()
                        passed, reason = self.firewall.validate(
                            checked,
                            regime_data=regime_data,
                            open_positions=[],
                            ignore_position_limit=True,
                            dry_run=True,
                        )
                        trade_signal.context.update(checked.context)
                        if not passed:
                            logger.info(f"  Firewall rejected copy {signal['side']} {signal['coin']}: {reason}")
                            self._journal_entry_result(
                                trade_signal, "firewall_prescreen", "firewall_prescreen_rejected", reason, "rejected",
                            )
                            continue

                    signal["confidence"] = trade_signal.confidence
                    signal["source_accuracy"] = trade_signal.source_accuracy
                    signal["regime"] = trade_signal.regime
                    pending_entries.append({
                        "signal": signal,
                        "trade_signal": trade_signal,
                    })
                else:
                    decision_coverage.resolve(ref, "blocked", reason="unsupported_copy_signal")

            except Exception as e:
                decision_coverage.resolve(ref, "error", reason=type(e).__name__)
                logger.error(f"Error executing copy signal: {e}")
                if trade_signal is not None:
                    self._journal_entry_result(trade_signal, "copy_prescreen", "copy_prescreen_rejected", "entry_error")

        for reason, summary in blocklisted_summary.items():
            coins = ",".join(sorted(summary["coins"]))
            sides = ",".join(sorted(summary["sides"]))
            logger.warning(
                "  Copy source blocklisted: rejected %d signal(s) for %s [%s] (%s)",
                summary["count"],
                coins or "?",
                sides or "?",
                reason,
            )

        replacements_used = 0
        rotation_enabled = bool(config.ROTATION_ENGINE_ENABLED)
        rotation_dry_run = bool(config.ROTATION_DRY_RUN_TELEMETRY)
        shadow_mode = rotation_enabled and rotation_dry_run
        for candidate in sorted(
            pending_entries,
            key=lambda item: self.rotation_manager.candidate_score(
                item["trade_signal"], regime_data=regime_data
            ),
            reverse=True,
        ):
            signal = candidate["signal"]
            trade_signal = candidate["trade_signal"]
            if entry_cap > 0 and len(executed) >= entry_cap:
                self._journal_entry_result(
                    trade_signal, "paper_execution", "copy_entry_rejected", "copy_execution_cap",
                )
                continue

            decision = self.rotation_manager.decide(
                trade_signal,
                open_trades,
                regime_data=regime_data,
                replacements_used=replacements_used,
            )
            victim = None
            candidate_risk_positions = risk_open_positions
            candidate_paper_positions = open_trades
            shadow_bypass_open = (
                shadow_mode
                and self.rotation_manager.should_bypass_reject_in_shadow_mode(
                    decision,
                    len(open_trades),
                )
            )

            if decision.action == "reject" and not shadow_bypass_open:
                logger.info(
                    "  Rotation skipped copy %s %s: %s",
                    signal["side"],
                    signal["coin"],
                    decision.reason,
                )
                self._journal_entry_result(trade_signal, "rotation", "rotation_rejected", decision.reason)
                continue
            if shadow_bypass_open:
                logger.info(
                    "  Rotation shadow mode: bypassing rotation reject for copy %s %s (%s)",
                    signal["side"],
                    signal["coin"],
                    decision.reason,
                )

            if decision.action == "replace":
                if not rotation_enabled:
                    if rotation_dry_run:
                        self.rotation_manager.record_dry_run_replacement_skip(
                            decision, reason_key="dry_run_rotation_disabled"
                        )
                        logger.info(
                            "  Rotation dry-run: would replace %s with copy %s (%s)",
                            decision.replacement_trade_id,
                            signal["coin"],
                            decision.reason,
                        )
                    logger.info(
                        "  Rotation disabled by config; skipped replacement for copy %s %s",
                        signal["side"],
                        signal["coin"],
                    )
                    self._journal_entry_result(trade_signal, "rotation", "rotation_rejected", "rotation_disabled")
                    continue
                if rotation_dry_run:
                    self.rotation_manager.record_dry_run_replacement_skip(
                        decision, reason_key="dry_run_shadow_mode"
                    )
                    logger.info(
                        "  Rotation shadow mode: simulated replacement of %s with copy %s (%s)",
                        decision.replacement_trade_id,
                        signal["coin"],
                        decision.reason,
                    )
                    self._journal_entry_result(trade_signal, "rotation", "rotation_rejected", "rotation_dry_run")
                    continue

            if decision.action == "replace":
                victim = next(
                    (trade for trade in open_trades if trade.get("id") == decision.replacement_trade_id),
                    None,
                )
                if not victim:
                    logger.info("  Rotation skipped copy %s: incumbent not found", signal["coin"])
                    self._journal_entry_result(trade_signal, "rotation", "rotation_rejected", "incumbent_not_found")
                    continue

                candidate_paper_positions = [
                    trade for trade in open_trades if trade.get("id") != victim.get("id")
                ]
                candidate_risk_positions = [
                    trade for trade in risk_open_positions if trade.get("id") != victim.get("id")
                ]

            if self.max_concurrent_trades > 0:
                projected_copy_count = self._open_copy_trade_count(candidate_paper_positions)
                if projected_copy_count >= self.max_concurrent_trades:
                    logger.info(
                        "  Copy-trader cap reached (%d/%d open copy trades); skipping %s %s",
                        projected_copy_count,
                        self.max_concurrent_trades,
                        signal["side"],
                        signal["coin"],
                    )
                    self._journal_entry_result(
                        trade_signal, "paper_execution", "copy_entry_rejected", "copy_position_cap",
                    )
                    continue

            share_before = trade_signal.position_pct
            if self.firewall:
                passed, reason = self.firewall.validate(
                    trade_signal,
                    regime_data=regime_data,
                    open_positions=candidate_risk_positions,
                )
                if not passed:
                    logger.info(
                        "  Firewall rejected copy %s %s at execution time: %s",
                        signal["side"],
                        signal["coin"],
                        reason,
                    )
                    self._journal_entry_result(
                        trade_signal, "firewall_execution", "firewall_execution_rejected", reason, "rejected",
                    )
                    continue
                signal["confidence"] = trade_signal.confidence
                signal["leverage"] = trade_signal.leverage

            # Retain local reductions as well as any tighter firewall sizing.
            try:
                local_modifier = float(signal.get("regime_size_modifier", 1.0))
                # Everything the firewall took off, of which the regime is one part.
                firewall_modifier = trade_signal.position_pct / share_before
                modifier = min(local_modifier, firewall_modifier) if local_modifier < 1 else firewall_modifier
                signal["regime_size_modifier"] = modifier if self.firewall else local_modifier
                source_modifier = float(signal.get("copy_source_size_multiplier", 1.0))
                valid_size = all(
                    math.isfinite(value) and value > 0
                    for value in (local_modifier, signal["regime_size_modifier"], source_modifier)
                )
            except (TypeError, ValueError):
                valid_size = False
            firewall_status = "approved" if self.firewall else None
            if not valid_size:
                self._journal_entry_result(
                    trade_signal, "paper_execution", "copy_entry_rejected", "copy_size_modifier_zero", firewall_status,
                )
                continue

            source_key = self._source_key(signal)
            signal["_source_key"] = source_key
            if self.agent_scorer:
                signal_id = self.agent_scorer.record_signal(source_key, {
                    "coin": signal["coin"],
                    "side": signal["side"],
                    "confidence": trade_signal.confidence,
                })
                signal["_signal_id"] = signal_id

            closed_trade = None
            if not decision_coverage.entry_allowed():
                release(self.firewall, trade_signal)
                continue
            if victim:
                victim_mid = mids.get(victim["coin"])
                current_price = float(
                    victim_mid or victim.get("entry_price", 0)
                )
                closed_trade = self._close_trade(
                    {**victim, "_exit_price_source": "market_mid" if victim_mid else "entry_price_fallback"},
                    exit_price=current_price,
                    close_reason=f"rotation_out:{signal['coin']}",
                )
                if not closed_trade:
                    logger.warning(
                        "  Rotation victim close failed for %s -- skipping copy replacement with %s",
                        victim.get("coin"),
                        signal["coin"],
                    )
                    self._journal_entry_result(
                        trade_signal, "rotation", "rotation_victim_close_failed", "victim_close_failed", firewall_status,
                    )
                    continue
                open_trades = [t for t in open_trades if t.get("id") != victim.get("id")]
                risk_open_positions = [
                    t for t in risk_open_positions if t.get("id") != victim.get("id")
                ]
                candidate_paper_positions = [
                    t for t in candidate_paper_positions if t.get("id") != victim.get("id")
                ]

            account = db.get_paper_account() or account
            signal["entry_decision"] = entry_memory(
                trade_signal, route="copy_trade", reason=COPY_REASONS.get(signal["type"]),
                firewall=firewall_status, rotation=decision.reason, copy=signal,
            )
            trade = self._open_copy_trade(account, signal, candidate_paper_positions)
            if trade:
                executed.append(trade)
                self._annotate_open_trades([trade], mids)
                open_trades.append(trade)
                risk_open_positions.append(trade)
                if victim:
                    replacements_used += 1
                    self.rotation_manager.register_replacement(
                        replaced_trade=victim,
                        new_coin=signal.get("coin", ""),
                        new_side=signal.get("side", ""),
                        candidate_score=decision.candidate_score,
                        incumbent_score=decision.incumbent_score,
                        reason=decision.reason,
                        new_trade_id=trade.get("id"),
                        closed_trade_event=closed_trade,
                    )
                    logger.info(
                        "  Rotation replaced %s with copy %s (%s)",
                        victim.get("coin"),
                        signal["coin"],
                        decision.reason,
                    )
            else:
                self._journal_entry_result(
                    trade_signal, "paper_execution", "paper_open_failed",
                    signal.get("_open_failure_reason", "open_paper_trade_failed"), firewall_status,
                )

        if executed:
            self._copy_count += len(executed)
            logger.info(f"Copy-trader executed {len(executed)} trades via V2 (total: {self._copy_count})")

        return executed

    @staticmethod
    def _build_trade_metadata(signal: Dict, risk_policy: Dict, execution_role: str) -> Dict:
        """
        Build the trade metadata dict once.

        Previously this was constructed twice inside _open_copy_trade (once for
        the DB call and once for the returned dict), which was a maintenance
        hazard — any new field had to be added in two places.  Now it's built
        here and shared between both usages.
        """
        return {
            "type": signal["type"],
            "source_trader": str(signal.get("source_trader", "") or "").strip().lower(),
            "confidence": signal.get("confidence", 0),
            "signal_id": signal.get("_signal_id", ""),
            "decision_id": signal.get("decision_id", ""),
            "entry_decision": signal.get("entry_decision"),
            "evaluation_ref": signal.get("evaluation_ref"),
            "source_key": signal.get("_source_key", ""),
            "source_accuracy": signal.get("source_accuracy", 0),
            "copy_source_size_multiplier": signal.get("copy_source_size_multiplier", 1.0),
            "copy_source_side_policy": signal.get("copy_source_side_policy", {}),
            "regime": signal.get("regime", ""),
            "risk_policy": risk_policy,
            "is_copy_trade": True,
            "is_golden": signal.get("is_golden", False),
            "golden_wallet": signal.get("is_golden", False),
            "source": "copy_trade",
            "execution_role": execution_role,
            "maker_fee_bps": config.PAPER_TRADING_MAKER_FEE_BPS,
            "taker_fee_bps": config.PAPER_TRADING_TAKER_FEE_BPS,
            "intended_entry_price": signal.get("price", 0),
            "entry_slipped_price": signal.get("price", 0),
        }

    def _open_copy_trade(self, account: Dict, signal: Dict, open_trades: List) -> Optional[Dict]:
        """Open a paper trade based on a copy signal."""
        # Kelly-based position sizing if available, else default 5%
        if self.kelly_sizer or self.rl_sizer:
            try:
                sizing = self._get_position_sizing(signal, account["balance"])
                size_usd = sizing.position_usd
            except Exception as exc:
                self._sizer_fallback_count += 1
                logger.warning(
                    "Copy-trader sizing failed for %s %s; using 5%% confidence fallback "
                    "(fallback_count=%d): %s",
                    signal.get("side", "?"),
                    signal.get("coin", "?"),
                    self._sizer_fallback_count,
                    exc,
                )
                size_usd = account["balance"] * 0.05 * signal.get("confidence", 0.5)
        else:
            size_usd = account["balance"] * 0.05 * signal.get("confidence", 0.5)

        # CRIT-FIX C4: apply the firewall's regime size modifier (e.g. 0.60x
        # in crash regimes, 1.20x in bullish) to the final notional.  Neither
        # the Kelly sizer nor the default 5% path is regime-aware, so without
        # this multiplication the firewall's regime protection was effectively
        # bypassed at execution time.  Clamp to [0, 2] to guard against a
        # malformed upstream modifier inflating size uncontrollably.
        regime_mod = float(signal.get("regime_size_modifier", 1.0))
        if regime_mod < 0.0:
            regime_mod = 0.0
        elif regime_mod > 2.0:
            regime_mod = 2.0
        if regime_mod != 1.0:
            logger.debug(
                "Copy trade %s %s: applying regime_size_modifier=%.3f to size_usd $%.2f",
                signal.get("side", "?"), signal.get("coin", "?"), regime_mod, size_usd,
            )
        size_usd = size_usd * regime_mod
        source_side_mod = float(signal.get("copy_source_size_multiplier", 1.0))
        if source_side_mod < 0.0:
            source_side_mod = 0.0
        elif source_side_mod > 1.0:
            source_side_mod = 1.0
        if source_side_mod != 1.0:
            logger.debug(
                "Copy trade %s %s: applying source/side multiplier %.3f to size_usd $%.2f",
                signal.get("side", "?"), signal.get("coin", "?"), source_side_mod, size_usd,
            )
        size_usd = size_usd * source_side_mod

        price = signal["price"]
        if not math.isfinite(price) or price <= 0:
            signal["_open_failure_reason"] = "invalid_entry_price"
            return None

        if not math.isfinite(size_usd) or size_usd <= 0:
            # Regime modifier can legitimately zero out sizing (e.g. extreme
            # crash regime).  Skip silently rather than opening a $0 position.
            logger.info(
                "Copy trade %s %s skipped: regime modifier zeroed size",
                signal.get("side", "?"), signal.get("coin", "?"),
            )
            signal["_open_failure_reason"] = "invalid_position_size"
            return None

        size = size_usd / price
        leverage = signal.get("leverage", 2)
        side = signal["side"]
        # Normalize both sides of the conflict comparison.  Upstream producers
        # mix Enum, "LONG"/"long"/"Long" etc., and a case-sensitive "!=" would
        # silently clear a real conflict (letting us open a short next to a
        # long on the same coin).  H12.
        side_norm = (
            side.value if hasattr(side, "value") else str(side)
        ).strip().lower()

        if signal.get("type") == "copy_open" and self._has_open_copy_from_source(
            open_trades,
            source_trader=signal.get("source_trader", ""),
            coin=signal["coin"],
            side=side_norm,
        ):
            logger.info(
                "Copy trade skipped: %s %s from %s is already open",
                side_norm,
                signal["coin"],
                signal.get("source_trader", ""),
            )
            signal["_open_failure_reason"] = "copy_already_open_from_source"
            return None

        # CRITICAL: No conflicting sides on same asset
        for t in open_trades:
            if t.get("coin") != signal["coin"]:
                continue
            t_side = t.get("side")
            t_side_norm = (
                t_side.value if hasattr(t_side, "value") else str(t_side or "")
            ).strip().lower()
            if t_side_norm and t_side_norm != side_norm:
                logger.debug(f"Copy skip: conflicting side for {signal['coin']}")
                signal["_open_failure_reason"] = "conflicting_position_side"
                return None

        # Check basic risk: max 5 copy trades per coin (same direction only)
        coin_copies = sum(1 for t in open_trades if t.get("coin") == signal["coin"])
        if coin_copies >= 5:
            signal["_open_failure_reason"] = "copy_coin_position_cap"
            return None

        try:
            stop_loss, take_profit, risk_policy = self._resolve_copy_trade_risk(
                signal, leverage, regime_data=signal.get("regime_data"),
            )
            execution_role = signal.get("execution_role", config.PAPER_TRADING_DEFAULT_EXECUTION_ROLE)
            size, sizing = size_for_planned_stop(
                coin=signal["coin"],
                balance=account["balance"], side=side_norm, entry=price, stop=stop_loss,
                size=size, leverage=leverage, execution_role=execution_role,
            )
            # Build metadata once, reuse for both the DB record and the return value
            metadata = self._build_trade_metadata(signal, risk_policy, execution_role)
            metadata.update(initial_stop_loss=stop_loss, **sizing)
            decision_id = metadata["decision_id"]

            trade_id = db.open_paper_trade(
                strategy_id=None,
                coin=signal["coin"],
                side=side,
                entry_price=price,
                size=size,
                leverage=leverage,
                stop_loss=stop_loss,
                take_profit=take_profit,
                metadata=metadata,
                **({"idempotency_key": f"paper:{decision_id}"} if decision_id else {}),
            )
            if decision_id:
                decision_journal.record_paper_opened(
                    decision_id, trade_id, confidence=signal.get("confidence"),
                    metadata={
                        "entry_price": price, "size": size, "leverage": leverage,
                        "paper_trade_signal_id": metadata["signal_id"], **sizing,
                    },
                )
            logger.info(
                f"Copy trade: {side.upper()} {signal['coin']} @ ${price:,.2f} "
                f"(from trader {signal.get('source_trader', '?')})"
            )
            return {
                "id": trade_id,
                "coin": signal["coin"],
                "side": side,
                "entry_price": price,
                "size": size,
                "leverage": leverage,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "strategy_id": None,
                "strategy_type": "copy_trade",
                "confidence": signal.get("confidence", 0),
                "trader_address": signal.get("source_trader", ""),
                "source": "copy_trade",
                "decision_id": decision_id,
                "signal_id": metadata["signal_id"],
                "opened_at": datetime.now(timezone.utc).isoformat(),
                "metadata": metadata,
            }
        except PaperEntryBlocked as exc:
            signal["_open_failure_reason"] = exc.reason
            logger.info("Copy trade %s %s not opened: %s", side_norm, signal["coin"], exc)
            return None
        except Exception as e:
            signal["_open_failure_reason"] = f"open_error: {type(e).__name__}"
            logger.error(f"Error opening copy trade: {e}")
            return None

    @staticmethod
    def _annotate_open_trades(open_trades: List[Dict], mids: Dict):
        for trade in open_trades:
            fallback_price = float(trade.get("entry_price", 0) or 0)
            trade["current_price"] = float(mids.get(trade.get("coin", ""), fallback_price) or fallback_price)

    def _close_trade(self, trade: Dict, exit_price: float, close_reason: str) -> Optional[Dict]:
        """Close a copy trade and feed the result into the paper-trading scorekeepers."""
        meta = trade.get("metadata", "{}")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                meta = {}
        else:
            meta = dict(meta or {})

        if trade["side"] == "long":
            gross_pnl = (exit_price - trade["entry_price"]) * trade["size"] * trade["leverage"]
        else:
            gross_pnl = (trade["entry_price"] - exit_price) * trade["size"] * trade["leverage"]
        gross_pnl = round(gross_pnl, 2)

        execution_role = meta.get("execution_role", config.PAPER_TRADING_DEFAULT_EXECUTION_ROLE)
        fee_rate = (config.PAPER_TRADING_MAKER_FEE_BPS if execution_role == "maker" else config.PAPER_TRADING_TAKER_FEE_BPS) / 10_000
        entry_notional = max(float(trade.get("entry_price", 0)), 0.0) * max(float(trade.get("size", 0)), 0.0) * max(float(trade.get("leverage", 1)), 1.0)
        exit_notional = max(float(exit_price), 0.0) * max(float(trade.get("size", 0)), 0.0) * max(float(trade.get("leverage", 1)), 1.0)
        entry_fee = entry_notional * fee_rate
        exit_fee = exit_notional * fee_rate
        total_fees = round(entry_fee + exit_fee, 4)
        from src.core import clock_provider
        from src.trading.paper_funding import funding_for_close
        event_at = clock_provider.utc_now()
        funding = funding_for_close(trade, now=event_at)
        funding_cost = (funding["known_cost"] or 0.) if funding is not None else 0.
        pnl = round(gross_pnl - total_fees - funding_cost, 2)

        close_metadata = {
            "execution_role": execution_role,
            "maker_fee_bps": config.PAPER_TRADING_MAKER_FEE_BPS,
            "taker_fee_bps": config.PAPER_TRADING_TAKER_FEE_BPS,
            "entry_fee_paid": round(entry_fee, 4),
            "exit_fee_paid": round(exit_fee, 4),
            "total_fees_paid": total_fees,
            "entry_slippage_cost": 0.0,
            "exit_slippage_cost": 0.0,
            "total_slippage_cost": 0.0,
            "gross_pnl_before_fees": round(gross_pnl, 4),
            "net_pnl_after_fees": pnl,
            "intended_exit_price": float(exit_price),
            "exit_price_source": trade.get("_exit_price_source", "market_mid"),
            "exit_slipped_price": float(exit_price),
            "close_reason": close_reason,
        }
        if funding is not None:
            close_metadata.update(funding_accrued=round(funding_cost, 4), funding_coverage=funding)

        # CRIT-FIX C2: atomic close + account credit in one transaction
        # (see src/data/database.py::close_paper_trade_and_credit_account).
        if not db.close_paper_trade_and_credit_account(
            trade["id"], exit_price, pnl, metadata_updates=close_metadata,
            **({"event_at": event_at} if funding is not None else {}),
        ):
            logger.error(
                "Copy trade close failed for trade %s (%s %s) -- "
                "already closed or account row missing; no credit applied.",
                trade["id"], trade.get("side", "?"), trade.get("coin", "?"),
            )
            return None
        meta.update(close_metadata)

        logger.info(
            "Copy trade closed (%s): %s %s entry=$%s exit=$%s gross=$%s fees=$%s net=$%s",
            close_reason,
            trade["side"].upper(),
            trade["coin"],
            f"{trade['entry_price']:,.2f}",
            f"{exit_price:,.2f}",
            f"{gross_pnl:,.2f}",
            f"{total_fees:,.2f}",
            f"{pnl:,.2f}",
        )

        return_pct = pnl / max(
            trade["entry_price"] * max(trade["size"], 1e-8) * max(trade.get("leverage", 1), 1),
            1e-8,
        )
        source_key = str(meta.get("source_key", "") or "").strip().lower()
        if not source_key:
            source_key = self._source_key(meta)

        # C8: every post-close hook is best-effort but failures used to be
        # swallowed silently; when the scorer or kelly sizer drifts into an
        # unusable state the operator had no breadcrumb.  Log at warning level
        # with the specific subsystem name so the root cause is greppable.
        if self.agent_scorer and meta.get("source_trader"):
            try:
                self.agent_scorer.record_outcome(source_key, meta.get("signal_id", ""), pnl, return_pct)
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'agent_scorer' failed: %s", hook_exc)
        if self.firewall:
            try:
                self.firewall.record_trade_outcome(trade["coin"], pnl)
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'firewall' failed: %s", hook_exc)

        if self.kelly_sizer:
            try:
                self.kelly_sizer.record_outcome(
                    strategy_key=source_key,
                    pnl=pnl,
                    entry_price=trade["entry_price"],
                    size=trade["size"],
                    leverage=trade.get("leverage", 1),
                )
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'kelly_sizer' failed: %s", hook_exc)

        if self.calibration:
            try:
                self.calibration.record(
                    source_key=source_key,
                    predicted_confidence=meta.get("confidence", 0.5),
                    actual_win=pnl > 0,
                    pnl=pnl,
                    coin=trade["coin"],
                    side=trade.get("side", ""),
                    regime=_calibration_bucket_regime(
                        meta.get("regime") or trade.get("regime")
                    ),
                )
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'calibration' failed: %s", hook_exc)

        if self.trade_memory:
            try:
                self.trade_memory.record_trade(
                    trade_id=str(trade["id"]),
                    coin=trade["coin"],
                    side=trade.get("side", ""),
                    strategy_type="copy_trade",
                    entry_price=trade["entry_price"],
                    exit_price=exit_price,
                    pnl=pnl,
                    return_pct=return_pct,
                    opened_at=trade.get("opened_at", ""),
                    closed_at=datetime.now(timezone.utc).isoformat(),
                    confidence=meta.get("confidence", 0),
                    source=source_key,
                )
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'trade_memory' failed: %s", hook_exc)

        if self.shadow_tracker:
            try:
                self.shadow_tracker.record_trade(
                    {
                        "signal_source": source_key,
                        "coin": trade["coin"],
                        "side": trade.get("side", ""),
                        "entry_price": trade["entry_price"],
                        "exit_price": exit_price,
                        "size": trade["size"],
                        "entry_ts": trade.get("opened_at") or None,
                        "exit_ts": datetime.now(timezone.utc).isoformat(),
                        "pnl": pnl,
                        "pnl_pct": return_pct * 100,
                        "regime_at_entry": meta.get("regime") or None,
                        "confidence": meta.get("confidence", 0),
                        "metadata": {
                            "source_trader": meta.get("source_trader", ""),
                            "signal_id": meta.get("signal_id", ""),
                        },
                    }
                )
            except Exception as hook_exc:
                logger.warning("copy_trader post-close hook 'shadow_tracker' failed: %s", hook_exc)

        closed_at = datetime.now(timezone.utc)
        decision_id = str(meta.get("decision_id") or trade.get("decision_id") or "").strip()
        if decision_id:
            hold_minutes = None
            try:
                opened_at = datetime.fromisoformat(str(trade.get("opened_at") or "").replace("Z", "+00:00"))
                if opened_at.tzinfo is None:
                    opened_at = opened_at.replace(tzinfo=timezone.utc)
                hold_minutes = max((closed_at - opened_at).total_seconds() / 60, 0.0)
            except ValueError:
                pass
            decision_journal.record_paper_closed(
                decision_id, trade["id"], confidence=meta.get("confidence"),
                outcome={
                    "exit_reason": close_reason, "outcome_pnl": pnl, "outcome_return_pct": return_pct,
                    "exit_price": exit_price, "hold_minutes": hold_minutes,
                    "metadata": {"close_reason": close_reason, "fees_paid": total_fees},
                },
            )

        closed_event = {
            "trade_id": trade["id"],
            "coin": trade["coin"],
            "side": trade.get("side", ""),
            "entry_price": trade.get("entry_price", 0),
            "exit_price": exit_price,
            "size": trade.get("size", 0),
            "leverage": trade.get("leverage", 1),
            "pnl": pnl,
            "gross_pnl": round(gross_pnl, 4),
            "fees_paid": total_fees,
            "slippage_cost": 0.0,
            "reason": close_reason,
            "metadata": meta,
            "strategy_type": "copy_trade",
            "trader_address": meta.get("source_trader", ""),
            "opened_at": trade.get("opened_at", ""),
            "closed_at": closed_at.isoformat(),
        }
        try:
            if self.rotation_manager:
                self.rotation_manager.record_trade_close(closed_event)
        except Exception as hook_exc:
            logger.warning("copy_trader post-close hook 'rotation_manager' failed: %s", hook_exc)
        self._closed_events.append(closed_event)
        return closed_event

    def _close_copy_trades(
        self,
        signal: Dict,
        open_trades: List,
        mids: Dict,
        close_reason: str = "source_exit",
    ) -> List[Dict]:
        """Close open copy trades for a coin when the source trader exits."""
        closed = []
        for trade in open_trades:
            meta = trade.get("metadata", "{}")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except (json.JSONDecodeError, TypeError):
                    meta = {}

            if (trade["coin"] == signal["coin"] and
                meta.get("is_copy_trade") and
                str(meta.get("source_trader", "") or "").strip().lower()
                == str(signal.get("source_trader", "") or "").strip().lower()):

                current_price = float(mids.get(trade["coin"], 0))
                if current_price <= 0:
                    continue
                closed_trade = self._close_trade(
                    trade,
                    exit_price=current_price,
                    close_reason=close_reason,
                )
                if closed_trade:
                    closed.append(closed_trade)

        return closed

    def drain_closed_events(self) -> List[Dict]:
        """Drain closed-trade events produced during this cycle."""
        events = list(self._closed_events)
        self._closed_events.clear()
        return events

    @property
    def total_copy_trades(self) -> int:
        return self._copy_count
