"""
Decision Firewall
=================
The CRITICAL validation layer between signal generation and execution.

Every signal must pass through this firewall before reaching the execution layer.
It enforces:
  1. Schema validation (is the signal well-formed?)
  2. Risk limits (per-trade, per-coin, portfolio-wide)
  3. Regime alignment (does the strategy fit current market conditions?)
  4. Conflict detection (no opposing positions on same coin)
  5. Track record (have the finished trades of this source clearly lost money?)
  6. Cooldown enforcement (no revenge trading)

Flow: Signal Source → TradeSignal → DecisionFirewall → Execution
"""
import logging
import math
import threading
from src.core import clock_provider
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from src.analysis.regime_detector import REGIME_STRATEGY_MAP, coin_phase, phase_side
from src.analysis.trade_analytics import may_try_again
from src.signals.calibration import bucket_regime, compose_calibration_key
from src.signals.ev_gate import check_costs
from src.signals.signal_schema import TradeSignal
from src.data import database as db

# Optional: predictive regime forecaster for dynamic de-risking
try:
    from src.signals.predictive_regime_forecaster import PredictiveRegimeForecaster
    HAS_FORECASTER = True
except ImportError:
    HAS_FORECASTER = False

logger = logging.getLogger(__name__)


class DecisionFirewall:
    """
    Validates and filters trade signals before execution.
    Acts as the final gatekeeper — nothing trades without passing here.
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}

        # Risk limits
        self.max_risk_per_trade = cfg.get("max_risk_per_trade", 0.01)   # 1% of portfolio
        self.max_total_risk = cfg.get("max_total_risk", 0.05)           # 5% total
        self.max_positions = cfg.get("max_positions", 8)
        self.max_per_coin = cfg.get("max_per_coin", 3)                  # Max 3 positions per coin
        self.max_leverage = cfg.get("max_leverage", 5)
        # Lowered from 0.30 → 0.15: during paper-trading bootstrap, most
        # strategies have thin history so confidence is dampened by sample-size
        # penalties.  0.15 lets early signals through for validation while still
        # blocking truly garbage signals.  Raise back to 0.25-0.30 once the
        # strategy DB has 50+ scored strategies with >10 trades each.
        self.min_confidence = cfg.get("min_confidence", 0.15)
        # Block signals whose source_key resolves to a known-untagged bucket
        # (``unknown``, ``strategy:unknown``, ``strategy:untagged``). These rows
        # dominate the calibration table when upstream signal generators fail
        # to set strategy_type/source, masking real per-source calibration
        # signal behind one fat untagged bucket. Default-on so the upstream
        # gap surfaces as a clear rejection rather than silently shipping
        # uncalibratable trades to live.
        self.block_unknown_sources = bool(cfg.get("block_unknown_sources", True))
        # Cold-start leverage clamp: until enough trades of a source, side and market phase have finished, no trade of
        # it runs a high leverage.  One would take up the whole exposure limit, which counts leverage, and lock out
        # every other idea for hours (one 8x short once refused 23 others within six hours).
        self.coldstart_leverage_clamp_enabled = bool(
            cfg.get("coldstart_leverage_clamp_enabled", True)
        )
        self.coldstart_max_leverage = float(
            cfg.get("coldstart_max_leverage", 3.0)
        )
        self.coldstart_calibration_min_samples = int(
            cfg.get("coldstart_calibration_min_samples", 30)
        )
        self.max_signals_per_source_per_day = int(
            cfg.get("max_signals_per_source_per_day", 0)
        )
        self.agent_scorer = cfg.get("agent_scorer")
        # How many trades of a source, side and market phase have finished, for the cold-start clamp. Optional.
        self.calibration = cfg.get("calibration")
        self.event_scanner = cfg.get("event_scanner")
        self.event_risk_enabled = bool(cfg.get("event_risk_enabled", True))
        # A paused source may try one small paper trade after this many hours without a trade (see _on_trial).
        # 0 = never.
        try:
            import config as _cfg_mod
            _rsb_default = float(
                getattr(_cfg_mod, "FIREWALL_RECENT_SIDE_BLOCK_MAX_HOURS", 24.0)
            )
        except Exception:
            _rsb_default = 24.0
        self.recent_side_block_max_hours = float(
            cfg.get("recent_side_block_max_hours", _rsb_default)
        )
        self.market_side_guard_enabled = bool(
            cfg.get("market_side_guard_enabled", True)
        )
        self.market_side_guard_min_confidence = float(
            cfg.get("market_side_guard_min_confidence", 0.60)
        )
        self._detect_phase = cfg.get("coin_phase")  # asked for the market phase of a coin that regime_data lacks
        self.market_read_uses_options_flow = bool(
            cfg.get("market_read_uses_options_flow", True)
        )
        self.options_flow_read_min_conviction = float(
            cfg.get("options_flow_read_min_conviction", 0.70)
        )
        # Only enforce strategy-level regime pauses when the regime call itself
        # is confident enough. A 49%-confidence "ranging" call shouldn't pause
        # momentum strategies — that's how the bot ends up rejecting 5/5
        # candidates and just paying infra to do nothing.
        self.regime_pause_min_confidence = float(
            cfg.get("regime_pause_min_confidence", 0.55)
        )
        self.canary_mode = bool(cfg.get("canary_mode", False))
        self.canary_max_positions = max(1, int(cfg.get("canary_max_positions", 2)))
        self.cooldown_seconds = int(cfg.get("cooldown_seconds", 180))
        self.same_side_cooldown_seconds = int(
            cfg.get("same_side_cooldown_seconds", 900)
        )
        self.max_same_side_positions_per_coin = max(
            1, int(cfg.get("max_same_side_positions_per_coin", 2))
        )
        self.block_losing_averaging = bool(cfg.get("block_losing_averaging", True))
        self.averaging_max_loss_roe_pct = float(
            cfg.get("averaging_max_loss_roe_pct", 0.015)
        )
        self.entry_location_filter_enabled = bool(
            cfg.get("entry_location_filter_enabled", True)
        )
        self.entry_max_price_extension_pct = float(
            cfg.get("entry_max_price_extension_pct", 0.035)
        )
        self.daily_loss_limit_pct = cfg.get("daily_loss_limit_pct", 0.03)
        if self.canary_mode:
            self.max_positions = min(self.max_positions, self.canary_max_positions)

        # Portfolio-level aggregate exposure limit
        # A hard cap on total notional exposure across ALL positions
        # Exposure cap: 8% position × 5x leverage = 40% notional per trade.
        # Two concurrent trades = 80%.  60% cap allows 1–2 leveraged positions.
        # Raised from 0.80 → 1.50: for paper trading, the 80% cap combined
        # with 5x leverage means only ~2 positions can co-exist. 1.50 allows
        # up to ~4-5 concurrent leveraged paper positions for better strategy
        # evaluation.  Reduce to 0.60-0.80 for live trading.
        #
        # AUDIT M1 — This cap is measured in *leveraged notional* because
        # _estimate_signal_notional() returns ``size × price × leverage``.
        # Conceptually this is "market exposure × leverage": a $200 margin
        # trade at 5x counts as $1000 against this cap.  The cap therefore
        # intentionally tightens with leverage — it's a circuit breaker on
        # both face value AND embedded leverage risk, not a pure
        # capital-at-risk limit.  For the capital-at-risk view we expose
        # ``max_aggregate_margin_pct`` separately below, so a trade must pass
        # BOTH caps to be approved.
        self.max_aggregate_exposure_pct = cfg.get("max_aggregate_exposure", 1.50)

        # AUDIT M1 — Aggregate margin cap (capital actually locked up).
        # This is the cleaner "how much of my balance is reserved as margin
        # across all open positions" view, independent of leverage math.
        # A single 5x-leveraged $200 margin trade counts as $200 here (not
        # $1000).  Default 0.60 = "never lock more than 60% of equity as
        # margin across all positions" — safer reading than the leveraged
        # exposure cap when leverage is high.  Set to 0 (or negative) to
        # disable this cap; both caps default to ON.
        self.max_aggregate_margin_pct = float(
            cfg.get("max_aggregate_margin_pct", 0.60)
        )

        # AUDIT M1 — absolute dollar floor for the leveraged-notional cap.
        # The percentage cap above scales with balance, which deadlocks a
        # very small live wallet (150% of a $102 account == $153 of
        # leveraged notional; one mirrored position blows it and every
        # subsequent live entry is hard-rejected).  When
        # ``balance * max_aggregate_exposure_pct`` is below this floor the
        # floor is used instead.  This does NOT loosen real risk: the
        # leverage-agnostic ``max_aggregate_margin_pct`` cap remains the
        # true capital-at-risk control and binds first on a small account.
        # Defaults to 0.0 here (disabled) so unit tests that build the
        # firewall directly keep their exact legacy behavior; production
        # wires the real floor via subsystem_registry / config.
        self.aggregate_exposure_floor_usd = max(
            0.0, float(cfg.get("aggregate_exposure_floor_usd", 0.0) or 0.0)
        )

        # Predictive regime forecaster for dynamic de-risking
        self.enable_predictive_derisk = cfg.get("enable_predictive_derisk", True)
        self.crash_confidence_threshold = cfg.get("crash_confidence_threshold", 0.4)
        self.crash_size_multiplier = cfg.get("crash_size_multiplier", 0.20)    # 80% reduction
        self.crash_exposure_cap = cfg.get("crash_exposure_cap", 0.25)          # 25% vs normal 60%
        self._normal_exposure_cap = self.max_aggregate_exposure_pct            # Save default for reset

        # Funding rate risk: block new longs when funding is deeply negative
        # (means longs pay shorts → holding longs is expensive)
        self.funding_risk_enabled = cfg.get("funding_risk_enabled", True)
        self.funding_negative_threshold = cfg.get("funding_negative_threshold", -0.001)  # -0.1%/8h
        self.funding_positive_threshold = cfg.get("funding_positive_threshold", 0.003)   # +0.3%/8h
        self._funding_cache: Dict[str, float] = {}
        self._funding_cache_ts: float = 0.0
        self._funding_cache_ttl = 120  # 2 minutes

        self._forecaster = cfg.get("forecaster", None)
        if self._forecaster is None and self.enable_predictive_derisk and HAS_FORECASTER:
            try:
                self._forecaster = PredictiveRegimeForecaster()
                logger.info("DecisionFirewall: predictive de-risking ENABLED")
            except Exception as e:
                logger.debug(f"Could not init forecaster: {e}")
        elif self._forecaster is not None:
            logger.info("DecisionFirewall: using externally-provided forecaster")

        # State tracking (protected by _lock for thread safety)
        self._lock = threading.RLock()
        self._recent_trades: Dict[str, float] = {}  # coin -> last trade timestamp
        self._recent_side_trades: Dict[Tuple[str, str], float] = {}
        self._daily_losses: float = 0.0
        self._daily_reset_date: str = ""
        self._source_signal_counts: Dict[str, int] = defaultdict(int)

        # Stats
        self.stats = {
            "total_signals": 0,
            "passed": 0,
            "rejected_schema": 0,
            "rejected_confidence": 0,
            "rejected_risk": 0,
            "rejected_regime": 0,
            "rejected_conflict": 0,
            "rejected_cooldown": 0,
            "rejected_pyramiding": 0,
            "rejected_source_cap": 0,
            "rejected_source_policy": 0,
            "rejected_drawdown": 0,
            "rejected_exposure": 0,
            "rejected_funding": 0,
            "rejected_event_risk": 0,
            "rejected_side_policy": 0,
            "rejected_entry_location": 0,
            "rejected_unknown_source": 0,
            "rejected_data_readiness": 0,
            "rejected_costs": 0,
            "rejected_coin_side_blocklist": 0,
            # LOW-FIX LOW-1: count audit-log write failures so ops can detect
            # when the audit trail is silently broken (DB full, locked, etc.)
            "audit_log_failures": 0,
        }

        logger.info(
            "DecisionFirewall initialized: max_risk=%s/trade, max_positions=%d, "
            "min_confidence=%s, canary_mode=%s",
            f"{self.max_risk_per_trade:.0%}",
            self.max_positions,
            f"{self.min_confidence:.0%}",
            self.canary_mode,
        )

    @staticmethod
    def _source_key(signal: TradeSignal) -> str:
        source = getattr(signal, "source", None)
        if hasattr(source, "value"):
            source = source.value
        key = str(source or "unknown").strip().lower()
        key = key or "unknown"

        trader_address = str(getattr(signal, "trader_address", "") or "").strip().lower()
        if key == "copy_trade":
            if trader_address:
                return f"{key}:{trader_address}"
            return key

        strategy_type = str(getattr(signal, "strategy_type", "") or "").strip().lower()
        if strategy_type:
            return f"{key}:{strategy_type}"
        return key

    _UNKNOWN_SOURCE_KEYS = frozenset({
        "unknown",
        "strategy:unknown",
        "strategy:untagged",
        "strategy:",
    })

    @classmethod
    def _is_unknown_source_key(cls, source_key: str) -> bool:
        """Return True if the source_key signals an upstream tagging gap.

        A bare ``copy_trade`` (no trader address) is also untagged for
        calibration purposes — every copy trade should resolve to
        ``copy_trade:0x...`` once the source is known. Catch that here so
        an unconfigured copy hook doesn't pollute the calibration table.
        """
        key = str(source_key or "").strip().lower()
        if not key:
            return True
        if key in cls._UNKNOWN_SOURCE_KEYS:
            return True
        if key == "copy_trade":  # no trader_address resolved
            return True
        return False

    def _effective_source_cap(self, policy: Dict) -> int:
        """Combine static per-source/day caps with allocator-driven caps."""
        configured_cap = int(self.max_signals_per_source_per_day or 0)
        policy_cap = int(policy.get("max_signals_per_day", 0) or 0)
        if configured_cap > 0 and policy_cap > 0:
            return min(configured_cap, policy_cap)
        return configured_cap or policy_cap

    def set_event_scanner(self, event_scanner) -> None:
        self.event_scanner = event_scanner

    def apply_runtime_overrides(self, overrides: Dict) -> None:
        """Apply hot-reloadable config values without recreating the firewall."""
        if not overrides:
            return
        with self._lock:
            self.min_confidence = float(
                overrides.get("FIREWALL_MIN_CONFIDENCE", self.min_confidence)
            )
            self.max_signals_per_source_per_day = int(
                overrides.get(
                    "FIREWALL_MAX_SIGNALS_PER_SOURCE_PER_DAY",
                    self.max_signals_per_source_per_day,
                )
                or 0
            )
            self.event_risk_enabled = bool(
                overrides.get("EVENT_RISK_ENABLED", self.event_risk_enabled)
            )
            self.block_unknown_sources = bool(
                overrides.get(
                    "FIREWALL_BLOCK_UNKNOWN_SOURCES", self.block_unknown_sources
                )
            )
            self.coldstart_leverage_clamp_enabled = bool(
                overrides.get(
                    "COLDSTART_LEVERAGE_CLAMP_ENABLED",
                    self.coldstart_leverage_clamp_enabled,
                )
            )
            self.coldstart_max_leverage = float(
                overrides.get(
                    "COLDSTART_MAX_LEVERAGE", self.coldstart_max_leverage
                )
            )
            self.coldstart_calibration_min_samples = int(
                overrides.get(
                    "COLDSTART_CALIBRATION_MIN_SAMPLES",
                    self.coldstart_calibration_min_samples,
                )
            )
            self.market_side_guard_enabled = bool(
                overrides.get(
                    "FIREWALL_MARKET_SIDE_GUARD_ENABLED",
                    self.market_side_guard_enabled,
                )
            )
            self.market_side_guard_min_confidence = float(
                overrides.get(
                    "FIREWALL_MARKET_SIDE_GUARD_MIN_CONFIDENCE",
                    self.market_side_guard_min_confidence,
                )
            )
            self.market_read_uses_options_flow = bool(
                overrides.get(
                    "FIREWALL_MARKET_READ_USES_OPTIONS_FLOW",
                    self.market_read_uses_options_flow,
                )
            )
            self.options_flow_read_min_conviction = float(
                overrides.get(
                    "FIREWALL_OPTIONS_FLOW_READ_MIN_CONVICTION",
                    self.options_flow_read_min_conviction,
                )
            )
            self.cooldown_seconds = int(
                overrides.get("FIREWALL_COIN_COOLDOWN_SECONDS", self.cooldown_seconds)
            )
            self.same_side_cooldown_seconds = int(
                overrides.get(
                    "FIREWALL_SAME_SIDE_COOLDOWN_SECONDS",
                    self.same_side_cooldown_seconds,
                )
            )
            self.max_same_side_positions_per_coin = max(
                1,
                int(
                    overrides.get(
                        "FIREWALL_MAX_SAME_SIDE_POSITIONS_PER_COIN",
                        self.max_same_side_positions_per_coin,
                    )
                ),
            )
            self.block_losing_averaging = bool(
                overrides.get(
                    "FIREWALL_BLOCK_LOSING_AVERAGING",
                    self.block_losing_averaging,
                )
            )
            self.averaging_max_loss_roe_pct = float(
                overrides.get(
                    "FIREWALL_AVERAGING_MAX_LOSS_ROE_PCT",
                    self.averaging_max_loss_roe_pct,
                )
            )
            self.entry_location_filter_enabled = bool(
                overrides.get(
                    "FIREWALL_ENTRY_LOCATION_FILTER_ENABLED",
                    self.entry_location_filter_enabled,
                )
            )
            self.entry_max_price_extension_pct = float(
                overrides.get(
                    "FIREWALL_ENTRY_MAX_PRICE_EXTENSION_PCT",
                    self.entry_max_price_extension_pct,
                )
            )

        logger.info(
            "DecisionFirewall runtime overrides applied: min_confidence=%s, source_cap=%s, "
            "event_risk=%s, coin_cooldown=%ss, "
            "same_side_cooldown=%ss, block_losing_averaging=%s, entry_location_filter=%s, "
            "market_side_guard=%s",
            f"{self.min_confidence:.0%}",
            self.max_signals_per_source_per_day,
            self.event_risk_enabled,
            self.cooldown_seconds,
            self.same_side_cooldown_seconds,
            self.block_losing_averaging,
            self.entry_location_filter_enabled,
            self.market_side_guard_enabled,
        )

    def _on_trial(self, signal: TradeSignal, source_key: str) -> bool:
        """Let one paper trade of a paused source pass, once the source has rested.

        A paused source closes no more trades, so it would be judged on the same losses for ever.  The rest is read
        from the stored trades: neither a restart nor a dry run uses it up, and an open trial stops the next one.
        """
        hours = float(self.recent_side_block_max_hours or 0.0)
        try:
            if not may_try_again(db, hours=hours, source=source_key):
                return False
        except Exception as exc:
            logger.warning("Could not look up earlier trades for a trial: %s", exc)
            return False
        if isinstance(getattr(signal, "context", None), dict):
            signal.context["trial"] = f"{source_key} is paused"
        logger.info("Trial of %s %s at a reduced size after %.0f h without such a trade",
                    source_key, signal.coin, hours)
        return True

    def _current_market_side_alignment(
        self,
        signal: TradeSignal,
        side: str,
        regime_data: Optional[Dict] = None,
    ) -> Dict:
        """Which way the coin itself trends now, and whether that agrees with this side.

        Only the coin's own trend counts.  Refusing shorts in every coin while Bitcoin, or most coins, trended up
        refused entries that did no worse than the others (docs/entry-rules.md).
        """
        phase, sure = coin_phase(signal.coin, regime_data, self._detect_phase)
        read = {"aligned": False, "direction": phase_side(phase), "source": f"coin:{signal.coin}", "regime": phase,
                "confidence": sure, "reason": f"{signal.coin} is {phase or 'unknown'} ({sure:.0%} sure)"}
        if read["direction"] == side and sure >= self.market_side_guard_min_confidence:
            return {**read, "aligned": True}

        # What options traders pay is independent evidence, so a clear lean may satisfy this check for its own signal.
        source = getattr(signal, "source", None)
        if (self.market_read_uses_options_flow
                and str(getattr(source, "value", source) or "").strip().lower() == "options_flow"
                and signal.confidence >= self.options_flow_read_min_conviction):
            return {**read, "aligned": True, "direction": side, "source": "options_flow", "confidence": signal.confidence,
                    "reason": f"options traders clearly lean {side} ({signal.confidence:.0%})"}
        return read

    def _below_average(self, signal: TradeSignal) -> float:
        """How far the price is below the average of the last 20 hours: 0.05 is 5% below.  0 when that is not known."""
        average = self._float_or_none((self._signal_context(signal).get("features") or {}).get("average_price"))
        price = self._signal_reference_price(signal)
        return max(0.0, 1 - price / average) if average and price else 0.0

    def _after_steep_fall(self, signal: TradeSignal) -> bool:
        """Far enough below its average that the price rather recovers: no shorts, and longs even against the trend."""
        return self._below_average(signal) > self.entry_max_price_extension_pct

    def _apply_market_side_guard(
        self,
        signal: TradeSignal,
        regime_data: Optional[Dict] = None,
    ) -> Tuple[bool, str]:
        """Refuse entries against a clear trend of the coin itself, except longs after a steep fall."""
        if not self.market_side_guard_enabled:
            return True, ""

        side = str(getattr(signal.side, "value", signal.side) or "").strip().lower()
        alignment = self._current_market_side_alignment(signal, side, regime_data=regime_data)
        if isinstance(getattr(signal, "context", None), dict):
            signal.context["market_side_alignment"] = dict(alignment)

        opposite = {"long": "short", "short": "long"}.get(side)
        if (alignment["aligned"] or not opposite or alignment["direction"] != opposite
                or alignment["confidence"] < self.market_side_guard_min_confidence
                or (side == "long" and self._after_steep_fall(signal))):
            return True, ""
        return False, f"Current market read blocks {side}: {alignment['reason']}"

    @staticmethod
    def _float_or_none(value: object) -> Optional[float]:
        try:
            if value is None:
                return None
            out = float(value)
            return out if out == out else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _signal_context(signal: TradeSignal) -> Dict:
        ctx = getattr(signal, "context", None)
        return dict(ctx) if isinstance(ctx, dict) else {}

    def _signal_reference_price(self, signal: TradeSignal) -> Optional[float]:
        ctx = self._signal_context(signal)
        features = ctx.get("features", {})
        if not isinstance(features, dict):
            features = {}
        for key in (
            "entry_price",
            "price",
            "current_price",
            "mid_price",
            "mark_price",
            "last_price",
        ):
            value = self._float_or_none(getattr(signal, key, None))
            if value and value > 0:
                return value
            value = self._float_or_none(ctx.get(key))
            if value and value > 0:
                return value
            value = self._float_or_none(features.get(key))
            if value and value > 0:
                return value
        return None

    def _same_side_position_loss_roe(
        self,
        pos: Dict,
        side_value: str,
        current_price: Optional[float],
        signal_leverage: float,
    ) -> Optional[float]:
        if not current_price or current_price <= 0:
            return None
        entry = (
            self._float_or_none(pos.get("entry_price"))
            or self._float_or_none(pos.get("entryPx"))
            or self._float_or_none(pos.get("avg_entry_price"))
            or self._float_or_none(pos.get("average_entry_price"))
        )
        if not entry or entry <= 0:
            return None
        leverage = (
            self._float_or_none(pos.get("leverage"))
            or self._float_or_none(pos.get("lev"))
            or self._float_or_none(signal_leverage)
            or 1.0
        )
        if side_value == "long":
            return max(0.0, (entry - current_price) / entry * leverage)
        if side_value == "short":
            return max(0.0, (current_price - entry) / entry * leverage)
        return None

    def _apply_losing_averaging_guard(
        self,
        signal: TradeSignal,
        same_side_positions: List[Dict],
        side_value: str,
    ) -> Tuple[bool, str]:
        if not self.block_losing_averaging or not same_side_positions:
            return True, ""
        ctx = self._signal_context(signal)
        if any(
            bool(ctx.get(flag))
            for flag in (
                "scale_in_allowed",
                "averaging_allowed",
                "new_information",
                "thesis_improved",
            )
        ):
            return True, ""

        current_price = self._signal_reference_price(signal)
        losses = [
            loss
            for loss in (
                self._same_side_position_loss_roe(
                    pos,
                    side_value,
                    current_price,
                    float(getattr(signal, "leverage", 1.0) or 1.0),
                )
                for pos in same_side_positions
            )
            if loss is not None
        ]
        if not losses:
            return True, ""
        max_loss = max(losses)
        if max_loss >= self.averaging_max_loss_roe_pct:
            return (
                False,
                f"Losing average-down blocked: existing {signal.coin} {side_value} "
                f"is down {max_loss:.2%} ROE without new-information override "
                f"(limit {self.averaging_max_loss_roe_pct:.2%})",
            )
        return True, ""

    def _apply_entry_location_filter(self, signal: TradeSignal) -> Tuple[bool, str]:
        """No short far below the average of the last 20 hours: after such a fall prices rather recover.

        Longs far above that average did better than other longs, so nothing stops them (docs/entry-rules.md).
        """
        side = signal.side.value if hasattr(signal.side, "value") else str(signal.side)
        if not self.entry_location_filter_enabled or side.strip().lower() != "short":
            return True, ""
        if not self._after_steep_fall(signal):
            return True, ""
        return False, f"Entry too extended for short: {self._below_average(signal):.1%} below the 20-hour average"

    def _apply_event_risk(self, signal: TradeSignal, dry_run: bool = False) -> Tuple[bool, str]:
        if not self.event_risk_enabled or not self.event_scanner:
            return True, ""

        risk = self.event_scanner.get_risk_state()
        reasons = "; ".join(risk["reasons"])
        if risk["block_new_entries"]:
            return False, f"Event risk: {reasons}"

        size_mult = risk["size_multiplier"]
        if size_mult < 1.0:
            signal.position_pct *= size_mult
            if signal.size > 0:
                signal.size *= size_mult
            logger.warning("Event risk: %s gets %.0f%% of its size (%s)", signal.coin, size_mult * 100, reasons)
        return True, ""

    def _clamp_new_leverage(self, signal: TradeSignal, source_key: str, regime_data: Optional[Dict]) -> None:
        """No high leverage before enough trades of this source, side and market phase have finished."""
        if not self.coldstart_leverage_clamp_enabled or signal.leverage <= self.coldstart_max_leverage:
            return
        phase = bucket_regime(str((regime_data or {}).get("overall_regime") or signal.regime or ""))
        side = getattr(signal.side, "value", signal.side)
        finished = self.calibration.get_sample_size(compose_calibration_key(source_key, side, phase)) if self.calibration else 0
        if finished >= self.coldstart_calibration_min_samples:
            return
        signal.context["coldstart_leverage_clamped"] = {
            "from": signal.leverage, "to": self.coldstart_max_leverage,
            "bucket_n": finished, "min_samples": self.coldstart_calibration_min_samples,
        }
        logger.info("Leverage of %s %s [%s|%s] %.1fx -> %.1fx: %.0f of %d trades finished", signal.coin, side, source_key,
                    phase, signal.leverage, self.coldstart_max_leverage, finished, self.coldstart_calibration_min_samples)
        signal.leverage = self.coldstart_max_leverage

    def _apply_source_policy(self, signal: TradeSignal, source_key: str) -> Tuple[bool, str, Dict]:
        """What the finished trades of the source allow: full size, a smaller one, or a pause."""
        if not self.agent_scorer:
            return True, "", {
                "source_key": source_key,
                "status": "unknown",
                "max_signals_per_day": int(self.max_signals_per_source_per_day or 0),
            }

        try:
            policy = self.agent_scorer.get_source_policy(source_key)
        except Exception as exc:
            logger.debug("Source policy lookup failed for %s: %s", source_key, exc)
            return False, f"Source policy unavailable for {source_key}", {
                "source_key": source_key,
                "status": "policy_error",
                "max_signals_per_day": int(self.max_signals_per_source_per_day or 0),
            }

        if not isinstance(policy, dict):
            return False, f"Invalid source policy for {source_key}", {"status": "policy_error"}
        status = str(policy.get("status", "unknown") or "unknown")
        if policy.get("blocked") and not self._on_trial(signal, source_key):
            return False, (f"Source allocator paused {source_key}: its last {int(policy.get('completed_trades') or 0)} "
                           f"trades returned {float(policy.get('avg_return') or 0):+.2%} each on average"), policy

        try:
            size_mult = float(policy.get("size_multiplier", 1.0))
            if not math.isfinite(size_mult) or not 0 < size_mult <= 1:
                raise ValueError("invalid source policy bounds")
        except (ValueError, TypeError):
            return False, f"Invalid or zero allocation for {source_key}", policy

        if size_mult < 1.0:
            signal.position_pct *= size_mult
            if signal.size > 0:
                signal.size *= size_mult
            logger.info("Source allocator: %s gets %.0f%% of its size (%s)", source_key, size_mult * 100, status)

        return True, "", policy

    @staticmethod
    def _resolve_signal_size_units(signal: TradeSignal, balance: Optional[float]) -> float:
        """Resolve a signal's unit size from balance/position_pct when possible."""
        current_size = float(getattr(signal, "size", 0.0) or 0.0)
        if current_size > 0:
            return current_size

        entry_price = float(getattr(signal, "entry_price", 0.0) or 0.0)
        position_pct = float(getattr(signal, "position_pct", 0.0) or 0.0)
        if balance and balance > 0 and position_pct > 0 and entry_price > 0:
            resolved_size = (balance * position_pct) / entry_price
            if resolved_size > 0:
                signal.size = resolved_size
                return resolved_size
        return 0.0

    @classmethod
    def _estimate_signal_notional(cls, signal: TradeSignal, balance: Optional[float]) -> float:
        """
        Estimate a signal's *leveraged* notional exposure even before size is resolved.

        AUDIT M1 — Despite the name, this returns ``size × price × leverage``
        rather than pure notional (``size × price``).  The firewall's
        ``max_aggregate_exposure_pct`` cap has historically been measured
        against this leveraged-notional metric (it's effectively "market
        exposure × leverage"), and changing the metric here would silently
        loosen that cap.  For capital-at-risk (pure margin) math use
        :meth:`_estimate_signal_margin`.
        """
        size = cls._resolve_signal_size_units(signal, balance)
        entry_price = float(getattr(signal, "entry_price", 0.0) or 0.0)
        leverage = max(float(getattr(signal, "leverage", 1.0) or 1.0), 1.0)
        if size > 0 and entry_price > 0:
            return abs(size * entry_price * leverage)

        position_pct = float(getattr(signal, "position_pct", 0.0) or 0.0)
        if balance and balance > 0 and position_pct > 0:
            return abs(balance * position_pct * leverage)
        return 0.0

    @classmethod
    def _estimate_signal_margin(cls, signal: TradeSignal, balance: Optional[float]) -> float:
        """
        Estimate a signal's *margin requirement* — the capital actually locked
        up by the position (``notional / leverage``).

        AUDIT M1 — added as a leverage-agnostic companion to
        :meth:`_estimate_signal_notional`.  The margin cap check uses this so
        a 5x-leveraged trade with $200 margin counts as $200 against the
        margin budget (not $1000 the way leveraged-notional would count it).
        """
        size = cls._resolve_signal_size_units(signal, balance)
        entry_price = float(getattr(signal, "entry_price", 0.0) or 0.0)
        leverage = max(float(getattr(signal, "leverage", 1.0) or 1.0), 1.0)
        if size > 0 and entry_price > 0:
            return abs(size * entry_price) / leverage

        # Fallback: position_pct is the fraction of balance earmarked as
        # margin for the trade, so ``balance × position_pct`` is margin.
        position_pct = float(getattr(signal, "position_pct", 0.0) or 0.0)
        if balance and balance > 0 and position_pct > 0:
            return abs(balance * position_pct)
        return 0.0

    @staticmethod
    def _position_margin(pos: Dict) -> float:
        """Extract/estimate margin for an open position for margin-cap aggregation."""
        try:
            projected_margin = float(pos.get("projected_margin", 0) or 0)
        except (TypeError, ValueError):
            projected_margin = 0.0
        if projected_margin > 0:
            return projected_margin

        try:
            size = float(pos.get("size", 0) or 0)
            price = float(pos.get("entry_price", pos.get("entryPx", 0)) or 0)
            leverage = float(pos.get("leverage", 1) or 1) or 1.0
        except (TypeError, ValueError):
            return 0.0
        if size <= 0 or price <= 0:
            return 0.0
        return abs(size * price) / max(leverage, 1.0)

    @staticmethod
    def _journal_record(signal: TradeSignal, **kwargs) -> None:
        """Best-effort decision journaling; never blocks validation."""
        try:
            from src.data import decision_journal

            decision_journal.record_decision_snapshot(signal, **kwargs)
        except Exception:
            logger.debug("Decision journal record failed", exc_info=True)

    @staticmethod
    def _journal_update(signal: TradeSignal, **kwargs) -> None:
        """Best-effort decision status update; never blocks validation."""
        try:
            from src.data import decision_journal

            decision_id = decision_journal.resolve_decision_id(signal)
            if decision_id:
                decision_journal.update_decision_status(decision_id, **kwargs)
        except Exception:
            logger.debug("Decision journal update failed", exc_info=True)

    def validate(self, signal: TradeSignal, regime_data: Optional[Dict] = None,
                 open_positions: Optional[List[Dict]] = None,
                 ignore_position_limit: bool = False,
                 dry_run: bool = False,
                 account_balance: Optional[float] = None,
                 require_live_balance: bool = False) -> Tuple[bool, str]:
        """
        Validate a single trade signal through all checks.
        Thread-safe: acquires _lock to prevent concurrent state corruption.

        Returns: (passed: bool, reason: str)
          - passed=True: signal is approved for execution
          - passed=False: signal is rejected with explanation
        """
        with self._lock:
            return self._validate_locked(
                signal,
                regime_data,
                open_positions,
                ignore_position_limit=ignore_position_limit,
                dry_run=dry_run,
                account_balance=account_balance,
                require_live_balance=require_live_balance,
            )

    def _release(self, signal: TradeSignal) -> None:
        with self._lock:
            held = signal.__dict__.pop("_approval", None)
            if held is None:
                return
            coin, side, at, coin_before, side_before, source_key = held
            if self._recent_trades.get(coin) == at:
                self._recent_trades[coin] = coin_before
            if self._recent_side_trades.get((coin, side)) == at:
                self._recent_side_trades[(coin, side)] = side_before
            if source_key and self._source_signal_counts.get(source_key, 0) > 0:
                self._source_signal_counts[source_key] -= 1

    def _validate_locked(self, signal: TradeSignal, regime_data: Optional[Dict] = None,
                         open_positions: Optional[List[Dict]] = None,
                         ignore_position_limit: bool = False,
                         dry_run: bool = False,
                         account_balance: Optional[float] = None,
                         require_live_balance: bool = False) -> Tuple[bool, str]:
        """Inner validate — must be called with _lock held."""
        # Activate the signal's trace ID so every downstream log line
        # (execution, fill verification, SL/TP placement) includes it.
        if hasattr(signal, "activate_trace"):
            signal.activate_trace()
        if isinstance(getattr(signal, "context", None), dict):
            signal.context.pop("trial", None)  # left by an earlier check of this signal; this one decides anew

        if not dry_run:
            self._journal_record(
                signal,
                regime_data=regime_data,
                account_balance=account_balance,
                final_status="firewall_validation",
                firewall_decision="pending",
                metadata={
                    "dry_run": dry_run,
                    "ignore_position_limit": ignore_position_limit,
                },
            )

        if not dry_run:
            self.stats["total_signals"] += 1

        def _reject(reason_key, reason_msg):
            """Helper to reject + audit log in one step."""
            if not dry_run:
                self._journal_update(
                    signal,
                    final_status="rejected",
                    firewall_decision="rejected",
                    rejection_reason=reason_msg,
                    metadata={
                        "reason_key": reason_key,
                        "dry_run": dry_run,
                        "market_side_alignment": (
                            dict(signal.context.get("market_side_alignment", {}))
                            if isinstance(getattr(signal, "context", None), dict)
                            else {}
                        ),
                    },
                )
            if not dry_run:
                self.stats[reason_key] += 1
                try:
                    db.audit_log(
                        action="signal_rejected",
                        coin=signal.coin,
                        side=signal.side.value if hasattr(signal.side, 'value') else str(signal.side),
                        source=getattr(signal, "source", None) or "unknown",
                        details={
                            "reason": reason_msg,
                            "confidence": getattr(signal, "confidence", 0),
                            "trace_id": signal.signal_id,
                        },
                    )
                except Exception:
                    self.stats["audit_log_failures"] += 1

            return False, reason_msg

        # 1. Schema validation
        if not signal.validate():
            return _reject("rejected_schema", f"Invalid signal schema: {signal.coin} {signal.side.value}")

        # 1a. Coins the owner does not want on one side (PER_COIN_SIDE_BLOCKLIST, empty by default).
        try:
            import config as _bl_cfg
            raw_blocklist = str(
                getattr(_bl_cfg, "PER_COIN_SIDE_BLOCKLIST", "") or ""
            ).strip()
            if raw_blocklist:
                blocklist = {
                    tuple(part.strip().split(":", 1))
                    for part in raw_blocklist.split(",")
                    if ":" in part
                }
                blocklist_norm = {
                    (c.strip().upper(), s.strip().lower())
                    for c, s in blocklist
                    if c and s
                }
                coin_norm = str(getattr(signal, "coin", "") or "").upper()
                side_norm = str(
                    signal.side.value if hasattr(signal.side, "value")
                    else signal.side
                ).lower()
                if (coin_norm, side_norm) in blocklist_norm:
                    return _reject(
                        "rejected_coin_side_blocklist",
                        f"{coin_norm} {side_norm} is on the per-coin-side "
                        f"blocklist (PER_COIN_SIDE_BLOCKLIST)",
                    )
        except Exception as exc:
            logger.debug("Per-coin-side blocklist check failed: %s", exc)

        # 1b. Data-readiness gate -- prop-firm rule: no trade if inputs
        # are incomplete. Reject upfront so we don't evaluate downstream
        # gates on half-data.
        try:
            from src.signals.data_readiness import is_signal_data_ready
            ready, ready_reason = is_signal_data_ready(signal)
            if not ready:
                return _reject("rejected_data_readiness", ready_reason)
        except Exception as exc:
            logger.debug("Data-readiness check failed (fail-open): %s", exc)

        predictive_regime = None
        if self._forecaster and self.enable_predictive_derisk:
            try:
                predictive_regime = self._forecaster.predict_regime(signal.coin)
            except Exception as e:
                logger.debug(f"Forecaster check failed: {e}")

        event_risk_ok, event_risk_reason = self._apply_event_risk(signal, dry_run=dry_run)
        if not event_risk_ok:
            return _reject("rejected_event_risk", event_risk_reason)

        market_ok, market_reason = self._apply_market_side_guard(signal, regime_data=regime_data)
        if not market_ok:
            return _reject("rejected_side_policy", market_reason)

        entry_location_ok, entry_location_reason = self._apply_entry_location_filter(signal)
        if not entry_location_ok:
            return _reject("rejected_entry_location", entry_location_reason)

        # 2. Minimum confidence
        if signal.confidence < self.min_confidence:
            return _reject("rejected_confidence",
                          f"Low confidence {signal.confidence:.0%} < {self.min_confidence:.0%}")

        # 2a. Unknown-source gate.
        # Calibration data is dominated by `strategy:unknown` and
        # `strategy:untagged` buckets when upstream signal sources fail to
        # tag their strategy_type/source. Letting those signals through
        # pollutes the calibration table with one fat untagged bucket and
        # gives any future bucket-aware threshold nothing to gate on.
        # Block them at the firewall by default so the upstream pipeline
        # gap becomes visible immediately rather than masked behind
        # bad confidence.
        self._check_daily_reset()
        source_key = self._source_key(signal)
        if self.block_unknown_sources and self._is_unknown_source_key(source_key):
            return _reject(
                "rejected_unknown_source",
                f"Unknown source key {source_key!r} -- upstream pipeline did not "
                "tag strategy_type/source, blocking from execution",
            )

        # 2b. What it costs against what it can win
        try:
            affordable, why, numbers = check_costs(signal)
        except Exception as exc:
            logger.warning("Costs of %s %s not checked: %s", signal.coin, signal.side, exc)
        else:
            if not affordable:
                return _reject("rejected_costs", why)
            signal.context["ev_breakdown"] = numbers
        self._clamp_new_leverage(signal, source_key, regime_data)

        # 2c. Track record of the source, and how many trades a day it may open
        policy_ok, policy_reason, source_policy = self._apply_source_policy(signal, source_key)
        if not policy_ok:
            return _reject("rejected_source_policy", policy_reason)

        effective_source_cap = self._effective_source_cap(source_policy)
        if effective_source_cap > 0:
            used = self._source_signal_counts.get(source_key, 0)
            if used >= effective_source_cap:
                return _reject(
                    "rejected_source_cap",
                    f"Source/day cap hit for {source_key} "
                    f"({used}/{effective_source_cap})",
                )

        # 3. Leverage check
        if signal.leverage > self.max_leverage:
            signal.leverage = self.max_leverage  # Clamp instead of reject
            logger.info(f"Clamped leverage to {self.max_leverage}x for {signal.coin}")

        side_value = (
            signal.side.value if hasattr(signal.side, "value") else str(signal.side)
        ).strip().lower()

        # 4. Position limits
        positions = open_positions if open_positions is not None else db.get_open_paper_trades()
        if not ignore_position_limit and len(positions) >= self.max_positions:
            return _reject("rejected_risk",
                          f"Max positions reached ({len(positions)}/{self.max_positions})")

        # 5. Per-coin limit
        coin_positions = [p for p in positions if str(p.get("coin") or "").strip().upper() == str(signal.coin).strip().upper()]
        if len(coin_positions) >= self.max_per_coin:
            return _reject("rejected_risk",
                          f"Max positions for {signal.coin} ({len(coin_positions)}/{self.max_per_coin})")
        same_side_positions = [
            p for p in coin_positions
            if str(p.get("side", "") or "").strip().lower() == side_value
        ]
        if len(same_side_positions) >= self.max_same_side_positions_per_coin:
            return _reject(
                "rejected_pyramiding",
                f"Pyramiding blocked: {signal.coin} already has "
                f"{len(same_side_positions)} {side_value} positions",
            )
        averaging_ok, averaging_reason = self._apply_losing_averaging_guard(
            signal,
            same_side_positions,
            side_value,
        )
        if not averaging_ok:
            return _reject("rejected_pyramiding", averaging_reason)

        # 5b. Aggregate portfolio exposure — hard cap across ALL positions
        # AUDIT M1 — two independent caps apply:
        #   (1) max_aggregate_exposure_pct against *leveraged notional*
        #       (historical behavior — scales up with leverage so it doubles
        #       as a soft leverage-concentration guard).
        #   (2) max_aggregate_margin_pct against *margin actually locked*
        #       (leverage-agnostic capital-at-risk view).
        # A signal must pass BOTH to be approved.
        balance = account_balance
        if require_live_balance:
            # Live entry path: the exposure/margin caps MUST be measured
            # against the real live wallet, never the ~$10k paper account.
            # Silently falling back to the paper balance would loosen the
            # cap ~100x on real money.  If the live balance is missing or
            # non-positive, fail safe (reject) rather than trade blind.
            if balance is None or balance <= 0:
                return _reject(
                    "rejected_exposure",
                    "Live balance unavailable; refusing to validate a live "
                    "entry against the paper-account fallback",
                )
        elif balance is None:
            account = db.get_paper_account()
            balance = account.get("balance", 10000) if account else None
        if balance:
            total_exposure = 0.0
            total_margin = 0.0
            for pos in positions:
                projected_notional = float(pos.get("projected_notional", 0) or 0)
                if projected_notional > 0:
                    total_exposure += abs(projected_notional)
                else:
                    pos_size = pos.get("size", 0)
                    pos_price = pos.get("entry_price", pos.get("entryPx", 0))
                    pos_leverage = pos.get("leverage", 1)
                    total_exposure += abs(pos_size * pos_price * pos_leverage)

                total_margin += self._position_margin(pos)

            new_notional = self._estimate_signal_notional(signal, balance)
            if new_notional <= 0:
                return _reject(
                    "rejected_exposure",
                    "Signal size unresolved; cannot validate aggregate exposure",
                )
            new_margin = self._estimate_signal_margin(signal, balance)

            projected_exposure = total_exposure + new_notional
            exposure_pct = projected_exposure / balance if balance > 0 else 1.0

            # Percentage cap, lifted to an absolute dollar floor when set so
            # a very small live wallet is not structurally deadlocked (the
            # leverage-agnostic margin cap below is the real capital-at-risk
            # control).  Floor defaults to 0 (disabled) for direct unit
            # tests, so this is mathematically identical to the legacy
            # ``exposure_pct > max_aggregate_exposure_pct`` check there.
            exposure_cap_usd = balance * self.max_aggregate_exposure_pct
            if self.aggregate_exposure_floor_usd > 0:
                exposure_cap_usd = max(
                    exposure_cap_usd, self.aggregate_exposure_floor_usd
                )

            if projected_exposure > exposure_cap_usd:
                return _reject("rejected_exposure",
                              f"Aggregate exposure {exposure_pct:.0%} would exceed "
                              f"{self.max_aggregate_exposure_pct:.0%} limit "
                              f"(${projected_exposure:,.0f}/${balance:,.0f}"
                              f"; cap ${exposure_cap_usd:,.0f})")

            # Separate margin-based cap (AUDIT M1).  Disabled when
            # max_aggregate_margin_pct <= 0 so operators can opt out.
            if self.max_aggregate_margin_pct > 0:
                projected_margin = total_margin + new_margin
                margin_pct = projected_margin / balance if balance > 0 else 1.0
                if margin_pct > self.max_aggregate_margin_pct:
                    return _reject(
                        "rejected_exposure",
                        f"Aggregate margin {margin_pct:.0%} would exceed "
                        f"{self.max_aggregate_margin_pct:.0%} limit "
                        f"(${projected_margin:,.0f}/${balance:,.0f})",
                    )

        # 6. Conflict detection — no opposing positions on same coin
        for pos in coin_positions:
            if str(pos.get("side", "") or "").strip().lower() != side_value:
                return _reject("rejected_conflict",
                              f"Conflict: have {pos.get('side')} {signal.coin}, "
                              f"signal wants {side_value}")

        # 7. Cooldown — prevent revenge trading
        now = clock_provider.unix_now()
        last_trade_ts = self._recent_trades.get(signal.coin, 0)
        if now - last_trade_ts < self.cooldown_seconds:
            return _reject("rejected_cooldown",
                          f"Cooldown: {signal.coin} traded {now - last_trade_ts:.0f}s ago, "
                          f"the wait is {self.cooldown_seconds:.0f}s")
        last_same_side_ts = self._recent_side_trades.get((signal.coin, side_value), 0)
        if now - last_same_side_ts < self.same_side_cooldown_seconds:
            return _reject(
                "rejected_pyramiding",
                f"Pyramiding cooldown: {signal.coin} {side_value} traded {now - last_same_side_ts:.0f}s ago, "
                f"the wait is {self.same_side_cooldown_seconds}s",
            )

        # 8. A strategy rests while the coin's own market phase does not suit it, unless it buys after a steep fall
        kind = (signal.strategy_type or "").strip().lower()
        phase, sure = coin_phase(signal.coin, regime_data, self._detect_phase)
        if (sure >= self.regime_pause_min_confidence and kind in REGIME_STRATEGY_MAP.get(phase, {}).get("pause", ())
                and not (side_value == "long" and self._after_steep_fall(signal))):
            return _reject("rejected_regime", f"Regime pauses {kind}: {signal.coin} is {phase} (conf {sure:.0%})")

        if regime_data:
            guidance = regime_data.get("strategy_guidance", {})
            if regime_data.get("regime_override") == "forecaster_crash" and side_value == "long":
                return _reject(
                    "rejected_regime",
                    f"Forecast crash blocks long entries (detector={regime_data.get('detector_regime', '?')}, "
                    f"forecaster {float(regime_data.get('forecaster_confidence') or 0):.0%} sure)",
                )

            # Apply size modifier from regime
            size_mod = float(guidance.get("size_modifier", 1.0) or 1.0)
            signal.regime_size_modifier = size_mod
            if size_mod != 1.0:
                if getattr(signal, "size", None):
                    signal.size *= size_mod
                if getattr(signal, "position_pct", None):
                    signal.position_pct *= size_mod

        # 9. Daily drawdown circuit breaker
        if not require_live_balance:
            import config as runtime_config
            if runtime_config.PAPER_PORTFOLIO_GUARD_ENABLED:
                from src.trading.equity_risk import paper_status
                equity_risk = paper_status(now=clock_provider.utc_now())
                if equity_risk["blocked"]:
                    return _reject("rejected_drawdown", "Paper equity risk: "+equity_risk["reason"])
        self._check_daily_reset()
        drawdown_balance = account_balance
        if drawdown_balance is None:
            account = db.get_paper_account()
            drawdown_balance = account.get("balance", 10000) if account else None
        if drawdown_balance:
            if self._daily_losses / drawdown_balance > self.daily_loss_limit_pct:
                return _reject("rejected_drawdown",
                              f"Daily loss limit hit ({self._daily_losses / drawdown_balance:.1%} > "
                              f"{self.daily_loss_limit_pct:.0%})")

        # 10. Funding rate risk check
        # Positive funding is paid by longs; negative funding is paid by shorts.
        if self.funding_risk_enabled:
            try:
                funding = self._get_funding_rate(signal.coin)
                side_val = signal.side.value if hasattr(signal.side, 'value') else str(signal.side)
                if not math.isfinite(funding):
                    return _reject("rejected_funding", "Funding rate is not finite")
                if side_val == "long" and funding > self.funding_positive_threshold:
                    return _reject("rejected_funding",
                                  f"Positive funding cost ({funding:.4%}/8h), blocking long")
                elif side_val == "short" and funding < self.funding_negative_threshold:
                    return _reject("rejected_funding",
                                  f"Negative funding cost ({funding:.4%}/8h), blocking short")
            except Exception as e:
                logger.debug(f"Funding rate check failed: {e}")

        # 11. Predictive regime de-risking
        #     If forecaster detects crash with high confidence, dynamically reduce
        #     position size and tighten exposure cap instead of outright blocking.
        #     NOTE: We do NOT mutate self.max_aggregate_exposure_pct here —
        #     that was a thread-safety bug (one thread's crash detection affected
        #     all other threads). Instead, the size reduction is per-signal only.
        if predictive_regime:
            try:
                if (predictive_regime["regime"] == "crash" and
                        predictive_regime["confidence"] > self.crash_confidence_threshold):
                    # De-risk: cut position size dramatically
                    if getattr(signal, "size", None):
                        signal.size *= self.crash_size_multiplier  # 80% reduction
                    if getattr(signal, "position_pct", None):
                        signal.position_pct *= self.crash_size_multiplier
                    logger.warning(
                        f"CRASH REGIME detected for {signal.coin} "
                        f"(conf={predictive_regime['confidence']:.2f}) -- "
                        f"de-risking: size *= {self.crash_size_multiplier}"
                    )
            except Exception as e:
                logger.debug(f"Forecaster check failed: {e}")

        # All checks passed
        if not dry_run:
            self.stats["passed"] += 1
            signal._approval = (signal.coin, side_value, now, last_trade_ts, last_same_side_ts,
                                source_key if effective_source_cap > 0 else None)
            self._recent_trades[signal.coin] = now
            self._recent_side_trades[(signal.coin, side_value)] = now
            if effective_source_cap > 0:
                self._source_signal_counts[source_key] += 1

            # Audit trail: record approval
            try:
                db.audit_log(
                    action="signal_approved",
                    coin=signal.coin,
                    side=signal.side.value,
                    source=getattr(signal, "source", None) or "unknown",
                    details={
                        "confidence": signal.confidence,
                        "leverage": signal.leverage,
                        "strategy_type": signal.strategy_type,
                        "trace_id": signal.signal_id,
                    },
                )
            except Exception:
                pass  # audit logging must never break the trading path

        if not dry_run:
            self._journal_update(
                signal,
                final_status="approved",
                firewall_decision="approved",
                rejection_reason=None,
                metadata={
                    "dry_run": dry_run,
                    "market_side_alignment": (
                        dict(signal.context.get("market_side_alignment", {}))
                        if isinstance(getattr(signal, "context", None), dict)
                        else {}
                    ),
                },
            )

        return True, "approved"

    def record_trade_outcome(self, coin: str, pnl: float):
        """Record a trade outcome for daily drawdown tracking."""
        with self._lock:
            if pnl < 0:
                self._daily_losses += abs(pnl)

    def set_daily_losses(self, loss_amount: float):
        """Set the current day's realized loss snapshot directly."""
        with self._lock:
            self._daily_losses = max(float(loss_amount or 0.0), 0.0)

    def _get_funding_rate(self, coin: str) -> float:
        """
        Fetch current funding rate from Hyperliquid (cached).
        Returns per-8h rate (NOT annualized).
        """
        now = clock_provider.unix_now()
        if now - self._funding_cache_ts < self._funding_cache_ttl and coin in self._funding_cache:
            return self._funding_cache[coin]

        try:
            # BUG-5 FIX: route through the centralized APIManager instead of
            # raw requests.post().  The old code bypassed rate limiting, TTL
            # cache, and the circuit breaker, risking untracked 429 responses.
            from src.core.api_manager import get_manager, Priority
            data = get_manager().post(
                payload={"type": "metaAndAssetCtxs"},
                priority=Priority.NORMAL,
                timeout=5,
            )
            if isinstance(data, list) and len(data) >= 2:
                meta = data[0]
                asset_ctxs = data[1]
                for i, asset in enumerate(meta.get("universe", [])):
                    if i < len(asset_ctxs):
                        name = asset.get("name", "").upper()
                        # Asset contexts report hourly funding; policy thresholds
                        # and this method's contract are eight-hour fractions.
                        rate = float(asset_ctxs[i].get("funding", 0)) * 8
                        if math.isfinite(rate):
                            self._funding_cache[name] = rate
                self._funding_cache_ts = now
        except Exception as e:
            logger.debug(f"Funding rate fetch failed: {e}")

        return self._funding_cache.get(coin.upper(), 0.0)

    def _check_daily_reset(self):
        """Reset daily loss counter at midnight UTC. Must hold _lock."""
        today = clock_provider.utc_now().strftime("%Y-%m-%d")
        if today != self._daily_reset_date:
            self._daily_reset_date = today
            self._daily_losses = 0.0
            self._source_signal_counts.clear()

    def get_stats(self) -> Dict:
        """Return firewall statistics."""
        total = self.stats["total_signals"]
        return {
            **self.stats,
            "pass_rate": self.stats["passed"] / total if total > 0 else 0,
            "daily_losses": round(self._daily_losses, 2),
            "top_rejection_reason": max(
                [(k, v) for k, v in self.stats.items() if k.startswith("rejected_")],
                key=lambda x: x[1], default=("none", 0)
            )[0],
            "canary_mode": self.canary_mode,
            "coin_cooldown_seconds": int(self.cooldown_seconds),
            "same_side_cooldown_seconds": int(self.same_side_cooldown_seconds),
            "max_same_side_positions_per_coin": int(self.max_same_side_positions_per_coin),
            "block_losing_averaging": bool(self.block_losing_averaging),
            "averaging_max_loss_roe_pct": float(self.averaging_max_loss_roe_pct),
            "entry_location_filter_enabled": bool(self.entry_location_filter_enabled),
            "entry_max_price_extension_pct": float(self.entry_max_price_extension_pct),
            "max_signals_per_source_per_day": int(self.max_signals_per_source_per_day),
            "source_signal_counts": dict(self._source_signal_counts),
            "source_policies": self.agent_scorer.get_scorecard() if self.agent_scorer else [],
            "market_side_guard_enabled": bool(self.market_side_guard_enabled),
            "market_side_guard_min_confidence": float(self.market_side_guard_min_confidence),
        }


def release(firewall, signal) -> None:
    """The approved signal did not become a position: it must not hold back the next one of its coin or source."""
    if isinstance(firewall, DecisionFirewall) and isinstance(signal, TradeSignal):
        firewall._release(signal)
