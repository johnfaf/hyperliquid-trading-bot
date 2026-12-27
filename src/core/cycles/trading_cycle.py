"""
Trading Cycle (Tier 2)
======================
Lightweight trading cycle: score strategies, detect regime, trade.
Uses existing DB data from last discovery — no leaderboard scanning.
Runs every ~5 minutes to react to market changes quickly.

Extracted from ``HyperliquidResearchBot._run_trading_cycle``.
"""
import json
import logging
import math

import config
from src.data import database as db
from src.data import decision_journal
from src.data import decision_coverage
from src.data.options_flow import flow_confidence
from src.signals.decision_firewall import DecisionFirewall, release
from src.trading.paper_risk import PaperEntryBlocked
from src.trading.trade_decision_memory import entry_memory
from src.core.live_execution import (
    get_live_trader,
    get_execution_open_positions,
    is_live_trading_active,
    mirror_executed_trades_to_live,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_OPTIONS_FLOW_MIN_CONVICTION_PCT = float(
    getattr(config, "OPTIONS_FLOW_MIN_CONVICTION_PCT", 30.0)
)

def _apply_dynamic_risk_policy(container, trade_signal, regime_data=None):
    engine = getattr(container, "risk_policy_engine", None)
    if not engine:
        return trade_signal
    try:
        return engine.apply(trade_signal, regime_data=regime_data)
    except Exception as exc:
        logger.debug("  Risk policy apply error for %s: %s", getattr(trade_signal, "coin", "?"), exc)
        return trade_signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _live_safety_stop_reason(live_trader) -> str:
    """Return the actual reason live entries are stopped.

    ``LiveTrader.check_daily_loss()`` intentionally acts as a shared safety
    gate for daily loss, external kill switch, persisted kill switch and
    dualwrite health.  Keep the trading-cycle log honest so operators do not
    chase a fake daily-loss incident when the active stop came from another
    guard.
    """
    state = {}
    try:
        if hasattr(live_trader, "get_safety_stop_reason"):
            return str(live_trader.get_safety_stop_reason())
        if hasattr(live_trader, "get_kill_switch_state"):
            state = live_trader.get_kill_switch_state() or {}
        elif hasattr(live_trader, "get_stats"):
            stats = live_trader.get_stats() or {}
            state = {
                "active": bool(stats.get("kill_switch_active", False)),
                "reason": stats.get("kill_switch_reason"),
                "status_reason": stats.get("status_reason"),
            }
    except Exception:
        state = {}

    if state.get("active"):
        reason = str(state.get("reason") or state.get("status_reason") or "active")
        return f"kill_switch_active:{reason}"
    return "daily_loss_limit_exceeded"


def _inject_forecaster_signals(container, regime_data):
    """Feed options flow + polymarket into the predictive forecaster."""
    forecaster = container.predictive_forecaster
    if not forecaster:
        return

    # Options flow
    try:
        convictions = getattr(container.options_scanner, "top_convictions", None)
        if convictions:
            forecaster.update_options_flow(convictions)
            logger.debug("  Forecaster <- %d options convictions", len(convictions))
    except Exception as exc:
        logger.debug("  Forecaster options injection error: %s", exc)

    # Polymarket
    try:
        if container.polymarket:
            pm_sentiment = container.polymarket.get_market_sentiment()
            forecaster.update_polymarket_sentiment(pm_sentiment)
            logger.debug("  Forecaster <- Polymarket sentiment: %s", pm_sentiment.get("sentiment", "?"))
    except Exception as exc:
        logger.debug("  Forecaster polymarket injection error: %s", exc)


_REGIME_MAP_FORECASTER_TO_DETECTOR = {
    "crash": {"trending_down", "volatile"},
    "bullish": {"trending_up"},
    "neutral": {"ranging", "unknown", "low_liquidity"},
}


def _reconcile_regimes(regime_data: dict, container) -> dict:
    """
    Compare regime detector (technical, 6-class) with forecaster (predictive, 3-class).
    Annotates regime_data with agreement metadata and applies conservative crash
    overrides when predictive crash risk is high.
    """
    forecaster = container.predictive_forecaster if container else None
    if not forecaster or not regime_data:
        return regime_data

    try:
        pred = forecaster.predict_regime("BTC")
    except Exception:
        return regime_data

    if not pred or not isinstance(pred, dict):
        return regime_data

    pred_regime = pred.get("regime", "neutral")           # crash / neutral / bullish
    pred_conf = float(pred.get("confidence", 0))
    pred_synthetic = bool(pred.get("synthetic_warm_start", False))
    pred_training_source = pred.get("training_source", "unknown")
    # ★ AUDIT FIX (PR #20 propagation): the forecaster sets
    # ``degraded=True`` when external feature fetchers
    # (funding_rate / volatility_5m / basis_spread) fail.  PR #20
    # also caps ``confidence`` proportionally, but ``_reconcile_regimes``
    # was making the override decision purely off ``pred_conf`` without
    # knowing the prediction was built on a corrupted (zero-padded)
    # feature vector.  A degraded forecaster should not be authoritative
    # enough to override a healthy detector reading -- treat it like the
    # synthetic-warm-start guard: log + skip the override.
    pred_degraded = bool(pred.get("degraded", False))
    pred_missing_features = pred.get("missing_features") or []
    det_regime = regime_data.get("overall_regime", "unknown")  # trending_up / trending_down / ranging / volatile / ...
    det_conf = float(regime_data.get("overall_confidence", 0))

    # Check compatibility
    compatible_detector_classes = _REGIME_MAP_FORECASTER_TO_DETECTOR.get(pred_regime, set())
    agree = det_regime in compatible_detector_classes

    regime_data["forecaster_regime"] = pred_regime
    regime_data["forecaster_confidence"] = pred_conf
    regime_data["detector_regime"] = det_regime
    regime_data["detector_confidence"] = det_conf
    regime_data["regime_agreement"] = agree
    regime_data["forecaster_training_source"] = pred_training_source
    regime_data["forecaster_synthetic_warm_start"] = pred_synthetic
    regime_data["forecaster_degraded"] = pred_degraded
    if pred_missing_features:
        regime_data["forecaster_missing_features"] = list(pred_missing_features)

    if not agree and min(pred_conf, det_conf) >= 0.5:
        # Conservative policy: if forecaster says crash, override to crash-equivalent.
        # Threshold raised from 0.60 -> 0.75: observed in production the
        # XGBoost forecaster would sit at 63–68% "crash" for hours while
        # the detector reported "trending_up", flipping regime to "volatile".
        # A 75% bar requires the forecaster to be meaningfully confident
        # before it can veto the consensus detector read.
        if pred_synthetic and pred_regime == "crash":
            logger.info(
                "  REGIME DISAGREEMENT: detector=%s (%.0f%%) vs forecaster=%s "
                "(%.0f%%, source=%s) -- synthetic warm-start cannot override detector",
                det_regime, det_conf * 100, pred_regime, pred_conf * 100, pred_training_source,
            )
        elif pred_degraded and pred_regime == "crash":
            # ★ AUDIT FIX: same guard as synthetic warm-start.  A degraded
            # forecaster (PR #20) was built from a zero-padded feature
            # vector after an external API failure -- the regime label is
            # untrustworthy.  Don't let it override a healthy detector
            # reading; log so the operator can see the suppressed override.
            logger.info(
                "  REGIME DISAGREEMENT: detector=%s (%.0f%%) vs forecaster=%s "
                "(%.0f%%, degraded -- missing: %s) -- degraded forecaster cannot "
                "override detector",
                det_regime, det_conf * 100, pred_regime, pred_conf * 100,
                ",".join(pred_missing_features) or "n/a",
            )
        elif pred_regime == "crash" and pred_conf >= 0.75:
            logger.warning(
                "  REGIME DISAGREEMENT: detector=%s (%.0f%%) vs forecaster=%s (%.0f%%) -- "
                "applying crash-protective override",
                det_regime, det_conf * 100, pred_regime, pred_conf * 100,
            )
            # The firewall then lets no new longs in.  Shorts stay possible: refusing them, as this once did while
            # the market still went up, helps nobody when a crash is expected.
            regime_data["overall_regime"] = "volatile"
            regime_data["regime_override"] = "forecaster_crash"
        else:
            logger.info(
                "  REGIME DISAGREEMENT: detector=%s (%.0f%%) vs forecaster=%s (%.0f%%) -- "
                "no crash override applied",
                det_regime, det_conf * 100, pred_regime, pred_conf * 100,
            )
    elif agree:
        logger.debug(
            "  Regime consensus: detector=%s <-> forecaster=%s (both confident)",
            det_regime, pred_regime,
        )

    return regime_data


def _run_hedger(container, regime_data):
    """Cross-venue hedging — auto-hedge on crash regime."""
    hedger = container.cross_venue_hedger
    if not hedger or not regime_data:
        return
    try:
        pred_regime = {}
        if container.predictive_forecaster:
            pred_regime = container.predictive_forecaster.predict_regime("BTC")
        else:
            pred_regime = {
                "regime": regime_data.get("overall_regime", "neutral"),
                "confidence": regime_data.get("overall_confidence", 0),
            }

        # ★ AUDIT FIX (PR #20 propagation): if the forecaster's external
        # feature fetchers failed (funding_rate / volatility_5m /
        # basis_spread), the prediction was built on a zero-padded
        # feature vector.  PR #20 caps confidence + sets ``degraded=True``
        # so consumers can de-rate.  The hedger MUST honor this --
        # otherwise:
        #
        #   * a degraded "crash" prediction can trigger spurious hedges
        #     on real positions when the actual regime is fine
        #   * a degraded "neutral" prediction can CLOSE existing crash
        #     hedges during a real crash that the forecaster can't
        #     see because its inputs are missing
        #
        # Conservative behaviour: skip the hedger entirely while
        # degraded.  Existing hedges stay open; no new hedges are
        # opened.  Once the feature fetchers recover the hedger
        # resumes normally on the next cycle.
        if isinstance(pred_regime, dict) and pred_regime.get("degraded"):
            missing = pred_regime.get("missing_features") or []
            logger.warning(
                "  Hedger: skipping cycle because forecaster is degraded "
                "(regime=%s, conf=%.2f, missing_features=%s).  Existing "
                "hedges are preserved; no new hedges are placed.",
                pred_regime.get("regime", "?"),
                float(pred_regime.get("confidence", 0) or 0),
                ",".join(missing) or "n/a",
            )
            return

        if not getattr(hedger, "dry_run", False):
            logger.error("Signed runtime hedging blocked: venue inventory is not certified")
            return
        open_trades = get_execution_open_positions(container)
        hedge_result = hedger.check_and_hedge(pred_regime, open_trades)
        if hedge_result.get("action") != "idle":
            logger.info(
                "  Hedger: %s | placed=%d, closed=%d, coins=%s",
                hedge_result["action"], hedge_result["hedges_placed"],
                hedge_result["hedges_closed"], hedge_result["coins_affected"],
            )
    except Exception as exc:
        logger.debug("  Cross-venue hedger error: %s", exc)


def _is_insufficient_margin_rejection(result) -> bool:
    """Return True when a rejection payload indicates insufficient margin."""
    if not isinstance(result, dict):
        return False

    reason = str(result.get("reason", "")).strip().lower()
    if "insufficient_margin" in reason:
        return True

    errors = result.get("errors")
    messages = []
    if isinstance(errors, list):
        messages.extend(str(e) for e in errors if e)
    elif errors:
        messages.append(str(errors))

    message = result.get("message")
    if message:
        messages.append(str(message))

    return any("insufficient margin" in msg.lower() for msg in messages)


def _execute_signal_live(container, trade_signal, source_label: str, bypass_firewall: bool = True):
    """Execute a TradeSignal directly on the live trader and log the outcome.

    Note: this is the direct-to-live path used by Options Flow -- it bypasses both the paper executor and (by default)
    the DecisionFirewall. Without the safety brakes below it would skip
    every gate added for the paper->live mirror path. The funding-
    divergence and unknown-source gates are applied here too because
    they're cheap, asymmetric (only block), and the same risks apply
    regardless of which path the signal came in on. The execution adapter
    applies the same evidence hold to direct, mirror, and reversal entries.
    """
    trader = get_live_trader(container)
    if not trader or not is_live_trading_active(container):
        return None

    # Unknown-source gate -- mirror the firewall check at the direct
    # live path so an untagged signal can't slip past via this shortcut.
    try:
        source = getattr(trade_signal, "source", None)
        if hasattr(source, "value"):
            source = source.value
        key = str(source or "unknown").strip().lower() or "unknown"
        strategy_type = str(getattr(trade_signal, "strategy_type", "") or "").strip().lower()
        if key == "copy_trade":
            trader_addr = str(getattr(trade_signal, "trader_address", "") or "").strip().lower()
            source_key = f"{key}:{trader_addr}" if trader_addr else key
        elif strategy_type:
            source_key = f"{key}:{strategy_type}"
        else:
            source_key = key
        if DecisionFirewall._is_unknown_source_key(source_key):
            logger.warning(
                "  LIVE %s blocked by unknown-source gate: %s %s (source_key=%s)",
                source_label,
                trade_signal.side.value.upper() if hasattr(trade_signal.side, "value") else trade_signal.side,
                trade_signal.coin,
                source_key,
            )
            return None
    except Exception as exc:
        logger.debug("Unknown-source check failed for %s (fail-open): %s", source_label, exc)

    try:
        result = trader.execute_signal(trade_signal, bypass_firewall=bypass_firewall)
    except Exception as exc:
        logger.error(
            "  LIVE %s execution error for %s %s: %s",
            source_label,
            trade_signal.side.value.upper(),
            trade_signal.coin,
            exc,
        )
        return None

    if not result:
        logger.info(
            "  LIVE %s skipped: %s %s (no execution result)",
            source_label,
            trade_signal.side.value.upper(),
            trade_signal.coin,
        )
        return None

    if result and result.get("status") not in ("error", "rejected"):
        logger.info(
            "  LIVE %s executed: %s %s (%s)",
            source_label,
            trade_signal.side.value.upper(),
            trade_signal.coin,
            result.get("status", "ok"),
        )
        return result

    if result.get("status") == "rejected":
        if _is_insufficient_margin_rejection(result):
            logger.warning(
                "  LIVE %s skipped due to insufficient margin: %s %s",
                source_label,
                trade_signal.side.value.upper(),
                trade_signal.coin,
            )
        else:
            logger.warning(
                "  LIVE %s rejected: %s %s -> %s",
                source_label,
                trade_signal.side.value.upper(),
                trade_signal.coin,
                result,
            )
        return None

    logger.error(
        "  LIVE %s failed: %s %s -> %s",
        source_label,
        trade_signal.side.value.upper(),
        trade_signal.coin,
        result,
    )
    return None


# ---------------------------------------------------------------------------
# Main trading cycle
# ---------------------------------------------------------------------------

def run_trading_cycle(container, cycle_count: int) -> None:
    with decision_coverage.track_cycle(cycle_count):
        _run_trading_cycle(container, cycle_count)


def _run_trading_cycle(container, cycle_count: int) -> None:
    """
    Execute one trading cycle using the subsystems in *container*.
    """
    from src.notifications import telegram_bot as tg

    # Kill switch check
    if container.live_trader and not container.live_trader.dry_run:
        container.live_trader.update_daily_pnl_from_fills()
        if container.live_trader.check_daily_loss():
            logger.warning(
                "LIVE SAFETY STOP -- %s; skipping new live entries",
                _live_safety_stop_reason(container.live_trader),
            )

    # Soft calibration pause -- not sticky, recovers automatically when
    # global ECE drops back below the threshold. Paper trading still
    # runs through this cycle so the calibrator keeps learning.
    cal = getattr(container, "calibration", None)
    if (
        cal is not None
        and getattr(cal, "is_live_paused", None)
        and container.live_trader
        and not container.live_trader.dry_run
    ):
        try:
            if cal.is_live_paused():
                ece = cal.get_ece("global")
                logger.warning(
                    "LIVE PAUSE (calibration) -- global ECE=%.3f >= %.3f; "
                    "skipping new live entries this cycle. Paper continues "
                    "to feed the calibrator.",
                    ece if ece is not None else float("nan"),
                    cal.live_pause_ece,
                )
                container.live_trader._calibration_live_paused_this_cycle = True
            else:
                container.live_trader._calibration_live_paused_this_cycle = False
        except Exception as exc:
            logger.debug("Calibration live-pause check failed: %s", exc)

        # Sweep for orphaned positions (opened successfully but SL/TP
        # placement was skipped due to an upstream error like the
        # get_positions float(dict) crash).  Safe to call every cycle —
        # protect_orphaned_positions checks for existing reduce-only
        # orders and no-ops for protected positions.
        try:
            container.live_trader.protect_orphaned_positions()
        except Exception as exc:
            logger.warning("Orphan protection sweep failed: %s", exc)

    logger.info("=" * 60)
    logger.info("Starting trading cycle #%d", cycle_count)
    logger.info("=" * 60)

    try:
        # ── Phase 3: Score all strategies ──
        logger.info("Phase 3: Strategy Scoring")
        score_results = container.scorer.score_all_strategies() if container.scorer else []
        logger.info("  Scored %d strategies", len(score_results))

        # ── Phase 3b: Multi-Exchange Volume Analysis ──
        logger.info("Phase 3b: Multi-Exchange Volume Analysis")
        market_overview = {}
        try:
            if container.exchange_agg:
                market_overview = container.exchange_agg.get_market_overview()
                logger.info(
                    "  Market bias: %s (score: %+.4f)",
                    market_overview.get("overall_bias", "?"),
                    market_overview.get("overall_bias_score", 0),
                )
                if tg.is_configured():
                    tg.notify_market_bias(market_overview)
        except Exception as exc:
            logger.warning("  Exchange aggregator error: %s", exc)

        # ── Phase 3c: Options Flow Scan ──
        logger.info("Phase 3c: Options Flow Scan")
        try:
            if container.options_scanner:
                flow_result = container.options_scanner.scan_flow()
                logger.info(
                    "  Unusual prints: %d  Top convictions: %d",
                    flow_result.get("unusual_prints", 0),
                    flow_result.get("top_convictions", 0),
                )
                if tg.is_configured() and container.options_scanner.top_convictions:
                    for conv in container.options_scanner.top_convictions[:3]:
                        if conv.get("conviction_pct", 0) >= _OPTIONS_FLOW_MIN_CONVICTION_PCT:
                            tg.notify_strong_signal(
                                coin=conv["ticker"],
                                side=str(conv.get("direction", "")).lower(),
                                reasons=[
                                    f"Options flow: {conv.get('total_prints', 0)} unusual prints",
                                    f"Net flow: ${conv.get('net_flow', 0):,.0f}",
                                    f"Conviction: {conv.get('conviction_pct', 0):.0f}%",
                                ],
                                confidence=flow_confidence(conv["conviction_pct"], conv.get("total_prints", 0)),
                            )
        except Exception as exc:
            logger.warning("  Options flow scan error: %s", exc)

        # ── Phase 3d: Regime Detection ──
        logger.info("Phase 3d: Market Regime Detection")
        regime_data = {}
        try:
            if container.regime_detector:
                regime_data = container.regime_detector.get_market_regime()
                logger.info(
                    "  Regime: %s (confidence=%s)",
                    regime_data.get("overall_regime", "?"),
                    f"{regime_data.get('overall_confidence', 0):.0%}",
                )
        except Exception as exc:
            logger.warning("  Regime detection error: %s", exc)

        # ── Phase 3d2: Polymarket Scan ──
        polymarket_signals = []
        if container.polymarket:
            logger.info("Phase 3d2: Polymarket Scan")
            try:
                polymarket_signals = container.polymarket.generate_signals(hl_regime=regime_data)
                sentiment = container.polymarket.get_market_sentiment()
                logger.info(
                    "  Polymarket: %d signals, sentiment=%s (conf=%s, markets=%d)",
                    len(polymarket_signals),
                    sentiment.get("sentiment", "?"),
                    f"{sentiment.get('confidence', 0):.0%}",
                    sentiment.get("markets_analyzed", 0),
                )
            except Exception as exc:
                logger.warning("  Polymarket scan error: %s", exc)

        # Inject into forecaster and reconcile detector vs forecaster
        _inject_forecaster_signals(container, regime_data)
        regime_data = _reconcile_regimes(regime_data, container)

        if container.event_scanner:
            container.event_scanner.scan_events()

        # ── Phase 3d4: Regime-Flip Exit (default OFF) ──
        # Closes existing live positions when the bot's regime + forecaster
        # agree that the trade thesis has flipped against them.  Runs AFTER
        # all regime overlays so we use the final reconciled read.  No-op
        # when REGIME_FLIP_EXIT_ENABLED is false; never raises.
        try:
            from src.trading.regime_flip_exit import evaluate_regime_flip_exits
            evaluate_regime_flip_exits(container, regime_data)
        except Exception as _rfe_exc:
            logger.debug("regime_flip_exit hook skipped: %s", _rfe_exc)

        # ── Phase 3d5: Break-even Stop Promotion (default OFF) ──
        # Once a live position is profitable, promote SL to entry price so
        # the worst-case outcome is non-negative.  Layered SL policy PR B;
        # no-op when BREAK_EVEN_STOP_ENABLED is false; never raises.
        try:
            from src.trading.break_even_stop import evaluate_break_even_stop
            evaluate_break_even_stop(container)
        except Exception as _bes_exc:
            logger.debug("break_even_stop hook skipped: %s", _bes_exc)

        # ── Phase 3d6: Time-decay SL Tightening (default OFF) ──
        # Tighten SL on positions whose trade thesis has gone stale,
        # banded by age.  Layered SL policy PR C; runs AFTER break-even
        # so a newly-promoted at-entry SL is the floor time-decay
        # tightens from.  No-op when TIME_DECAY_SL_ENABLED is false.
        try:
            from src.trading.time_decay_sl import evaluate_time_decay_sl
            evaluate_time_decay_sl(container)
        except Exception as _tds_exc:
            logger.debug("time_decay_sl hook skipped: %s", _tds_exc)

        # ── Phase 3d7: Trailing Stop (default OFF) ──
        # Trail SL behind favourable-direction high/low-water mark.
        # Layered SL policy PR D; runs LAST in the SL-policy chain so
        # it can ratchet up from whatever floor break-even and
        # time-decay have established.  No-op when TRAILING_STOP_ENABLED
        # is false; never raises.
        try:
            from src.trading.trailing_stop import evaluate_trailing_stop
            evaluate_trailing_stop(container)
        except Exception as _ts_exc:
            logger.debug("trailing_stop hook skipped: %s", _ts_exc)

        # Cross-venue hedging
        _run_hedger(container, regime_data)

        # ── Phase 3e: Multi-Exchange Scan ──
        cross_venue_data, funding_arbs = _run_multi_exchange_scan(container)

        # ── Phase 4: Paper Trading ──
        logger.info("Phase 4: Paper Trading")
        top_strategies = container.scorer.get_top_strategies() if container.scorer else []

        # Signal processing
        if container.signal_processor:
            top_strategies = container.signal_processor.process(top_strategies, regime_data=regime_data)
            logger.info("  Post-signal-processor: %d strategies", len(top_strategies))

        # Inject Polymarket signals as synthetic strategies
        if polymarket_signals:
            for pm in polymarket_signals:
                # Default-to-long fallbacks removed. A polymarket signal
                # without a side is malformed and gets skipped rather than
                # silently coerced into a long.
                pm_raw_side = str(pm.get("side", "") or "").strip().lower()
                if pm_raw_side in {"buy", "long"}:
                    pm_side = "long"
                elif pm_raw_side in {"sell", "short"}:
                    pm_side = "short"
                else:
                    logger.debug(
                        "  Polymarket: skipping signal with no side (coin=%s)",
                        pm.get("coin", "?"),
                    )
                    continue
                synthetic = {
                    "id": None,
                    "name": f"polymarket_{pm.get('coin', 'UNK')}_{pm_side}",
                    "strategy_type": "event_driven",
                    "trader_address": "polymarket",
                    "current_score": pm.get("confidence", 0.5),
                    "confidence": pm.get("confidence", 0.5),
                    "direction": pm_side,
                    "side": pm_side,
                    "source": "polymarket",
                    "parameters": {
                        "coins": [pm.get("coin", "BTC")],
                        "market": pm.get("polymarket_market", ""),
                        "probability": pm.get("polymarket_probability", 0),
                    },
                    "metrics": {},
                    "metadata": {
                        "polymarket_volume_24h": pm.get("polymarket_volume_24h", 0),
                        "reason": pm.get("reason", ""),
                    },
                }
                top_strategies.append(synthetic)
            logger.info("  Injected %d Polymarket signals", len(polymarket_signals))

        # Inject high-conviction options flow as synthetic strategies
        # (Phase 4a2 still handles direct trades; this feeds the decision engine too)
        if container.options_scanner:
            convictions = getattr(container.options_scanner, "top_convictions", None) or []
            injected_options = 0
            for conv in convictions:
                if conv.get("conviction_pct", 0) < _OPTIONS_FLOW_MIN_CONVICTION_PCT:
                    continue
                side = {"BULLISH": "long", "BEARISH": "short"}.get(str(conv.get("direction", "")).upper())
                if side is None:
                    continue
                confidence = flow_confidence(conv["conviction_pct"], conv.get("total_prints", 0))
                synthetic = {
                    "id": None,
                    "name": f"options_flow_{conv.get('ticker', 'UNK')}_{side}",
                    "strategy_type": "options_momentum",
                    "trader_address": "options_flow",
                    "current_score": confidence,
                    "confidence": confidence,
                    "direction": side,
                    "side": side,
                    "source": "options_flow",
                    "parameters": {
                        "coins": [conv.get("ticker", "BTC")],
                    },
                    "metrics": {},
                    "metadata": {
                        "net_flow": conv.get("net_flow", 0),
                        "total_prints": conv.get("total_prints", 0),
                        "conviction_pct": conv.get("conviction_pct", 0),
                    },
                }
                top_strategies.append(synthetic)
                injected_options += 1
            if injected_options:
                logger.info("  Injected %d options flow signals into decision engine", injected_options)

        # BUG-3 FIX (consumption): drain any whale signals queued by fast_cycle
        # into the trading pipeline so they actually influence decisions.
        whale_queue = getattr(container, "_whale_strategy_queue", None)
        if whale_queue:
            top_strategies.extend(whale_queue)
            logger.info("  Injected %d whale trade signals from fast cycle", len(whale_queue))
            container._whale_strategy_queue = []

        # Paper outcomes are independent of live acknowledgments and positions.
        closed = container.paper_trader.check_open_positions() if container.paper_trader else []
        if closed:
            logger.info("  Closed %d positions", len(closed))

        # Cross-venue signal confirmation
        _run_cross_venue_confirmation(container, top_strategies)

        # Decision engine
        open_trades = get_execution_open_positions(container)
        if container.decision_engine:
            top_strategies = container.decision_engine.decide(
                top_strategies, regime_data=regime_data,
                open_positions=open_trades,
            )

        # Execute new signals
        if top_strategies and container.paper_trader:
            executed = container.paper_trader.execute_strategy_signals(
                top_strategies, exchange_agg=container.exchange_agg,
                options_scanner=container.options_scanner,
                regime_data=regime_data,
                execution_open_positions=open_trades,
            )
            logger.info("  Executed %d new paper trades", len(executed))

            mirror_executed_trades_to_live(
                container,
                executed,
                success_label="  LIVE",
                skip_label="  Live trader requested but not deployable; skipping strategy mirroring",
            )

            if tg.is_configured():
                for t in executed:
                    tg.notify_trade_opened(t, source="strategy")
        elif not top_strategies:
            decision_coverage.expect("strategy", [])

        # Phase 4a: Options flow standalone trades
        _execute_options_flow_trades(container, regime_data)

        # Phase 4b: Copy trading
        _run_copy_trading(container, regime_data)

        closed = _collect_closed_trade_events(container, closed)
        if closed and tg.is_configured():
            for c_trade in closed:
                tg.notify_trade_closed(
                    c_trade, c_trade.get("exit_price", 0),
                    c_trade.get("pnl", 0), c_trade.get("reason", ""),
                )

        logger.info("Trading cycle #%d complete.", cycle_count)

        # Why-not-trading rollup: one line per cycle in the log so
        # "bullish shown but no orders / only shorts" is answerable in
        # seconds instead of hours of log archaeology. Strictly best-effort
        # and read-only — a journal hiccup must never affect trading.
        try:
            from src.data import decision_journal

            _dsum = decision_journal.summarize_recent_decisions(hours=6.0)
            logger.info("  %s", decision_journal._summary_line(_dsum))
        except Exception as exc:
            logger.debug("decision summary line skipped: %s", exc)

        # Notify the v2 dashboard's WS subscribers (no-op when v2 isn't
        # running). Wrapped so a dashboard glitch never breaks trading.
        try:
            from src.ui.v2.events import publish_event
            publish_event("cycle", cycle=cycle_count)
        except Exception:
            pass

    except Exception as exc:
        decision_coverage.mark_failed()
        logger.error("Error in cycle #%d: %s", cycle_count, exc, exc_info=True)


# ---------------------------------------------------------------------------
# Sub-phases (keep the main function readable)
# ---------------------------------------------------------------------------

def _run_multi_exchange_scan(container):
    """Phase 3e: multi-exchange scan."""
    cross_venue_data = {}
    funding_arbs = []
    logger.info("Phase 3e: Multi-Exchange Scanner")
    try:
        if container.multi_scanner:
            venue_health = container.multi_scanner.check_health()
            logger.info("  Venue health: %s", venue_health)
            common_markets = container.multi_scanner.get_common_markets()
            if common_markets:
                logger.info("  Common markets: %s...", common_markets[:15])
            funding_arbs = container.multi_scanner.scan_funding_arb()
            if funding_arbs:
                for arb in funding_arbs[:3]:
                    logger.info(
                        "  Funding arb: %s long@%s(%+.4f%%) / short@%s(%+.4f%%) = %.1f%% ann.",
                        arb.coin, arb.long_venue, arb.long_funding_rate,
                        arb.short_venue, arb.short_funding_rate,
                        arb.funding_spread_annualized,
                    )
            if getattr(config, "LIGHTER_STRATEGY_INJECTION_ENABLED", False):
                injected = container.multi_scanner.inject_lighter_strategies(
                    limit=int(getattr(config, "LIGHTER_STRATEGY_INJECTION_LIMIT", 25)),
                    min_volume_usd=float(getattr(config, "LIGHTER_STRATEGY_MIN_VOLUME_USD", 10_000.0)),
                )
                logger.info("  Lighter strategy injection: %s", injected)
            elif "lighter" in getattr(container.multi_scanner, "adapters", {}):
                logger.info(
                    "  Lighter strategy injection disabled "
                    "(LIGHTER_STRATEGY_INJECTION_ENABLED=false)"
                )
            cross_venue_data = {
                "health": venue_health,
                "common_markets": common_markets,
                "funding_arbs": funding_arbs,
            }
        else:
            logger.info("  Multi-exchange scanner not available")
    except Exception as exc:
        logger.warning("  Multi-exchange scanner error: %s", exc)
    return cross_venue_data, funding_arbs


def _run_cross_venue_confirmation(container, top_strategies):
    """Enrich strategies with cross-venue confirmation scores."""
    if not (container.multi_scanner and getattr(container.multi_scanner, "cross_venue", None) and top_strategies):
        return
    logger.info("Phase 4 cross-venue: Signal Confirmation")
    try:
        signals_to_confirm = []
        for s in top_strategies:
            params = s.get("parameters", {})
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except (json.JSONDecodeError, TypeError):
                    params = {}
            coins = params.get("coins") or params.get("coins_traded") or params.get("coin") or []
            if isinstance(coins, str):
                coins = [coins]
            coin = coins[0] if coins else ""
            # Default-to-long removed. Drop strategies without a direction
            # rather than silently confirming them as long.
            raw_dir = str(s.get("direction", "") or s.get("side", "") or "").strip().lower()
            if raw_dir in {"buy", "long"}:
                direction = "long"
            elif raw_dir in {"sell", "short"}:
                direction = "short"
            else:
                continue
            score = s.get("score", 0.5)
            if coin and coin != "unknown":
                signals_to_confirm.append({"coin": coin, "direction": direction, "score": score})

        if signals_to_confirm:
            confirmed = container.multi_scanner.confirm_signals(signals_to_confirm)
            confirm_map = {f"{c.coin}:{c.direction}": c.confirmation_score for c in confirmed}
            for s in top_strategies:
                params = s.get("parameters", {})
                if isinstance(params, str):
                    try:
                        params = json.loads(params)
                    except (json.JSONDecodeError, TypeError):
                        params = {}
                coins = params.get("coins") or params.get("coins_traded") or params.get("coin") or []
                if isinstance(coins, str):
                    coins = [coins]
                coin = coins[0] if coins else ""
                # Same direction normalisation as the loop above. A strategy
                # without a usable side gets cv_score=0 instead of being
                # silently keyed as long:0:0.
                raw_dir = str(s.get("direction", "") or s.get("side", "") or "").strip().lower()
                if raw_dir in {"buy", "long"}:
                    direction = "long"
                elif raw_dir in {"sell", "short"}:
                    direction = "short"
                else:
                    direction = ""
                key = f"{coin}:{direction}" if direction else None
                cv_score = confirm_map.get(key, 0.0) if key else 0.0
                if "metadata" not in s:
                    s["metadata"] = {}
                s["metadata"]["cross_venue_score"] = cv_score
                if cv_score > 0.15:
                    original = s.get("current_score", s.get("score", 0.5))
                    s["current_score"] = min(1.0, original + cv_score * 0.15)

            boosted = sum(
                1 for s in top_strategies
                if s.get("metadata", {}).get("cross_venue_score", 0) > 0.15
            )
            logger.info("  Cross-venue: confirmed %d signals, %d boosted", len(signals_to_confirm), boosted)
    except Exception as exc:
        logger.warning("  Cross-venue confirmation error: %s", exc)


def _direct_account_balance(container):
    """Never substitute a paper balance for a missing live wallet snapshot."""
    try:
        if is_live_trading_active(container):
            trader = get_live_trader(container)
            balance = trader.get_free_margin() if callable(getattr(trader, "get_free_margin", None)) else None
            if balance is None and callable(getattr(trader, "get_account_value", None)):
                balance = trader.get_account_value()
        else:
            balance = (db.get_paper_account() or {}).get("balance")
        value = float(balance) if balance is not None else 0.
        return value if math.isfinite(value) and value > 0 else None
    except Exception:
        return None


def _admit_direct_entry(container, signal, regime_data, ref):
    """Validate the final candidate against a fresh book and the correct wallet."""
    firewall = getattr(container, "firewall", None)
    reason = None
    balance = None
    live = is_live_trading_active(container)
    if firewall is None:
        reason = "firewall_unavailable"
    else:
        try:
            balance = _direct_account_balance(container)
            if balance is None:
                reason = "account_balance_unavailable"
            else:
                if not math.isfinite(signal.entry_price) or signal.entry_price <= 0:
                    raise ValueError("invalid entry price")
                signal.size = balance * signal.effective_size / signal.entry_price
                passed, why = firewall.validate(
                    signal, regime_data=regime_data,
                    open_positions=get_execution_open_positions(container),
                    account_balance=balance, require_live_balance=live,
                )
                if not passed:
                    reason = f"firewall: {why}"
        except Exception as exc:
            logger.warning("Direct entry validation unavailable (%s)", type(exc).__name__)
            reason = "entry_validation_unavailable"
    if reason:
        decision_coverage.resolve(ref, "blocked", reason=reason)
        return None
    return balance


def _direct_entry_refused(container, signal, ref, stage, blocked):
    """The firewall said yes, the paper account no: keep the reason and give the approval back."""
    release(container.firewall, signal)
    decision_coverage.resolve(ref, "blocked", reason=blocked.code, context={"stage": stage})
    decision_journal.finalize_decision(
        decision_journal.resolve_decision_id(signal), final_status="risk_rejected", stage=stage,
        reason=blocked.reason, confidence=signal.confidence, firewall_decision="approved",
    )


def _open_direct_paper_trade(container, signal, balance, ref, route, metadata):
    """All direct routes execute the approved size, leverage and stop budget."""
    from src.signals.trade_costs import half_spread
    from src.trading.paper_risk import paper_fill, size_for_planned_stop

    price, side = signal.entry_price, signal.side.value
    spread = half_spread(signal.coin)
    filled = paper_fill(price, side, half_spread=spread)
    sl, tp = signal.risk.resolve_trigger_prices(
        price, side, signal.leverage, atr_pct=(signal.context or {}).get("atr_pct"),
    )
    proposed_size = balance * signal.effective_size / price
    if signal.size > 0:
        proposed_size = min(proposed_size, signal.size)
    try:
        size, budget = size_for_planned_stop(
            coin=signal.coin,
            balance=balance, side=side, entry=filled, stop=sl,
            size=proposed_size, leverage=signal.leverage, execution_role="taker", half_spread=spread,
        )
    except PaperEntryBlocked as exc:
        _direct_entry_refused(container, signal, ref, "planned_stop", exc)
        return None
    source_key = DecisionFirewall._source_key(signal)
    scorer = getattr(container, "agent_scorer", None)
    signal_id = scorer.record_signal(source_key, {
        "coin": signal.coin, "side": side, "confidence": signal.confidence,
    }) if scorer else None
    try:
        return db.open_paper_trade(
            strategy_id=None, coin=signal.coin, side=side, entry_price=filled,
            size=size, leverage=signal.leverage, stop_loss=sl, take_profit=tp,
            metadata={**metadata, "source": route, "strategy_type": signal.strategy_type,
                      "source_key": source_key, "signal_id": signal_id, "evaluation_ref": ref,
                      "decision_id": decision_journal.resolve_decision_id(signal),
                      "entry_decision": entry_memory(signal, route=route, firewall="approved"),
                      "planned_stop": budget, "confidence": signal.confidence, "initial_stop_loss": sl,
                      "intended_entry_price": price, "entry_slipped_price": filled, "half_spread": spread,
                      "risk_policy": dict((signal.context or {}).get("risk_policy", {}) or {})},
        )
    except PaperEntryBlocked as exc:
        _direct_entry_refused(container, signal, ref, "paper_admission", exc)
        return None
    except Exception:
        release(container.firewall, signal)
        raise


def _execute_options_flow_trades(container, regime_data):
    """Phase 4a: high-conviction options flow → direct trade."""
    logger.info("Phase 4a: Options Flow Trades")
    try:
        from src.data import hyperliquid_client as hl_client
        convictions = getattr(container.options_scanner, "top_convictions", None) or []
        refs = decision_coverage.expect("options_flow", convictions)
        mids = hl_client.get_all_mids() or {}
        executed = 0
        for conv, ref in zip(convictions, refs):
            try:
                executed += _follow_options(container, conv, ref, float(mids.get(conv["ticker"], 0)), regime_data)
            except Exception as exc:                      # One idea that fails must not stop the others.
                decision_coverage.resolve(ref, "error", reason=type(exc).__name__)
                logger.warning("  Options flow trade failed for %s (%s: %s)", conv.get("ticker"), type(exc).__name__, exc)
        if executed:
            logger.info("  Executed %d options flow trades", executed)
    except Exception as exc:
        decision_coverage.mark_failed()
        logger.warning("  Options flow trading error: %s", exc)


def _follow_options(container, conv, ref, price, regime_data) -> bool:
    """Trade one coin that the options traders bet on; says whether a trade was opened."""
    from src.notifications import telegram_bot as tg
    from src.signals.signal_schema import signal_from_options_flow

    if conv.get("conviction_pct", 0) < _OPTIONS_FLOW_MIN_CONVICTION_PCT:
        decision_coverage.resolve(ref, "blocked", reason="below_minimum_conviction")
        return False
    if not math.isfinite(price) or price <= 0:
        decision_coverage.resolve(ref, "blocked", reason="quote_unavailable")
        return False
    signal = signal_from_options_flow(
        ticker=conv["ticker"], direction=conv["direction"], net_flow=conv["net_flow"],
        prints=conv["total_prints"], conviction_pct=conv["conviction_pct"],
    )
    signal.position_pct = 0.04
    signal.leverage = 2.0
    signal.entry_price = price
    signal.context = {"features": {}, "volatility": None}
    signal = _apply_dynamic_risk_policy(container, signal, regime_data=regime_data)
    decision_coverage.bind_signal(ref, signal)
    kelly_sizer, account = getattr(container, "kelly_sizer", None), _direct_account_balance(container)
    if kelly_sizer and account:
        sizing = kelly_sizer.get_sizing(
            strategy_key=DecisionFirewall._source_key(signal), account_balance=account,
            signal_confidence=signal.confidence,
        )
        signal.position_pct = min(signal.position_pct, sizing.position_pct)

    balance = _admit_direct_entry(container, signal, regime_data, ref)
    if balance is None:
        return False
    side = signal.side.value
    if is_live_trading_active(container):                 # The admission above already checked the real wallet and book.
        if not _execute_signal_live(container, signal, "OPTIONS FLOW", bypass_firewall=True):
            release(container.firewall, signal)
            return False
    else:
        trade_id = _open_direct_paper_trade(
            container, signal, balance, ref, "options_flow", {
                "conviction": conv["conviction_pct"], "net_flow": conv["net_flow"], "prints": conv["total_prints"],
            },
        )
        if trade_id is None:
            return False
        decision_journal.record_paper_opened(
            decision_journal.resolve_decision_id(signal), trade_id, confidence=signal.confidence,
        )
        logger.info("  Options flow trade: %s %s @ $%s (conviction: %d%%)",
                    side.upper(), conv["ticker"], f"{price:,.2f}", conv["conviction_pct"])
    if tg.is_configured():
        tg.notify_trade_opened({"coin": conv["ticker"], "side": side, "entry_price": price}, source="options_flow")
    return True


def _run_copy_trading(container, regime_data):
    """Phase 4b: copy trading — WebSocket + REST."""
    from src.notifications import telegram_bot as tg
    logger.info("Phase 4b: Copy Trading")
    ws_signals = []
    if container.position_monitor:
        ws_signals = container.position_monitor.drain_signals()
        if ws_signals:
            logger.info("  WebSocket: %d real-time signals", len(ws_signals))
    _copy_top_n = int(getattr(config, "COPY_TRADER_SCAN_TOP_N", 10) or 10)
    copy_signals = ws_signals + (
        container.copy_trader.scan_top_traders(top_n=_copy_top_n) if container.copy_trader else []
    )

    if copy_signals and container.copy_trader:
        copy_executed = container.copy_trader.execute_copy_signals(
            copy_signals,
            regime_data=regime_data,
            execution_open_positions=get_execution_open_positions(container),
        )
        logger.info("  Executed %d copy trades", len(copy_executed))
        if tg.is_configured():
            for t in copy_executed:
                tg.notify_trade_opened(t, source="copy")
        mirror_executed_trades_to_live(
            container,
            copy_executed,
            success_label="  LIVE COPY",
            skip_label="  Live trader requested but not deployable; skipping copy mirroring",
        )
    elif not copy_signals:
        decision_coverage.expect("copy", [])


def _collect_closed_trade_events(container, initial_closed):
    """Merge in-memory close events from paper/copy traders, deduping by trade id."""
    merged = list(initial_closed or [])
    seen = set()
    for trade in merged:
        trade_id = trade.get("trade_id")
        if trade_id is not None:
            seen.add(trade_id)

    for trader_name in ("paper_trader", "copy_trader"):
        trader = getattr(container, trader_name, None)
        if not trader or not hasattr(trader, "drain_closed_events"):
            continue
        try:
            for event in trader.drain_closed_events() or []:
                trade_id = event.get("trade_id")
                if trade_id is not None and trade_id in seen:
                    continue
                merged.append(event)
                if trade_id is not None:
                    seen.add(trade_id)
        except Exception as exc:
            logger.debug("  Failed draining %s close events: %s", trader_name, exc)

    return merged
