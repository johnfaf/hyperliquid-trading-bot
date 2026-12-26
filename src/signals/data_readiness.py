"""Data-readiness check for trade signals.

Prop-firm rule: no trade if inputs are incomplete. This module is the
single source of truth for "is everything we need for this decision
actually available and fresh?". Wired into the firewall so a signal
with sparse features, stale funding, or missing OI is rejected
upfront rather than slipping through and getting evaluated on
half-data.

The gate is *coin-keyed*: BTC-level signals pull BTC's data, ETH
pulls ETH's, etc. Returns a structured payload so logs and dashboards
can see exactly *which* component was missing.

Candles and features come from the feature store when it has recent ones
and from the exchange otherwise: the store needs a Postgres mirror and
only covers the watched coins, so on its own it rejected every signal on
a plain SQLite install and every signal for an unwatched coin elsewhere.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Tuple

import config
from src.core.coin_names import exchange_coin
from src.data import hourly_inputs

logger = logging.getLogger(__name__)


# Default required components -- the firewall reads from config so
# operators can soften the gate during data-pipeline bootstraps.
_DEFAULT_REQUIRED = (
    "candles",
    "funding",
    "spread",
    "feature_vector",
)
_OPTIONAL_BUT_LOGGED = ("oi", "source_health")


def _required_components() -> Tuple[str, ...]:
    raw = getattr(config, "DATA_READINESS_REQUIRED_COMPONENTS", None)
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",") if s.strip()]
        if items:
            return tuple(items)
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(s).strip() for s in raw if s)
    return _DEFAULT_REQUIRED


def _check_candles(coin: str) -> Tuple[bool, str]:
    """Are recent 1h candles available, stored or from the exchange?

    Failure modes: neither has enough of them, or the newest one started
    more than two hours ago (nobody trades this coin, or the exchange
    itself is not answering properly).
    """
    try:
        from src.data import feature_store

        rows = feature_store.get_candles(coin, "1h", limit=6) or []
    except Exception as exc:
        logger.debug("data_readiness: stored candles for %s: %s", coin, exc)
        rows = []
    if len(rows) >= 4 and hourly_inputs.newest_is_recent(rows):
        return True, "ok"
    try:
        rows = hourly_inputs.exchange_candles(coin)
    except Exception as exc:
        return False, f"exchange_error:{exc.__class__.__name__}"
    if len(rows) < 4:
        return False, f"insufficient_candles:{len(rows)}"
    if not hourly_inputs.newest_is_recent(rows):
        return False, "stale_candles"
    return True, "ok_from_exchange"


def _check_funding(coin: str) -> Tuple[bool, str]:
    """Is a current funding rate observable for this coin?"""
    try:
        from src.data.hyperliquid_client import get_asset_contexts

        contexts = get_asset_contexts() or {}
    except Exception as exc:
        return False, f"asset_contexts_error:{exc.__class__.__name__}"
    ctx = contexts.get(exchange_coin(coin), {})
    if "funding" not in ctx:
        return False, "no_funding_field"
    try:
        float(ctx.get("funding"))
    except (TypeError, ValueError):
        return False, "non_numeric_funding"
    return True, "ok"


def _check_oi(coin: str) -> Tuple[bool, str]:
    try:
        from src.data.hyperliquid_client import get_asset_contexts

        contexts = get_asset_contexts() or {}
    except Exception:
        return False, "asset_contexts_error"
    ctx = contexts.get(exchange_coin(coin), {})
    if "open_interest" not in ctx:
        return False, "no_oi_field"
    try:
        if float(ctx.get("open_interest") or 0.0) <= 0:
            return False, "oi_zero_or_negative"
    except (TypeError, ValueError):
        return False, "non_numeric_oi"
    return True, "ok"


def _check_spread(coin: str) -> Tuple[bool, str]:
    """Is the live mid available so spread/slippage can be estimated?"""
    try:
        from src.data.hyperliquid_client import get_all_mids

        mids = get_all_mids() or {}
    except Exception as exc:
        return False, f"all_mids_error:{exc.__class__.__name__}"
    if exchange_coin(coin) not in mids:
        return False, "no_mid_price"
    return True, "ok"


def _check_source_health(signal: Any) -> Tuple[bool, str]:
    """Source health is reported via signal context when copy_trader /
    agent_scorer enrich the signal. Optional unless explicitly required."""
    context = getattr(signal, "context", None)
    if not isinstance(context, dict):
        return False, "no_context"
    sh = context.get("source_health")
    if sh is None:
        # Source health is best-effort. Skip-skip is a soft fail (logged
        # but doesn't reject the signal unless ``source_health`` is
        # explicitly in the required-components list).
        return False, "no_source_health"
    return True, "ok"


def _min_feature_overlap() -> int:
    try:
        from src.trading.trade_memory import MIN_FEATURE_OVERLAP
        return int(MIN_FEATURE_OVERLAP)
    except Exception:
        return 3


def _similarity_features() -> Tuple[str, ...]:
    try:
        from src.trading.trade_memory import SIMILARITY_FEATURES
        return tuple(SIMILARITY_FEATURES)
    except Exception:
        return (
            "funding_rate", "oi_change", "price_change", "trend_strength",
            "volatility", "volume_ratio", "rsi", "momentum_score",
            "bollinger_position", "overall_score",
        )


def _usable_feature_count(features: Any) -> int:
    if not isinstance(features, dict) or not features:
        return 0
    sim = _similarity_features()
    aligned = sum(
        1 for k in sim
        if k in features and isinstance(features.get(k), (int, float))
    )
    if aligned:
        return aligned
    # Generic fallback: any numeric, non-zero values (handles feature
    # stores that use different naming, e.g. ``rsi_14``).
    return sum(
        1 for v in features.values()
        if isinstance(v, (int, float)) and float(v) != 0.0
    )


def _signal_coin(signal: Any) -> str:
    coin = getattr(signal, "coin", "") or (signal.get("coin", "") if isinstance(signal, dict) else "")
    return exchange_coin(coin)


def complete_features(signal: Any) -> None:
    """Attach the market numbers that this signal's own route left out.

    Options, copy, arena and whale signals arrive without any. Computing
    them here gives every later check, the journal and trade memory the
    same picture for every route; what a route did attach is kept.
    """
    context = getattr(signal, "context", None)
    if not isinstance(context, dict):
        return
    own = context.get("features")
    if _usable_feature_count(own) >= _min_feature_overlap():
        return
    found = hourly_inputs.entry_features(_signal_coin(signal))
    if found:
        context["features"] = {**found, **(own if isinstance(own, dict) else {})}


def _check_feature_vector(signal: Any) -> Tuple[bool, str]:
    """Is feature data *available* for this decision?

    A readiness gate asks "does the data exist?", not "did this specific
    code path attach it?". So: first check the signal's own context
    (``complete_features`` has filled it from the exchange if it could);
    if that's sparse, fall back to a recent vector in the feature store.
    Only reject when no feature data exists anywhere -- which is the
    genuine "not ready" case (brand-new coin, or nobody trades it).
    """
    min_overlap = _min_feature_overlap()
    context = getattr(signal, "context", None)
    if isinstance(context, dict):
        ctx_features = context.get("features")
        if _usable_feature_count(ctx_features) >= min_overlap:
            return True, "ok"

    # Fallback: persisted feature store for this coin.
    coin = _signal_coin(signal)
    if coin:
        try:
            from src.data import feature_store
            stored = feature_store.get_feature_vector(coin, "1h")
        except Exception as exc:
            logger.debug("data_readiness: feature_store lookup failed: %s", exc)
            stored = None
        if isinstance(stored, dict) and hourly_inputs.is_recent(stored.get("timestamp_ms")):
            # ``timestamp_ms`` is bookkeeping, not a feature.
            usable = sum(
                1 for k, v in stored.items()
                if k != "timestamp_ms"
                and isinstance(v, (int, float))
                and float(v) != 0.0
            )
            if usable >= min_overlap:
                return True, "ok_from_feature_store"

    ctx_usable = (
        _usable_feature_count(context.get("features"))
        if isinstance(context, dict) else 0
    )
    return (
        False,
        f"feature_vector_sparse:ctx={ctx_usable},store=0<{min_overlap}",
    )


_CHECKERS = {
    "candles": (lambda signal, coin: _check_candles(coin)),
    "funding": (lambda signal, coin: _check_funding(coin)),
    "oi": (lambda signal, coin: _check_oi(coin)),
    "spread": (lambda signal, coin: _check_spread(coin)),
    "source_health": (lambda signal, coin: _check_source_health(signal)),
    "feature_vector": (lambda signal, coin: _check_feature_vector(signal)),
}


def assess_signal_readiness(signal: Any) -> Dict[str, Any]:
    """Return a structured readiness payload for a signal.

    Shape::

        {
          "ready": bool,
          "missing": ["funding", "feature_vector", ...],
          "details": {"candles": "ok", "funding": "no_funding_field", ...},
          "required": [...],
          "checked_at": <unix ts>,
        }
    """
    required = list(_required_components())
    coin = _signal_coin(signal)

    details: Dict[str, str] = {}
    missing = []
    for component in list(required) + [c for c in _OPTIONAL_BUT_LOGGED if c not in required]:
        check = _CHECKERS.get(component)
        if check is None:
            details[component] = "no_checker"
            if component in required:
                missing.append(component)
            continue
        try:
            ok, reason = check(signal, coin)
        except Exception as exc:
            ok, reason = False, f"checker_error:{exc.__class__.__name__}"
        details[component] = reason if ok else f"missing:{reason}"
        if not ok and component in required:
            missing.append(component)
    return {
        "ready": not missing,
        "missing": missing,
        "details": details,
        "required": required,
        "coin": coin,
        "checked_at": time.time(),
    }


def is_signal_data_ready(signal: Any) -> Tuple[bool, str]:
    """Convenience boolean wrapper for the firewall."""
    if not bool(getattr(config, "DATA_READINESS_GATE_ENABLED", True)):
        return True, "gate_disabled"
    complete_features(signal)
    payload = assess_signal_readiness(signal)
    if payload["ready"]:
        return True, "ok"
    return False, (
        f"data_readiness_missing:{','.join(payload['missing'])}"
    )
