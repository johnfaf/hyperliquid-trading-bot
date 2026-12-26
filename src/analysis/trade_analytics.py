"""
Trade analytics helpers.

Provides lightweight aggregation over closed trade rows so the dashboard,
firewall, and reporting paths can all reason about side/source performance
without duplicating parsing logic.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional


def _coerce_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _trade_metadata(trade: Dict) -> Dict:
    raw = trade.get("metadata", {})
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _is_trade_tainted(trade: Dict) -> bool:
    """Return True if the trade is flagged as tainted analytics data.

    A trade is tainted when its recorded PnL is not a real reflection
    of the strategy / source's performance.  Two distinct reasons
    trigger this:

    1. Explicit flag (``metadata.tainted = True``) — written by the
       one-time migration in ``scripts/mark_tainted_trades.py`` for
       pre-fix reconciler kills that happened on UNMIRRORED paper
       trades.

    2. ★ EXPANDED FIX (Phase 6): any ``close_reason ==
       'live_reconciled_closed'`` row, regardless of mirror status.
       The reconciler stamps PnL = (current_mid - entry_price), not
       the actual live exit price.  Even on a mirrored trade where
       the live position genuinely closed externally (HL SL hit,
       manual close, kill-switch), the recorded PnL is the bot's
       mid-snapshot at reconcile-tick time — NOT the real exit fill.
       Production audit found 9 such ``mirror_status=success`` rows
       on ``strategy:momentum_short`` alone, totalling -$277 and
       contributing ~70% of the firewall's "underperforming" gate
       reading.  Treat the whole class as tainted so the gate sees
       real strategy performance, not reconciler-mid artefacts.

    Tainted trades are excluded from the firewall's recent-loss
    gates and the agent_scorer's outcome history so the bot doesn't
    keep pausing strategies on artefacts of fixed bugs.

    Env opt-out: ``ANALYTICS_INCLUDE_TAINTED=1`` restores legacy
    (include) behaviour for forensic comparisons.
    """
    import os as _os
    if str(_os.environ.get("ANALYTICS_INCLUDE_TAINTED", "0") or "0").strip().lower() in {
        "1", "true", "yes", "on",
    }:
        return False
    meta = _trade_metadata(trade)
    if meta.get("tainted"):
        return True
    close_reason = str(
        meta.get("close_reason")
        or meta.get("reconciliation_reason")
        or ""
    ).strip().lower()
    if close_reason == "live_reconciled_closed":
        return True
    return False


def _normalize_source_label(value) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "unknown"
    if raw.startswith("copy_trade"):
        return "copy_trade"
    if raw.startswith("options_flow"):
        return "options_flow"
    if raw.startswith("strategy"):
        return "strategy"
    if ":" in raw:
        return raw.split(":", 1)[0] or "unknown"
    return raw


def _trade_source_label(trade: Dict) -> str:
    meta = _trade_metadata(trade)
    return _normalize_source_label(
        meta.get("source_key")
        or meta.get("source")
        or trade.get("source")
        or trade.get("strategy_type")
        or "unknown"
    )


def _trade_source_key(trade: Dict) -> str:
    """Return the exact source key, preserving trader/strategy identity."""
    meta = _trade_metadata(trade)
    raw = (
        meta.get("source_key")
        or meta.get("source")
        or trade.get("source")
        or trade.get("strategy_type")
        or "unknown"
    )
    key = str(raw or "unknown").strip().lower() or "unknown"
    if key == "copy_trade":
        trader = str(
            meta.get("source_trader")
            or trade.get("trader_address")
            or trade.get("source_trader")
            or ""
        ).strip().lower()
        if trader:
            return f"copy_trade:{trader}"
    if key == "strategy":
        strategy_type = str(
            meta.get("strategy_type")
            or trade.get("strategy_type")
            or ""
        ).strip().lower()
        if strategy_type:
            return f"strategy:{strategy_type}"
    return key


def _unix(value) -> float:
    """A stored trade time in seconds; 0.0 when it cannot be read."""
    try:
        when = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def rested(closed: Iterable[Dict], open_trades: Iterable[Dict], *, hours: float, now: float,
           side: str = "", coin: str = "", source: str = "") -> bool:
    """True when no such trade is open and none has closed in the last ``hours``.

    Rules that judge past trades ask this.  What they block closes no more trades, so they would judge the same
    losses for ever; after a rest one small paper trade may show whether the verdict still holds.
    ``source`` is one source ("strategy:breakout") or a whole family ("copy_trade").
    """
    side, coin, source = side.strip().lower(), coin.strip().upper(), source.strip().lower()

    def such(trade) -> bool:
        return ((not side or str(trade.get("side") or "").strip().lower() == side)
                and (not coin or str(trade.get("coin") or "").strip().upper() == coin)
                and (not source or source in (_trade_source_key(trade), _trade_source_label(trade))))

    if any(such(trade) for trade in open_trades or []):
        return False
    return not any(now - _unix(trade.get("closed_at")) < hours * 3600 for trade in closed or [] if such(trade))


def may_try_again(db, closed: Optional[Iterable[Dict]] = None, *, hours: Optional[float] = None, **kind) -> bool:
    """Whether one reduced paper trade may test such a block now.  Never with real money.

    ``db`` is the caller's database module, so that both look at the same trades.
    """
    import config
    from src.core import clock_provider

    hours = float(config.FIREWALL_RECENT_SIDE_BLOCK_MAX_HOURS if hours is None else hours)
    if hours <= 0 or db._resolve_history_mode_for_runtime() != "paper":
        return False
    if closed is None:
        closed = db.get_paper_trade_history(limit=200, mode="paper")
    return rested(closed, db.get_open_paper_trades(), hours=hours, now=clock_provider.unix_now(), **kind)


def _fill_direction(fill: Mapping) -> str:
    return str(fill.get("dir", fill.get("direction", "")) or "")


def _fill_closed_side(fill: Mapping) -> Optional[str]:
    direction = _fill_direction(fill).lower()
    if "close long" in direction or "long > short" in direction:
        return "long"
    if "close short" in direction or "short > long" in direction:
        return "short"
    if "open long" in direction or "open short" in direction:
        return None

    closed_pnl = _coerce_float(
        fill.get("closedPnl", fill.get("closed_pnl", 0.0))
    )
    if abs(closed_pnl) <= 1e-12:
        return None

    order_side = str(fill.get("side", "") or "").strip().lower()
    if order_side == "sell":
        return "long"
    if order_side == "buy":
        return "short"
    return None


def _fill_open_side(fill: Mapping) -> Optional[str]:
    direction = _fill_direction(fill).lower()
    if "open long" in direction:
        return "long"
    if "open short" in direction:
        return "short"

    closed_pnl = _coerce_float(
        fill.get("closedPnl", fill.get("closed_pnl", 0.0))
    )
    if abs(closed_pnl) > 1e-12:
        return None

    order_side = str(fill.get("side", "") or "").strip().lower()
    if order_side == "buy":
        return "long"
    if order_side == "sell":
        return "short"
    return None


def _fill_size(fill: Mapping) -> float:
    return abs(_coerce_float(
        fill.get(
            "sz",
            fill.get("size", fill.get("qty", fill.get("quantity", 0.0))),
        )
    ))


def _fill_time_ms(fill: Mapping) -> int:
    try:
        return int(float(fill.get("time", fill.get("time_ms", 0)) or 0))
    except (TypeError, ValueError):
        return 0


def _fill_closed_at_iso(fill: Mapping) -> str:
    time_ms = _fill_time_ms(fill)
    if time_ms > 0:
        try:
            return datetime.fromtimestamp(time_ms / 1000, tz=timezone.utc).isoformat()
        except Exception:
            pass
    raw_time = fill.get("time", fill.get("time_ms", ""))
    return str(raw_time or "")


def normalise_hyperliquid_fill_history(
    fills: Iterable[Mapping],
    *,
    limit: int = 200,
    subtract_fees: bool = True,
) -> List[Dict]:
    """Convert Hyperliquid fills into closed-trade rows for recent policies.

    Hyperliquid exposes opening fills with fee-only negative ``closedPnl`` in
    CSV/API exports.  Those rows are not realized losses.  Opening fills are
    tracked FIFO by coin/side so their fees can be charged to later closes
    when both legs are present in the lookback.
    """
    rows: List[Dict] = []
    open_fee_lots: Dict[tuple, deque] = defaultdict(deque)
    ordered_fills = [
        fill for fill in (fills or [])
        if isinstance(fill, Mapping)
    ]
    ordered_fills.sort(key=_fill_time_ms)

    for fill in ordered_fills:
        coin = str(fill.get("coin", "") or "UNKNOWN").strip().upper() or "UNKNOWN"
        fill_size = _fill_size(fill)
        fee = abs(_coerce_float(fill.get("fee", 0.0)))
        side = _fill_closed_side(fill)
        open_side = _fill_open_side(fill)

        if open_side in {"long", "short"} and fill_size > 0 and fee > 0:
            open_fee_lots[(coin, open_side)].append({
                "remaining_size": fill_size,
                "fee_remaining": fee,
            })

        if side not in {"long", "short"}:
            continue

        closed_pnl = _coerce_float(
            fill.get("closedPnl", fill.get("closed_pnl", 0.0))
        )
        entry_fee = 0.0
        remaining_to_close = fill_size
        lots = open_fee_lots[(coin, side)]
        while subtract_fees and remaining_to_close > 0 and lots:
            lot = lots[0]
            lot_size = _coerce_float(lot.get("remaining_size", 0.0))
            lot_fee = _coerce_float(lot.get("fee_remaining", 0.0))
            if lot_size <= 0 or lot_fee <= 0:
                lots.popleft()
                continue
            matched_size = min(remaining_to_close, lot_size)
            matched_fee = lot_fee * (matched_size / lot_size)
            entry_fee += matched_fee
            remaining_to_close -= matched_size
            lot["remaining_size"] = lot_size - matched_size
            lot["fee_remaining"] = lot_fee - matched_fee
            if lot["remaining_size"] <= 1e-12 or lot["fee_remaining"] <= 1e-12:
                lots.popleft()

        total_fees = fee + entry_fee
        net_pnl = closed_pnl - total_fees if subtract_fees else closed_pnl
        direction = _fill_direction(fill)
        time_ms = _fill_time_ms(fill)

        rows.append(
            {
                "coin": coin,
                "side": side,
                "pnl": net_pnl,
                "closed_at": _fill_closed_at_iso(fill),
                "time_ms": time_ms,
                "metadata": {
                    "source": "live_fill",
                    "source_key": "live_fill",
                    "direction": direction,
                    "gross_pnl_before_fees": closed_pnl,
                    "total_fees_paid": total_fees,
                    "close_fee_paid": fee,
                    "matched_entry_fee_paid": entry_fee,
                    "hyperliquid_fill_hash": fill.get("hash", ""),
                    "hyperliquid_order_id": fill.get("oid", ""),
                },
            }
        )

    rows.sort(key=lambda row: int(row.get("time_ms", 0) or 0), reverse=True)
    if limit and limit > 0:
        rows = rows[: int(limit)]
    return rows


def _new_bucket() -> Dict:
    return {
        "count": 0,
        "wins": 0,
        "losses": 0,
        "net_pnl": 0.0,
        "gross_pnl": 0.0,
        "fees": 0.0,
        "slippage": 0.0,
        "avg_pnl": 0.0,
        "win_rate": 0.0,
        "path_count": 0,
        "mfe_r_sum": 0.0,
        "mae_r_sum": 0.0,
        "exit_r_sum": 0.0,
        "path_capture_sum": 0.0,
    }


def _finalize_bucket(label: str, bucket: Dict) -> Dict:
    count = int(bucket.get("count", 0) or 0)
    wins = int(bucket.get("wins", 0) or 0)
    losses = int(bucket.get("losses", 0) or 0)
    net_pnl = round(float(bucket.get("net_pnl", 0.0) or 0.0), 4)
    gross_pnl = round(float(bucket.get("gross_pnl", 0.0) or 0.0), 4)
    fees = round(float(bucket.get("fees", 0.0) or 0.0), 4)
    slippage = round(float(bucket.get("slippage", 0.0) or 0.0), 4)
    path_count = int(bucket.get("path_count", 0) or 0)
    return {
        "label": label,
        "count": count,
        "wins": wins,
        "losses": losses,
        "net_pnl": net_pnl,
        "gross_pnl": gross_pnl,
        "fees": fees,
        "slippage": slippage,
        "avg_pnl": round(net_pnl / count, 4) if count else 0.0,
        # ★ M31 FIX: previously divided wins by `count` (which includes
        # zero-PnL trades).  Every other win_rate in the codebase
        # (strategy_scorer, agent_scoring, replay_backtester, golden_wallet)
        # uses ``wins / (wins + losses)`` -- excluding break-even fills.
        # Using count made buckets with many zero-PnL closes look worse
        # than they were.  Switch to the project-wide convention.
        "win_rate": round(wins / (wins + losses), 4) if (wins + losses) else 0.0,
        "path_count": path_count,
        "avg_mfe_r": round(float(bucket.get("mfe_r_sum", 0.0) or 0.0) / path_count, 4)
        if path_count else 0.0,
        "avg_mae_r": round(float(bucket.get("mae_r_sum", 0.0) or 0.0) / path_count, 4)
        if path_count else 0.0,
        "avg_exit_r": round(float(bucket.get("exit_r_sum", 0.0) or 0.0) / path_count, 4)
        if path_count else 0.0,
        "avg_path_capture_ratio": round(
            float(bucket.get("path_capture_sum", 0.0) or 0.0) / path_count,
            4,
        ) if path_count else 0.0,
    }


def compute_trade_analytics(
    trades: Iterable[Dict],
    *,
    source_limit: int = 12,
    coin_side_limit: int = 12,
) -> Dict:
    summary = _new_bucket()
    by_side = defaultdict(_new_bucket)
    by_source = defaultdict(_new_bucket)
    by_exact_source = defaultdict(_new_bucket)
    by_source_side = defaultdict(_new_bucket)
    by_exact_source_side = defaultdict(_new_bucket)
    by_coin_side = defaultdict(_new_bucket)

    for trade in trades or []:
        # ★ Tainted-trade fix: skip outcomes flagged as artefacts of a
        # known upstream bug (e.g. pre-fix reconciler kills) so they
        # don't poison source/side performance windows.  See
        # _is_trade_tainted docstring + scripts/mark_tainted_trades.py.
        if _is_trade_tainted(trade):
            continue
        pnl = _coerce_float(trade.get("pnl", 0.0))
        side = str(trade.get("side", "") or "unknown").strip().lower() or "unknown"
        coin = str(trade.get("coin", "") or "unknown").strip().upper() or "UNKNOWN"
        meta = _trade_metadata(trade)
        fees = _coerce_float(meta.get("total_fees_paid", 0.0))
        slippage = _coerce_float(meta.get("total_slippage_cost", 0.0))
        gross_pnl = _coerce_float(meta.get("gross_pnl_before_fees", pnl + fees))
        has_path_metrics = any(
            key in meta
            for key in (
                "max_r_multiple",
                "min_r_multiple",
                "exit_r_multiple",
                "path_capture_ratio",
            )
        )
        max_r = _coerce_float(meta.get("max_r_multiple", meta.get("mfe_r_multiple", 0.0)))
        min_r = _coerce_float(meta.get("min_r_multiple", meta.get("mae_r_multiple", 0.0)))
        exit_r = _coerce_float(meta.get("exit_r_multiple", 0.0))
        capture_ratio = _coerce_float(meta.get("path_capture_ratio", 0.0))
        source_key = _trade_source_label(trade)
        exact_source_key = _trade_source_key(trade)

        for bucket in (
            summary,
            by_side[side],
            by_source[source_key],
            by_exact_source[exact_source_key],
            by_source_side[(source_key, side)],
            by_exact_source_side[(exact_source_key, side)],
            by_coin_side[(coin, side)],
        ):
            bucket["count"] += 1
            bucket["net_pnl"] += pnl
            bucket["gross_pnl"] += gross_pnl
            bucket["fees"] += fees
            bucket["slippage"] += slippage
            if pnl > 0:
                bucket["wins"] += 1
            elif pnl < 0:
                bucket["losses"] += 1
            if has_path_metrics:
                bucket["path_count"] += 1
                bucket["mfe_r_sum"] += max_r
                bucket["mae_r_sum"] += min_r
                bucket["exit_r_sum"] += exit_r
                bucket["path_capture_sum"] += capture_ratio

    side_rows: List[Dict] = []
    for side in ("long", "short", "unknown"):
        if by_side.get(side, {}).get("count"):
            side_rows.append(_finalize_bucket(side, by_side[side]))

    source_rows = [
        _finalize_bucket(source_key, bucket)
        for source_key, bucket in by_source.items()
        if bucket.get("count")
    ]
    source_rows.sort(key=lambda row: (row["net_pnl"], row["win_rate"], row["count"]), reverse=True)
    exact_source_rows = [
        _finalize_bucket(source_key, bucket)
        for source_key, bucket in by_exact_source.items()
        if bucket.get("count")
    ]
    exact_source_rows.sort(
        key=lambda row: (row["net_pnl"], row["win_rate"], row["count"]), reverse=True
    )
    source_side_rows = []
    for (source_key, side), bucket in by_source_side.items():
        if not bucket.get("count"):
            continue
        row = _finalize_bucket(f"{source_key} {side}", bucket)
        row["source"] = source_key
        row["side"] = side
        source_side_rows.append(row)
    source_side_rows.sort(key=lambda row: (row["net_pnl"], -row["count"], row["label"]))
    exact_source_side_rows = []
    for (source_key, side), bucket in by_exact_source_side.items():
        if not bucket.get("count"):
            continue
        row = _finalize_bucket(f"{source_key} {side}", bucket)
        row["source"] = source_key
        row["side"] = side
        exact_source_side_rows.append(row)
    exact_source_side_rows.sort(
        key=lambda row: (row["net_pnl"], -row["count"], row["label"])
    )
    coin_side_rows = []
    for (coin, side), bucket in by_coin_side.items():
        if not bucket.get("count"):
            continue
        row = _finalize_bucket(f"{coin} {side}", bucket)
        row["coin"] = coin
        row["side"] = side
        coin_side_rows.append(row)
    coin_side_rows.sort(key=lambda row: (row["net_pnl"], -row["count"], row["label"]))

    short_row = next((row for row in side_rows if row["label"] == "short"), None)
    long_row = next((row for row in side_rows if row["label"] == "long"), None)

    return {
        "summary": _finalize_bucket("all", summary),
        "by_side": side_rows,
        "by_source": source_rows[:source_limit],
        "by_exact_source": exact_source_rows[:source_limit],
        "by_source_side": source_side_rows[:source_limit],
        "by_exact_source_side": exact_source_side_rows[:source_limit],
        "by_coin_side": coin_side_rows[:coin_side_limit],
        "short_vs_long": {
            "short_trades": int(short_row["count"]) if short_row else 0,
            "short_net_pnl": float(short_row["net_pnl"]) if short_row else 0.0,
            "short_win_rate": float(short_row["win_rate"]) if short_row else 0.0,
            "long_trades": int(long_row["count"]) if long_row else 0,
            "long_net_pnl": float(long_row["net_pnl"]) if long_row else 0.0,
            "long_win_rate": float(long_row["win_rate"]) if long_row else 0.0,
        },
    }


def evaluate_side_source_policy(
    trades: Iterable[Dict],
    *,
    side: str,
    source_key: str | None = None,
    coin: str | None = None,
    min_trades: int,
    degrade_win_rate: float,
    block_win_rate: float,
    block_net_pnl: float,
    exact_source: bool = True,
) -> Dict:
    """Evaluate a performance policy for a side, optionally scoped by source/coin."""
    normalized_side = str(side or "").strip().lower()
    normalized_coin = str(coin or "").strip().upper()
    normalized_source = str(source_key or "").strip().lower()
    filtered: List[Dict] = []

    for trade in trades or []:
        # ★ Tainted-trade fix: skip artefacts of fixed upstream bugs.
        if _is_trade_tainted(trade):
            continue
        trade_side = str(trade.get("side", "") or "").strip().lower()
        if normalized_side and trade_side != normalized_side:
            continue
        if normalized_coin:
            trade_coin = str(trade.get("coin", "") or "").strip().upper()
            if trade_coin != normalized_coin:
                continue
        if normalized_source:
            trade_source = _trade_source_key(trade) if exact_source else _trade_source_label(trade)
            if trade_source != normalized_source:
                continue
        filtered.append(trade)

    analytics = compute_trade_analytics(filtered, source_limit=8)
    summary = analytics["summary"]
    count = int(summary.get("count", 0) or 0)
    win_rate = float(summary.get("win_rate", 0.0) or 0.0)
    net_pnl = float(summary.get("net_pnl", 0.0) or 0.0)
    metrics = {"count": count, "win_rate": win_rate, "net_pnl": net_pnl}

    scope_parts = []
    if normalized_coin:
        scope_parts.append(normalized_coin)
    if normalized_source:
        scope_parts.append(normalized_source)
    scope_parts.append(normalized_side or "side")
    scope = " ".join(scope_parts)

    if count < int(min_trades):
        return {
            "status": "insufficient",
            "reason": f"Need {min_trades} closed {scope} trades before policy activates",
            "metrics": metrics,
            "source": normalized_source or "all",
            "side": normalized_side,
            "coin": normalized_coin,
            "scope": scope,
        }
    if win_rate < float(block_win_rate) and net_pnl <= float(block_net_pnl):
        return {
            "status": "blocked",
            "reason": (
                f"Recent {scope} trades are underperforming ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": metrics,
            "source": normalized_source or "all",
            "side": normalized_side,
            "coin": normalized_coin,
            "scope": scope,
        }
    if win_rate < float(degrade_win_rate) and net_pnl < 0:
        return {
            "status": "degraded",
            "reason": (
                f"Recent {scope} trades need caution ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": metrics,
            "source": normalized_source or "all",
            "side": normalized_side,
            "coin": normalized_coin,
            "scope": scope,
        }
    return {
        "status": "healthy",
        "reason": (
            f"{scope} healthy enough ({count} trades, "
            f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
        ),
        "metrics": metrics,
        "source": normalized_source or "all",
        "side": normalized_side,
        "coin": normalized_coin,
        "scope": scope,
    }


def source_status_from_pvalue(*, count, win_rate, net_pnl, min_trades,
                              degrade_win_rate, block_win_rate, block_net_pnl, pvalue):
    """Apply the source performance thresholds to already observed statistics."""
    if count < int(min_trades):
        return "insufficient"
    significant = pvalue is None or pvalue < 0.20
    if win_rate < float(block_win_rate) and net_pnl <= float(block_net_pnl) and significant:
        return "blocked"
    if win_rate < float(degrade_win_rate) and net_pnl < 0 and significant:
        return "degraded"
    return "healthy"


def source_performance_status(*, count, win_rate, net_pnl, min_trades,
                              degrade_win_rate, block_win_rate, block_net_pnl):
    """Classify exact decision-time source aggregates without reading trade history."""
    if count < int(min_trades):
        return "insufficient", None
    pvalue = None
    try:
        from src.analysis.strategy_scorer import _binomial_pvalue_two_sided

        pvalue = _binomial_pvalue_two_sided(int(round(win_rate * count)), count, 0.5)
    except Exception:
        pass
    return source_status_from_pvalue(
        count=count, win_rate=win_rate, net_pnl=net_pnl, min_trades=min_trades,
        degrade_win_rate=degrade_win_rate, block_win_rate=block_win_rate,
        block_net_pnl=block_net_pnl, pvalue=pvalue,
    ), pvalue


def evaluate_source_policy(
    trades: Iterable[Dict],
    *,
    source_label: str,
    min_trades: int,
    degrade_win_rate: float,
    block_win_rate: float,
    block_net_pnl: float,
) -> Dict:
    normalized = _normalize_source_label(source_label)
    # ★ Tainted-trade fix: exclude trades flagged as artefacts of fixed
    # bugs.  compute_trade_analytics also filters, but this filter
    # bounds the source-label lookup too.
    source_trades = [
        trade for trade in (trades or [])
        if _trade_source_label(trade) == normalized and not _is_trade_tainted(trade)
    ]
    analytics = compute_trade_analytics(source_trades, source_limit=8)
    summary = analytics["summary"]
    count = int(summary.get("count", 0) or 0)
    win_rate = float(summary.get("win_rate", 0.0) or 0.0)
    net_pnl = float(summary.get("net_pnl", 0.0) or 0.0)
    metrics = {"count": count, "win_rate": win_rate, "net_pnl": net_pnl}

    status, pvalue = source_performance_status(
        **metrics, min_trades=min_trades, degrade_win_rate=degrade_win_rate,
        block_win_rate=block_win_rate, block_net_pnl=block_net_pnl,
    )
    if status == "insufficient":
        return {
            "status": "insufficient",
            "reason": f"Need {min_trades} closed {normalized} trades before policy activates",
            "metrics": metrics,
            "source": normalized,
        }

    metrics["win_rate_pvalue"] = round(pvalue, 4) if pvalue is not None else None
    if status == "blocked":
        return {
            "status": "blocked",
            "reason": (
                f"Recent {normalized} trades are underperforming ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f}, "
                f"p={pvalue:.3f})" if pvalue is not None else
                f"Recent {normalized} trades are underperforming ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": metrics,
            "source": normalized,
        }
    if status == "degraded":
        return {
            "status": "degraded",
            "reason": (
                f"Recent {normalized} trades need caution ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f}, "
                f"p={pvalue:.3f})" if pvalue is not None else
                f"Recent {normalized} trades need caution ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": metrics,
            "source": normalized,
        }
    return {
        "status": "healthy",
        "reason": (
            f"{normalized} healthy enough ({count} trades, "
            f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
        ),
        "metrics": metrics,
        "source": normalized,
    }


def compute_live_paper_drift(
    *,
    closed_trades: Iterable[Dict],
    open_trades: Iterable[Dict],
    audit_rows: Iterable[Mapping],
    live_source_orders_today: Mapping[str, object] | None = None,
    source_limit: int = 8,
) -> Dict:
    by_source = defaultdict(
        lambda: {
            "paper_open": 0,
            "paper_closed": 0,
            "paper_net_pnl": 0.0,
            "audit_approved": 0,
            "audit_rejected": 0,
            "live_entries_today": 0,
            "reject_reasons": Counter(),
        }
    )
    by_side = defaultdict(
        lambda: {
            "paper_open": 0,
            "paper_closed": 0,
            "paper_net_pnl": 0.0,
            "audit_approved": 0,
            "audit_rejected": 0,
        }
    )
    summary = {
        "paper_open_positions": 0,
        "paper_closed_trades": 0,
        "paper_net_pnl": 0.0,
        "audit_approved": 0,
        "audit_rejected": 0,
        "live_entries_today": 0,
        "live_sources_active": 0,
        "paper_sources_realized": 0,
    }

    for trade in open_trades or []:
        source = _trade_source_label(trade)
        side = str(trade.get("side", "") or "unknown").strip().lower() or "unknown"
        by_source[source]["paper_open"] += 1
        by_side[side]["paper_open"] += 1
        summary["paper_open_positions"] += 1

    for trade in closed_trades or []:
        source = _trade_source_label(trade)
        side = str(trade.get("side", "") or "unknown").strip().lower() or "unknown"
        pnl = _coerce_float(trade.get("pnl", 0.0))
        by_source[source]["paper_closed"] += 1
        by_source[source]["paper_net_pnl"] += pnl
        by_side[side]["paper_closed"] += 1
        by_side[side]["paper_net_pnl"] += pnl
        summary["paper_closed_trades"] += 1
        summary["paper_net_pnl"] += pnl

    for row in audit_rows or []:
        action = str(row.get("action", "") or "").strip().lower()
        source = _normalize_source_label(row.get("source"))
        side = str(row.get("side", "") or "unknown").strip().lower() or "unknown"
        if action == "signal_approved":
            by_source[source]["audit_approved"] += 1
            by_side[side]["audit_approved"] += 1
            summary["audit_approved"] += 1
        elif action == "signal_rejected":
            by_source[source]["audit_rejected"] += 1
            by_side[side]["audit_rejected"] += 1
            summary["audit_rejected"] += 1
            details = row.get("details") or {}
            if isinstance(details, str):
                try:
                    details = json.loads(details or "{}")
                except Exception:
                    details = {}
            reason = str((details or {}).get("reason", "") or "").strip()
            if reason:
                by_source[source]["reject_reasons"][reason] += 1

    live_source_orders_today = dict(live_source_orders_today or {})
    for source_key, value in live_source_orders_today.items():
        source = _normalize_source_label(source_key)
        count = int(_coerce_float(value, 0.0))
        by_source[source]["live_entries_today"] += count
        summary["live_entries_today"] += count

    source_rows = []
    for label, bucket in by_source.items():
        if not any(
            bucket[key]
            for key in ("paper_open", "paper_closed", "audit_approved", "audit_rejected", "live_entries_today")
        ):
            continue
        top_reject_reason = ""
        if bucket["reject_reasons"]:
            top_reject_reason = bucket["reject_reasons"].most_common(1)[0][0]
        source_rows.append(
            {
                "label": label,
                "paper_open": int(bucket["paper_open"]),
                "paper_closed": int(bucket["paper_closed"]),
                "paper_net_pnl": round(float(bucket["paper_net_pnl"]), 4),
                "audit_approved": int(bucket["audit_approved"]),
                "audit_rejected": int(bucket["audit_rejected"]),
                "live_entries_today": int(bucket["live_entries_today"]),
                "top_reject_reason": top_reject_reason,
            }
        )
    source_rows.sort(
        key=lambda row: (
            row["live_entries_today"],
            row["paper_closed"],
            row["audit_approved"],
            row["paper_net_pnl"],
        ),
        reverse=True,
    )

    side_rows = []
    for label, bucket in by_side.items():
        if not any(bucket.values()):
            continue
        side_rows.append(
            {
                "label": label,
                "paper_open": int(bucket["paper_open"]),
                "paper_closed": int(bucket["paper_closed"]),
                "paper_net_pnl": round(float(bucket["paper_net_pnl"]), 4),
                "audit_approved": int(bucket["audit_approved"]),
                "audit_rejected": int(bucket["audit_rejected"]),
            }
        )
    side_rows.sort(key=lambda row: row["label"])

    summary["paper_net_pnl"] = round(float(summary["paper_net_pnl"]), 4)
    summary["paper_sources_realized"] = sum(1 for row in source_rows if row["paper_closed"] > 0)
    summary["live_sources_active"] = sum(1 for row in source_rows if row["live_entries_today"] > 0)
    summary["approval_gap"] = int(summary["audit_approved"] - summary["live_entries_today"])

    return {
        "summary": summary,
        "by_source": source_rows[:source_limit],
        "by_side": side_rows,
    }


def _evaluate_side_policy(
    trades: Iterable[Dict],
    *,
    side_label: str,
    min_trades: int,
    degrade_win_rate: float,
    block_win_rate: float,
    block_net_pnl: float,
) -> Dict:
    """Side-agnostic implementation. ``evaluate_short_side_policy`` and
    ``evaluate_long_side_policy`` are thin wrappers that pin ``side_label``.

    The short/long-hardening machinery is now symmetric: previously only the
    short side had a "recent N trades are losing -> block/degrade new entries"
    gate, which combined with naturally long-leaning signal sources to push
    the bot toward 88-90% long. Long hardening uses the same logic against
    long history to break that asymmetry.
    """
    side_label = (side_label or "").strip().lower()
    if side_label not in {"long", "short"}:
        raise ValueError(f"side_label must be 'long' or 'short', got {side_label!r}")

    analytics = compute_trade_analytics(trades, source_limit=8)
    side_row = next((row for row in analytics["by_side"] if row["label"] == side_label), None)
    if not side_row:
        return {
            "status": "insufficient",
            "reason": f"No closed {side_label} trades yet",
            "metrics": {"count": 0, "win_rate": 0.0, "net_pnl": 0.0},
        }

    count = int(side_row["count"])
    win_rate = float(side_row["win_rate"])
    net_pnl = float(side_row["net_pnl"])
    if count < int(min_trades):
        return {
            "status": "insufficient",
            "reason": f"Need {min_trades} closed {side_label}s before policy activates",
            "metrics": {"count": count, "win_rate": win_rate, "net_pnl": net_pnl},
        }
    if win_rate < float(block_win_rate) and net_pnl <= float(block_net_pnl):
        return {
            "status": "blocked",
            "reason": (
                f"Recent {side_label}s are underperforming ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": {"count": count, "win_rate": win_rate, "net_pnl": net_pnl},
        }
    if win_rate < float(degrade_win_rate) and net_pnl < 0:
        return {
            "status": "degraded",
            "reason": (
                f"Recent {side_label}s need caution ({count} trades, "
                f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
            ),
            "metrics": {"count": count, "win_rate": win_rate, "net_pnl": net_pnl},
        }
    return {
        "status": "healthy",
        "reason": (
            f"{side_label.capitalize()} side healthy enough ({count} trades, "
            f"win rate {win_rate:.0%}, net {net_pnl:.2f})"
        ),
        "metrics": {"count": count, "win_rate": win_rate, "net_pnl": net_pnl},
    }


def evaluate_short_side_policy(
    trades: Iterable[Dict],
    *,
    min_trades: int,
    degrade_win_rate: float,
    block_win_rate: float,
    block_net_pnl: float,
) -> Dict:
    return _evaluate_side_policy(
        trades,
        side_label="short",
        min_trades=min_trades,
        degrade_win_rate=degrade_win_rate,
        block_win_rate=block_win_rate,
        block_net_pnl=block_net_pnl,
    )


def evaluate_long_side_policy(
    trades: Iterable[Dict],
    *,
    min_trades: int,
    degrade_win_rate: float,
    block_win_rate: float,
    block_net_pnl: float,
) -> Dict:
    return _evaluate_side_policy(
        trades,
        side_label="long",
        min_trades=min_trades,
        degrade_win_rate=degrade_win_rate,
        block_win_rate=block_win_rate,
        block_net_pnl=block_net_pnl,
    )
