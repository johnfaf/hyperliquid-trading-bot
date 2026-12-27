"""
What closed trades say: which source they belong to, what they returned, and
whether they show that their source loses money.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional

ONE_TRY_SIZE = 0.5  # of the usual size: the one small paper trade a day that tests whether a pause still holds


def _coerce_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def trade_metadata(trade: Dict) -> Dict:
    """The notes of a trade, which the database may return as text."""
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
    meta = trade_metadata(trade)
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
    meta = trade_metadata(trade)
    return _normalize_source_label(
        meta.get("source_key")
        or meta.get("source")
        or trade.get("source")
        or trade.get("strategy_type")
        or "unknown"
    )


def _trade_source_key(trade: Dict) -> str:
    """Return the exact source key, preserving trader/strategy identity."""
    meta = trade_metadata(trade)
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


def trade_return(trade: Mapping) -> Optional[float]:
    """The result of a closed trade after costs, as a share of the amount it moved.  None when the row does not say."""
    moved = (_coerce_float(trade.get("entry_price")) * abs(_coerce_float(trade.get("size")))
             * max(_coerce_float(trade.get("leverage"), 1.0), 1.0))
    return _coerce_float(trade["pnl"]) / moved if moved > 0 and trade.get("pnl") is not None else None


def return_stats(returns: Iterable[float]) -> Dict:
    """How many results there are, their average, and how far chance may have moved that average (standard error)."""
    values = [float(value) for value in returns]
    if not values:
        return {"count": 0, "avg_return": 0.0, "error": 0.0}
    average = statistics.fmean(values)
    return {"count": len(values), "avg_return": average,
            "error": statistics.pstdev(values, average) / math.sqrt(len(values))}


def money_verdict(*, count: int, avg_return: float, error: float, judge_after: int, losing_t: float) -> str:
    """Whether finished trades show that their source loses money: "insufficient", "losing" or "healthy".

    Money decides, not how often a source won.  With this bot's stops and targets 38 to 40 of 100 trades win, so the
    earlier rules, which asked for 40 to 50, stopped every source after a few dozen trades.  "losing" takes
    ``judge_after`` trades and an average more than ``losing_t`` standard errors below zero.  The test on prices since
    2020 is in docs/entry-rules.md.
    """
    if count < judge_after:
        return "insufficient"
    return "losing" if avg_return < -losing_t * error else "healthy"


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
