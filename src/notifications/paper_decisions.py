"""Bounded paper decision digests, outside the exit and admission paths."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
import json
import logging
import time

LOG = logging.getLogger(__name__)
CURSOR = "paper_decision_digest_end"


def explain(metadata):
    check = metadata.get("hourly_check") or (metadata.get("planned_stop") or {}).get("hourly_check")
    if not check:
        return ""
    return ("Firewall approved; price checks fresh. "
            f"Hourly volatility {check['hourly_sigma']:.2%}, size {check['factor']:.0%} of risk cap. "
            f"Recent bullish SMA24 signal: {'yes' if check['long_signal'] else 'no'}.")


def reason(status, detail):
    # Never echo raw provider errors, wallet identifiers or arbitrary signal text.
    detail = (detail or "").lower()
    if "six hours" in detail:
        return "Six-hour short cooldown after loss"
    if "sma24" in detail:
        return "Conflicting SMA24 signal"
    if "conflicting long" in detail:
        return "Opposing eligible strategies"
    if any(word in detail for word in ("stale", "price check", "volatility", "hourly", "fresh check")):
        return "Missing or stale risk evidence"
    if status == "copy_prescreen_rejected" and "underperform" in detail:
        return "Copy trading below performance threshold"
    if "underperform" in detail:
        return "Recent performance below threshold"
    if "market read" in detail:
        return "Market direction conflict"
    if "imbalance" in detail:
        return "Directional concentration"
    if "rotation" in detail:
        return "Replacement deferred"
    if "paused" in detail:
        return "Source paused"
    return "Other risk or execution filters"


def message(start, end, accepted, rejected):
    if not accepted and not rejected:
        return ""
    rows = [f"<b>Paper decisions | {start:%d %b %H:%M} to {end:%H:%M} UTC</b>",
            f"Accepted: {len(accepted)} | Rejected: {sum(rejected.values())}"]
    for entry in accepted[:6]:
        meta = json.loads(entry["metadata"]) if isinstance(entry["metadata"], str) else entry["metadata"]
        name = escape(str(meta.get("strategy_type") or "signal")[:35])
        rows.append(f"{escape(entry['coin'][:15])} {escape(entry['side'])} / {name}: {explain(meta)}")
    rows.extend(f"{n} / {why}" for why, n in rejected.most_common())
    return "\n".join(rows)


def digest(db, send, now):
    # Allow the last cycle to finish recording decisions before reading the hour.
    end = (now - timedelta(minutes=5)).replace(minute=0, second=0, microsecond=0)
    previous = db.get_bot_state(CURSOR)
    if previous and previous >= end.isoformat():
        return
    start = end - timedelta(hours=1)
    window = (start.isoformat(), end.isoformat())
    with db.get_connection(for_read=True) as conn:
        accepted = conn.execute("SELECT coin,side,metadata FROM paper_trades "
                                "WHERE opened_at>=? AND opened_at<? ORDER BY opened_at", window).fetchall()
        rejected = Counter()
        for row in conn.execute(
                "SELECT final_status,rejection_reason FROM decision_snapshots WHERE created_at>=? AND created_at<? "
                "AND paper_trade_id IS NULL AND (final_status LIKE '%rejected' OR final_status='paper_open_failed')",
                window).fetchall():
            rejected[reason(row["final_status"], row["rejection_reason"])] += 1
    text = message(start, end, accepted, rejected)
    if text and not send(text):
        return
    if not db.set_bot_state(CURSOR, end.isoformat()):
        LOG.warning("Paper digest timestamp not persisted")


def run(running):
    from src.data import database as db
    from src.notifications import telegram_bot
    while running():
        try:
            if telegram_bot.is_configured():
                digest(db, telegram_bot._send_message, datetime.now(timezone.utc))
        except Exception as exc:
            LOG.warning("Paper decision digest unavailable (%s)", type(exc).__name__)
        time.sleep(300)
