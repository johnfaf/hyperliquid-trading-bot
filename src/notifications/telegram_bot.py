"""
Telegram Bot for Trade Signal Notifications
Sends alerts when the bot opens/closes trades, detects strong signals,
or finds interesting market conditions.
Uses Telegram Bot API directly — no extra packages needed.
"""
import html
import os
import logging
import requests
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_TELEGRAM_SUBSYSTEM = "telegram"
_MAX_SEND_RETRIES = max(1, int(os.environ.get("TELEGRAM_SEND_RETRIES", "3")))
_RETRY_BASE_DELAY_S = max(0.2, float(os.environ.get("TELEGRAM_SEND_RETRY_BASE_S", "0.8")))
_failure_streak = 0
_MAX_FAILURE_STREAK = 100  # Cap to prevent unbounded growth
_last_failure_ts: float = 0.0  # Auto-reset streak after extended silence
_FAILURE_RESET_WINDOW_S = 300.0  # 5 minutes without sends → reset streak


def _load_credentials() -> tuple:
    """Load Telegram credentials lazily from environment."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    api = f"https://api.telegram.org/bot{token}" if token else ""
    return token, chat_id, api


def _report_health(success: bool, reason: str = "") -> None:
    """Report Telegram subsystem health to the shared registry (best effort)."""
    try:
        from src.core.health_registry import registry, SubsystemState
    except Exception:
        return

    try:
        registry.register(_TELEGRAM_SUBSYSTEM, affects_trading=False)
        if success:
            registry.set_status(
                _TELEGRAM_SUBSYSTEM,
                SubsystemState.HEALTHY,
                reason="",
                dependency_ready=True,
                startup_status="READY",
            )
            registry.heartbeat(_TELEGRAM_SUBSYSTEM)
            return
        state = SubsystemState.DEGRADED if _failure_streak < 3 else SubsystemState.FAILED
        registry.set_status(
            _TELEGRAM_SUBSYSTEM,
            state,
            reason=reason[:200],
            dependency_ready=False,
            startup_status="ERROR",
        )
    except Exception:
        return


def heartbeat() -> None:
    """Refresh Telegram subsystem heartbeat without changing its current state."""
    try:
        from src.core.health_registry import registry
    except Exception:
        return

    try:
        registry.register(_TELEGRAM_SUBSYSTEM, affects_trading=False)
        registry.heartbeat(_TELEGRAM_SUBSYSTEM)
    except Exception:
        return


def is_configured() -> bool:
    """Check if Telegram credentials are set."""
    token, chat_id, _ = _load_credentials()
    return bool(token and chat_id)


def _send_message(text: str, parse_mode: str = "HTML", disable_preview: bool = True) -> bool:
    """Send a message via Telegram Bot API."""
    global _failure_streak, _last_failure_ts

    token, chat_id, telegram_api = _load_credentials()
    if not (token and chat_id and telegram_api):
        return False

    last_error = "unknown"
    for attempt in range(1, _MAX_SEND_RETRIES + 1):
        try:
            resp = requests.post(
                f"{telegram_api}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": disable_preview,
                },
                timeout=10,
                allow_redirects=False,
            )
            if resp.status_code == 200:
                _failure_streak = 0
                _report_health(success=True)
                return True

            last_error = f"http_{resp.status_code}"
            transient = resp.status_code == 429 or resp.status_code >= 500
            if transient and attempt < _MAX_SEND_RETRIES:
                wait = _RETRY_BASE_DELAY_S * (2 ** (attempt - 1))
                logger.warning(
                    "Telegram send transient failure (%s) attempt %d/%d; retrying in %.1fs",
                    resp.status_code,
                    attempt,
                    _MAX_SEND_RETRIES,
                    wait,
                )
                time.sleep(wait)
                continue

            logger.warning("Telegram send failed: %s", last_error)
            break
        except Exception as e:
            last_error = type(e).__name__
            if attempt < _MAX_SEND_RETRIES:
                wait = _RETRY_BASE_DELAY_S * (2 ** (attempt - 1))
                logger.warning(
                    "Telegram send error attempt %d/%d; retrying in %.1fs: %s",
                    attempt,
                    _MAX_SEND_RETRIES,
                    wait,
                    last_error,
                )
                time.sleep(wait)
                continue
            logger.warning("Telegram send error: %s", last_error)

    # Cap streak and record timestamp for time-based decay
    now = time.time()
    if _last_failure_ts > 0 and (now - _last_failure_ts) > _FAILURE_RESET_WINDOW_S:
        _failure_streak = 0  # Reset after prolonged silence
    _failure_streak = min(_failure_streak + 1, _MAX_FAILURE_STREAK)
    _last_failure_ts = now  # noqa: F841 – used on next call
    _report_health(success=False, reason=f"send_failure_streak={_failure_streak} last_error={last_error}")
    return False


# ─── Notification Templates ──────────────────────────────────

def notify_trade_opened(trade: Dict, source: str = "strategy"):
    """Notify when a new paper trade is opened."""
    emoji = "🟢" if trade.get("side") == "long" else "🔴"
    leverage = trade.get("leverage", 1)
    confidence = trade.get("confidence", 0)

    text = (
        f"{emoji} <b>NEW TRADE OPENED</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Coin:</b> {trade.get('coin', '?')}\n"
        f"<b>Side:</b> {trade.get('side', '?').upper()}\n"
        f"<b>Entry:</b> ${trade.get('entry_price', trade.get('price', 0)):,.4f}\n"
        f"<b>Size:</b> {trade.get('size', 0):.4f}\n"
        f"<b>Leverage:</b> {leverage}x\n"
        f"<b>SL:</b> ${trade.get('stop_loss', 0):,.4f}\n"
        f"<b>TP:</b> ${trade.get('take_profit', 0):,.4f}\n"
    )

    if confidence:
        text += f"<b>Confidence:</b> {confidence:.0%}\n"

    if isinstance(trade.get("metadata"), dict):
        from src.notifications.paper_decisions import explain
        rationale = explain(trade["metadata"])
        if rationale:
            text += f"<b>Paper only:</b> {rationale}\n"

    if source == "copy":
        text += f"<b>Source:</b> Copy trade from {trade.get('source_trader', '?')}\n"
    elif source == "strategy":
        text += f"<b>Strategy:</b> {trade.get('strategy_type', '?')}\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"

    _send_message(text)


def notify_trade_closed(trade: Dict, exit_price: float, pnl: float, reason: str = ""):
    """Notify when a trade is closed."""
    emoji = "💰" if pnl > 0 else "💸"
    pnl_pct = ""
    if trade.get("entry_price") and trade["entry_price"] > 0:
        leverage = trade.get("leverage", 1)
        if trade.get("side") == "long":
            pct = ((exit_price - trade["entry_price"]) / trade["entry_price"]) * 100 * leverage
        else:
            pct = ((trade["entry_price"] - exit_price) / trade["entry_price"]) * 100 * leverage
        pnl_pct = f" ({pct:+.2f}%)"

    reason_labels = {
        "stop_loss": "🛑 Stop Loss",
        "take_profit": "🎯 Take Profit",
        "trailing_stop": "📈 Trailing Stop",
        "time_exit_24h": "⏰ Time Exit (24h)",
        "copy_close": "👤 Source Exited",
    }
    reason_text = reason_labels.get(reason, reason or "Manual")

    text = (
        f"{emoji} <b>TRADE CLOSED</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Coin:</b> {trade.get('coin', '?')}\n"
        f"<b>Side:</b> {trade.get('side', '?').upper()}\n"
        f"<b>Entry:</b> ${trade.get('entry_price', 0):,.4f}\n"
        f"<b>Exit:</b> ${exit_price:,.4f}\n"
        f"<b>PnL:</b> ${pnl:+,.2f}{pnl_pct}\n"
        f"<b>Reason:</b> {reason_text}\n"
        f"\n⏰ {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
    )

    _send_message(text)


def notify_market_bias(overview: Dict):
    """Notify about overall market directional bias."""
    bias = overview.get("overall_bias", "neutral")
    score = overview.get("overall_bias_score", 0)
    volume = overview.get("total_market_volume", 0)

    if bias == "neutral":
        return  # Don't spam on neutral

    emoji = "🐂" if bias == "bullish" else "🐻"

    bullish = overview.get("bullish_coins", [])
    bearish = overview.get("bearish_coins", [])

    text = (
        f"{emoji} <b>MARKET BIAS: {bias.upper()}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Bias Score:</b> {score:+.4f}\n"
        f"<b>24h Volume:</b> ${volume:,.0f}\n"
    )

    if bullish:
        text += f"<b>Bullish:</b> {', '.join(bullish)}\n"
    if bearish:
        text += f"<b>Bearish:</b> {', '.join(bearish)}\n"

    # Per-coin breakdown
    coins = overview.get("coins", {})
    if coins:
        text += "\n<b>Coin Details:</b>\n"
        for coin, data in list(coins.items())[:7]:
            cb = data.get("directional_bias", "?")
            chg = data.get("avg_price_change_pct", 0)
            vol = data.get("total_volume_24h", 0)
            icon = "🟢" if cb == "bullish" else "🔴" if cb == "bearish" else "⚪"
            text += f"{icon} {coin}: {chg:+.2f}% | Vol: ${vol:,.0f}\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"

    _send_message(text)


def notify_cycle_summary(summary: Dict):
    """Notify with a cycle summary (sent every full research cycle)."""
    text = (
        f"📊 <b>CYCLE SUMMARY</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Balance:</b> ${summary.get('balance', 0):,.2f}\n"
        f"<b>Total PnL:</b> ${summary.get('total_pnl', 0):+,.2f}\n"
        f"<b>Unrealized:</b> ${summary.get('unrealized_pnl', 0):+,.2f}\n"
        f"<b>Equity:</b> ${summary.get('total_equity', 0):,.2f}\n"
        f"<b>ROI:</b> {summary.get('roi_pct', 0):+.2f}%\n"
        f"<b>Win Rate:</b> {summary.get('win_rate', 0):.0%}\n"
        f"<b>Open Positions:</b> {summary.get('open_positions', 0)}\n"
        f"<b>Total Trades:</b> {summary.get('total_trades', 0)}\n"
    )

    if summary.get("top_strategy"):
        text += f"\n<b>Top Strategy:</b> {summary['top_strategy']}\n"

    if summary.get("market_bias"):
        text += f"<b>Market Bias:</b> {summary['market_bias']}\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"

    _send_message(text)


def notify_runtime_incident(snapshot: Dict, resolved: bool = False):
    """Notify operators when runtime readiness changes materially."""
    checks = snapshot.get("checks", {}) if isinstance(snapshot, dict) else {}
    reasons = list(snapshot.get("reasons", []) or []) if isinstance(snapshot, dict) else []
    ready = bool(snapshot.get("ready", False)) if isinstance(snapshot, dict) else False
    live_ready = bool(snapshot.get("live_ready", False)) if isinstance(snapshot, dict) else False

    title = "RUNTIME RECOVERED" if resolved else "RUNTIME INCIDENT"
    emoji = "✅" if resolved else "🚨"
    text = (
        f"{emoji} <b>{title}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Ready:</b> {'YES' if ready else 'NO'}\n"
        f"<b>Live Ready:</b> {'YES' if live_ready else 'NO'}\n"
        f"<b>Live Requested:</b> {'YES' if checks.get('live_requested') else 'NO'}\n"
    )

    if reasons:
        text += "\n<b>Reasons:</b>\n"
        for reason in reasons[:6]:
            text += f"• {reason}\n"

    stale = checks.get("stale_trading_subsystems", []) or []
    at_risk = checks.get("at_risk_trading_subsystems", []) or []
    if stale:
        text += f"\n<b>Stale Trading Subsystems:</b> {', '.join(stale[:6])}\n"
    if at_risk:
        text += f"<b>At-Risk Trading Subsystems:</b> {', '.join(at_risk[:6])}\n"

    status_reason = checks.get("live_status_reason")
    if status_reason:
        text += f"<b>Live Status:</b> {status_reason}\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    _send_message(text)



def notify_live_margin_blocked(
    *,
    free_margin: float,
    perps_margin: float | None,
    spot_usdc: float | None,
    max_order_usd: float,
    zero_for_seconds: float = 0.0,
    resolved: bool = False,
) -> None:
    """Alert when live trading is quiet because free margin is exhausted."""
    title = "LIVE FREE MARGIN RESTORED" if resolved else "LIVE FREE MARGIN BLOCKED"
    emoji = "✅" if resolved else "🚫"
    text = (
        f"{emoji} <b>{title}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Free Margin:</b> ${float(free_margin or 0):,.2f}\n"
        f"<b>Perps Margin:</b> "
        f"{f'${float(perps_margin):,.2f}' if perps_margin is not None else 'n/a'}\n"
        f"<b>Spot USDC:</b> "
        f"{f'${float(spot_usdc):,.2f}' if spot_usdc is not None else 'n/a'}\n"
        f"<b>Live Order Cap:</b> ${float(max_order_usd or 0):,.2f}\n"
    )
    if zero_for_seconds > 0:
        text += f"<b>Zero Since:</b> {int(zero_for_seconds)}s\n"
    if resolved:
        text += "\nLive mirroring can resume.\n"
    else:
        text += "\nNew live entries will be skipped until free margin is available.\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    _send_message(text)

def notify_manual_close_detected(trade: Dict, exit_price: float):
    """Alert when reconcile finds an exchange position disappeared unexpectedly."""
    text = (
        f"\u26A0\uFE0F <b>MANUAL / EXTERNAL CLOSE DETECTED</b>\n"
        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
        f"<b>Coin:</b> {trade.get('coin', '?')}\n"
        f"<b>Side:</b> {str(trade.get('side', '?')).upper()}\n"
        f"<b>Entry:</b> ${float(trade.get('entry_price', 0) or 0):,.4f}\n"
        f"<b>Exchange Exit:</b> ${float(exit_price or 0):,.4f}\n"
        f"<b>Paper Trade ID:</b> {trade.get('id', trade.get('trade_id', '?'))}\n"
        f"<b>Reason:</b> exchange position missing during reconcile\n"
        f"\n\u23F0 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )
    _send_message(text)


def _write_local_kill_switch_log(payload: Dict) -> None:
    """★ M29 FIX: guaranteed-local fallback for kill-switch alerts.

    Telegram alerts are best-effort -- if Telegram is down or its creds
    are missing during a kill-switch event, an operator who SSHs in
    has no out-of-band record of when/why the switch tripped.  Append
    a JSONL row to ``data/kill_switch_log/YYYYMMDD.jsonl`` so the local
    filesystem always has the audit trail.  Errors here are swallowed
    -- we never want this fallback to itself block the kill switch.
    """
    try:
        import os
        import json as _json
        log_dir = os.path.join("data", "kill_switch_log")
        os.makedirs(log_dir, exist_ok=True)
        date_stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        log_path = os.path.join(log_dir, f"{date_stamp}.jsonl")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(_json.dumps(payload, default=str) + "\n")
    except Exception:
        pass


def notify_kill_switch_activated(reason: str, *, status_reason: str = "kill_switch_active") -> None:
    """Alert operators when the live kill switch trips.  C1.

    Emitted from every path that activates the sticky kill switch: manual
    invocation, rolling-window drawdown (S3), fast-cycle failure escalation
    (S7), and the external KILL_SWITCH file.  Failures to send are swallowed
    so the kill switch itself cannot be blocked by a misconfigured Telegram.

    ★ M29 FIX: always write a local JSONL row first so the audit trail
    survives a Telegram outage.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _write_local_kill_switch_log({
        "timestamp_utc": now_iso,
        "event": "kill_switch_activated",
        "reason": str(reason or "unspecified")[:500],
        "status_reason": str(status_reason or "kill_switch_active")[:200],
        "telegram_configured": bool(is_configured()),
    })

    if not is_configured():
        return
    text = (
        f"\U0001F6D1 <b>KILL SWITCH ACTIVATED</b>\n"
        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
        f"<b>Reason:</b> {str(reason or 'unspecified')[:180]}\n"
        f"<b>Status:</b> {str(status_reason or 'kill_switch_active')[:80]}\n"
        f"<b>Impact:</b> No new live orders will ship until the operator clears the sticky flag.\n"
        f"\n\u23F0 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )
    _send_message(text)


def notify_emergency_close_incomplete(detail: str) -> None:
    """Tell the operator an emergency close could not be confirmed."""
    if not is_configured():
        return
    _send_message(
        "\U0001F6A8 <b>EMERGENCY CLOSE NOT CONFIRMED</b>\n"
        f"{html.escape(str(detail)[:500])}\n"
        "<b>Action:</b> check the account on the exchange and close anything still open."
    )


def notify_entry_cancel_unconfirmed(reason: str) -> None:
    """Tell the operator the bot stopped with entry orders possibly still resting."""
    if not is_configured():
        return
    _send_message(
        "\U0001F6A8 <b>ENTRY ORDERS MAY STILL BE OPEN</b>\n"
        f"The bot is stopping ({html.escape(str(reason)[:180])}) and the exchange has not confirmed "
        "that its entry orders were cancelled.\n"
        "<b>Action:</b> check open orders on the exchange and cancel any entries."
    )


def notify_kill_switch_cleared(
    *, operator: str, previous_reason: Optional[str] = None,
    audit_reason: Optional[str] = None,
) -> None:
    """Alert operators when an authorised user clears the sticky kill switch.

    Counterpart to ``notify_kill_switch_activated``. The local JSONL
    audit log records every clear regardless of Telegram configuration
    so the trail is intact even if alerts are dropped.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _write_local_kill_switch_log({
        "timestamp_utc": now_iso,
        "event": "kill_switch_cleared",
        "operator": str(operator or "operator")[:100],
        "previous_reason": str(previous_reason or "")[:500],
        "audit_reason": str(audit_reason or "")[:500],
        "telegram_configured": bool(is_configured()),
    })
    if not is_configured():
        return
    text = (
        f"\u2705 <b>KILL SWITCH CLEARED</b>\n"
        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
        f"<b>Operator:</b> {str(operator or 'operator')[:80]}\n"
        f"<b>Previous reason:</b> {str(previous_reason or '(none)')[:180]}\n"
        f"<b>Audit reason:</b> {str(audit_reason or '(none)')[:180]}\n"
        f"<b>Impact:</b> Live entries can resume; the next safety check that fails will re-trip the switch.\n"
        f"\n\u23F0 {now_iso}"
    )
    _send_message(text)


def notify_strong_signal(coin: str, side: str, reasons: List[str], confidence: float):
    """Notify about a high-confidence convergence signal."""
    emoji = "⚡🟢" if side == "long" else "⚡🔴"

    text = (
        f"{emoji} <b>STRONG SIGNAL DETECTED</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Coin:</b> {coin}\n"
        f"<b>Direction:</b> {side.upper()}\n"
        f"<b>Confidence:</b> {confidence:.0%}\n"
        f"\n<b>Confluence Reasons:</b>\n"
    )

    for reason in reasons:
        text += f"  • {reason}\n"

    text += f"\n⏰ {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"

    _send_message(text)


def notify_trailing_stop_update(coin: str, side: str, old_sl: float, new_sl: float):
    """Notify when a trailing stop is updated."""
    text = (
        f"📈 <b>TRAILING STOP UPDATED</b>\n"
        f"<b>{coin}</b> {side.upper()}\n"
        f"SL: ${old_sl:,.4f} → ${new_sl:,.4f}\n"
    )
    _send_message(text)


def send_startup_message():
    """Send a message when the bot starts."""
    text = (
        f"🤖 <b>Hyperliquid Research Bot Started</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"Monitoring top traders, strategies, and\n"
        f"multi-exchange volume data.\n"
        f"\n⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )
    _send_message(text)


def send_test_message():
    """Send a test message to verify configuration."""
    if not is_configured():
        print("Telegram not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables.")
        return False
    return _send_message("✅ <b>Hyperliquid Bot</b> — Telegram notifications working!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if is_configured():
        print("Sending test message...")
        send_test_message()
    else:
        print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to test.")
