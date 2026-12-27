"""
Reporting Module
Generates human-readable reports on trader research, strategy performance,
paper trading results, and self-improvement metrics.
"""
import logging
import os
from datetime import datetime, timezone

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.core.price_text import price_text
from src.data import database as db

logger = logging.getLogger(__name__)


def _text(value, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _num(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class Reporter:
    """Generates reports and summaries."""

    def __init__(self):
        os.makedirs(config.REPORTS_DIR, exist_ok=True)

    def generate_daily_report(self) -> str:
        """Generate a comprehensive daily report as markdown."""
        now = datetime.now(timezone.utc)
        report = []
        report.append("# Hyperliquid Research Bot - Daily Report")
        report.append(f"**Generated:** {now.strftime('%Y-%m-%d %H:%M UTC')}\n")

        # 1. Trader Overview
        report.append("## Tracked Traders")
        traders = db.get_active_traders()
        report.append(f"Currently tracking **{len(traders)}** traders.\n")

        if traders:
            report.append("| Rank | Address | Account Value | Total PnL | Win Rate | Trades |")
            report.append("|------|---------|--------------|-----------|----------|--------|")
            for i, t in enumerate(traders[:20], 1):
                addr = f"{t['address'][:6]}...{t['address'][-4:]}"
                report.append(
                    f"| {i} | `{addr}` | ${t['account_value']:,.0f} | "
                    f"${t['total_pnl']:,.0f} | {t['win_rate']*100:.1f}% | {t['trade_count']} |"
                )
        report.append("")

        # 2. Strategy Rankings
        report.append("## Strategy Rankings")
        strategies = db.get_active_strategies()
        report.append(f"**{len(strategies)}** active strategies being tracked.\n")

        if strategies:
            report.append("| Rank | Strategy | Type | Score | PnL | Win Rate |")
            report.append("|------|----------|------|-------|-----|----------|")
            for i, s in enumerate(strategies[:15], 1):
                report.append(
                    f"| {i} | {s['name'][:30]} | {s['strategy_type']} | "
                    f"{s['current_score']:.3f} | ${s['total_pnl']:,.0f} | {s['win_rate']*100:.1f}% |"
                )
        report.append("")

        # 3. Paper Trading Performance
        report.append("## Paper Trading Performance")
        account = db.get_paper_account()
        if account:
            roi = ((account['balance'] / config.PAPER_TRADING_INITIAL_BALANCE) - 1) * 100
            wr = (account['winning_trades'] / account['total_trades'] * 100
                  if account['total_trades'] > 0 else 0)
            report.append(f"- **Balance:** ${account['balance']:,.2f}")
            report.append(f"- **Total PnL:** ${account['total_pnl']:,.2f}")
            report.append(f"- **ROI:** {roi:+.2f}%")
            report.append(f"- **Total Trades:** {account['total_trades']}")
            report.append(f"- **Win Rate:** {wr:.1f}%")
        else:
            report.append("Paper trading not yet initialized.")
        report.append("")

        # Open positions
        open_trades = db.get_open_paper_trades()
        if open_trades:
            report.append("### Open Positions")
            report.append("| Coin | Side | Entry | Size | Leverage | SL | TP |")
            report.append("|------|------|-------|------|----------|----|----|")
            for t in open_trades:
                coin = _text(t.get("coin"), "?")
                side = _text(t.get("side"), "?").upper()
                report.append(
                    f"| {coin} | {side} | ${price_text(_num(t.get('entry_price')))} | "
                    f"{_num(t.get('size')):.4f} | {_num(t.get('leverage'), 1):g}x | "
                    f"${price_text(_num(t.get('stop_loss')))} | "
                    f"${price_text(_num(t.get('take_profit')))} |"
                )
            report.append("")

        # Recent closed trades
        closed = db.get_paper_trade_history(limit=10)
        if closed:
            report.append("### Recent Closed Trades")
            report.append("| Coin | Side | Entry | Exit | PnL | Leverage |")
            report.append("|------|------|-------|------|-----|----------|")
            for t in closed:
                coin = _text(t.get("coin"), "?")
                side = _text(t.get("side"), "?").upper()
                pnl = _num(t.get("pnl"))
                pnl_str = f"${pnl:+,.2f}" if pnl else "$0"
                report.append(
                    f"| {coin} | {side} | ${price_text(_num(t.get('entry_price')))} | "
                    f"${price_text(_num(t.get('exit_price')))} | {pnl_str} | "
                    f"{_num(t.get('leverage'), 1):g}x |"
                )
            report.append("")

        # 4. Strategy type distribution
        report.append("## Strategy Type Distribution")
        if strategies:
            type_counts = {}
            type_avg_scores = {}
            for s in strategies:
                st = s["strategy_type"]
                type_counts[st] = type_counts.get(st, 0) + 1
                type_avg_scores.setdefault(st, []).append(s["current_score"])

            report.append("| Strategy Type | Count | Avg Score |")
            report.append("|--------------|-------|-----------|")
            for st, count in sorted(type_counts.items(), key=lambda x: -x[1]):
                avg = sum(type_avg_scores[st]) / len(type_avg_scores[st])
                report.append(f"| {st} | {count} | {avg:.3f} |")
        report.append("")

        # 5. Self-improvement metrics
        report.append("## Self-Improvement Metrics")
        report.append(
            "The bot tracks strategy scores over time. Strategies that consistently "
            "perform well get higher scores, while underperformers are automatically "
            "deactivated."
        )
        report.append(f"- **Minimum active score:** {config.MIN_STRATEGY_SCORE}")
        report.append("")

        report_text = "\n".join(report)

        # Save to file
        filename = f"report_{now.strftime('%Y%m%d_%H%M')}.md"
        filepath = os.path.join(config.REPORTS_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)

        logger.info(f"Daily report saved to {filepath}")
        return report_text

    def print_live_status(self) -> str:
        """Print a compact live status summary for terminal output."""
        account = db.get_paper_account()
        traders = db.get_active_traders()
        strategies = db.get_active_strategies()
        open_trades = db.get_open_paper_trades()

        lines = []
        lines.append("=" * 60)
        lines.append("  HYPERLIQUID RESEARCH BOT - LIVE STATUS")
        lines.append(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        lines.append("=" * 60)

        if account:
            roi = ((account['balance'] / config.PAPER_TRADING_INITIAL_BALANCE) - 1) * 100
            lines.append(f"  Paper Balance: ${account['balance']:,.2f} ({roi:+.1f}% ROI)")
            lines.append(f"  Paper PnL:     ${account['total_pnl']:,.2f}")

        lines.append(f"  Tracked Traders:    {len(traders)}")
        lines.append(f"  Active Strategies:  {len(strategies)}")
        lines.append(f"  Open Positions:     {len(open_trades)}")

        if strategies:
            top = strategies[0]
            lines.append(f"  Top Strategy:       {top['strategy_type']} (score={top['current_score']:.3f})")

        lines.append("=" * 60)

        status = "\n".join(lines)
        return status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    db.init_db()
    reporter = Reporter()
    print(reporter.print_live_status())
