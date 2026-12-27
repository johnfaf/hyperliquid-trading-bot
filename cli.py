"""
CLI Entrypoints
===============
The command-line options, and the commands that do not need the running bot:
backtest on candles, candle cache, database check and repair, diagnosis.
"""
import argparse
import json

import config


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def run_candle_backtest(logger, args):
    """Run candle-based backtest."""
    from src.backtest.data_fetcher import DataFetcher
    from src.backtest.candle_backtester import CandleBacktester, CandleBacktestConfig

    fetcher = DataFetcher()
    cfg = CandleBacktestConfig(
        strategy=args.cbt_strategy,
        taker_fee_bps=float(config.PAPER_TRADING_TAKER_FEE_BPS),
    )
    use_cache = not args.cbt_no_cache

    if args.cbt_import:
        filepath = args.cbt_import
        if filepath.endswith(".json"):
            candles = fetcher.import_json(filepath, coin=args.cbt_coin, timeframe=args.cbt_timeframe)
        else:
            candles = fetcher.import_csv(filepath, coin=args.cbt_coin, timeframe=args.cbt_timeframe)
        if not candles:
            logger.error("No candles imported from %s", filepath)
            return
    elif args.cbt_multi:
        coins = [c.strip().upper() for c in args.cbt_multi.split(",")]
        bt = CandleBacktester(cfg)
        candle_sets = {}
        for coin in coins:
            logger.info("Fetching %s…", coin)
            data = fetcher.fetch_candles(
                coin, args.cbt_timeframe, start=args.cbt_start, end=args.cbt_end, use_cache=use_cache
            )
            if data:
                candle_sets[coin] = data
        results = bt.run_multi_coin(candle_sets, strategy=args.cbt_strategy)
        print(f"\n{'='*70}")
        print(f"  Multi-Coin Backtest: {args.cbt_strategy} | {args.cbt_timeframe}")
        print(f"{'='*70}")
        print(f"{'Coin':<8} {'Trades':>7} {'Win%':>7} {'PnL':>12} {'MaxDD':>8} {'Sharpe':>8} {'PF':>8}")
        print("-" * 70)
        for coin, r in sorted(results.items(), key=lambda x: x[1].total_pnl, reverse=True):
            print(f"{coin:<8} {r.total_trades:>7} {r.win_rate:>6.1f}% "
                  f"${r.total_pnl:>+10,.2f} {r.max_drawdown_pct:>7.1f}% "
                  f"{r.sharpe_ratio:>7.3f} {r.profit_factor:>7.2f}")
        total = sum(r.total_pnl for r in results.values())
        print(f"{'TOTAL':<8} {'':>7} {'':>7} ${total:>+10,.2f}")
        print("Each coin ran on its own account. For one shared account, use scripts.strategy_check.")
        return
    else:
        candles = fetcher.fetch_candles(
            args.cbt_coin, args.cbt_timeframe,
            start=args.cbt_start, end=args.cbt_end, use_cache=use_cache,
        )
        if not candles:
            logger.error("No candle data found for %s", args.cbt_coin)
            return

    # Parameter sweep
    if args.cbt_sweep:
        parts = args.cbt_sweep.split("=")
        param_name = parts[0]
        vals = parts[1].split(",")
        if len(vals) == 3:
            import numpy as _np
            start_val, end_val, step_val = float(vals[0]), float(vals[1]), float(vals[2])
            sweep_values = _np.arange(start_val, end_val + step_val, step_val).tolist()
            if param_name in ("fast_period", "slow_period", "rsi_period", "bb_period", "atr_period"):
                sweep_values = [int(v) for v in sweep_values]
        else:
            sweep_values = [float(v) if "." in v else int(v) for v in vals]
        bt = CandleBacktester(cfg)
        results = bt.parameter_sweep(candles, param_name, sweep_values, strategy=args.cbt_strategy)
        print(f"\n{'='*70}")
        print(f"  Parameter Sweep: {param_name} | {args.cbt_strategy} | {args.cbt_coin} {args.cbt_timeframe}")
        print(f"{'='*70}")
        for r in results:
            val = r.config.get(param_name, "?")
            print(f"{val:>10} {r.total_trades:>7} {r.win_rate:>6.1f}% "
                  f"${r.total_pnl:>+10,.2f} {r.max_drawdown_pct:>7.1f}% "
                  f"{r.sharpe_ratio:>7.3f}")
        return

    # Standard run
    bt = CandleBacktester(cfg)
    result = bt.run(candles, strategy=args.cbt_strategy)
    print(f"\n{'='*60}")
    print(f"  Candle Backtest: {result.coin} {result.timeframe} | {args.cbt_strategy}")
    print(f"{'='*60}")
    for k, v in result.summary().items():
        print(f"  {k:<20} {v}")

    if args.bt_export and result.trades:
        import csv as _csv
        with open(args.bt_export, "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=result.trades[0].keys() if result.trades else [])
            writer.writeheader()
            writer.writerows(result.trades)
        print(f"\n  Exported {len(result.trades)} trades to {args.bt_export}")


def run_cache_list(logger):
    from src.backtest.data_fetcher import DataFetcher
    fetcher = DataFetcher()
    cached = fetcher.list_cached()
    stats = fetcher.get_cache_stats()
    if not cached:
        print("No cached candle data. Run --candle-backtest to fetch some.")
        return
    print(f"\nCandle Cache ({stats['db_size_mb']:.1f} MB, {stats['total_candles']:,} candles)")
    print(f"{'Coin':<8} {'TF':<6} {'Start':<12} {'End':<12} {'Candles':>10} {'Days':>8}")
    print("-" * 60)
    for c in cached:
        print(f"{c['coin']:<8} {c['timeframe']:<6} {c['start']:<12} {c['end']:<12} "
              f"{c['candles']:>10,} {c['days']:>7.0f}")


def run_cache_clear(logger):
    from src.backtest.data_fetcher import DataFetcher
    fetcher = DataFetcher()
    stats_before = fetcher.get_cache_stats()
    fetcher.clear_cache()
    print(f"Cleared {stats_before['total_candles']:,} candles ({stats_before['db_size_mb']:.1f} MB)")


def run_db_audit_cli(args) -> int:
    from src.data.db_audit import audit_exit_code, format_db_audit_report, run_db_audit

    report = run_db_audit(
        include_candle_cache=not args.db_audit_no_candle_cache,
        include_code_scan=not args.db_audit_no_code_scan,
    )
    block_severity = str(args.db_audit_block_severity or config.READINESS_DB_AUDIT_BLOCK_SEVERITY)
    if args.db_audit_json:
        print(json.dumps(report.to_dict(block_severity=block_severity), indent=2, sort_keys=True))
    else:
        print(format_db_audit_report(report, block_severity=block_severity))
    return audit_exit_code(report, block_severity=block_severity) if args.db_audit_strict else 0


def run_diagnose_cli(args) -> int:
    """Print a diagnostic snapshot of the bot's state.

    Output sections (each one is best-effort — a failure in one section does
    NOT prevent the others from rendering):

      [1] Distinct sources in shadow_trades / paper_trades / live fills
          (with trade counts + win rates + net PnL).
      [2] Calibration ECE per source (top N by sample count).
      [3] Active strategies with their composite scores.
      [4] WS reconnect rate from PositionMonitor stats.

    Use for triaging firewall rejections, calibration drift, untagged
    sources (the recent "strategy:unknown" / "strategy:untagged" findings),
    and ws_position_monitor churn.
    """
    import json as _json
    from collections import defaultdict
    from datetime import datetime, timezone

    out = {"generated_at": datetime.now(timezone.utc).isoformat()}

    # ── [1] Sources across the trade tables ─────────────────────
    try:
        import src.data.database as db_mod
        with db_mod.get_connection(for_read=True) as conn:
            paper_rows = conn.execute(
                "SELECT metadata, side, pnl, status FROM paper_trades "
                "WHERE status = 'closed' ORDER BY closed_at DESC LIMIT 1000"
            ).fetchall()
        paper_by_source: dict = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0})
        live_by_source: dict = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0})
        for r in paper_rows:
            d = dict(r)
            try:
                meta = _json.loads(d.get("metadata") or "{}")
            except (ValueError, TypeError):
                meta = {}
            src = (meta.get("source") or meta.get("source_key") or "untagged").strip()
            pnl = float(d.get("pnl") or 0.0)
            bucket = live_by_source if meta.get("live_mirror") else paper_by_source
            bucket[src]["trades"] += 1
            bucket[src]["pnl"] += pnl
            if pnl > 0:
                bucket[src]["wins"] += 1
        out["paper_sources"] = _format_source_breakdown(paper_by_source)
        out["live_sources"] = _format_source_breakdown(live_by_source)
    except Exception as exc:
        out["paper_sources_error"] = str(exc)
        out["live_sources_error"] = str(exc)

    # Shadow tracker
    try:
        from src.analysis.shadow_tracker import ShadowTracker
        st = ShadowTracker()
        attribution = st.get_attribution(days=90)
        shadow = []
        for src, m in attribution.items():
            shadow.append({
                "source": src,
                "trades": int(m.get("trades", 0)),
                "win_rate": float(m.get("win_rate", 0.0)),
                "pnl": float(m.get("pnl", 0.0)),
                "sharpe": float(m.get("sharpe", 0.0)),
            })
        shadow.sort(key=lambda x: -x["trades"])
        out["shadow_sources"] = shadow
    except Exception as exc:
        out["shadow_sources_error"] = str(exc)

    # ── [2] Calibration ECE per source ──────────────────────────
    try:
        from src.signals.calibration import CalibrationTracker
        tracker = CalibrationTracker()
        ranking = tracker.get_source_ranking() if hasattr(tracker, "get_source_ranking") else []
        if not ranking and hasattr(tracker, "_bins"):
            # Fallback: compute a quick top-N from in-memory bins
            ranking = []
            for key, bins in tracker._bins.items():
                if key == "global":
                    continue
                samples = sum(b.get("total", 0) for b in bins.values())
                if samples < 20:
                    continue
                ranking.append({"source_key": key, "samples": samples})
            ranking.sort(key=lambda x: -x["samples"])
        out["calibration_top"] = ranking[:25]
    except Exception as exc:
        out["calibration_top_error"] = str(exc)

    # ── [3] Active strategies + scores ──────────────────────────
    try:
        import src.data.database as db_mod
        with db_mod.get_connection(for_read=True) as conn:
            rows = conn.execute(
                "SELECT id, name, strategy_type, current_score, trade_count, win_rate "
                "FROM strategies WHERE active = 1 "
                "ORDER BY current_score DESC LIMIT 25"
            ).fetchall()
        out["active_strategies"] = [dict(r) for r in rows]
    except Exception as exc:
        out["active_strategies_error"] = str(exc)

    # ── [4] WS reconnect rate from PositionMonitor stats ────────
    out["ws_position_monitor"] = {
        "note": (
            "Reconnect rate isn't queryable without a running PositionMonitor "
            "instance -- use grep on the logs for 'WebSocket closed (code=' "
            "events per minute. Counts in the bot's running log are the "
            "authoritative source."
        )
    }

    if getattr(args, "diagnose_json", False):
        print(_json.dumps(out, indent=2, sort_keys=True, default=str))
    else:
        _print_diagnose_human(out)
    return 0


def _format_source_breakdown(by_source: dict) -> list:
    out = []
    for src, m in by_source.items():
        n = int(m.get("trades", 0))
        wins = int(m.get("wins", 0))
        out.append({
            "source": src,
            "trades": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate": (wins / n) if n else 0.0,
            "pnl": round(float(m.get("pnl", 0.0)), 4),
        })
    out.sort(key=lambda x: -x["trades"])
    return out


def _print_diagnose_human(out: dict) -> None:
    print(f"=== DIAGNOSE @ {out.get('generated_at', '?')} ===\n")

    def _section(title: str, rows: list, columns: list, formatters: dict = None) -> None:
        formatters = formatters or {}
        print(f"-- {title} --")
        if not rows:
            print("  (none)\n")
            return
        widths = [
            max(len(c), max((len(str(formatters.get(c, str)(r.get(c, '')))) for r in rows), default=0))
            for c in columns
        ]
        header = "  " + "  ".join(c.ljust(w) for c, w in zip(columns, widths))
        print(header)
        print("  " + "  ".join("-" * w for w in widths))
        for r in rows:
            print(
                "  " + "  ".join(
                    str(formatters.get(c, str)(r.get(c, ''))).ljust(w)
                    for c, w in zip(columns, widths)
                )
            )
        print()

    _section(
        "Paper-only trade sources (last 1000)",
        out.get("paper_sources", [])[:25],
        ["source", "trades", "wins", "losses", "win_rate", "pnl"],
        {"win_rate": lambda v: f"{float(v) * 100:.1f}%", "pnl": lambda v: f"${float(v):+.3f}"},
    )
    _section(
        "Live-mirrored trade sources (last 1000)",
        out.get("live_sources", [])[:25],
        ["source", "trades", "wins", "losses", "win_rate", "pnl"],
        {"win_rate": lambda v: f"{float(v) * 100:.1f}%", "pnl": lambda v: f"${float(v):+.3f}"},
    )
    _section(
        "Shadow tracker sources (90d)",
        out.get("shadow_sources", [])[:25],
        ["source", "trades", "win_rate", "pnl", "sharpe"],
        {"win_rate": lambda v: f"{float(v) * 100:.1f}%", "pnl": lambda v: f"${float(v):+.2f}"},
    )
    _section(
        "Calibration top sources (by sample count)",
        out.get("calibration_top", [])[:25],
        ["source_key", "samples"],
    )
    _section(
        "Active strategies (top 25 by score)",
        out.get("active_strategies", [])[:25],
        ["id", "name", "strategy_type", "current_score", "trade_count", "win_rate"],
        {"current_score": lambda v: f"{float(v):.4f}", "win_rate": lambda v: f"{float(v) * 100:.1f}%"},
    )
    note = out.get("ws_position_monitor", {}).get("note")
    if note:
        print(f"-- WS position monitor --\n  {note}\n")


def run_db_repair_cli(args) -> int:
    from src.data.db_audit import format_db_repair_report, run_db_repair

    block_severity = str(args.db_audit_block_severity or config.READINESS_DB_AUDIT_BLOCK_SEVERITY)
    report = run_db_repair(
        include_candle_cache=not args.db_audit_no_candle_cache,
        include_code_scan=not args.db_audit_no_code_scan,
        repair_live_data=not args.db_repair_no_live_refresh,
    )
    if args.db_repair_json:
        print(json.dumps(report.to_dict(block_severity=block_severity), indent=2, sort_keys=True))
    else:
        print(format_db_repair_report(report, block_severity=block_severity))
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hyperliquid Auto-Research Trading Bot")
    parser.add_argument("command", nargs="?", choices=["investor_report"],
                        help="Optional command: investor_report")
    parser.add_argument("--once", action="store_true", help="Run a single cycle then exit")
    parser.add_argument("--report", action="store_true", help="Generate a report and exit")
    parser.add_argument("--status", action="store_true", help="Print current status and exit")
    parser.add_argument("--reset-paper", action="store_true",
                        help="Clear all paper trades and reset balance")
    parser.add_argument("--reset-balance", type=float, default=None)
    parser.add_argument(
        "--i-understand-the-risks",
        action="store_true",
        help="Allow destructive maintenance commands while live trading is enabled",
    )
    parser.add_argument("--bt-export", type=str, default=None)
    parser.add_argument("--candle-backtest", action="store_true")
    parser.add_argument("--cbt-coin", type=str, default="BTC")
    parser.add_argument("--cbt-timeframe", type=str, default="1h")
    parser.add_argument("--cbt-start", type=str, default=None)
    parser.add_argument("--cbt-end", type=str, default=None)
    parser.add_argument("--cbt-strategy", type=str, default="momentum")
    parser.add_argument("--cbt-import", type=str, default=None)
    parser.add_argument("--cbt-sweep", type=str, default=None)
    parser.add_argument("--cbt-multi", type=str, default=None)
    parser.add_argument("--cbt-no-cache", action="store_true")
    parser.add_argument("--cache-list", action="store_true")
    parser.add_argument("--cache-clear", action="store_true")
    parser.add_argument("--db-audit", action="store_true",
                        help="Run read-only database and app-structure audit")
    parser.add_argument("--db-audit-json", action="store_true",
                        help="Print --db-audit output as JSON")
    parser.add_argument("--db-audit-strict", action="store_true",
                        help="Exit non-zero if --db-audit finds blocking findings")
    parser.add_argument("--db-audit-block-severity", type=str, default=None,
                        choices=["low", "medium", "high", "critical"])
    parser.add_argument("--db-audit-no-candle-cache", action="store_true")
    parser.add_argument("--db-audit-no-code-scan", action="store_true")
    parser.add_argument("--db-repair", action="store_true",
                        help="Run safe database auto-repair and then re-audit")
    parser.add_argument("--db-repair-json", action="store_true",
                        help="Print --db-repair output as JSON")
    parser.add_argument("--db-repair-no-live-refresh", action="store_true",
                        help="Skip network-backed candle/regime refresh during --db-repair")
    parser.add_argument("--core-only", action="store_true",
                        help="Run with fundable-core profile only (minimal subsystems)")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Print a diagnostic snapshot of trade sources, calibration, "
             "active strategies, and WS reconnect notes",
    )
    parser.add_argument("--diagnose-json", action="store_true",
                        help="Print --diagnose output as JSON")
    parser.add_argument("--window", default="90d",
                        help="Investor-report lookback window, e.g. 30d or 90d")
    parser.add_argument("--out", default=None,
                        help="Investor-report markdown output path")
    parser.add_argument("--capital", type=float, default=10_000.0,
                        help="Investor-report benchmark capital")
    parser.add_argument("--num-trials", type=int, default=1,
                        help="Number of tried strategies/configs for DSR deflation")
    parser.add_argument("--dataset-dir", default=None,
                        help="Investor-report dataset artifact directory")
    parser.add_argument("--candle-cache-db", default="data/candle_cache.db",
                        help="Investor-report BTC/ETH candle cache DB")
    parser.add_argument("--require-parquet", action="store_true",
                        help="Investor-report fails if Parquet cannot be written")
    return parser
