#!/usr/bin/env python3
"""
Hyperliquid Auto-Research Trading Bot
======================================
Slim orchestrator.  All heavy logic lives in domain modules:

  src/core/boot.py               — logging, dependency validation, DB init
  src/core/subsystem_registry.py — instantiate + wire subsystems
  src/core/health_registry.py    — per-subsystem health states
  src/core/task_runner.py        — supervised background threads
  src/core/cycles/               — research, trading, fast, reporting cycles
  cli.py                         — CLI entrypoints (backtest, bootstrap, etc.)

Usage:
    python main.py              # Run the full bot loop
    python main.py --once       # Run a single cycle then exit
    python main.py --core-only  # Run with fundable-core profile only
    python main.py --report     # Generate a report and exit
    python main.py --status     # Print current status and exit
    python main.py --bootstrap  # Cold-start DB seeding
"""
import os
import signal
import sys
import threading
import time

# Force unbuffered stdout/stderr for Docker/Railway log visibility
# Belt-and-suspenders: also set via PYTHONUNBUFFERED=1 in Dockerfile
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="backslashreplace")
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(line_buffering=True, encoding="utf-8", errors="backslashreplace")

sys.path.insert(0, os.path.dirname(__file__))

# Load .env BEFORE importing config so os.environ.get() calls pick up values.
# On Railway/Docker the vars come from the platform; load_dotenv() is a no-op
# when variables are already set, so this is always safe to call.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass  # python-dotenv not installed; env vars must be set externally

import config

from src.core.boot import (
    setup_logging,
    validate_dependencies,
    init_database,
    log_persistence_info,
)
from src.core.health_registry import registry as health_registry
from src.core.readiness import RuntimeIncidentMonitor
from src.core.runtime_config import RuntimeConfigManager
from src.core.task_runner import SupervisedTaskRunner
from src.core.subsystem_registry import (
    build_subsystems,
    heartbeat_active,
    FUNDABLE_CORE,
    FULL_PROFILE,
)
from src.core.env_utils import safe_env_float
from src.core.cycles.research_cycle import run_discovery
from src.core.cycles.trading_cycle import run_trading_cycle
from src.core.cycles.fast_cycle import (
    run_fast_cycle,
    check_file_kill_switch,
    cancel_live_orders_once,
    cancel_live_orders_until_confirmed,
    start_kill_switch_watchdog,
    stop_kill_switch_watchdog,
    DEFAULT_KILL_SWITCH_FILE,
)
from src.core.cycles.reporting_cycle import run_reporting
from src.core.cycles.feature_cycle import run_feature_cycle, backfill_all as backfill_features, feature_store_is_empty
from src.data import database as db
from src.data.database import backup_to_json

from cli import (
    build_parser,
    bootstrap_seed_data,
    run_cli_backtest,
    run_candle_backtest,
    run_cache_list,
    run_diagnose_cli,
    run_cache_clear,
    run_db_audit_cli,
    run_db_repair_cli,
)


# ─── Destructive CLI Guardrails ─────────────────────────────────

def _bool_config(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _refuse_destructive_cli_if_live(action: str, args) -> bool:
    if not _bool_config(getattr(config, "LIVE_TRADING_ENABLED", False)):
        return False
    if getattr(args, "i_understand_the_risks", False):
        return False
    print(
        f"Refusing {action}: LIVE_TRADING_ENABLED=true. Stop live trading first "
        "or rerun with --i-understand-the-risks if this is an intentional maintenance action."
    )
    return True


def _confirm_destructive_cli_action(action: str, summary_lines: list[str]) -> bool:
    print("")
    print(f"DESTRUCTIVE ACTION: {action}")
    for line in summary_lines:
        print(f"  {line}")
    print("This cannot be undone from the bot unless you have an external backup.")
    try:
        answer = input("Type yes to continue: ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "yes":
        print("Aborted.")
        return False
    return True


def _paper_reset_summary(balance: float) -> dict[str, int | float]:
    with db.get_connection(for_read=True) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                SUM(CASE WHEN LOWER(COALESCE(status, '')) = 'open' THEN 1 ELSE 0 END) AS open_count
            FROM paper_trades
            """
        ).fetchone()
    total = int((row["total_count"] if isinstance(row, dict) else row[0]) or 0)
    open_count = int((row["open_count"] if isinstance(row, dict) else row[1]) or 0)
    return {
        "open_count": open_count,
        "closed_count": max(total - open_count, 0),
        "reset_balance": float(balance),
    }


def _cache_clear_summary() -> dict:
    from src.backtest.data_fetcher import DataFetcher

    return DataFetcher().get_cache_stats()


# ─── Bot Engine ────────────────────────────────────────────────

def _strategy_pool_requires_startup_discovery() -> tuple[bool, dict]:
    """Return whether startup should refresh trader/strategy discovery.

    Startup previously only checked whether traders existed. After the
    strategy-source guardrails quarantine contaminated rows, the DB can still
    contain traders while every strategy is invalid. In that state waiting for
    the daily discovery timer leaves the strategy engine empty for hours.
    """
    try:
        status = db.get_strategy_runtime_status()
    except Exception as exc:
        return False, {"error": str(exc)}

    total = int(status.get("total", 0) or 0)
    active_valid = int(status.get("active_valid", 0) or 0)
    inactive_valid = int(status.get("inactive_valid", 0) or 0)
    if total <= 0:
        return True, status
    if active_valid <= 0 and inactive_valid <= 0:
        return True, status
    return False, status

class HyperliquidResearchBot:
    """
    Orchestrates the 3-tier scheduling loop.  Delegates all work to cycle
    modules and uses the health registry to track subsystem state.
    """

    def __init__(self, profile=None):
        self.logger = setup_logging()
        self.running = False
        self._last_research = 0
        self._last_discovery = 0
        self._last_report = 0
        self._cycle_count = 0
        self._fast_cycle_count = 0
        self._shutdown_orders_cancelled = False
        self._discovery_thread = None
        self._discovery_state_lock = threading.Lock()
        self._discovery_retry_after_ts = 0.0

        # ── Boot sequence ──
        log_persistence_info(self.logger)
        validate_dependencies(self.logger)
        init_database(self.logger)
        # ★ MITIGATION (May 2026): on a large /data/bot.db the
        # ``run_db_audit`` call can take 10+ minutes (PRAGMA
        # integrity_check + per-table scans), blocking the bot from
        # reaching its trading cycles.  The audit is purely
        # informational -- it never mutates state and never blocks
        # trading; it just logs findings.  Two operator controls:
        #
        #   * ``BOOT_DB_AUDIT_SKIP=true`` -> skip it entirely
        #     (introduced in PR #23 as the emergency bypass)
        #   * ``BOOT_DB_AUDIT_BACKGROUND=true`` (default) -> run the
        #     audit asynchronously in a daemon thread so boot proceeds
        #     immediately.  Findings still get logged when the audit
        #     finishes; the bot is already trading by then.
        #
        # Setting both flags to ``false`` restores the legacy
        # blocking behaviour (audit runs synchronously during boot).
        if getattr(config, "BOOT_DB_AUDIT_SKIP", False):
            self.logger.warning(
                "Skipping startup DB audit (BOOT_DB_AUDIT_SKIP=true). "
                "Run it on demand via the readiness CLI when the DB is "
                "quieter."
            )
        elif getattr(config, "BOOT_DB_AUDIT_BACKGROUND", True):
            self._launch_background_db_audit()
        else:
            self._run_blocking_db_audit()

        # ── Build subsystems ──
        effective_profile = profile or FULL_PROFILE
        self.container = build_subsystems(health_registry, effective_profile)
        self.runtime_config = RuntimeConfigManager()
        self.runtime_config.poll(self.container, force=True)
        self.runtime_monitor = RuntimeIncidentMonitor()
        self.auto_backtest_loop = None

        # Wire Telegram critical alert for any subsystem that transitions
        # to FAILED — operator is notified within seconds, not on next log read.
        try:
            from src.notifications.telegram_alerts import send_subsystem_failure_alert
            health_registry.set_failure_callback(send_subsystem_failure_alert)
        except Exception as exc:
            self.logger.warning("Could not wire failure alert callback: %s", exc)

        # ── Feature store initial backfill (Postgres-only, non-blocking) ──
        if getattr(config, "POSTGRES_DSN", ""):
            try:
                from src.data.db.router import init_postgres_schema
                init_postgres_schema()
                if feature_store_is_empty():
                    self.logger.info("Feature store empty — running initial backfill…")
                    backfill_features(self.container)
            except Exception as exc:
                self.logger.warning("Feature store init skipped: %s", exc)

        # ── Supervised background tasks ──
        self.task_runner = SupervisedTaskRunner(health_registry=health_registry)
        self._register_background_tasks()

        self.logger.info("Bot initialized.")
        try:
            from src.core.build_info import build_banner

            self.logger.info(build_banner())
        except Exception as exc:
            self.logger.debug("build banner unavailable: %s", exc)
        sys.stdout.flush()
        try:
            self.logger.info(health_registry.get_health_report())
        except Exception as exc:
            self.logger.warning("Health report failed: %s", exc)
        sys.stdout.flush()

    # ── Background tasks (replaces raw daemon threads) ────────

    def _register_background_tasks(self):
        """Register background scanner tasks with the supervised runner."""
        defer_scanner_startup = os.environ.get(
            "DEFER_STARTUP_SCANNER_TASKS",
            "true",
        ).strip().lower() not in {"0", "false", "no", "off"}
        self._startup_background_task_names = ["bg-heartbeat"]
        self._deferred_background_task_names = []
        self._deferred_background_tasks_started = False
        heartbeat_interval = max(
            15.0,
            min(60.0, float(getattr(config, "READINESS_STALE_SECONDS", 600)) / 4.0),
        )
        heartbeat_startup_delay = max(
            0.0,
            float(os.environ.get("BG_HEARTBEAT_STARTUP_DELAY_S", "5")),
        )
        polymarket_startup_delay = max(
            0.0,
            float(os.environ.get("BG_POLYMARKET_STARTUP_DELAY_S", "20")),
        )
        options_startup_delay = max(
            0.0,
            float(os.environ.get("BG_OPTIONS_FLOW_STARTUP_DELAY_S", "40")),
        )
        self.task_runner.register(
            "bg-heartbeat",
            self._background_heartbeat,
            interval_seconds=heartbeat_interval,
            initial_delay_seconds=heartbeat_startup_delay,
            max_retries=3,
        )
        health_registry.register("bg-heartbeat", affects_trading=False)

        if self.container.polymarket:
            self.task_runner.register(
                "bg-polymarket",
                self._polymarket_scan,
                interval_seconds=config.POLYMARKET_SCAN_INTERVAL,
                initial_delay_seconds=polymarket_startup_delay,
                max_retries=10,
            )
            health_registry.register("bg-polymarket", affects_trading=False)
            if defer_scanner_startup:
                self._deferred_background_task_names.append("bg-polymarket")
            else:
                self._startup_background_task_names.append("bg-polymarket")

        if self.container.options_scanner:
            self.task_runner.register(
                "bg-options-flow",
                self._options_scan,
                interval_seconds=config.OPTIONS_FLOW_SCAN_INTERVAL,
                initial_delay_seconds=options_startup_delay,
                max_retries=10,
            )
            health_registry.register("bg-options-flow", affects_trading=False)
            if defer_scanner_startup:
                self._deferred_background_task_names.append("bg-options-flow")
            else:
                self._startup_background_task_names.append("bg-options-flow")

        if _bool_config(os.environ.get("AUTO_BACKTEST_LOOP_ENABLED", "false")):
            try:
                from src.learning.auto_backtest_loop import (
                    AutoBacktestConfig,
                    AutoBacktestLoop,
                )

                auto_bt_config = AutoBacktestConfig.from_env()
                self.auto_backtest_loop = AutoBacktestLoop(auto_bt_config)
                self.task_runner.register(
                    "bg-auto-backtest",
                    self._auto_backtest_cycle,
                    interval_seconds=auto_bt_config.interval_seconds,
                    initial_delay_seconds=auto_bt_config.startup_delay_seconds,
                    max_retries=2,
                    auto_recover_cooldown_s=max(300.0, auto_bt_config.interval_seconds / 2.0),
                )
                # Long-cadence worker: only heartbeats AFTER each cycle completes,
                # so the global 5–10 min stale threshold would warn every interval.
                # Tell the registry the expected cadence so stale-check uses 1.5×
                # the cycle interval (e.g. 6h cycle → 9h stale threshold).
                health_registry.register(
                    "bg-auto-backtest",
                    affects_trading=False,
                    expected_interval_s=float(auto_bt_config.interval_seconds),
                )
                self._startup_background_task_names.append("bg-auto-backtest")
                self.logger.info(
                    "Auto-backtest loop enabled: interval=%ss startup_delay=%ss",
                    auto_bt_config.interval_seconds,
                    auto_bt_config.startup_delay_seconds,
                )
            except Exception as exc:
                self.logger.warning("Auto-backtest loop not registered: %s", exc)

        if config.CRASH_BUYER_ENABLED:
            try:
                from src.trading.crash_buyer import CrashBuyer, path_for

                self.task_runner.register(
                    "bg-crash-buyer",
                    CrashBuyer(path_for(), config.CRASH_BUYER_BALANCE).tick,
                    interval_seconds=5,
                    max_retries=10,
                )
                health_registry.register("bg-crash-buyer", affects_trading=False)
                self._startup_background_task_names.append("bg-crash-buyer")
            except Exception as exc:
                self.logger.warning("Crash buyer not started: %s", exc)

        if config.POLYMARKET_REWARDS_ENABLED:
            try:
                from src.trading import polymarket_rewards

                self.task_runner.register(
                    "bg-polymarket-rewards",
                    polymarket_rewards.PolymarketRewards(
                        polymarket_rewards.path_for(), config.POLYMARKET_REWARDS_BALANCE).tick,
                    interval_seconds=5,
                    max_retries=10,
                )
                health_registry.register("bg-polymarket-rewards", affects_trading=False)
                self._startup_background_task_names.append("bg-polymarket-rewards")
            except Exception as exc:
                self.logger.warning("Polymarket reward offers not started: %s", exc)

        from src.analysis import refused_signals

        self.task_runner.register("bg-refused-signals", refused_signals.update,
                                  interval_seconds=refused_signals.EVERY_S, initial_delay_seconds=300)
        health_registry.register("bg-refused-signals", affects_trading=False,
                                 expected_interval_s=float(refused_signals.EVERY_S))
        self._startup_background_task_names.append("bg-refused-signals")

        if not self._deferred_background_task_names:
            self._deferred_background_tasks_started = True

    def _start_boot_background_tasks(self) -> None:
        """Start only the startup-safe background tasks.

        The trading cycle already runs options/polymarket scans inline on boot.
        Deferring those non-critical background scanners until the first trading
        cycle completes avoids duplicate market scans and SQLite write
        contention during startup.
        """
        start_one = getattr(self.task_runner, "start", None)
        if not callable(start_one):
            self.task_runner.start_all()
            self._deferred_background_tasks_started = True
            return

        for name in self._startup_background_task_names:
            start_one(name)

        if self._deferred_background_task_names:
            self.logger.info(
                "Deferring non-critical background scanners until after the first "
                "trading cycle: %s",
                ", ".join(self._deferred_background_task_names),
            )
        else:
            self._deferred_background_tasks_started = True

    def _ensure_deferred_background_tasks_started(self) -> None:
        """Start scanner tasks that were intentionally deferred during boot."""
        if self._deferred_background_tasks_started:
            return

        start_one = getattr(self.task_runner, "start", None)
        if not callable(start_one):
            self._deferred_background_tasks_started = True
            return

        started = []
        for name in self._deferred_background_task_names:
            try:
                start_one(name)
                started.append(name)
            except KeyError:
                continue

        self._deferred_background_tasks_started = True
        if started:
            self.logger.info(
                "Started deferred background scanners after the first trading cycle: %s",
                ", ".join(started),
            )

    def _polymarket_scan(self):
        self.container.polymarket.scan_markets()
        self.container.polymarket.get_market_sentiment()

    def _options_scan(self):
        self.container.options_scanner.scan_flow()

    def _auto_backtest_cycle(self):
        if self.auto_backtest_loop is None:
            return
        result = self.auto_backtest_loop.run_cycle()
        if result.status == "failed":
            raise RuntimeError("; ".join(result.errors) or "auto-backtest cycle failed")

    def _background_heartbeat(self):
        heartbeat_active(self.container, health_registry)
        try:
            from src.learning.source_inventory import persist_source_health_snapshot

            persist_source_health_snapshot(getattr(self.container, "data_source_registry", None))
        except Exception as exc:
            self.logger.debug("Source-health snapshot skipped: %s", exc)

    # ── Discovery timer persistence ───────────────────────────

    def _save_last_discovery_time(self):
        try:
            with db.get_connection() as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS bot_state "
                    "(key TEXT PRIMARY KEY, value TEXT)"
                )
                conn.execute(
                    "INSERT INTO bot_state (key, value) VALUES (?, ?) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                    ("last_discovery_ts", str(self._last_discovery)),
                )
        except Exception:
            pass

    def _restore_last_discovery_time(self) -> float:
        try:
            with db.get_connection() as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS bot_state "
                    "(key TEXT PRIMARY KEY, value TEXT)"
                )
                row = conn.execute(
                    "SELECT value FROM bot_state WHERE key = ?",
                    ("last_discovery_ts",),
                ).fetchone()
            return float(row["value"]) if row else 0.0
        except Exception as exc:
            self.logger.warning("Could not restore last discovery timestamp: %s", exc)
            return 0.0

    # ── Scheduling loops ──────────────────────────────────────

    def _run_discovery(self):
        self.runtime_config.poll(self.container)
        run_feature_cycle(self.container, tier="daily")
        run_discovery(self.container)
        heartbeat_active(self.container, health_registry)
        self.runtime_monitor.evaluate_and_alert(
            container=self.container,
            health_registry=health_registry,
        )
        self._last_discovery = time.time()
        self._save_last_discovery_time()

    def _discovery_running(self) -> bool:
        with self._discovery_state_lock:
            return bool(self._discovery_thread and self._discovery_thread.is_alive())

    def _start_discovery_async(self, reason: str) -> bool:
        now = time.time()
        with self._discovery_state_lock:
            if self._discovery_thread and self._discovery_thread.is_alive():
                self.logger.info(
                    "Discovery already running in background — skipping %s request",
                    reason,
                )
                return False
            if now < self._discovery_retry_after_ts:
                retry_in = max(0.0, self._discovery_retry_after_ts - now)
                self.logger.info(
                    "Discovery backoff active — next background retry in %.0fs (%s)",
                    retry_in,
                    reason,
                )
                return False

            def _runner():
                started = time.time()
                failed = False
                self.logger.info(
                    "Starting background discovery (%s) — trading loop remains active",
                    reason,
                )
                try:
                    self._run_discovery()
                except Exception as exc:
                    failed = True
                    backoff = min(900.0, max(60.0, config.FAST_CYCLE_INTERVAL * 5.0))
                    with self._discovery_state_lock:
                        self._discovery_retry_after_ts = time.time() + backoff
                    self.logger.error(
                        "Background discovery failed (%s): %s",
                        reason,
                        exc,
                        exc_info=True,
                    )
                    try:
                        self.runtime_monitor.evaluate_and_alert(
                            container=self.container,
                            health_registry=health_registry,
                        )
                    except Exception:
                        pass
                finally:
                    elapsed = time.time() - started
                    with self._discovery_state_lock:
                        self._discovery_thread = None
                        if not failed:
                            self._discovery_retry_after_ts = 0.0
                    if not failed:
                        self.logger.info(
                            "Background discovery complete (%.1fs, reason=%s)",
                            elapsed,
                            reason,
                        )

            self._discovery_thread = threading.Thread(
                target=_runner,
                daemon=True,
                name=f"bg-discovery-{reason}",
            )
            self._discovery_thread.start()
        return True

    def _run_trading_cycle(self):
        self.runtime_config.poll(self.container)
        try:
            if check_file_kill_switch(self.container):
                self.logger.critical("KILL_SWITCH triggered before trading cycle execution")
                self.running = False
                return
        except Exception as exc:
            self.logger.warning("Kill-switch check failed before trading cycle: %s", exc)
        self._cycle_count += 1
        run_feature_cycle(self.container, tier="trading")
        run_trading_cycle(self.container, self._cycle_count)
        run_reporting(self.container, self._cycle_count, health_registry)
        heartbeat_active(self.container, health_registry)
        self.runtime_monitor.evaluate_and_alert(
            container=self.container,
            health_registry=health_registry,
        )

    def _fast_cycle(self):
        self.runtime_config.poll(self.container)
        self._fast_cycle_count += 1
        if check_file_kill_switch(self.container):
            self.logger.critical("KILL_SWITCH triggered before fast cycle execution")
            self.running = False
            return
        run_fast_cycle(self.container, self._fast_cycle_count)
        if getattr(self.container, "_stop_requested", False):
            self.logger.critical("Stop requested during fast cycle; exiting main loop")
            self.running = False
            return
        heartbeat_active(self.container, health_registry)
        self.runtime_monitor.evaluate_and_alert(
            container=self.container,
            health_registry=health_registry,
        )

    def _cancel_live_orders_for_shutdown(self, reason: str) -> None:
        # Use the same entry-only sweep as the file kill switch.
        cancel_live_orders_until_confirmed(
            self.container,
            reason=reason,
            timeout_s=safe_env_float("SHUTDOWN_CANCEL_RETRY_S", 60.0, lo=0.0, hi=600.0),
        )
        self._shutdown_orders_cancelled = getattr(self.container, "_shutdown_orders_cancelled", False)

    def _run_with_timeout(self, name: str, func, timeout_s: float) -> bool:
        """Run shutdown work with a hard wait bound so SIGTERM cannot hang forever."""
        done = threading.Event()
        errors = []

        def _target():
            try:
                func()
            except Exception as exc:  # pragma: no cover - defensive shutdown path
                errors.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=_target, daemon=True, name=f"shutdown-{name}")
        worker.start()
        worker.join(max(0.1, float(timeout_s)))
        if not done.is_set():
            self.logger.error("%s timed out after %.1fs during shutdown; continuing", name, timeout_s)
            return False
        if errors:
            self.logger.error("%s failed during shutdown: %s", name, errors[0])
            return False
        return True

    def _sleep_with_kill_switch_checks(self, interval_s: float) -> None:
        deadline = time.time() + max(0.0, float(interval_s))
        while self.running and time.time() < deadline:
            try:
                self.runtime_config.poll(self.container)
            except Exception as exc:
                self.logger.warning("Runtime config poll failed during sleep window: %s", exc)

            try:
                if check_file_kill_switch(self.container):
                    self.logger.critical("KILL_SWITCH detected during sleep window")
                    self.running = False
                    return
            except Exception as exc:
                self.logger.warning("Kill-switch check failed during sleep window: %s", exc)

            remaining = deadline - time.time()
            time.sleep(min(1.0, max(0.0, remaining)))

    @staticmethod
    def _kill_switch_file_path() -> str:
        return (
            os.environ.get("LIVE_EXTERNAL_KILL_SWITCH_FILE", "").strip()
            or DEFAULT_KILL_SWITCH_FILE
        )

    def _wait_for_startup_kill_switch_clear(self) -> None:
        """Pause startup while the external kill-switch file is present."""
        path = self._kill_switch_file_path()
        if not path:
            return

        warned = False
        while self.running and os.path.exists(path):
            try:
                check_file_kill_switch(self.container)
            except Exception as exc:
                self.logger.warning("Startup kill-switch check failed: %s", exc)

            if not warned:
                self.logger.critical(
                    "KILL_SWITCH active at startup (%s). Background tasks and "
                    "trading loops are paused until the file is removed.",
                    path,
                )
                warned = True

            try:
                self.runtime_config.poll(self.container)
            except Exception as exc:
                self.logger.warning(
                    "Runtime config poll failed while startup kill switch is active: %s",
                    exc,
                )
            time.sleep(1.0)

        if warned and self.running:
            # Reset the edge-trigger bookkeeping now that the file itself is
            # gone, so a later real shutdown or future file-trigger can still
            # dispatch order cancels exactly once.
            setattr(self.container, "_file_kill_switch_triggered", False)
            setattr(self.container, "_stop_requested", False)
            setattr(self.container, "_shutdown_orders_cancelled", False)
            self.logger.info(
                "Startup KILL_SWITCH file cleared; resuming bot startup. "
                "Persisted live-trader kill-switch state, if any, still applies."
            )

    def _run_blocking_db_audit(self) -> None:
        """Run the boot DB audit synchronously and log the result.

        This is the legacy behaviour: the audit runs on the boot
        thread and blocks subsystem initialisation until it returns.
        Kept for operators who explicitly want blocking semantics
        (set ``BOOT_DB_AUDIT_BACKGROUND=false``).
        """
        try:
            from src.data.db_audit import format_db_audit_report, run_db_audit
            include_candle_cache = bool(
                getattr(config, "BOOT_DB_AUDIT_INCLUDE_CANDLE_CACHE", False)
            )
            self.logger.info(
                "Running startup DB audit (candle_cache=%s, blocking)...",
                include_candle_cache,
            )
            audit_report = run_db_audit(
                include_candle_cache=include_candle_cache,
                include_code_scan=False,
            )
            block_severity = getattr(
                config, "READINESS_DB_AUDIT_BLOCK_SEVERITY", "high",
            )
            if audit_report.findings_at_or_above(block_severity):
                self.logger.warning(
                    "Database audit found readiness blockers:\n%s",
                    format_db_audit_report(audit_report, block_severity=block_severity),
                )
            else:
                self.logger.info(
                    "Database audit passed readiness threshold (%s): %d finding(s)",
                    block_severity,
                    len(audit_report.findings),
                )
        except Exception as exc:
            self.logger.warning("Database audit skipped during boot: %s", exc)

    def _launch_background_db_audit(self) -> None:
        """Run the boot DB audit in a daemon thread.

        The audit is purely informational and never blocks the bot,
        so deferring it off the boot path lets the trading cycles
        start immediately.  Findings get logged when the audit
        finishes, by which point the bot is already trading.

        Marked daemon so the thread doesn't keep the process alive
        on shutdown -- if the audit is still running when the bot
        exits, it just gets cut off (the audit is read-only against
        the DB, so there's nothing to clean up).
        """
        import threading

        include_candle_cache = bool(
            getattr(config, "BOOT_DB_AUDIT_INCLUDE_CANDLE_CACHE", False)
        )
        self.logger.info(
            "Scheduling startup DB audit in background "
            "(candle_cache=%s, non-blocking) -- boot continues immediately. "
            "Set BOOT_DB_AUDIT_BACKGROUND=false to run blocking instead.",
            include_candle_cache,
        )

        def _bg_audit() -> None:
            try:
                from src.data.db_audit import format_db_audit_report, run_db_audit
                audit_report = run_db_audit(
                    include_candle_cache=include_candle_cache,
                    include_code_scan=False,
                )
                block_severity = getattr(
                    config, "READINESS_DB_AUDIT_BLOCK_SEVERITY", "high",
                )
                if audit_report.findings_at_or_above(block_severity):
                    self.logger.warning(
                        "Background DB audit found readiness blockers:\n%s",
                        format_db_audit_report(
                            audit_report, block_severity=block_severity,
                        ),
                    )
                else:
                    self.logger.info(
                        "Background DB audit passed readiness threshold (%s): "
                        "%d finding(s)",
                        block_severity,
                        len(audit_report.findings),
                    )
            except Exception as exc:
                self.logger.warning("Background DB audit failed: %s", exc)

        thread = threading.Thread(
            target=_bg_audit,
            name="boot-db-audit",
            daemon=True,
        )
        thread.start()
        # Hold a reference so the thread isn't garbage-collected if
        # something weird happens; daemon=True still applies.
        self._boot_db_audit_thread = thread

    def run_once(self):
        """Run discovery + trading cycle (CLI --once)."""
        self._run_discovery()
        self._run_trading_cycle()

    def generate_report(self):
        if self.container.reporter:
            print(self.container.reporter.generate_daily_report())

    def print_status(self):
        if self.container.reporter:
            print(self.container.reporter.print_live_status())
        print(health_registry.get_health_report())

    def run_loop(self):
        """
        3-tier continuous loop:
          Tier 1 — Fast (60s):     position SL/TP, copy-trade scan
          Tier 2 — Trading (5m):   regime, scoring, paper+live trading
          Tier 3 — Discovery (24h): leaderboard scan, strategy ID
        """
        self.running = True
        self.logger.info("Entering run_loop()…")
        sys.stdout.flush()

        # ── Graceful shutdown handler ──
        # Second SIGINT/SIGTERM forces immediate exit so operators can never be
        # held hostage by a hung shutdown path (exchange call wedged, etc.).
        shutdown_in_progress = {"flag": False}

        def signal_handler(sig, frame):
            if shutdown_in_progress["flag"]:
                # Second signal → force exit immediately.
                self.logger.critical(
                    "Second shutdown signal received — forcing immediate exit."
                )
                os._exit(1)

            shutdown_in_progress["flag"] = True
            # CRITICAL: set self.running = False FIRST so the main loop and any
            # worker threads observing it stop scheduling new work even if the
            # cancel/backup calls below hang inside their watchdog windows.
            self.running = False
            self.logger.info("Shutdown signal received. Stopping background tasks…")
            # Stop the independent kill-switch watchdog BEFORE the synchronous
            # shutdown cancel — otherwise the watchdog thread could race with
            # our cancel call and double-dispatch cancellations.
            try:
                stop_kill_switch_watchdog(timeout=2.0)
            except Exception as exc:
                self.logger.warning("stop_kill_switch_watchdog failed: %s", exc)
            # One quick attempt here; the loop exit below keeps trying until the
            # exchange confirms.
            self._run_with_timeout(
                "cancel_live_orders",
                lambda: cancel_live_orders_once(self.container, reason=f"signal:{sig}"),
                float(os.environ.get("SHUTDOWN_CANCEL_TIMEOUT_S", "8")),
            )
            self.task_runner.stop_all(timeout=10)
            if self._run_with_timeout(
                "backup_to_json",
                backup_to_json,
                float(os.environ.get("SHUTDOWN_BACKUP_TIMEOUT_S", "15")),
            ):
                self.logger.info("DB backup complete.")

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        self._wait_for_startup_kill_switch_clear()

        if self.running:
            # Start supervised background tasks
            self._start_boot_background_tasks()

            self.logger.info("Bot starting continuous operation…")
            self.logger.info("  Fast cycle:      every %ds", config.FAST_CYCLE_INTERVAL)
            self.logger.info("  Trading cycle:   every %ds", config.TRADING_CYCLE_INTERVAL)
            self.logger.info("  Discovery cycle: every %ds", config.DISCOVERY_CYCLE_INTERVAL)
            sys.stdout.flush()

            # Initial discovery if needed
            trader_count = 0
            try:
                trader_count = len(db.get_active_traders())
            except Exception:
                pass

            if trader_count == 0:
                self.logger.info(
                    "No traders in DB -- scheduling initial discovery in background "
                    "so trading cycles can continue."
                )
                self._start_discovery_async("startup_empty_trader_pool")
            else:
                strategy_refresh_needed, strategy_status = _strategy_pool_requires_startup_discovery()
                if strategy_refresh_needed:
                    self.logger.warning(
                        "Strategy pool has no valid rows (status=%s) -- scheduling "
                        "startup discovery instead of waiting for the daily timer.",
                        strategy_status,
                    )
                    self._start_discovery_async("startup_empty_strategy_pool")
                restored_ts = self._restore_last_discovery_time()
                if (
                    not strategy_refresh_needed
                    and restored_ts
                    and (time.time() - restored_ts) < config.DISCOVERY_CYCLE_INTERVAL
                ):
                    self._last_discovery = restored_ts
                    remaining_h = (config.DISCOVERY_CYCLE_INTERVAL - (time.time() - restored_ts)) / 3600
                    self.logger.info("Restored discovery timer, next in %.1fh", remaining_h)
                else:
                    self._last_discovery = time.time()
                    self.logger.info(
                        "DB has %d traders; strategy_status=%s -- next scheduled "
                        "discovery in %.0fh",
                        trader_count, strategy_status, config.DISCOVERY_CYCLE_INTERVAL / 3600,
                    )

            # Independent kill-switch watchdog (P0-1)
            # Polls /data/KILL_SWITCH on a 1s cadence regardless of what the
            # main loop is doing. Catches the case where a long trading cycle
            # is mid-flight when the operator drops the file.
            try:
                watchdog_interval_s = float(
                    os.environ.get("LIVE_KILL_SWITCH_WATCHDOG_INTERVAL_S", "1.0")
                )
            except (TypeError, ValueError):
                watchdog_interval_s = 1.0
            start_kill_switch_watchdog(self.container, interval_s=watchdog_interval_s)

        if config.PAPER_WATCH_ENABLED:
            from src.trading.paper_watch import start as start_paper_watch
            start_paper_watch(self.container.paper_trader, lambda: self.running)

        # ── Main loop ──
        while self.running:
            now = time.time()
            try:
                # Tier 3: Discovery (daily)
                if (
                    not self._discovery_running()
                    and now - self._last_discovery >= config.DISCOVERY_CYCLE_INTERVAL
                ):
                    self._start_discovery_async("scheduled_cycle")

                # Tier 2: Trading (5 min)
                if now - self._last_research >= config.TRADING_CYCLE_INTERVAL:
                    self._run_trading_cycle()
                    self._ensure_deferred_background_tasks_started()
                    self._last_research = now
                else:
                    # Tier 1: Fast (60s)
                    self._fast_cycle()

                # Daily report
                if now - self._last_report >= 86400:
                    self.logger.info("Generating daily report…")
                    if self.container.reporter:
                        self.container.reporter.generate_daily_report()
                    self._last_report = now

            except Exception as exc:
                self.logger.error("Error in main loop: %s", exc, exc_info=True)
                try:
                    self.runtime_monitor.evaluate_and_alert(
                        container=self.container,
                        health_registry=health_registry,
                    )
                except Exception:
                    pass

            # Status heartbeat every 10 fast cycles
            if self._fast_cycle_count % 10 == 0 and self._fast_cycle_count > 0:
                if self.container.reporter:
                    self.logger.info(self.container.reporter.print_live_status())

            sys.stdout.flush()
            if self.running:
                self._sleep_with_kill_switch_checks(config.FAST_CYCLE_INTERVAL)

        # ── Shutdown ──
        # Stop the watchdog BEFORE the shutdown cancel path so only one thread
        # is driving the exchange cancel RPC.
        try:
            stop_kill_switch_watchdog(timeout=2.0)
        except Exception as exc:
            self.logger.warning("stop_kill_switch_watchdog failed: %s", exc)
        self._cancel_live_orders_for_shutdown(reason="run_loop_exit")
        self.task_runner.stop_all(timeout=10)
        if self._discovery_running():
            self.logger.info(
                "Background discovery is still running during shutdown — not waiting for completion."
            )
        try:
            if getattr(self.container, "position_monitor", None):
                self.container.position_monitor.stop()
        except Exception as exc:
            self.logger.warning("Position monitor stop failed: %s", exc)
        try:
            from src.data.hyperliquid_client import stop_websocket
            stop_websocket()
        except Exception as exc:
            self.logger.warning("Market websocket stop failed: %s", exc)
        try:
            if getattr(self.container, "dashboard", None):
                self.container.dashboard.shutdown()
                self.container.dashboard.server_close()
        except Exception as exc:
            self.logger.warning("Dashboard shutdown failed: %s", exc)
        self.logger.info("Bot stopped.")
        if self.container.reporter:
            self.container.reporter.generate_daily_report()


# ─── CLI ───────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    # Commands that don't need the full bot
    if getattr(args, "command", None) == "investor_report":
        import json as _json

        from scripts.investor_report import generate_investor_report

        result = generate_investor_report(
            window=args.window,
            out=args.out,
            capital=args.capital,
            num_trials=args.num_trials,
            candle_cache_db=args.candle_cache_db,
            dataset_dir=args.dataset_dir,
            require_parquet=args.require_parquet,
        )
        print(_json.dumps({
            "out": result["out"],
            "dataset_sha256": result["dataset_sha256"],
            "trade_csv": result["trade_csv"],
            "checksum_path": result["checksum_path"],
            "evidence_class": result["evidence_class"],
        }, indent=2))
        return

    if args.bootstrap:
        logger = setup_logging()
        bootstrap_seed_data(logger, days=args.bootstrap_days)
        return

    if args.reset_paper:
        init_database(setup_logging())
        balance = args.reset_balance or config.PAPER_TRADING_INITIAL_BALANCE
        if _refuse_destructive_cli_if_live("--reset-paper", args):
            raise SystemExit(2)
        summary = _paper_reset_summary(balance)
        if not _confirm_destructive_cli_action(
            "--reset-paper",
            [
                f"open paper trades to delete: {summary['open_count']}",
                f"closed paper trades to delete: {summary['closed_count']}",
                f"new paper balance: ${float(summary['reset_balance']):,.2f}",
            ],
        ):
            raise SystemExit(2)
        result = db.reset_paper_trades(balance)
        print(f"Paper trades cleared ({result['open_deleted']} open + "
              f"{result['closed_deleted']} closed). Balance reset to ${balance:,.2f}")
        return

    if args.cache_list:
        run_cache_list(setup_logging())
        return

    if args.cache_clear:
        if _refuse_destructive_cli_if_live("--cache-clear", args):
            raise SystemExit(2)
        stats_before = _cache_clear_summary()
        if not _confirm_destructive_cli_action(
            "--cache-clear",
            [
                f"cached candles to delete: {int(stats_before.get('total_candles', 0) or 0):,}",
                f"cache size: {float(stats_before.get('db_size_mb', 0.0) or 0.0):.1f} MB",
            ],
        ):
            raise SystemExit(2)
        run_cache_clear(setup_logging())
        return

    if args.db_repair:
        sys.exit(run_db_repair_cli(args))

    if args.db_audit:
        sys.exit(run_db_audit_cli(args))

    if args.diagnose or args.diagnose_json:
        sys.exit(run_diagnose_cli(args))

    if args.candle_backtest:
        run_candle_backtest(setup_logging(), args)
        return

    if args.backtest:
        run_cli_backtest(setup_logging(), args)
        return

    # Commands that need the bot
    profile = FUNDABLE_CORE if args.core_only else None
    bot = HyperliquidResearchBot(profile=profile)

    if args.status:
        bot.print_status()
    elif args.report:
        bot.generate_report()
    elif args.once:
        bot.run_once()
    else:
        bot.run_loop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import logging
        logging.getLogger("boot").critical("FATAL: unhandled exception — %s", exc, exc_info=True)
        sys.exit(1)
