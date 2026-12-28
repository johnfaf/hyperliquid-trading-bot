"""What happens before any part of the bot is built: the log, the check of the installed packages, and the database."""
import logging
import logging.handlers
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import config


# ─── Secret scrubbing ─────────────────────────────────────────

_SECRET_PATTERNS = [
    re.compile(
        r'(api[_-]?key|api[_-]?secret|private[_-]?key|secret[_-]?key'
        r'|password|token|authorization)\s*[=:]\s*\S+',
        re.IGNORECASE,
    ),
    re.compile(r'0x[a-fA-F0-9]{64}'),                                  # ETH private keys
    re.compile(r'(Bearer|Basic)\s+[A-Za-z0-9+/=_-]{20,}', re.IGNORECASE),  # Auth headers
]


def _scrub_secrets(text: str) -> str:
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


class JSONFormatter(logging.Formatter):
    """One JSON object per line, with keys and passwords blanked out and the id of the trade it is about."""
    def format(self, record):
        import json as _json
        msg = _scrub_secrets(record.getMessage())
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": msg,
        }
        if record.exc_info and record.exc_info[0]:
            entry["exception"] = _scrub_secrets(self.formatException(record.exc_info))
        # Inject active trade trace_id from contextvars so every log line
        # in the signal→firewall→execution→fill pipeline shares an ID.
        try:
            from src.signals.signal_schema import current_trace_id
            tid = current_trace_id.get("")
            if tid:
                entry["trace_id"] = tid
        except Exception:
            pass
        for key in ("wallet", "coin", "action", "latency_ms", "status_code"):
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        return _json.dumps(entry, default=str)


class TextFormatter(logging.Formatter):
    """Plain lines for a person, with keys and passwords blanked out."""
    def format(self, record):
        return _scrub_secrets(super().format(record))


def setup_logging() -> logging.Logger:
    """Log to the console and to ``logs/bot.log``, which never takes more than 100 MB."""
    os.makedirs(config.LOG_DIR, exist_ok=True)
    text = TextFormatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file = logging.handlers.RotatingFileHandler(
        os.path.join(config.LOG_DIR, "bot.log"), maxBytes=20_000_000, backupCount=4, encoding="utf-8")
    file.setFormatter(text)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(text if os.environ.get("LOG_FORMAT", "json").lower() == "text" else JSONFormatter())
    root = logging.getLogger()
    root.setLevel(config.LOG_LEVEL)
    root.addHandler(file)
    root.addHandler(console)
    return logging.getLogger("boot")


def missing_packages(listed: Path = Path(__file__).resolve().parents[2] / "requirements.txt") -> list:
    """The packages that ``requirements.txt`` names and that are not installed here."""
    missing = []
    for line in listed.read_text(encoding="utf-8").splitlines() if listed.exists() else ():
        name = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", line)
        try:
            if name:
                metadata.version(name.group())
        except metadata.PackageNotFoundError:
            missing.append(name.group())
    return missing


def validate_dependencies(logger: logging.Logger) -> None:
    """Stop with a plain message when a package or a setting is missing that the bot cannot do without."""
    missing = missing_packages()
    if missing:
        raise RuntimeError(f"Packages are missing: {', '.join(missing)}. Install them with: "
                           "python -m pip install --require-hashes -r requirements.lock")
    validate_operational_controls(logger)
    validate_wallet_security_controls(logger)


def validate_operational_controls(logger: logging.Logger) -> None:
    """
    Validate rotation-engine operational controls at boot.

    Built-in portfolio rotation defaults are now deliberate and validated in
    config, so explicit env-only thresholds are optional by default.  Teams
    that want stricter deployment discipline can still force env-provided
    thresholds via ROTATION_REQUIRE_EXPLICIT_THRESHOLDS=true.
    """
    if not getattr(config, "ROTATION_ENGINE_ENABLED", False):
        return
    if not getattr(config, "ROTATION_REQUIRE_EXPLICIT_THRESHOLDS", True):
        logger.info("Rotation engine enabled with built-in threshold defaults.")
        return

    required_envs = [
        "PORTFOLIO_REPLACEMENT_THRESHOLD",
        "PORTFOLIO_MAX_REPLACEMENTS_PER_CYCLE",
        "PORTFOLIO_MAX_REPLACEMENTS_PER_HOUR",
        "PORTFOLIO_MAX_REPLACEMENTS_PER_DAY",
        "PORTFOLIO_FORCED_EXIT_COOLDOWN_MINUTES",
        "PORTFOLIO_ROUND_TRIP_BLOCK_MINUTES",
        "PORTFOLIO_MAX_COIN_EXPOSURE_PCT",
        "PORTFOLIO_MAX_SIDE_EXPOSURE_PCT",
        "PORTFOLIO_MAX_CLUSTER_EXPOSURE_PCT",
        "PORTFOLIO_TRANSACTION_COST_WEIGHT",
        "PORTFOLIO_CHURN_PENALTY",
        "PORTFOLIO_EXPECTED_SLIPPAGE_BPS",
    ]
    missing = [env for env in required_envs if not str(os.environ.get(env, "")).strip()]
    shadow_mode = bool(getattr(config, "ROTATION_DRY_RUN_TELEMETRY", True))
    if missing:
        if shadow_mode:
            logger.warning(
                "Rotation shadow mode enabled with missing explicit threshold env vars: %s. "
                "Using config defaults for shadow simulation; set these env vars before "
                "live replacement mode.",
                ", ".join(missing),
            )
        else:
            raise RuntimeError(
                "Rotation engine is enabled but explicit threshold env vars are missing: "
                + ", ".join(missing)
            )
    else:
        logger.info("Rotation operational controls validated (explicit thresholds present).")

    if shadow_mode:
        shadow_days = max(int(getattr(config, "ROTATION_SHADOW_MODE_DAYS", 7)), 1)
        end_at = datetime.now(timezone.utc) + timedelta(days=shadow_days)
        logger.info(
            "Rotation shadow mode active: replacements will be simulated only for %sd "
            "(window end target %s).",
            shadow_days,
            end_at.isoformat(),
        )


def validate_wallet_security_controls(logger: logging.Logger) -> None:
    """Enforce wallet-mode and secret-manager safety constraints."""
    wallet_mode = str(getattr(config, "HL_WALLET_MODE", "agent_only")).lower().strip()
    provider = str(getattr(config, "SECRET_MANAGER_PROVIDER", "none")).lower().strip()
    if wallet_mode not in {"agent_only"}:
        raise RuntimeError(
            f"Unsupported HL_WALLET_MODE '{wallet_mode}'. Only 'agent_only' is permitted."
        )
    if os.environ.get("HL_PRIVATE_KEY"):
        raise RuntimeError(
            "Legacy HL_PRIVATE_KEY is disallowed in agent-only mode. "
            "Use HL_AGENT_PRIVATE_KEY or SECRET_MANAGER_PROVIDER."
        )
    if provider not in {"none", "aws_kms", "hashicorp", "hashicorp_vault", "vault"}:
        raise RuntimeError(
            f"Unsupported SECRET_MANAGER_PROVIDER '{provider}'. "
            "Expected one of: none, aws_kms, hashicorp."
        )

    if provider == "aws_kms":
        missing = []
        if not os.environ.get("AWS_KMS_CIPHERTEXT_B64"):
            missing.append("AWS_KMS_CIPHERTEXT_B64")
        if not os.environ.get("AWS_KMS_REGION"):
            missing.append("AWS_KMS_REGION")
        if missing:
            raise RuntimeError(
                "SECRET_MANAGER_PROVIDER=aws_kms but required env vars are missing: "
                + ", ".join(missing)
            )
        try:
            import boto3  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "SECRET_MANAGER_PROVIDER=aws_kms requires boto3. "
                "Install it or switch provider."
            ) from exc

    if provider in {"hashicorp", "hashicorp_vault", "vault"}:
        missing = []
        for env_name in ("VAULT_ADDR", "VAULT_TOKEN", "VAULT_SECRET_PATH"):
            if not os.environ.get(env_name):
                missing.append(env_name)
        if missing:
            raise RuntimeError(
                "SECRET_MANAGER_PROVIDER=hashicorp but required env vars are missing: "
                + ", ".join(missing)
            )

    logger.info(
        "Wallet security controls validated (mode=%s, secret_provider=%s).",
        wallet_mode,
        provider,
    )


def _run_safe_repair_inline(logger: logging.Logger) -> None:
    """Run startup DB safe-repair synchronously and log the outcome.

    Extracted so both the blocking-mode path and the background-mode
    daemon thread share the same logic.  Safe-repair is bounded
    (each ``_repair_*`` function caps at a few hundred rows) and
    fully idempotent, so re-running it is harmless.
    """
    try:
        from src.data.db_audit import run_startup_safe_repair

        actions = run_startup_safe_repair()
        applied = [a for a in actions if str(a.status).lower() == "applied"]
        failed = [a for a in actions if str(a.status).lower() == "failed"]
        if applied:
            benign_actions = {
                "source_health_history",
                "stale_pending_decisions",
            }
            log = logger.info if all(a.action in benign_actions for a in applied) else logger.warning
            log(
                "Startup DB safe-repair applied: %s",
                ", ".join(a.action for a in applied),
            )
        if failed:
            logger.warning(
                "Startup DB safe-repair failures: %s",
                ", ".join(f"{a.action}:{a.details.get('error', '')[:80]}" for a in failed),
            )
    except Exception as exc:
        logger.warning("Startup DB safe-repair failed: %s", exc)


def init_database(logger: logging.Logger) -> None:
    """Initialize DB and restore from backup if needed."""
    from src.data.database import init_db, restore_from_json
    from src.discovery.golden_wallet import init_golden_tables
    init_db()
    init_golden_tables()  # The dashboard reads them, and the first search that fills them takes a while.
    if restore_from_json():
        logger.info("Restored DB from backup (post-deploy recovery)")
    if not getattr(config, "DB_SAFE_AUTO_REPAIR_ON_BOOT", True):
        return

    # ★ MITIGATION (May 2026): on a large /data/bot.db the
    # ``run_startup_safe_repair`` call walks several tables (strategies,
    # strategy_scores, paper_trades, pending_decisions, source_health)
    # and can take 10+ minutes when those tables are bloated.  Like the
    # boot DB audit (PR #27), safe-repair is informational from the
    # bot's perspective -- the repaired state matters for cycle N+1,
    # not the boot itself -- so deferring it to a daemon thread lets
    # boot continue immediately.
    #
    # Operator controls:
    #   * DB_SAFE_AUTO_REPAIR_ON_BOOT=false -> skip entirely (PR #23)
    #   * BOOT_SAFE_REPAIR_BACKGROUND=true (default) -> daemon thread
    #   * BOOT_SAFE_REPAIR_BACKGROUND=false -> legacy blocking behaviour
    if getattr(config, "BOOT_SAFE_REPAIR_BACKGROUND", True):
        import threading

        logger.info(
            "Scheduling startup DB safe-repair in background "
            "(non-blocking) -- boot continues immediately.  Set "
            "BOOT_SAFE_REPAIR_BACKGROUND=false to run blocking instead."
        )
        thread = threading.Thread(
            target=_run_safe_repair_inline,
            args=(logger,),
            name="boot-safe-repair",
            daemon=True,
        )
        thread.start()
    else:
        logger.info("Running startup DB safe-repair...")
        _run_safe_repair_inline(logger)


def log_persistence_info(logger: logging.Logger) -> None:
    """Log where the database lies and whether that place outlives the container."""
    try:
        uid = os.getuid()
    except AttributeError:
        uid = "n/a"
    logger.info(
        "[PERSISTENCE] persistent_volume=%s DB_PATH=%s HL_BOT_DB_env=%s uid=%s /data_exists=%s",
        config._HAS_PERSISTENT_VOLUME, config.DB_PATH,
        os.environ.get("HL_BOT_DB", "NOT SET"),
        uid, os.path.isdir("/data"),
    )
