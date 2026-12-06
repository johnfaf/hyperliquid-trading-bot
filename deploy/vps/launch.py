"""The versioned VPS entrypoint is intentionally paper-only."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile


def prepare_environment(env):
    result = dict(env)
    if result.get("BOT_RUN_MODE", "").strip().lower() != "paper":
        raise ValueError("explicit BOT_RUN_MODE=paper is required")
    backend = result.get("DB_BACKEND", "sqlite").strip().lower()
    if backend not in {"sqlite", "dualwrite"}:
        raise ValueError("SQLite must remain the authoritative paper ledger")
    if backend == "dualwrite" and not result.get("POSTGRES_DSN", "").strip():
        raise ValueError("dualwrite requires the configured PostgreSQL mirror")
    if len(result.get("DASHBOARD_AUTH_TOKEN", "").strip()) < 32:
        raise ValueError("dashboard operator token missing or too short")
    for name in ("HL_PRIVATE_KEY", "HL_AGENT_PRIVATE_KEY", "LIGHTER_PRIVATE_KEY",
                 "KRAKEN_FUTURES_API_KEY", "KRAKEN_FUTURES_API_SECRET", "VAULT_TOKEN",
                 "AWS_KMS_CIPHERTEXT_B64"):
        result.pop(name, None)
    if backend == "sqlite":
        for name in ("POSTGRES_DSN", "DATABASE_URL", "DATABASE_PRIVATE_URL"):
            result.pop(name, None)
    result.update(BOT_RUN_MODE="paper", DB_BACKEND=backend, HL_BOT_DB="/data/bot.db",
                  LIVE_TRADING_ENABLED="false", LIVE_TRADING_DUAL_CONTROL_CONFIRM="false",
                  LIGHTER_LIVE_TRADING_ENABLED="false", LIGHTER_LIVE_TRADING_DUAL_CONTROL_CONFIRM="false",
                  HEDGER_DRY_RUN="true", LIVE_EXECUTION_VENUE="hyperliquid",
                  LIVE_KILL_SWITCH_DISABLED="false", SECRET_MANAGER_PROVIDER="none",
                  PYTHON_DOTENV_DISABLED="1")
    return result


def main():
    try:
        env = prepare_environment(os.environ)
        for directory in (Path("/data"), Path("/app/models")):
            with TemporaryFile(dir=directory):
                pass
    except ValueError as exc:
        raise SystemExit(f"Paper startup blocked: {exc}") from None
    except OSError:
        raise SystemExit("Paper data and model mounts must be writable") from None
    print(f"Paper boot: SQLite authoritative (backend={env['DB_BACKEND']})", flush=True)
    os.execve(sys.executable, [sys.executable, "-u", "/app/main.py"], env)


if __name__ == "__main__":
    main()
