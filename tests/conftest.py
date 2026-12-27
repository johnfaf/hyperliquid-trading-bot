"""
Shared pytest configuration.

Adds the project root to sys.path once so individual test files
don't need their own sys.path.insert hacks.
"""
import sys
import os
import contextlib
import sqlite3
import tempfile
from contextlib import closing

# Add project root to path so `import config` and `from src.xxx` work
_PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


import pytest  # noqa: E402  -- must follow the sys.path shim above

_TEST_DB_DIR = tempfile.TemporaryDirectory(prefix="hyperliquid-pytest-")
_TEST_DB = os.path.join(_TEST_DB_DIR.name, "bot.db")
_KILL_SWITCH = os.path.join(_TEST_DB_DIR.name, "kill_switch.json")
os.environ["HL_BOT_DB"] = _TEST_DB
# Where a real bot keeps its files in /data, an emergency stop that a test pulls would stop that bot.
os.environ["LIVE_KILL_SWITCH_STATE_FILE"] = _KILL_SWITCH
os.environ["DB_BACKEND"] = "sqlite"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

_RESET_TABLES = (
    "decision_stage_events",
    "decision_outcomes",
    "shadow_trades",
    "paper_trades",
    "agent_scores",
    "bot_state",
)


def _clear_test_state():
    with contextlib.suppress(FileNotFoundError):
        os.remove(_KILL_SWITCH)
    # Never follow a runtime config override from this destructive fixture.
    with closing(sqlite3.connect(_TEST_DB)) as _conn, _conn:
        for table in _RESET_TABLES:
            try:
                _conn.execute(f"DELETE FROM {table}")
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).lower():
                    continue
                raise


@pytest.fixture(autouse=True)
def _reset_persistent_runtime_state(monkeypatch):
    """Ensure persistent runtime rows do not leak between tests.

    LiveTrader and learning/replay paths persist kill-switch, dedup, paper
    trade, shadow, and decision state. Clear the volatile tables before and
    after each test so ordering does not hide state bugs.
    """
    import config
    from src.core import api_manager
    from src.data import database, hyperliquid_client

    # Replay tests temporarily bind Python modules to other scratch ledgers.
    # Pin the baseline again before any test-specific overrides are applied.
    monkeypatch.setenv("HL_BOT_DB", _TEST_DB)
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setattr(config, "DB_PATH", _TEST_DB)
    monkeypatch.setattr(config, "DB_BACKEND", "sqlite")
    monkeypatch.setattr(config, "LIVE_KILL_SWITCH_STATE_FILE", _KILL_SWITCH)
    monkeypatch.setattr(database, "_DB_PATH", _TEST_DB)
    # Every paper trade looks up its coin's spread. No test waits for the real exchange: what a test does not bring
    # itself is answered with nothing.
    ask, manager = hyperliquid_client._post, hyperliquid_client.get_manager

    def only_stand_ins(payload, *args, **kwargs):
        real = hyperliquid_client.get_manager is manager and isinstance(api_manager._manager, (type(None), api_manager.APIManager))
        return None if real else ask(payload, *args, **kwargs)

    monkeypatch.setattr(hyperliquid_client, "_post", only_stand_ins)
    try:
        _clear_test_state()
    except Exception as exc:
        pytest.fail(f"Could not reset persistent test DB state before test: {exc}")
    yield
    try:
        _clear_test_state()
    except Exception as exc:
        pytest.fail(f"Could not reset persistent test DB state after test: {exc}")


@pytest.fixture
def operator_session(monkeypatch):
    from src.ui.v2 import auth
    from collections import deque

    monkeypatch.setattr(auth, "_LOGIN_ATTEMPTS", deque())

    def login(client):
        monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "pytest-operator")
        response = client.post("/api/auth/login", data={"token": "pytest-operator"}, follow_redirects=False)
        assert response.status_code == 303
        return client

    return login
