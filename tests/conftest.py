"""
Shared pytest configuration.

Adds the project root to sys.path once so individual test files
don't need their own sys.path.insert hacks.
"""
import sys
import os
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
os.environ["HL_BOT_DB"] = _TEST_DB
os.environ["DB_BACKEND"] = "sqlite"

_RESET_TABLES = (
    "decision_stage_events",
    "decision_outcomes",
    "shadow_trades",
    "paper_trades",
    "bot_state",
)


def _clear_test_state():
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
def _reset_persistent_runtime_state():
    """Ensure persistent runtime rows do not leak between tests.

    LiveTrader and learning/replay paths persist kill-switch, dedup, paper
    trade, shadow, and decision state. Clear the volatile tables before and
    after each test so ordering does not hide state bugs.
    """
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
