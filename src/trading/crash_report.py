"""What a crash buyer tells about itself, on the command line and to the dashboard.

On a server each one runs in a container of its own, beside a key and an alarm address that nobody else may read.
So once a minute it writes the harmless part into a shared folder, and the dashboard reads only that one.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core import email_alarm
from src.trading.crash_buyer import overdue, status

FOLDER = Path("/crash-status")   # Where the main bot finds the shared files, see deploy/dashboard
EVERY_S = 60.0           # How often they are written
SILENT_MS = 180_000      # Without a price check for so long, it is not running
MAX_TRADES = 200         # The file must stay small, however long the account runs


def about(path: Path, now: int, lock: Optional[List[str]] = None) -> Dict[str, Any]:
    """The account's results, whether its email alarm works, and ``lock``: what real money still waits for.

    With ``alarm_mark`` the main bot can refuse the same address for its own alarm.
    """
    s = status(path)
    heard = email_alarm.heard(path)
    running = is_running(s, now)
    works = "off" if heard is None else "broken" if running and now - heard > email_alarm.SILENT_MS else "on"
    mark = heard and email_alarm.mark(email_alarm.file_for(path).read_text())
    return {**s, "running": running, "late": overdue(s, s["trades"], now), "alarm": works, "alarm_ms": heard,
            "alarm_mark": mark, "lock": lock}


def is_running(account: Dict[str, Any], now: int) -> bool:
    return bool(account["seen_ms"]) and now - account["seen_ms"] <= SILENT_MS


def write(file: Path, report: Dict[str, Any]) -> None:
    """In one step, so nobody reads half of it."""
    new = file.with_suffix(".new")
    new.write_text(json.dumps({**report, "trades": report["trades"][-MAX_TRADES:]}))
    os.replace(new, file)


def read(file: Path, now: int) -> Dict[str, Any]:
    """What was written there, with ``running`` as of now."""
    report = json.loads(file.read_text())
    return {**report, "running": is_running(report, now)}
