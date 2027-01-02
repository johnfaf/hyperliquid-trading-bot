#!/usr/bin/env python3
"""Get an email when the main bot stops or hangs, or when one of its dip buyers cannot do its job.

    python -m scripts.email_alarm     # Shows whether it works, and sets it up

On the server: sudo docker exec -it hyperliquid-bot python -m scripts.email_alarm
The crash buyers have alarms of their own, see scripts/crash_buyer.py.  The guide is docs/email-alarm.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.core import bot_alarm, email_alarm  # noqa: E402
from src.trading import crash_report  # noqa: E402


def crash_buyers() -> list:
    """The marks of the alarms of those in containers of their own."""
    marks = []
    for file in crash_report.FOLDER.glob("*.json"):
        try:
            marks.append(json.loads(file.read_text()).get("alarm_mark"))
        except (OSError, ValueError):
            pass   # It is replaced once a minute
    return marks


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    path = Path(config.DB_PATH)
    if not path.exists():
        raise SystemExit(f"no bot at {path}; start it first")
    heard = email_alarm.heard(path)
    if heard is None:
        print("The alarm of the main bot is off.\n")
    elif time.time() * 1000 - heard <= email_alarm.SILENT_MS:
        print("The alarm of the main bot is on, and works.\n")
    else:
        print(f"The alarm of the main bot is on, but nothing has got through since {email_alarm.utc(heard)}.\n"
              f"Either the bot is not running, or the address is wrong. What to do: {bot_alarm.GUIDE}\n")
    bot_alarm.alarm().set_up(crash_buyers())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
