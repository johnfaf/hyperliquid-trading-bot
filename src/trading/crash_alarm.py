"""Email alarm for the crash buyer, through a free account at Healthchecks.io.

That service sends an email when it is told that something is wrong, and also when it has heard nothing
for an hour.  So it notices what the crash buyer cannot report itself: that its server or container is down.

The address to report to is kept in a file beside the account's.  Whoever knows it can silence the alarm,
so it is never logged.
"""
from __future__ import annotations

import logging
import os
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Tuple

import requests

logger = logging.getLogger(__name__)

MINUTE_MS = 60_000
EVERY_MS = 5 * MINUTE_MS       # The service asks for no more signals than necessary
PATIENCE_MS = 30 * MINUTE_MS   # Shorter trouble, such as a pause of the exchange, is not worth an email
ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")   # The secret part of an address
GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot#crash-buyer"   # Short, or phones shrink the whole email


class Unsent(Exception):
    """A signal did not get through.  The text says why, and never holds the address."""


def file_for(account: Path) -> Path:
    return Path(account).with_suffix(".alarm")


def utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def send(address: str, text: str, event: str = "") -> None:
    """Report that all is well, or with "/fail" that it is not.  After "/start" the next report is due within an hour."""
    message = f"{textwrap.fill(text, 45)}\n\nWhat to do about an alarm:\n{GUIDE}"   # Phones do not wrap these lines
    try:
        answer = requests.post(address + event, data=message.encode(), timeout=(4, 6))
    except Exception as exc:   # Whatever it is, its own text may have the address
        raise Unsent(f"Healthchecks.io cannot be reached ({type(exc).__name__})") from None
    said = ID.sub("...", answer.text.strip())[:80]
    if said == "OK (not found)":   # With the status of a success
        raise Unsent("Healthchecks.io does not know this address")
    if answer.status_code != 200 or said != "OK":
        raise Unsent(f"Healthchecks.io answered {answer.status_code}: {said}")


def arm(account: Path, pasted: str) -> None:
    """Send a test alarm to an address and keep it for this account.  A running crash buyer finds it within a minute."""
    found = ID.search(pasted.lower())
    if not found:
        raise Unsent("a ping address is https://hc-ping.com/ followed by 36 letters, digits and dashes")
    address = f"https://hc-ping.com/{found.group()}"
    send(address, "The alarm is being set up.")   # An alarm is only sent for a check that was not down already
    send(address, "This is only a test, sent while setting up the alarm of the crash buyer. "
                  "The next email, UP, comes when the crash buyer has reported that it is ready, within about ten minutes.", "/fail")
    with os.fdopen(os.open(file_for(account), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        out.write(address)


class Alarm:
    """The signals of one account."""

    def __init__(self, account: Path):
        self.file = file_for(account)
        self._next = self._sent = 0         # Next look, and last signal
        self._told, self._since = "", 0     # What is wrong according to the last email, and since when
        self._known = 0                     # When there was nothing else wrong last

    def beat(self, now: int, report: Callable[[int], Tuple[str, str]]) -> None:
        """To be called every few seconds, with a function that gives (what is wrong, or ""; what is held).

        What follows a colon are details.  Only the words before it say whether something else is wrong now,
        which is worth another email.  It raises nothing: the alarm must never keep the crash buyer from trading.
        """
        if now < self._next:
            return
        self._next = now + MINUTE_MS
        try:
            if not self.file.exists():
                self._known = now
                return
            address = self.file.read_text().strip()
            trouble, held = report(now)
            what = trouble.split(":")[0]
            if what in ("", self._told) or not self._known:
                self._known = now
            new = now >= self._known + PATIENCE_MS
            if now >= self._sent + EVERY_MS and (new or what in ("", self._told)):
                if new and self._told:   # An alarm is only sent for a check that was not down already
                    send(address, "Something else is wrong now. The next email, DOWN, says what.")
                if trouble:   # Only the first of these signals causes an email
                    since = self._known if new else self._since
                    send(address, f"The crash buyer is running, but something has been wrong since {utc(since)}: {trouble}.", "/fail")
                else:
                    text = (f"Last report of the crash buyer, {utc(now)}: all is well, and it holds {held}. "
                            "If the subject says DOWN, nothing was heard after that, so its server may be down.")
                    send(address, text)
                    send(address, text, "/start")
                if new or not trouble:
                    self._told, self._since = what, self._known
                self._sent = now
            os.utime(self.file)   # So the status command can see that signals get through
        except Unsent as exc:
            logger.warning("Crash buyer: the email alarm is not working: %s", exc)
        except Exception:
            logger.exception("Crash buyer: the email alarm failed")
