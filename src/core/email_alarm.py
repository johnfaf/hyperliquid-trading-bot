"""Email alarm through a free account at Healthchecks.io, for the crash buyers and for the main bot.

That service sends an email when it is told that something is wrong, and also when it has heard nothing
for an hour.  So it notices what a program cannot report itself: that its server or container is down.

The address to report to is kept in a file beside the account's.  Whoever knows it can silence the alarm,
so it is never logged.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

MINUTE_MS = 60_000
EVERY_MS = 5 * MINUTE_MS       # The service asks for no more signals than necessary
PATIENCE_MS = 30 * MINUTE_MS   # Shorter trouble, such as a pause of the exchange, is not worth an email
SILENT_MS = 3 * MINUTE_MS      # When nothing has got through for so long, the alarm itself does not work
ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")   # The secret part of an address


class Unsent(Exception):
    """A signal did not get through.  The text says why, and never holds the address."""


def file_for(account: Path) -> Path:
    return Path(account).with_suffix(".alarm")


def heard(account: Path) -> Optional[int]:
    """When a signal last got through.  None without an alarm."""
    file = file_for(account)
    return int(file.stat().st_mtime * 1000) if file.exists() else None


def mark(address: str) -> str:
    """Enough to see that two alarms have the same address, and too little to use it."""
    return hashlib.sha256(address.strip().encode()).hexdigest()[:8]


def utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class Alarm:
    """The signals of one program.  ``who`` is what the emails call it, ``guide`` a short link to what to do about them."""

    def __init__(self, account: Path, who: str, guide: str):
        self.file, self.who, self.guide = file_for(account), who, guide
        self._next = self._sent = 0         # Next look, and last signal
        self._told, self._since = "", 0     # What is wrong according to the last email, and since when
        self._known = 0                     # When there was nothing else wrong last

    def _send(self, address: str, text: str, event: str = "") -> None:
        """Report that all is well, or with "/fail" that it is not.  After "/start" the next report is due within an hour."""
        message = f"{textwrap.fill(text, 45)}\n\nWhat to do about an alarm:\n{self.guide}"   # Phones do not wrap these lines
        try:
            answer = requests.post(address + event, data=message.encode(), timeout=(4, 6))
        except Exception as exc:   # Whatever it is, its own text may have the address
            raise Unsent(f"Healthchecks.io cannot be reached ({type(exc).__name__})") from None
        said = ID.sub("...", answer.text.strip())[:80]
        if said == "OK (not found)":   # With the status of a success
            raise Unsent("Healthchecks.io does not know this address")
        if answer.status_code != 200 or said != "OK":
            raise Unsent(f"Healthchecks.io answered {answer.status_code}: {said}")

    def arm(self, pasted: str, others: Iterable[str] = ()) -> None:
        """Send a test alarm to an address and keep it.  The running program finds it within a minute.

        ``others`` are the marks of alarms whose files are not in the same folder.
        """
        found = ID.search(pasted.lower())
        if not found:
            raise Unsent("a ping address is https://hc-ping.com/ followed by 36 letters, digits and dashes")
        address = f"https://hc-ping.com/{found.group()}"
        beside = {mark(file.read_text()) for file in self.file.parent.glob("*.alarm") if file != self.file}
        if mark(address) in beside.union(others):
            raise Unsent("another of your alarms has this address, and each would hide that the other has stopped. "
                         "Click Add Check there, and take the new one's")
        self._send(address, "The alarm is being set up.")   # An alarm is only sent for a check that was not down already
        self._send(address, f"This is only a test, sent while setting up the alarm of {self.who}. "
                            f"The next email, UP, comes when {self.who} has reported that it is ready, within about ten minutes.", "/fail")
        with os.fdopen(os.open(self.file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
            out.write(address)

    def set_up(self, others: Iterable[str] = ()) -> None:
        """Ask for the address on the terminal."""
        print(f"Email alarm: Healthchecks.io sends you an email when {self.who} stops. It is free.\n"
              "Sign up at https://healthchecks.io with your email address, or log in if you have an account.\n"
              "Then copy the address beside \"My First Check\". It starts with https://hc-ping.com/\n"
              "If another alarm uses that one already, click Add Check and take the new one's.")
        try:
            while pasted := input("Paste the address, or press Enter to skip this: ").strip():
                try:
                    self.arm(pasted, others)
                except Unsent as exc:
                    print(f"That did not work: {exc}.")
                    continue
                print("The alarm is set. You should get two emails: a test alarm, DOWN, about now, and UP within ten\n"
                      f"minutes, when {self.who} reports that it is ready. If not, look in your spam folder.")
                return
        except EOFError:
            print("\nThere is no terminal to answer in. With Docker, use: docker exec -it")
        print("Nothing was changed.")

    def beat(self, now: int, report: Callable[[int], Tuple[str, str]]) -> None:
        """To be called every few seconds, with a function that gives (what is wrong, or ""; what is held).

        What follows a colon are details.  Only the words before it say whether something else is wrong now,
        which is worth another email.  It raises nothing: the alarm must never keep the program from trading.
        """
        if now < self._next:
            return
        self._next = now + MINUTE_MS
        try:
            if not self.file.exists():
                self._known = now
                return
            address = self.file.read_text().strip()
            try:
                trouble, held = report(now)
            except Exception as exc:
                logger.exception("%s: cannot see how it is doing", self.who.capitalize())
                trouble, held = f"it cannot see how it is doing: {type(exc).__name__}", ""
            what = trouble.split(":")[0]
            if what in ("", self._told) or not self._known:
                self._known = now
            new = now >= self._known + PATIENCE_MS
            if now >= self._sent + EVERY_MS and (new or what in ("", self._told)):
                if new:   # An alarm is only sent for a check that was not down already
                    self._send(address, "Something is wrong. The next email, DOWN, says what.")
                if trouble:   # Only the first of these signals causes an email
                    since = self._known if new else self._since
                    self._send(address, f"{self.who.capitalize()} is running, but something has been wrong since "
                                        f"{utc(since)}: {trouble}.", "/fail")
                else:
                    text = (f"Last report of {self.who}, {utc(now)}: all is well, and it holds {held}. "
                            "If the subject says DOWN, nothing was heard after that, so its server may be down.")
                    self._send(address, text)
                    self._send(address, text, "/start")
                if new or not trouble:
                    self._told, self._since = what, self._known
                self._sent = now
            os.utime(self.file)   # So the status command can see that signals get through
        except Unsent as exc:
            logger.warning("%s: the email alarm is not working: %s", self.who.capitalize(), exc)
        except Exception:
            logger.exception("%s: the email alarm failed", self.who.capitalize())
