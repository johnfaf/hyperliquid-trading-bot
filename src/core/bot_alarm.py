"""What the main bot tells its email alarm: whether it still works, and with it the index dip buyer.

This runs in a thread of its own.  When the main loop hangs, nothing else notices: the other parts go on, and so does
the dashboard.  When the whole bot is down, the alarm falls silent, and that causes an email too.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

import config
from src.core import clock_provider
from src.core.email_alarm import MINUTE_MS, Alarm, utc
from src.core.health_registry import SubsystemHealthRegistry, SubsystemState
from src.data import database as db
from src.data.hyperliquid_client import get_all_mids
from src.trading import index_dip_buyer

GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot#email-alarm"   # Short, or phones shrink the whole email
HOUR_MS = 60 * MINUTE_MS
DAY_MS = 24 * HOUR_MS
LATE_MS = 15 * MINUTE_MS      # Without a good round or a price.  A round takes seconds or a few minutes
FAILED_MS = 15 * MINUTE_MS    # A part that keeps failing is started again after a while, and looks well for some minutes
MIN_FREE = 2e9                # Bytes on the disk.  Everything on the server stops when it is full


def alarm() -> Alarm:
    return Alarm(Path(config.DB_PATH), "the main bot", GUIDE)


class BotAlarm:
    def __init__(self, health: SubsystemHealthRegistry):
        self.health, self.alarm, self._started = health, alarm(), clock_provider.unix_ms()
        self._round = self._trading_round = 0   # When one last worked.  Until one has, the alarm does not say that all is well
        self._priced = self._started            # When there were prices last
        self._failed: Dict[str, int] = {}    # When a part was last seen broken
        self._since: Dict[str, int] = {}     # What is wrong, and since when

    def worked(self, trading: bool) -> None:
        """A round of the main loop is done and had no error."""
        self._round = clock_provider.unix_ms()
        if trading:
            self._trading_round = self._round

    def tick(self) -> None:
        self.alarm.beat(clock_provider.unix_ms(), self.report)

    def report(self, now: int) -> Tuple[str, str]:
        """(The worst of what is wrong, or ""; what it holds).

        Trouble that can last counts for a day.  The alarm goes off only once, so after that it must be quiet again, or
        nobody would hear that the bot itself is down.
        """
        path = index_dip_buyer.path_for()
        dips = index_dip_buyer.status(path, now) if config.INDEX_DIP_BUYER_ENABLED and path.exists() else None
        wrong = {what: (details, lasts) for what, details, lasts in self._wrong(now, dips)}
        self._since = {what: self._since.get(what, now) for what in wrong}
        told = [what for what, (_, lasts) in wrong.items() if lasts and now >= self._since[what] + DAY_MS]
        for what, (details, _) in wrong.items():
            if what not in told:
                return f"{what}: {details}" if details else what, ""
        count = len(db.get_open_paper_trades())
        held = f"{count} paper trade{'s' * (count != 1)}" + (f", and the index dip buyer holds {dips['open']}" if dips else "")
        return "", held + (f". You know already that {' and that '.join(told)}" if told else "")

    def _wrong(self, now: int, dips: Optional[Mapping[str, Any]]) -> Iterator[Tuple[str, str, bool]]:
        """(What, details, whether it can last), the worst first."""
        if get_all_mids():
            self._priced = now
        if now > self._priced + LATE_MS:
            yield "it gets no prices from Hyperliquid", f"none since {utc(self._priced)}", False
        if now > self._round + LATE_MS:
            yield "it hangs or keeps failing", f"no good round since {utc(self._round or self._started)}", False
        last = self._trading_round or self._started
        if now > last + 2 * config.TRADING_CYCLE_INTERVAL * 1_000 + LATE_MS:
            yield "it cannot look for new trades", f"no good look since {utc(last)}", False
        if config.INDEX_DIP_BUYER_ENABLED:
            if not dips:
                yield "the index dip buyer has not started", "", False
            elif dips["state"] == "not running":
                yield "the index dip buyer does not look at its markets any more", "", False
            elif now // HOUR_MS > dips["hour"] + 1:
                yield "the index dip buyer gets no answer from the exchange", "", False
            elif dips["state"] == "stuck":
                yield "the index dip buyer could not act on the last close of the stock market", "", False
            if dips and dips["stopped_ms"]:
                yield "the index dip buyer has stopped for good, by its loss limit or the close command", "", True
            elif dips and dips["state"] == "fee":
                yield "the index dip buyer buys nothing, because an order there costs too much now", "", True
        free = shutil.disk_usage(Path(config.DB_PATH).resolve().parent).free
        if free < MIN_FREE:
            yield "the disk is nearly full", f"{free / 1e9:.1f} GB left", True
        self._failed.update({name: now for name, part in self.health.get_all().items() if part.state is SubsystemState.FAILED})
        failed = [name for name, seen in self._failed.items() if now < seen + FAILED_MS]
        if failed:
            yield "a part of it has failed", ", ".join(sorted(failed)), True
