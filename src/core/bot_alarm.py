"""What the main bot tells its email alarm: whether it still works, and with it the accounts that run inside it.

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
from src.trading import coin_dip_buyer, index_dip_buyer, joint_account

GUIDE = "https://github.com/johnfaf/hyperliquid-trading-bot#email-alarm"   # Short, or phones shrink the whole email
HOUR_MS = 60 * MINUTE_MS
DAY_MS = 24 * HOUR_MS
LATE_MS = 15 * MINUTE_MS      # Without a good round or a price.  A round takes seconds or a few minutes
FAILED_MS = 15 * MINUTE_MS    # A part that keeps failing is started again after a while, and looks well for some minutes
MIN_FREE = 2e9                # Bytes on the disk.  Everything on the server stops when it is full
# The accounts that run inside the bot, the setting that switches each one on, and what it acts on
BUYERS = (("the index dip buyer", "INDEX_DIP_BUYER_ENABLED", index_dip_buyer, "the last close of the stock market"),
          ("the coin dip buyer", "COIN_DIP_BUYER_ENABLED", coin_dip_buyer, "the prices of the last hour"),
          ("the joint account", "JOINT_ACCOUNT_ENABLED", joint_account, None))     # It follows others, and acts on nothing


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
        buyers = {name: buyer.status(buyer.path_for(), now) if buyer.path_for().exists() else None
                  for name, switch, buyer, _ in BUYERS if getattr(config, switch)}
        wrong = {what: (details, lasts) for what, details, lasts in self._wrong(now, buyers)}
        self._since = {what: self._since.get(what, now) for what in wrong}
        told = [what for what, (_, lasts) in wrong.items() if lasts and now >= self._since[what] + DAY_MS]
        for what, (details, _) in wrong.items():
            if what not in told:
                return f"{what}: {details}" if details else what, ""
        count = len(db.get_open_paper_trades())
        held = [f"{count} paper trade{'s' * (count != 1)}", *(f"{name} {buyer['open']}" for name, buyer in buyers.items() if buyer and "open" in buyer)]
        return "", ", ".join(held) + (f". You know already that {' and that '.join(told)}" if told else "")

    def _wrong(self, now: int, buyers: Mapping[str, Optional[Mapping[str, Any]]]) -> Iterator[Tuple[str, str, bool]]:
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
        acts_on = {name: what for name, _, _, what in BUYERS}
        for name, buyer in buyers.items():
            if not buyer:
                yield f"{name} has not started", "", False
            elif buyer["state"] == "not running":
                yield f"{name} does not work any more", "", False
            elif now // HOUR_MS > buyer["hour"] + 1:
                yield f"{name} gets no answer from the exchange", "", False
            elif buyer["state"] == "stuck":
                yield f"{name} could not act on {acts_on[name]}", "", False
            if buyer and buyer["stopped_ms"]:
                yield f"{name} has stopped for good, by its loss limit or the close command", "", True
            elif buyer and buyer["state"] == "fee":
                yield f"{name} buys nothing, because an order there costs too much now", "", True
            elif buyer and buyer["state"] == "pool":
                yield "Hyperliquid's own pool has lost money", f"it is {buyer['fall']:.1%} below its best value", True
            elif buyer and buyer["state"] == "waiting":
                yield f"{name} does not hear from the {' and the '.join(buyer['silent'])}", "", True
        free = shutil.disk_usage(Path(config.DB_PATH).resolve().parent).free
        if free < MIN_FREE:
            yield "the disk is nearly full", f"{free / 1e9:.1f} GB left", True
        self._failed.update({name: now for name, part in self.health.get_all().items() if part.state is SubsystemState.FAILED})
        failed = [name for name, seen in self._failed.items() if now < seen + FAILED_MS]
        if failed:
            yield "a part of it has failed", ", ".join(sorted(failed)), True
