"""Dates that shake the whole market: US jobs and inflation figures, decisions of the Fed, outages at Coinbase and Kraken.

In the five minutes after such a date Bitcoin, Ether, Solana and Dogecoin moved 2.6 to 4.5 times as much as at the same
time in other weeks (2020 to 2026), and up to twice as much in the half hour after that.  Other US figures, such as
GDP or regional jobs, moved them no more than usual, so they are left out.

The trading cycle keeps the dates fresh.  The firewall only reads what is known: no idea waits for a web page.
"""
from datetime import datetime, timedelta, timezone
import json
import logging
import re
from zoneinfo import ZoneInfo

import requests

import config

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")


def figures(text):
    """From the page of one release of the Bureau of Labor Statistics.  Their calendar file gets a new year too late."""
    what = re.search(r"Schedule of Releases for (?:the )?([^<]+)<", text)[1].strip()
    for month, day, time in re.findall(r"<td>\s*(\w{3})\.? (\d+, \d{4})\s*</td>\s*<td>\s*(\d+:\d\d [AP]M)", text):
        yield datetime.strptime(f"{month} {day} {time}", "%b %d, %Y %I:%M %p").replace(tzinfo=EASTERN), what


def decisions(text):
    """From the Fed's page of meetings.  The decision comes at 2 pm on the last day, the press conference at 2:30 pm."""
    for year, meetings in re.findall(r">(\d{4}) FOMC Meetings<(.*?)(?=>\d{4} FOMC Meetings<|\Z)", text, re.S):
        # "Apr/May 30-1" ends in May. A vote without a meeting has more words behind its day.
        for month, day in re.findall(r"meeting__month[^>]*>\s*<strong>(?:\w+/)?(\w{3})\w*</strong>\s*</div>\s*<div[^>]*meeting__date[^>]*>\s*(?:\d+-)?(\d+)\*?\s*<", meetings):
            last_day = datetime.strptime(f"{month} {day} {year}", "%b %d %Y").replace(tzinfo=EASTERN)
            yield last_day.replace(hour=14), "FOMC Meeting"
            yield last_day.replace(hour=14, minute=30), "FOMC Press Conference"


def outages(text):
    """Outages of a whole exchange that are not over yet, from its status page."""
    for incident in json.loads(text)["incidents"]:
        if incident["impact"] == "critical":
            yield None, incident["name"]


# Name, address, reader, minutes between two looks
CALENDARS = (
    ("US jobs dates", "https://www.bls.gov/schedule/news_release/empsit.htm", figures, 720),
    ("US consumer price dates", "https://www.bls.gov/schedule/news_release/cpi.htm", figures, 720),
    ("US producer price dates", "https://www.bls.gov/schedule/news_release/ppi.htm", figures, 720),
    ("Fed dates", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", decisions, 720),
)
STATUS_PAGES = (
    ("Coinbase", "https://status.coinbase.com/api/v2/incidents/unresolved.json", outages, 15),
    ("Kraken", "https://status.kraken.com/api/v2/incidents/unresolved.json", outages, 15),
)


class EventScanner:
    def __init__(self):
        self.pages = CALENDARS + STATUS_PAGES * config.EVENT_SCANNER_ENABLE_CRYPTO_INCIDENTS
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "HyperliquidBotEventScanner/1.0 (+official-release-tracker)"
        self.known = {}     # Page -> [(time or None while it lasts, what)]
        self.sources = {}   # Page -> how the last look went

    def scan_events(self, now=None):
        """Read the pages that are due.  A page that fails keeps what it said before."""
        now = now or datetime.now(timezone.utc)
        for name, address, reader, minutes in self.pages:
            last = self.sources.get(name)
            if last and now - last["looked"] < timedelta(minutes=minutes if last["ok"] else 15):
                continue
            try:
                answer = self.session.get(address, timeout=15)
                answer.raise_for_status()
                found = list(reader(answer.content.decode("utf-8", "replace")))
                if reader is not outages and not any(when > now for when, _ in found):
                    raise ValueError("no date ahead in it")
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                log.warning("Cannot read %s: %s", name, error)
                self.sources[name] = {"ok": False, "looked": now, "error": str(error)[:160]}
            else:
                self.known[name] = found
                self.sources[name] = {"ok": True, "looked": now, "error": ""}

    def get_risk_state(self, now=None) -> dict:
        """Whether a new trade should wait or be smaller, from what is known already."""
        now = now or datetime.now(timezone.utc)
        waits, smaller = [], []
        for name, found in list(self.known.items()):
            for when, what in found:
                minutes = (when - now).total_seconds() / 60 if when else 0
                if when is None:
                    waits.append(f"Outage at {name}: {what}")
                elif -config.EVENT_RISK_COOLDOWN_MINUTES <= minutes <= config.EVENT_RISK_BLOCK_MINUTES:
                    waits.append(f"{what} at {when.astimezone(timezone.utc):%H:%M} UTC")
                elif 0 < minutes <= config.EVENT_RISK_DEGRADE_LOOKAHEAD_MINUTES:
                    smaller.append(f"{what} at {when.astimezone(timezone.utc):%H:%M} UTC")
        return {"block_new_entries": bool(waits), "reasons": waits or smaller,
                "size_multiplier": config.EVENT_RISK_SIZE_MULTIPLIER if smaller and not waits else 1.0}

    def get_stats(self, now=None) -> dict:
        now = now or datetime.now(timezone.utc)
        ahead = sorted((when.astimezone(timezone.utc), what) for found in list(self.known.values()) for when, what in found if when and when > now)
        return {"next": {"at": ahead[0][0].isoformat(), "what": ahead[0][1]} if ahead else None,
                "outages": [what for found in list(self.known.values()) for when, what in found if when is None],
                "sources": {name: {**source, "looked": source["looked"].isoformat()} for name, source in list(self.sources.items())}}
