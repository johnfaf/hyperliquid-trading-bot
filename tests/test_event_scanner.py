"""The news calendar reads the files as the offices really publish them, and only the firewall's clock decides."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from src.data import event_scanner
from src.data.event_scanner import EventScanner

# Cut from the real files of 26 December 2026.
JOBS = """BEGIN:VCALENDAR\r
X-WR-TIMEZONE:US-Eastern\r
BEGIN:VTIMEZONE\r
DTSTART:20070311T020000\r
END:VTIMEZONE\r
BEGIN:VEVENT\r
UID:f65741ec-4080-474c-b2e3-1349fe430963\r
DTSTART;TZID=US-Eastern:20261204T083000\r
DURATION:PT0M\r
SUMMARY:Employment Situation\r
LOCATION:Washington\\, DC\r
END:VEVENT\r
BEGIN:VEVENT\r
DTSTART;TZID=US-Eastern:20260714T083000\r
SUMMARY:Consumer Price Index\r
END:VEVENT\r
BEGIN:VEVENT\r
DTSTART;TZID=US-Eastern:20261230T100000\r
SUMMARY:Metropolitan Area Employment and Unemployment (Monthly)\r
END:VEVENT\r
END:VCALENDAR\r
"""
FED = "\ufeff" + json.dumps({"events": [
    {"description": "Supervision and Regulation", "title": "Panel Discussion", "time": "11:00 a.m.", "month": "2026-12", "days": "18", "type": "Speeches"},
    {"description": "Meeting of December 12-13", "title": "FOMC Meeting", "time": "2:00 p.m.", "month": "", "days": "3", "type": "events"},
    {"description": "Two-day meeting, December 8 - 9", "title": "FOMC Meeting", "time": "2:00 p.m.", "month": "2026-12", "days": "9", "type": "FOMC"},
    {"title": "FOMC Press Conference", "time": "2:30 p.m.", "month": "2026-12", "days": "9", "type": "FOMC"},
]})
OUTAGES = json.dumps({"incidents": [
    {"name": "Paused Sends/Receives - Cosmos (ATOM)", "impact": "major"},
    {"name": "Trading is down", "impact": "critical"},
]})
QUIET = json.dumps({"incidents": []})


class Pages:
    """Answers like the web, and counts how often it is asked."""

    def __init__(self, scanner, **pages):
        self.pages, self.asked = pages, []
        scanner.session.get = self.get

    def get(self, address, timeout):
        name = next(name for name in self.pages if name in address)
        self.asked.append(name)
        page = self.pages[name]
        if page is None:
            raise event_scanner.requests.ConnectionError("no answer")

        class Answer:
            content = page.encode()
            raise_for_status = staticmethod(lambda: None)
        return Answer


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def test_reads_the_published_files():
    assert [(when.astimezone(timezone.utc), what) for when, what in event_scanner.figures(JOBS)] == [
        (at("2026-12-04T13:30"), "Employment Situation"), (at("2026-07-14T12:30"), "Consumer Price Index")]
    assert [(when.astimezone(timezone.utc), what) for when, what in event_scanner.decisions(FED)] == [
        (at("2026-12-09T19:00"), "FOMC Meeting"), (at("2026-12-09T19:30"), "FOMC Press Conference")]
    assert list(event_scanner.outages(OUTAGES)) == [(None, "Trading is down")]


@pytest.mark.parametrize("now, waits, size", [
    ("2026-12-04T12:20", False, 1.0),    # more than an hour ahead
    ("2026-12-04T12:45", False, 0.6),    # within the hour before
    ("2026-12-04T13:20", True, 1.0),     # ten minutes before
    ("2026-12-04T13:59", True, 1.0),     # half an hour after
    ("2026-12-04T14:05", False, 1.0),
    ("2026-12-09T19:58", True, 1.0),     # the press conference goes on after the decision
])
def test_new_trades_wait_only_around_the_dates(now, waits, size):
    scanner = EventScanner()
    Pages(scanner, bls=JOBS, federalreserve=FED, coinbase=QUIET, kraken=QUIET)
    scanner.scan_events(at("2026-12-01T00:00"))
    state = scanner.get_risk_state(at(now))
    assert (state["block_new_entries"], state["size_multiplier"]) == (waits, size)
    assert bool(state["reasons"]) == (waits or size < 1)


def test_an_outage_counts_until_it_is_over():
    scanner, now = EventScanner(), at("2026-12-20T00:00")
    pages = Pages(scanner, bls=JOBS, federalreserve=FED, coinbase=OUTAGES, kraken=QUIET)
    scanner.scan_events(now)
    assert scanner.get_risk_state(now)["reasons"] == ["Outage at Coinbase: Trading is down"]
    pages.pages["coinbase"] = QUIET
    scanner.scan_events(now + timedelta(minutes=16))
    assert not scanner.get_risk_state(now)["block_new_entries"]


def test_asks_calendars_twice_a_day_and_status_pages_every_quarter_of_an_hour():
    scanner, now = EventScanner(), at("2026-12-20T00:00")
    pages = Pages(scanner, bls=JOBS, federalreserve=FED, coinbase=QUIET, kraken=QUIET)
    for minutes in (0, 5, 15, 30, 721):
        scanner.scan_events(now + timedelta(minutes=minutes))
    assert {name: pages.asked.count(name) for name in pages.pages} == {"bls": 2, "federalreserve": 2, "coinbase": 4, "kraken": 4}


@pytest.mark.parametrize("broken", [None, "<html>Access denied</html>", "BEGIN:VEVENT\nDTSTART:soon\nSUMMARY:Consumer Price Index\n"])
def test_a_page_that_cannot_be_read_is_reported_and_keeps_its_old_dates(broken):
    scanner = EventScanner()
    pages = Pages(scanner, bls=JOBS, federalreserve=FED, coinbase=QUIET, kraken=QUIET)
    scanner.scan_events(at("2026-12-04T00:00"))
    pages.pages["bls"] = broken
    scanner.scan_events(at("2026-12-04T13:25"))
    stats = scanner.get_stats(at("2026-12-04T13:25"))
    assert [name for name, source in stats["sources"].items() if not source["ok"]] == ["US jobs and inflation dates"]
    assert stats["next"] == {"at": "2026-12-04T13:30:00+00:00", "what": "Employment Situation"}
    assert scanner.get_risk_state(at("2026-12-04T13:25"))["block_new_entries"]


def test_asking_for_the_risk_never_opens_a_page():
    scanner = EventScanner()
    pages = Pages(scanner)
    assert scanner.get_risk_state() == {"block_new_entries": False, "reasons": [], "size_multiplier": 1.0}
    assert scanner.get_stats() == {"next": None, "outages": [], "sources": {}}
    assert pages.asked == []
