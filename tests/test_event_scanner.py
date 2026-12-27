"""The news calendar reads the files as the offices really publish them, and only the firewall's clock decides."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from src.data import event_scanner
from src.data.event_scanner import EventScanner

# Cut from the real pages of 27 December 2026.
JOBS = """<h2>Schedule of Releases for the Employment Situation</h2>
<table class="release-list"><thead><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr></thead><tbody>
<tr class="release-list-odd-row">\r
<td>November 2026</td>\r
<td>Dec. 04, 2026</td>\r
<td>08:30 AM</td>\r
</tr>
<tr class="release-list-even-row">
<td>April 2027</td>
<td>May 07, 2027</td>
<td>08:30 AM</td>
</tr></tbody></table>"""
PRICES = JOBS.replace("Employment Situation", "Consumer Price Index").replace("Dec. 04", "Dec. 10").replace("May 07", "May 12")
MEETING = """<div class="row fomc-meeting" ">

            <div class="fomc-meeting__month col-xs-5 col-sm-3 col-md-2"><strong>{}</strong></div>

            <div class="fomc-meeting__date col-xs-4 col-sm-9 col-md-10 col-lg-1">{}</div>
            <div class="col-xs-12 col-md-4 col-lg-2">"""
FED = "".join([
    '<div class="panel-heading"><h4><a id="42828">2026 FOMC Meetings</a></h4></div>', MEETING.format("December", "8-9*"),
    '<div class="panel-heading"><h4><a id="41021">2025 FOMC Meetings</a></h4></div>', MEETING.format("August", "22 (notation vote)"),
    '<div class="panel-heading"><h4><a id="45694">2027 FOMC Meetings</a></h4></div>', MEETING.format("Apr/May", "30-1")])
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


def web(scanner, **pages):
    return Pages(scanner, **{"empsit": JOBS, "cpi": PRICES, "ppi": PRICES, "federalreserve": FED, "coinbase": QUIET, "kraken": QUIET, **pages})


def test_reads_the_published_pages():
    assert [(when.astimezone(timezone.utc), what) for when, what in event_scanner.figures(JOBS)] == [
        (at("2026-12-04T13:30"), "Employment Situation"), (at("2027-05-07T12:30"), "Employment Situation")]
    assert [(when.astimezone(timezone.utc), what) for when, what in event_scanner.decisions(FED)] == [
        (at("2026-12-09T19:00"), "FOMC Meeting"), (at("2026-12-09T19:30"), "FOMC Press Conference"),
        (at("2027-05-01T18:00"), "FOMC Meeting"), (at("2027-05-01T18:30"), "FOMC Press Conference")]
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
    web(scanner)
    scanner.scan_events(at("2026-12-01T00:00"))
    state = scanner.get_risk_state(at(now))
    assert (state["block_new_entries"], state["size_multiplier"]) == (waits, size)
    assert bool(state["reasons"]) == (waits or size < 1)


def test_an_outage_counts_until_it_is_over():
    scanner, now = EventScanner(), at("2026-12-20T00:00")
    pages = web(scanner, coinbase=OUTAGES)
    scanner.scan_events(now)
    assert scanner.get_risk_state(now)["reasons"] == ["Outage at Coinbase: Trading is down"]
    pages.pages["coinbase"] = QUIET
    scanner.scan_events(now + timedelta(minutes=16))
    assert not scanner.get_risk_state(now)["block_new_entries"]


def test_asks_calendars_twice_a_day_and_status_pages_every_quarter_of_an_hour():
    scanner, now = EventScanner(), at("2026-12-20T00:00")
    pages = web(scanner)
    for minutes in (0, 5, 15, 30, 721):
        scanner.scan_events(now + timedelta(minutes=minutes))
    assert {name: pages.asked.count(name) for name in pages.pages} == {"empsit": 2, "cpi": 2, "ppi": 2, "federalreserve": 2, "coinbase": 4, "kraken": 4}


# Nobody answers, a page without a table, a page whose newest date is long over
@pytest.mark.parametrize("broken", [None, "<html>Access denied</html>", JOBS.replace("2027", "2025").replace("Dec. 04", "Nov. 06")])
def test_a_page_that_cannot_be_read_is_reported_and_keeps_its_old_dates(broken):
    scanner = EventScanner()
    pages = web(scanner)
    scanner.scan_events(at("2026-12-04T00:00"))
    pages.pages["empsit"] = broken
    scanner.scan_events(at("2026-12-04T13:25"))
    stats = scanner.get_stats(at("2026-12-04T13:25"))
    assert [name for name, source in stats["sources"].items() if not source["ok"]] == ["US jobs dates"]
    assert stats["next"] == {"at": "2026-12-04T13:30:00+00:00", "what": "Employment Situation"}
    assert scanner.get_risk_state(at("2026-12-04T13:25"))["block_new_entries"]


def test_asking_for_the_risk_never_opens_a_page():
    scanner = EventScanner()
    pages = Pages(scanner)
    assert scanner.get_risk_state() == {"block_new_entries": False, "reasons": [], "size_multiplier": 1.0}
    assert scanner.get_stats() == {"next": None, "outages": [], "sources": {}}
    assert pages.asked == []
