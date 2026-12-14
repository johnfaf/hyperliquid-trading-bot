"""Alpaca historical SIP data only. Emit compressed regular-session OHLC, never credentials."""
from datetime import date, datetime, time, timedelta
import gzip
import json
import os
import sys
from time import sleep
from urllib.error import HTTPError

from scripts.capital_challenger_sources import CALENDAR, NY, STOCK_ROOT, Client, StockHistory, timestamp, utc

SYMBOLS = ("AAPL", "MSFT", "NVDA", "TSLA")
START = date(2023, 12, 29)
STOP = date(2026, 12, 1)


def capture(feed):
    calendar = feed.get(CALENDAR, {"start": START.isoformat(), "end": (STOP - timedelta(days=1)).isoformat()})
    sessions = {}
    for row in calendar:
        day = date.fromisoformat(row["date"])
        op, cl = (time.fromisoformat(row[k]) for k in ("open", "close"))
        if (day in sessions or not START <= day < STOP or op != time(9, 30)
                or not time(12) <= cl <= time(16) or day.weekday() > 4):
            raise ValueError("invalid market calendar")
        start, end = (int(datetime.combine(day, x, NY).timestamp() * 1000) for x in (op, cl))
        sessions[day] = {"day": day.isoformat(), "start": start, "end": end, "prices": {s: [] for s in SYMBOLS}}
    if not sessions or min(sessions) != START or max(sessions) != STOP - timedelta(days=1):
        raise ValueError("missing first or final session")
    query = {"symbols": ",".join(SYMBOLS), "timeframe": "5Min", "adjustment": "raw", "sort": "asc",
             "feed": "sip", "start": utc(sessions[min(sessions)]["start"]),
             "end": utc(sessions[max(sessions)]["end"] - 1), "limit": 10000}
    tokens = set()
    for page_no in range(400):
        for attempt in range(4):
            try:
                page = feed.get(STOCK_ROOT + "bars", query)
                break
            except OSError as err:
                if attempt == 3 or (isinstance(err, HTTPError) and err.code not in (429, 500, 502, 503, 504)):
                    raise
                sleep(2 ** (attempt + 1))
        if (page_no + 1) % 50 == 0:
            print(f"Received {page_no + 1} SIP pages", file=sys.stderr, flush=True)
        for symbol, batch in page["bars"].items():
            if symbol not in SYMBOLS:
                raise ValueError("unexpected ticker")
            for bar in batch:
                at = timestamp(bar["t"])
                session = sessions.get(datetime.fromtimestamp(at / 1000, NY).date())
                if session and session["start"] <= at < session["end"]:
                    session["prices"][symbol].append([at, *(bar[k] for k in ("o", "h", "l", "c"))])
        token = page.get("next_page_token")
        if not token:
            return {"feed": "sip", "adjustment": "raw", "sessions": [sessions[k] for k in sorted(sessions)]}
        if not isinstance(token, str) or token in tokens:
            raise ValueError("invalid page token")
        tokens.add(token)
        query["page_token"] = token
    raise ValueError("too many pages")


if __name__ == "__main__":
    if os.getenv("STOCK_PAPER_SEND_ORDERS") != "false":
        raise ValueError("requires isolated data-only environment")
    history = StockHistory(Client(), os.getenv("STOCK_PAPER_KEY"), os.getenv("STOCK_PAPER_SECRET"))
    tape = json.dumps(capture(history), separators=(",", ":"), allow_nan=False, sort_keys=True)
    sys.stdout.buffer.write(gzip.compress(tape.encode("ascii"), mtime=0))
