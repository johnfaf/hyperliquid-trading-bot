"""One bounded, public L2/print observation. No orders or account identifiers stored."""
from collections import Counter
import json
from time import monotonic

from scripts.run_trailing_shadow import now
from src.backtest.market_selector import COINS
from src.data.absorption_feed import FRESH_MS, number, sided_book

INTERVAL = 300_000
NOTIONAL = 10000 / 3


class Sample:
    """Freeze top of book at a preset time, then accumulate deduplicated opposing trades."""

    def __init__(self, start, *, extended=False):
        self.start = start
        self.extended = extended
        self.end = start + INTERVAL
        self.quotes = {}
        self.latest = {}
        self.silence = Counter()
        self.seen = set()
        self.bad = set()
        self.volume = {c: Counter() for c in COINS}

    def ingest(self, msg, received):
        channel, data = msg.get("channel"), msg.get("data")
        if channel == "error":
            raise ValueError("public subscription failed")
        if channel == "l2Book":
            c = data["coin"]
            try:
                book = sided_book(data, received)
            except (ValueError, KeyError, TypeError, IndexError, OverflowError):
                self.bad.add(c)
                return
            if received <= self.start and book[0] <= self.start:
                if c not in self.quotes or book[0] >= self.quotes[c][0]:
                    self.quotes[c] = book
            else:
                self.silence[c] = max(self.silence[c], received - self.latest.get(c, self.start))
                if self.silence[c] > FRESH_MS:
                    self.bad.add(c)
            self.latest[c] = received
        if channel != "trades":
            return
        for event in data:
            c, t, tid = event["coin"], event["time"], event["tid"]
            if not self.start < t < self.end or (c, t, tid) in self.seen:
                continue
            if (type(tid) is not int or tid < 0 or event["side"] not in ("A", "B")
                    or received < self.start or not -500 <= received - t <= FRESH_MS):
                self.bad.add(c)
                continue
            self.seen.add((c, t, tid))
            if len(self.seen) > 500000:
                raise ValueError("excessive event volume")
            if c not in self.quotes:
                continue
            buy = event["side"] == "A"  # seller hitting our hypothetical bid
            limit = self.quotes[c][2 if buy else 3]
            px, qty = number(event["px"]), number(event["sz"])
            name = "bid" if buy else "ask"
            v = self.volume[c]
            v["prints"] += 1
            if self.extended:
                v["sell" if buy else "buy"] += px * qty
            if px == limit:
                v[name + "_at"] += qty * limit
            elif (px < limit if buy else px > limit):
                v[name + "_through"] += qty * limit

    def finish(self, at):
        if at < self.end + FRESH_MS:
            raise ValueError("unfinished depth window")
        rows = {}
        for c in COINS:
            quote = self.quotes.get(c)
            if (not quote or c in self.bad or self.start - quote[0] > FRESH_MS
                    or self.end - self.latest.get(c, 0) > FRESH_MS):
                rows[c] = dict(status="gap", max_gap_ms=self.silence[c], prints=self.volume[c]["prints"])
                continue
            v = self.volume[c]
            rows[c] = dict(status="observed", venue=quote[0], received=quote[1],
                           max_gap_ms=self.silence[c], prints=v["prints"])
            if self.extended:
                rows[c].update(buy=v["buy"], sell=v["sell"])
            for i, side in enumerate(("bid", "ask")):
                queue, same, beyond = quote[4+i], v[side+"_at"], v[side+"_through"]
                rows[c][side] = dict(limit=quote[2+i], ahead_usd=queue, at_usd=same, through_usd=beyond,
                                     supported=beyond >= NOTIONAL or same >= queue + NOTIONAL)
                if self.extended:
                    rows[c][side]["depth_usd"] = quote[6+i]
        return dict(start=self.start, end=self.end, quotes=rows, orders_enabled=False)


def capture(start, *, extended=False):
    import websocket

    if not 0 < start - now() <= 60000:
        raise ValueError("require a future probe boundary within one minute")
    sample = Sample(start, extended=extended)
    ws = websocket.create_connection("wss://api.hyperliquid.xyz/ws", timeout=6)
    try:
        ws.settimeout(2)
        for c in COINS:
            for kind in ("l2Book", "trades"):
                subscription = {"type": kind, "coin": c}
                if kind == "l2Book":
                    subscription["fast"] = True
                ws.send(json.dumps({"method": "subscribe", "subscription": subscription}))
        deadline = monotonic() + 375
        ping = monotonic() + 20
        while now() < sample.end + FRESH_MS:
            if monotonic() >= deadline:
                raise ValueError("capture deadline exceeded")
            if monotonic() >= ping:
                ws.send('{"method":"ping"}')
                ping = monotonic() + 20
            try:
                msg = json.loads(ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            sample.ingest(msg, now())
    finally:
        ws.close(timeout=1)
    return sample.finish(now())
