"""Read-only inputs for the capital challenger research runner."""

from collections import defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
import json
from math import isfinite
import sqlite3
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, build_opener
from zoneinfo import ZoneInfo

from scripts.run_stock_orb_replay import NoRedirects
from src.backtest.capital_crypto import BookFrame, HOUR, MIN, Series
from src.backtest.capital_stock import Quote, Session, TICKERS
from src.learning.btc_short_challenger import load_dataset


NY = ZoneInfo("America/New_York")
SPOT_PATHS = (
    "https://api.exchange.coinbase.com/products/BTC-USD/candles",
    "https://www.bitstamp.net/api/v2/ohlc/btcusd/",
)
HL_INFO = "https://api.hyperliquid.xyz/info"
STOCK_ROOT = "https://data.alpaca.markets/v2/stocks/"
CALENDAR = "https://paper-api.alpaca.markets/v2/calendar"


def timestamp(value):
    d = datetime.fromisoformat(value)
    if d.utcoffset() is None:
        raise ValueError("UTC offset required")
    return int(d.timestamp() * 1000)


def utc(at):
    return datetime.fromtimestamp(at / 1000, UTC).isoformat()


def readonly(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=4)


def quote_frames(path, start, end):
    rows = {}
    with closing(readonly(path)) as db:
        for row in db.execute("""SELECT at,bid,ask,bid_usd,ask_usd,bid_depth,ask_depth
                FROM frames WHERE coin='BTC' AND at>=? AND at<? AND state='ready'
                AND book_received_ms<at AND book_received_ms>=at-3000
                AND book_venue_ms<=at AND book_venue_ms>=at-3000 ORDER BY at""", (start, end)):
            at, bid, ask, bid_usd, ask_usd, bid_depth, ask_depth = row
            if all(v is not None and isfinite(v) and v > 0 for v in row[1:]) and bid < ask:
                rows[at] = BookFrame(at, bid, ask, bid_usd, ask_usd, bid_depth + ask_depth)
    return Series(rows)


def funding_values(path, start, end):
    with closing(readonly(path)) as db:
        return {h: rate * px for h, rate, px in db.execute("""SELECT r.hour_ms, r.rate, o.price
            FROM paper_funding_rates r JOIN paper_oracle_samples o USING(coin,hour_ms)
            WHERE r.coin='BTC' AND r.hour_ms>=? AND r.hour_ms<? AND r.conflicted=0
                AND r.published_ms BETWEEN r.hour_ms AND r.hour_ms+30000
                AND r.received_ms>=r.published_ms AND r.received_ms<=?
                AND o.received_ms<r.hour_ms AND o.received_ms>=r.hour_ms-120000""", (start, end, end))
            if h % HOUR == 0 and isfinite(rate) and abs(rate) <= .10 and isfinite(px) and px > 0}


def paper_receipts(path, start, end):
    # Entry eligibility uses the point-in-time receipt, not whether a later close won.
    data = load_dataset(path, datetime.fromtimestamp(end / 1000, UTC))
    cohorts = defaultdict(list)
    for entry in data["candidates"]:
        at = timestamp(entry["decision_utc"])
        if start <= at < end:
            cohorts[tuple(entry["cohort"])].append((at, str(entry["trade_id"]), timestamp(entry["opened_utc"])))
    with closing(readonly(path)) as db:
        interest = Series({at: float(oi) for at, oi in db.execute(
            """SELECT timestamp_ms, open_interest FROM open_interest_history
            WHERE coin='BTC' AND source='hyperliquid' AND timestamp_ms>=? AND timestamp_ms<?""",
            (start - 3 * HOUR, end)) if isfinite(oi) and oi > 0})
        signals = [timestamp(when) for (when,) in db.execute(
            """SELECT opened_at FROM paper_trades WHERE coin='BTC' AND side='short' AND opened_at>=? AND opened_at<?
            AND json_valid(metadata) AND json_extract(metadata,'$.source')='strategy'
            AND json_extract(metadata,'$.strategy_type')='scalping'""", (utc(start - 8 * HOUR), utc(end)))]
    signals.extend(row[0] for cohort in cohorts.values() for row in cohort)
    return cohorts, signals, interest, {"verified_closes_all_180d": len(data["verified"]), "exclusions_all_180d": data["exclusions"]}


class Client:
    def __init__(self):
        self.opener = build_opener(NoRedirects())

    def get(self, endpoint, params, headers=None):
        req = Request(endpoint + "?" + urlencode(params), headers={"User-Agent": "capital-research/1", **(headers or {})})
        return self.read(req)

    def funding(self, start, end):
        return self.info({"type": "fundingHistory", "coin": "BTC", "startTime": start, "endTime": end - 1})

    def btc_context(self):
        meta, contexts = self.info({"type": "metaAndAssetCtxs"})
        matches = [ctx for asset, ctx in zip(meta["universe"], contexts, strict=True) if asset["name"] == "BTC"]
        if len(matches) != 1:
            raise ValueError("BTC context ambiguous")
        oi, oracle = (float(matches[0][k]) for k in ("openInterest", "oraclePx"))
        if not all(isfinite(v) and v > 0 for v in (oi, oracle)):
            raise ValueError("BTC context incomplete")
        return oi, oracle

    def info(self, body):
        req = Request(HL_INFO, method="POST", headers={"Content-Type": "application/json"},
                      data=json.dumps(body).encode("utf-8"))
        return self.read(req)

    def read(self, req):
        with self.opener.open(req, timeout=12) as response:
            raw = response.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ValueError("oversized public data response")
        sleep(.1)
        return json.loads(raw)


def proxy_funding_values(client, start, end, exact, spot_a, spot_b):
    """Supplement historical costs using published rates and a two-spot price proxy."""
    values, rates = dict(exact), {}
    span = 7 * 24 * HOUR
    for left in range(start, end, span):
        right = min(end, left + span)
        for row in client.funding(left, right):
            stamp, rate = row["time"], float(row["fundingRate"])
            hour = stamp // HOUR * HOUR
            if (row["coin"] != "BTC" or type(stamp) is not int or not left <= hour < right
                    or not 0 <= stamp - hour <= 30_000 or not isfinite(rate) or abs(rate) > .04):
                raise ValueError("malformed public funding settlement")
            if hour in rates and rates[hour] != rate:
                raise ValueError("conflicting public funding settlements")
            rates[hour] = rate
    for hour, rate in rates.items():
        if hour in values:
            continue
        # This is the bar ending five minutes before the settlement, with the
        # same publication delay as all other historical spot observations.
        previous = hour - 4 * MIN
        a, b = spot_a.get(previous), spot_b.get(previous)
        if a and b and abs(a / b - 1) <= .002:
            values[hour] = rate * (a + b) / 2
    return values


def spot_series(client, venue, start, end):
    step = 5 * MIN
    count = 275 if venue == 0 else 900
    start = start // step * step
    prices = {}
    for left in range(start, end, count * step):
        right = min(end, left + count * step)
        if venue == 0:
            payload = client.get(SPOT_PATHS[0], {"start": utc(left), "end": utc(right), "granularity": 300})
            candles = ((int(r[0]), float(r[4])) for r in payload)
        else:
            payload = client.get(SPOT_PATHS[1], {"start": left // 1000, "end": right // 1000 - 1,
                                                 "step": 300, "limit": count, "exclude_current_candle": "true"})
            candles = ((int(r["timestamp"]), float(r["close"])) for r in payload["data"]["ohlc"])
        for sec, price in candles:
            stamp = sec * 1000
            if left <= stamp < right and stamp % step == 0 and isfinite(price) and price > 0:
                if stamp + step + MIN in prices and prices[stamp + step + MIN] != price:
                    raise ValueError("conflicting spot bars")
                prices[stamp + step + MIN] = price
    return prices


class StockHistory:
    def __init__(self, client, key, secret):
        if not key or not secret:
            raise ValueError("existing Alpaca paper market-data credentials unavailable")
        self.client = client
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.cache = {}

    def get(self, url, params):
        return self.client.get(url, params, self.headers)

    def bars(self, begin, end, adjustment, *, symbols=TICKERS):
        query = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": begin.isoformat(), "end": end.isoformat(),
                 "limit": 2000, "feed": "iex", "sort": "asc", "adjustment": adjustment}
        rows, tokens = defaultdict(dict), set()
        for _ in range(8):
            payload = self.get(STOCK_ROOT + "bars", query)
            for symbol, bars in payload["bars"].items():
                for bar in bars:
                    timestamped = datetime.fromisoformat(bar["t"])
                    if timestamped.utcoffset() is None:
                        raise ValueError("untimed daily bar")
                    stamp = timestamped.astimezone(NY)
                    c = float(bar["c"])
                    if stamp.time() != time() or stamp.date() in rows[symbol] or not isfinite(c) or c <= 0:
                        raise ValueError("invalid or duplicate daily bar")
                    rows[symbol][stamp.date()] = c
            token = payload.get("next_page_token")
            if not token:
                return rows
            if not isinstance(token, str) or token in tokens:
                break
            tokens.add(token)
            query["page_token"] = token
        raise ValueError("incomplete daily bar pagination")

    def sessions(self, earlier, end):
        cal = self.get(CALENDAR, {"start": earlier.isoformat(), "end": (end - timedelta(days=1)).isoformat()})
        begin_at, end_at = (datetime.combine(day, time(), NY) for day in (earlier, end))
        raw, adjusted = (self.bars(begin_at, end_at - timedelta(microseconds=1), mode) for mode in ("raw", "all"))
        sessions, ratios = [], {}
        if not cal:
            raise ValueError("missing Alpaca trading calendar")
        for row in sorted(cal, key=lambda r: r["date"]):
            d = date.fromisoformat(row["date"])
            op, cl = (time.fromisoformat(row[k]) for k in ("open", "close"))
            if not earlier <= d < end or op != time(9, 30) or not time(12) <= cl <= time(16):
                raise ValueError("unexpected Alpaca calendar session")
            prices, actions, present = {}, set(), {}
            for ticker in TICKERS:
                a, b = raw[ticker].get(d), adjusted[ticker].get(d)
                if a is None or b is None:
                    actions.add(ticker)
                    continue
                prices[ticker], present[ticker] = a, b / a
                if ticker not in ratios or abs(present[ticker] / ratios[ticker] - 1) > .0002:
                    actions.add(ticker)
            ratios = present
            sessions.append(Session(str(d), *(int(datetime.combine(d, t, NY).timestamp() * 1000) for t in (op, cl)),
                                    prices, frozenset(actions)))
        return sessions

    def quote(self, symbol, t):
        key = (symbol, t)
        if key not in self.cache:
            result = self.get(STOCK_ROOT + symbol + "/quotes", {"start": utc(t + 1000), "end": utc(t + 30_000),
                                                               "feed": "sip", "sort": "asc", "limit": 150})
            self.cache[key] = next((q for r in result["quotes"] or ()
                                    if (q := Quote(timestamp(r["t"]), float(r["bp"]), float(r["ap"]),
                                                   float(r["bs"]), float(r["as"]))).valid(t)), None)
            if self.cache[key] is None and result.get("next_page_token"):
                raise ValueError("unresolved historical quote page")
        return self.cache[key]
