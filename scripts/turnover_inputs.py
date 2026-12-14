"""Verify complete historical equity sessions, BTC/ETH prices and both funding streams."""
from argparse import ArgumentParser
from datetime import datetime, time
from gzip import GzipFile
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from scripts.capital_challenger_sources import NY
from scripts.capture_gap_sessions import START, STOP, SYMBOLS
from scripts.entry_validation_data import ROOT, YEARS, archives, download, parse
from src.backtest.momentum_short_costs import MINUTE
from src.backtest.lower_turnover import Candle, STEP, Session


def eth_funding(name):
    return name.replace("BTCUSDT", "ETHUSDT")


def capture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pins = {}
    for year in YEARS:
        for kind, _, _, _, name, _ in archives(year):
            if kind != "funding" or eth_funding(name) in pins:
                continue
            target = folder / eth_funding(name)
            url = f"{ROOT}/fundingRate/ETHUSDT/{target.name}"
            raw = target.read_bytes() if target.exists() else download(url)
            digest = sha256(raw).hexdigest()
            if download(url + ".CHECKSUM").decode("ascii").split() != [digest, target.name]:
                raise ValueError("ETH funding checksum mismatch")
            if not target.exists():
                with target.open("xb") as fp:
                    fp.write(raw)
            pins[target.name] = digest
    path = folder / "eth.json"
    with path.open("x", encoding="ascii") as fp:
        json.dump(pins, fp, sort_keys=True, indent=2)
    return sha256(path.read_bytes()).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"input checksum mismatch: {path.name}")
    return raw


def crypto(original, inputs, hashes):
    manifest = json.loads(pinned(original / "archives.json", hashes["original"]))
    extra = json.loads(pinned(inputs / "eth.json", hashes["eth"]))
    prices, funding = ({"BTC": {}, "ETH": {}} for _ in range(2))
    seen = set()
    for year in YEARS:
        for kind, step, start, end, name, _ in archives(year):
            if name in seen:
                continue
            seen.add(name)
            raw = pinned(original / name, manifest[name])
            if kind == "funding":
                funding["BTC"].update(parse(raw, name, kind, step, start, end))
                src = eth_funding(name)
                eth = pinned(inputs / src, extra[src])
                funding["ETH"].update(parse(eth, src, kind, step, start, end))
            elif kind == "eth":
                # Use the full bar validation path, not the older ETH close-only projection.
                for t, b in parse(raw, name, "btc", step, start, end):
                    prices["ETH"][t] = Candle(*b[:4])
            else:
                group = []
                for t, b in parse(raw, name, kind, step, start, end):
                    group.append(b)
                    if len(group) == STEP // MINUTE:
                        prices["BTC"][t + MINUTE - STEP] = Candle(group[0].open, max(v.high for v in group),
                                                                  min(v.low for v in group), b.close)
                        group.clear()
                if group:
                    raise ValueError("incomplete BTC interval")
    if prices["BTC"].keys() != prices["ETH"].keys() or funding["BTC"].keys() != funding["ETH"].keys():
        raise ValueError("asynchronous pair inputs")
    return prices, funding


def stocks(inputs, digest):
    path = inputs / "sessions.json.gz"
    pinned(path, digest)
    with GzipFile(path) as fp:
        raw = fp.read(32_000_001)
    if len(raw) > 32_000_000:
        raise ValueError("oversized stock input")
    data = json.loads(raw)
    if (data["feed"], data["adjustment"]) != ("sip", "raw"):
        raise ValueError("unexpected stock tape")
    prices = {s: {} for s in SYMBOLS}
    sessions = []
    for row in data["sessions"]:
        a, b = row["start"], row["end"]
        op, cl = (datetime.fromtimestamp(u / 1000, NY) for u in (a, b))
        if (op.date().isoformat() != row["day"] or not START <= op.date() < STOP or op.date() != cl.date()
                or op.time() != time(9, 30) or cl.time() not in (time(13), time(16)) or op.weekday() > 4
                or set(row["prices"]) != set(SYMBOLS) or (sessions and a <= sessions[-1].end)):
            raise ValueError("invalid or duplicate session")
        sessions.append(Session(row["day"], a, b))
        for ticker in SYMBOLS:
            batch = row["prices"][ticker]
            if [x[0] for x in batch] != list(range(a, b, STEP)):
                raise ValueError(f"incomplete {ticker} bars on {row['day']}")
            for t, *values in batch:
                q = Candle(*values)
                if not (all(isfinite(v) for v in q)
                        and 0 < q.low <= min(q.open, q.close) <= max(q.open, q.close) <= q.high):
                    raise ValueError("bad historical stock bar")
                prices[ticker][t] = q
    if (len(sessions) < 700 or sessions[0].day != START.isoformat() or sessions[-1].day != "2026-11-30"):
        raise ValueError("incomplete stock calendar")
    return sessions, prices


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(capture(parser.parse_args().folder))
