"""Capture and independently verify minute bars for the BTC perpetual proxy, never for trading."""
from argparse import ArgumentParser
import csv
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from math import isfinite
from pathlib import Path
from time import sleep
from typing import NamedTuple
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

from src.backtest.momentum_short_costs import HORIZON, MINUTE

START = datetime(2026, 1, 1, tzinfo=UTC)
ARCHIVE = "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m"
API = "https://fapi.binance.com/fapi/v1/klines"


class Bar(NamedTuple):
    open: float
    high: float
    low: float
    close: float
    volume_usd: float
    taker_buy_usd: float


def ms(dt):
    return int(dt.timestamp()) * 1000


def fetch(url):
    with urlopen(url, timeout=30) as response:
        data = response.read(5_000_001)
    if len(data) > 5_000_000:
        raise ValueError("oversized download")
    return data


def capture(folder, until):
    if until <= START or until.year != START.year:
        raise ValueError("expected a 2026 cutoff")
    folder.mkdir(parents=True, exist_ok=False)
    files = {}

    def save(name, raw, url):
        with (folder / name).open("xb") as out:
            out.write(raw)
        files[name] = {"sha256": sha256(raw).hexdigest(), "url": url}

    def rest(start, stop):
        while start < stop:
            end = min(stop, start + 1000 * MINUTE)
            query = urlencode(dict(symbol="BTCUSDT", interval="1m", startTime=start, endTime=end - 1, limit=1000))
            url = API + "?" + query
            raw = fetch(url)
            if len(json.loads(raw)) != (end - start) // MINUTE:
                raise ValueError(f"incomplete API response at {start}")
            save(f"{start}.json", raw, url)
            start = end
            sleep(.3)

    rest(ms(START) - HORIZON - MINUTE, ms(START))
    for month in range(1, until.month):
        name = f"BTCUSDT-1m-2026-{month:02}.zip"
        url = f"{ARCHIVE}/{name}"
        raw = fetch(url)
        if fetch(url + ".CHECKSUM").decode().split() != [sha256(raw).hexdigest(), name]:
            raise ValueError(f"archive checksum failure: {name}")
        save(name, raw, url)
    rest(ms(until.replace(day=1, hour=0, minute=0)), ms(until))
    manifest = {"from_ms": ms(START), "until_ms": ms(until), "files": files}
    with (folder / "manifest.json").open("x", encoding="ascii") as fp:
        json.dump(manifest, fp, indent=2)
    return sha256((folder / "manifest.json").read_bytes()).hexdigest()


def rows(raw, name):
    if name.endswith(".json"):
        yield from json.loads(raw)
        return
    with ZipFile(BytesIO(raw)) as z:
        member, = z.infolist()
        if member.file_size > 12_000_000 or member.filename != name[:-4] + ".csv":
            raise ValueError("unexpected zip member")
        with z.open(member) as fp:
            reader = csv.reader(TextIOWrapper(fp, encoding="ascii"))
            for i, row in enumerate(reader):
                if i == 0 and row[0] == "open_time":
                    continue
                yield row


def load(folder, digest):
    manifest = (folder / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != digest:
        raise ValueError("manifest checksum failure")
    data = json.loads(manifest)
    end = data["until_ms"]
    start = ms(START) - HORIZON - MINUTE
    if data["from_ms"] != ms(START) or not ms(START) < end <= ms(START + timedelta(days=365)) or end % MINUTE:
        raise ValueError("invalid interval")
    bars = {}
    for name, origin in data["files"].items():
        if Path(name).name != name or not name.endswith((".json", ".zip")):
            raise ValueError("invalid file name")
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != origin["sha256"]:
            raise ValueError("bar checksum failure")
        for row in rows(raw, name):
            t = int(row[0])
            bar = Bar(*(float(row[j]) for j in (1, 2, 3, 4, 7, 10)))
            if (not start <= t < end or t % MINUTE or t in bars or int(row[6]) != t + MINUTE - 1
                    or not all(isfinite(v) for v in bar)
                    or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
                    or not 0 <= bar.taker_buy_usd <= bar.volume_usd):
                raise ValueError(f"invalid or duplicate bar at {t}")
            bars[t] = bar
    if len(bars) != (end - start) // MINUTE:
        raise ValueError("incomplete minute series")
    return bars, end


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    digest = capture(args.folder, datetime.now(UTC).replace(second=0, microsecond=0))
    print(digest, flush=True)
    print("Verified bars including warmup:", len(load(args.folder, digest)[0]))
