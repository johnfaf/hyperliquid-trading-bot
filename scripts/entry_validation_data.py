"""Verified Binance USD-M monthly inputs for the offline BTC entry screen."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import sleep
from urllib.error import URLError

from scripts.pressure_bars import Bar, fetch, ms, rows
from src.backtest.momentum_short_costs import DAY, HOUR, MINUTE

ROOT = "https://data.binance.vision/data/futures/um/monthly"
FEEDS = {"btc": ("BTCUSDT", "1m", MINUTE), "eth": ("ETHUSDT", "5m", 5 * MINUTE),
         "funding": ("BTCUSDT", "fundingRate", 8 * HOUR)}
YEARS = (2024, 2025, 2026)


def month(t):
    return ms(datetime(t // 12, t % 12 + 1, 1, tzinfo=UTC))


def archives(year):
    if year not in YEARS:
        raise ValueError("unexpected year")
    for t in range(year * 12 - 1, year * 12 + (11 if year == 2026 else 12)):
        for key, (symbol, interval, step) in FEEDS.items():
            prefix = f"fundingRate/{symbol}" if key == "funding" else f"klines/{symbol}/{interval}"
            name = f"{symbol}-{interval}-{t // 12}-{t % 12 + 1:02}.zip"
            yield key, step, month(t), month(t + 1), name, f"{ROOT}/{prefix}/{name}"


def download(url):
    for attempt in range(3):
        try:
            return fetch(url)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def capture(folder, cache=None):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "archives.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    hashes = {}
    for year in YEARS:
        for _, _, _, _, name, url in archives(year):
            if name in hashes:
                continue
            dest = folder / name
            local = cache / name if cache else None
            if dest.exists():
                raw = dest.read_bytes()
            elif local and local.is_file():
                raw = local.read_bytes()
            else:
                raw = download(url)
            digest = sha256(raw).hexdigest()
            if download(url + ".CHECKSUM").decode("ascii").split() != [digest, name]:
                raise ValueError(f"checksum failure: {name}")
            if not dest.exists():
                with dest.open("xb") as fp:
                    fp.write(raw)
            hashes[name] = digest
            if len(hashes) % 12 == 0:
                print(len(hashes), "archives verified", flush=True)
    with manifest.open("x", encoding="ascii") as fp:
        json.dump(hashes, fp, sort_keys=True, indent=2)
    return sha256(manifest.read_bytes()).hexdigest()


def parse(raw, name, kind, step, start, stop):
    expected = start
    for i, row in enumerate(rows(raw, name)):
        if kind == "funding" and i == 0 and row[0] == "calc_time":
            continue
        at = int(row[0])
        # Record times jitter after the settlement boundary. Features lag at least ten minutes.
        if kind == "funding" and expected <= at < expected + MINUTE:
            at = expected
        if at != expected or at >= stop:
            raise ValueError(f"gap or duplicate in {name}: expected {expected}, got {at}")
        if kind == "funding":
            value = float(row[2])
            if int(row[1]) != 8 or not isfinite(value) or abs(value) > .1:
                raise ValueError("unexpected BTC settlement")
        else:
            bar = Bar(*(float(row[j]) for j in (1, 2, 3, 4, 7, 10)))
            if (int(row[6]) != at + step - 1 or not all(isfinite(x) for x in bar)
                    or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
                    or not 0 <= bar.taker_buy_usd <= bar.volume_usd):
                raise ValueError(f"invalid bar: {name} {at}")
            value = bar.close if kind == "eth" else bar
        yield at, value
        expected += step
    if expected != stop:
        raise ValueError(f"truncated archive: {name}")


def load_year(folder, digest, year):
    raw = (folder / "archives.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("archive manifest mismatch")
    hashes = json.loads(raw)
    start = month(year * 12)
    series = {key: {} for key in FEEDS}
    for kind, step, left, end, name, _ in archives(year):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"archive mismatch: {name}")
        for at, value in parse(data, name, kind, step, left, end):
            if at >= start - DAY:
                series[kind][at] = value
    return series, start, end


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    print(capture(args.folder, args.cache))
