"""Verified spot prices and breadth constituents, independent of execution credentials."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from scripts.entry_validation_data import download, month
from scripts.pressure_bars import rows
from scripts.run_entry_validation import write
from scripts.turnover_inputs import pinned
from src.backtest.lower_turnover import Candle, DAY, STEP
from src.backtest.portfolio_breadth import BASKET, SYMBOLS

ROOT = "https://data.binance.vision/data/spot/monthly/klines"
FIRST, END = 2022 * 12 - 1, 2026 * 12 + 11


def archives():
    for m in range(FIRST, END):
        for s in SYMBOLS + BASKET:
            interval = "5m" if s in SYMBOLS else "1d"
            name = f"{s}USDT-{interval}-{m // 12}-{m % 12 + 1:02}.zip"
            yield s, m, name, f"{ROOT}/{s}USDT/{interval}/{name}"


def capture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError("refusing to replace a sealed archive")

    def fetch(spec):
        _, _, name, url = spec
        path = folder / name
        raw = path.read_bytes() if path.exists() else download(url)
        digest = sha256(raw).hexdigest()
        if download(url + ".CHECKSUM").decode("ascii").split() != [digest, name]:
            raise ValueError(f"bad spot archive: {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        return name, digest

    manifest = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for name, digest in pool.map(fetch, archives()):
            manifest[name] = digest
            if len(manifest) % 45 == 0:
                print(len(manifest), "verified", flush=True)
    return write(folder / "manifest.json", manifest)


def candles(raw, name, start, end, step, spot=True):
    unit = 1000 if spot and start >= month(2025 * 12) else 1
    expected = start
    for row in rows(raw, name):
        # March 24 halt: omit the malformed empty bar and the missing interval.
        # Access to a required mark in this hole must fail, never forward-fill.
        if spot and step == STEP and expected == 1679661300000 and int(row[0]) == expected:
            if float(row[5]) != 0:
                raise ValueError("unexpected activity during halt")
            expected = 1679666400000
            continue
        bar = Candle(*map(float, row[1:5]))
        if (int(row[0]) != expected * unit or int(row[6]) != (expected + step) * unit - 1
                or expected >= end or not all(map(isfinite, bar))
                or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
            raise ValueError(f"bad or missing candle {expected} in {name}: {row[0]}")
        yield expected, bar
        expected += step
    if expected != end:
        raise ValueError(f"short archive: {name}")


def load(folder, digest):
    pins = json.loads(pinned(folder / "manifest.json", digest))
    result = {s: {} for s in SYMBOLS + BASKET}
    for s, m, name, _ in archives():
        raw = pinned(folder / name, pins[name])
        if m == FIRST and s in SYMBOLS:
            continue  # Only the daily breadth basket needs December 2021.
        result[s].update(candles(raw, name, month(m), month(m + 1), STEP if s in SYMBOLS else DAY))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    pin = capture(args.folder)
    print("Verified inputs:", pin, flush=True)
    print({s: len(t) for s, t in load(args.folder, pin).items()})
