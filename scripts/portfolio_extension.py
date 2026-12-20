"""Isolated two-week validation after the last complete week of the parent."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite

from scripts.entry_validation_data import download, month
from scripts.portfolio_spot_inputs import candles
from scripts.run_entry_validation import write
from scripts.run_portfolio_shadow import query
from scripts.turnover_inputs import pinned
from src.backtest.exit_protection import settlements
from src.backtest.portfolio_breadth import BASKET, DAY, STEP, SYMBOLS, WEEK

DEC = month(2026 * 12 + 11)
START, STOP = DEC - DAY, DEC + 13 * DAY


def specs():
    for t in range(DEC, STOP, DAY):
        date = datetime.fromtimestamp(t / 1000, UTC).date()
        for s in SYMBOLS + BASKET:
            interval = "5m" if s in SYMBOLS else "1d"
            name = f"{s}USDT-{interval}-{date}.zip"
            for kind in (("spot", "futures/um") if s in SYMBOLS else ("spot",)):
                url = f"https://data.binance.vision/data/{kind}/daily/klines/{s}USDT/{interval}/{name}"
                yield kind == "spot", s, t, name, url


def capture(folder, lock):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError("extension already sealed")

    def fetch(spec):
        spot, _, _, name, url = spec
        key = ("spot-" if spot else "perp-") + name
        dest = folder / key
        raw = dest.read_bytes() if dest.exists() else download(url)
        digest = sha256(raw).hexdigest()
        if download(url + ".CHECKSUM").decode("ascii").split() != [digest, name]:
            raise ValueError(f"bad daily archive: {key}")
        if not dest.exists():
            with dest.open("xb") as fp:
                fp.write(raw)
        return key, digest

    with ThreadPoolExecutor(max_workers=5) as pool:
        pins = dict(pool.map(fetch, specs()))
    for s in SYMBOLS:
        key = s + ".json"
        path = folder / key
        pins[key] = (sha256(path.read_bytes()).hexdigest() if path.exists()
                     else write(path, query(s, "fundingRate", DEC, STOP, 100)))
    return write(folder / "manifest.json", {"rules": lock, "pins": pins})


def extend(folder, digest, lock, prices, rates, spots):
    meta = json.loads(pinned(folder / "manifest.json", digest))
    if meta["rules"] != lock or STOP - START != 2 * WEEK:
        raise ValueError("extension protocol changed")
    pins = meta["pins"]
    for is_spot, s, t, name, _ in specs():
        key = ("spot-" if is_spot else "perp-") + name
        tape = (spots if is_spot else prices)[s]
        if t in tape:
            raise ValueError("overlapping extension")
        tape.update(candles(pinned(folder / key, pins[key]), name, t, t + DAY,
                            STEP if s in SYMBOLS else DAY, is_spot))
    for s in SYMBOLS:
        key = s + ".json"
        payments = json.loads(pinned(folder / key, pins[key]))
        for t, row in zip(settlements(s, DEC - 1, STOP - 1), payments, strict=True):
            rate = float(row["fundingRate"])
            if (row["symbol"] != s + "USDT" or not t <= row["fundingTime"] < t + 60000
                    or not isfinite(rate) or abs(rate) > .1 or t in rates[s]):
                raise ValueError("bad validation funding")
            rates[s][t] = rate
