"""Offline SOL companion to the pinned 2022-2026 BTC/ETH exit tapes."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from scripts.entry_validation_data import ROOT, download, month, parse
from scripts.pressure_bars import rows
from scripts.run_entry_validation import write
from scripts.turnover_inputs import pinned
from src.backtest.exit_protection import settlements
from src.backtest.lower_turnover import Candle, DAY, MINUTE, STEP

GAPS = {2022 * 12 + 1: (-3, 0), 2022 * 12 + 3: (0, 2)}


def archives():
    for m in range(2022 * 12 - 1, 2026 * 12 + 11):
        for kind, interval, prefix in (("bar", "5m", "klines/SOLUSDT/5m"),
                                       ("funding", "fundingRate", "fundingRate/SOLUSDT")):
            name = f"SOLUSDT-{interval}-{m // 12}-{m % 12 + 1:02}.zip"
            start, end = month(m), month(m + 1)
            if kind == "bar" and m in GAPS:
                left, right = GAPS[m]
                origin = end if left < 0 else start
                for day in range(origin + left * DAY, origin + right * DAY, DAY):
                    date = datetime.fromtimestamp(day / 1000, UTC).date()
                    daily = f"SOLUSDT-5m-{date}.zip"
                    yield kind, day, day + DAY, daily, f"{ROOT.replace('monthly', 'daily')}/{prefix}/{daily}"
                start += right * DAY
                end += left * DAY
            yield kind, start, end, name, f"{ROOT}/{prefix}/{name}"


def capture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pins = {}
    for _, _, _, name, url in archives():
        path = folder / name
        raw = path.read_bytes() if path.exists() else download(url)
        digest = sha256(raw).hexdigest()
        if download(url + ".CHECKSUM").decode("ascii").split() != [digest, name]:
            raise ValueError(f"SOL checksum mismatch: {name}")
        if not path.exists():
            with path.open("xb") as fp:
                fp.write(raw)
        pins[name] = digest
        if len(pins) % 20 == 0:
            print(len(pins), "verified", flush=True)
    return write(folder / "complete.json", pins)


def funding(rows_in, start, stop):
    records = iter(rows_in)
    if next(records)[0] != "calc_time":
        raise ValueError("missing SOL funding header")
    for expected, row in zip(settlements("SOL", start - 1, stop - 1), records, strict=True):
        value = float(row[2])
        if (not expected <= int(row[0]) < expected + MINUTE or int(row[1]) not in (2, 4, 8)
                or not isfinite(value) or abs(value) > .1):
            raise ValueError(f"unexpected SOL settlement at {expected}")
        yield expected, value


def load_sol(folder, digest):
    pins = json.loads(pinned(folder / "complete.json", digest))
    bars, rates = {}, {}
    for kind, start, stop, name, _ in archives():
        raw = pinned(folder / name, pins[name])
        if kind == "funding":
            rates.update(funding(rows(raw, name), start, stop))
        else:
            for t, bar in parse(raw, name, "btc", STEP, start, stop):
                if t in bars:
                    raise ValueError("duplicate SOL candle")
                bars[t] = Candle(*bar[:4])
    if len(bars) != (month(2026 * 12 + 11) - month(2022 * 12 - 1)) // STEP:
        raise ValueError("incomplete SOL tape")
    return bars, rates


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    path = parser.parse_args().folder
    digest = capture(path)
    print("SOL manifest:", digest, flush=True)
    print("Bars and settlements:", list(map(len, load_sol(path, digest))))
