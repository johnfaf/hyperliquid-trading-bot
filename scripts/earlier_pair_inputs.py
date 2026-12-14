"""Collect verified, separate 2022-23 USD-M data (December 2021 is warm-up only)."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts.entry_validation_data import ROOT, download, month, parse
from scripts.turnover_inputs import pinned
from src.backtest.entry_validation import SETTLEMENT
from src.backtest.lower_turnover import Candle, STEP


def sources():
    for m in range(2022 * 12 - 1, 2024 * 12):
        for symbol in ("BTC", "ETH"):
            pair = symbol + "USDT"
            for interval, prefix in (("5m", f"klines/{pair}/5m"), ("fundingRate", f"fundingRate/{pair}")):
                name = f"{pair}-{interval}-{m // 12}-{m % 12 + 1:02}.zip"
                yield symbol, interval, month(m), month(m + 1), name, f"{ROOT}/{prefix}/{name}"


def collect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "earlier.json"
    if index.exists():
        raise FileExistsError(index)
    pins = {}
    for _, _, _, _, name, url in sources():
        path = folder / name
        raw = path.read_bytes() if path.exists() else download(url)
        digest = sha256(raw).hexdigest()
        if download(url + ".CHECKSUM").decode("ascii").split() != [digest, name]:
            raise ValueError(f"archive checksum mismatch: {name}")
        if not path.exists():
            with path.open("xb") as fp:
                fp.write(raw)
        pins[name] = digest
        if len(pins) % 20 == 0:
            print("Verified archives:", len(pins), flush=True)
    with index.open("x", encoding="ascii") as fp:
        json.dump(pins, fp, sort_keys=True, indent=2)
    return sha256(index.read_bytes()).hexdigest()


def load(folder, digest):
    pins = json.loads(pinned(folder / "earlier.json", digest))
    prices, funding = ({"BTC": {}, "ETH": {}} for _ in range(2))
    for symbol, interval, start, end, name, _ in sources():
        raw = pinned(folder / name, pins[name])
        if interval == "fundingRate":
            funding[symbol].update(parse(raw, name, "funding", SETTLEMENT, start, end))
        else:
            # Use the existing full OHLC parser for both assets.
            for t, bar in parse(raw, name, "btc", STEP, start, end):
                prices[symbol][t] = Candle(*bar[:4])
    return prices, funding


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sha = collect(args.folder)
    print(sha, flush=True)
    books, rates = load(args.folder, sha)
    print({s: (len(books[s]), len(rates[s])) for s in books})
