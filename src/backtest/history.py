"""Verified long price history: 5-minute bars and funding from Binance's public archive.

Hyperliquid's candle API only returns the most recent 5,000 bars (about 17 days of
5-minute data), which is too short to judge a strategy.  Binance USD-M futures are
the closest public stand-in.  Every monthly archive is checked against its published
SHA-256 before use, and only complete months are downloaded.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests

from src.backtest.simulator import HOUR_MS, Market

ARCHIVE_URL = "https://data.binance.vision"
BAR_MS = 300_000
_MAX_ARCHIVE_BYTES = 20_000_000
_MAX_CSV_BYTES = 100_000_000


@dataclass
class History:
    """Aligned 5-minute bars for one coin, with its funding settlements."""
    coin: str
    time: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    funding_time: np.ndarray
    funding_rate: np.ndarray

    def market(self) -> Market:
        return Market(self.time, self.open, self.high, self.low, self.close,
                      funding=(self.funding_time, self.funding_rate))

    def bars(self, interval_ms: int) -> Dict[str, np.ndarray]:
        """Resample to complete UTC-aligned bars.  Bars with missing pieces are dropped."""
        if interval_ms % BAR_MS:
            raise ValueError("the interval must be a multiple of 5 minutes")
        group = self.time // interval_ms
        starts = np.flatnonzero(np.r_[True, np.diff(group) > 0])
        counts = np.diff(np.r_[starts, len(group)])
        keep = counts == interval_ms // BAR_MS
        last = starts + counts - 1
        return {
            "time": (group[starts] * interval_ms)[keep],
            "open": self.open[starts][keep],
            "high": np.maximum.reduceat(self.high, starts)[keep],
            "low": np.minimum.reduceat(self.low, starts)[keep],
            "close": self.close[last][keep],
            "volume": np.add.reduceat(self.volume, starts)[keep],
        }


def symbol(coin: str) -> str:
    """Binance futures symbol.  Hyperliquid's kPEPE is Binance's 1000PEPE."""
    return ("1000" + coin[1:] if re.match(r"k[A-Z]", coin) else coin.upper()) + "USDT"


def months(first: str, last: str) -> List[str]:
    """Inclusive list of YYYY-MM months."""
    (y, m), (last_y, last_m) = (tuple(map(int, part.split("-"))) for part in (first, last))
    out = []
    while (y, m) <= (last_y, last_m):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    if not out:
        raise ValueError(f"{first} is after {last}")
    return out


def _get(session: requests.Session, url: str, limit: int) -> Optional[bytes]:
    """Fetch a bounded file; None when the archive does not have it."""
    for attempt in range(4):
        try:
            response = session.get(url, timeout=60)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            if len(response.content) > limit:
                raise ValueError(f"archive is larger than expected: {url}")
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return None


def _rows(session: requests.Session, name: str, url: str) -> Optional[Tuple[str, List[List[str]]]]:
    raw = _get(session, url, _MAX_ARCHIVE_BYTES)
    if raw is None:
        return None
    published = _get(session, url + ".CHECKSUM", 1_000)
    digest = sha256(raw).hexdigest()
    if published is None or published.decode("ascii").split()[0].lower() != digest:
        raise ValueError(f"checksum mismatch: {name}")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        (info,) = archive.infolist()
        if info.file_size > _MAX_CSV_BYTES:
            raise ValueError(f"unexpected archive size: {name}")
        with archive.open(info) as stream:
            rows = [row for row in csv.reader(io.TextIOWrapper(stream, "utf-8")) if row and row[0].isdigit()]
    if not rows:
        raise ValueError(f"empty archive: {name}")
    return digest, rows


def _joined(parts: List[Optional[Tuple[str, List[List[str]]]]], names: List[str], coin: str) -> List[List[str]]:
    """Concatenate months.  A coin may be listed late, but a hole in the middle is an error."""
    present = [part is not None for part in parts]
    if not any(present):
        raise ValueError(f"no history for {coin} in the requested months")
    first = present.index(True)
    missing = [name for name, ok in zip(names[first:], present[first:]) if not ok]
    if missing:
        raise ValueError(f"missing archives for {coin}: {', '.join(missing)}")
    return [row for part in parts[first:] for row in part[1]]


def download(coin: str, first: str, last: str, folder: Path, *, base_url: str = ARCHIVE_URL,
             workers: int = 8) -> History:
    """Download, verify and store one coin.  Returns the stored history."""
    name, wanted = symbol(coin), months(first, last)
    root = f"{base_url.rstrip('/')}/data/futures/um/monthly"
    bars = [f"{name}-5m-{month}.zip" for month in wanted]
    funding = [f"{name}-fundingRate-{month}.zip" for month in wanted]
    jobs = [(n, f"{root}/klines/{name}/5m/{n}") for n in bars] + [(n, f"{root}/fundingRate/{name}/{n}") for n in funding]
    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool:
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
        parts = list(pool.map(lambda job: _rows(session, *job), jobs))
    history = build(coin, _joined(parts[:len(bars)], bars, coin), _joined(parts[len(bars):], funding, coin))

    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{coin}.npz", **{k: v for k, v in vars(history).items() if k != "coin"})
    (folder / f"{coin}.json").write_text(json.dumps({
        "coin": coin, "symbol": name, "source": base_url, "bars": len(history.time),
        "first_bar_ms": int(history.time[0]), "last_bar_ms": int(history.time[-1]),
        "missing_bars": int((history.time[-1] - history.time[0]) // BAR_MS + 1 - len(history.time)),
        "sha256": {job[0]: part[0] for job, part in zip(jobs, parts) if part},
    }, indent=2), encoding="utf-8")
    return history


def build(coin: str, bar_rows: Iterable[List[str]], funding_rows: Iterable[List[str]]) -> History:
    bars = np.array([[float(x) for x in row[:6]] for row in bar_rows])
    stamps = bars[:, 0].astype(np.int64)
    stamps = np.where(stamps > 10**14, stamps // 1000, stamps)   # Some archives use microseconds.
    order = np.argsort(stamps, kind="stable")
    stamps, bars = stamps[order], bars[order]
    if np.any(np.diff(stamps) <= 0) or np.any(stamps % BAR_MS) or np.any(bars[:, 5] < 0):
        raise ValueError(f"{coin}: duplicate, misaligned or negative-volume bars")
    rates = np.array([[float(row[0]), float(row[2])] for row in funding_rows])
    # Settlements are stamped a few milliseconds late; put them back on the hour.
    when = np.round(rates[:, 0] / HOUR_MS).astype(np.int64) * HOUR_MS
    when, index = np.unique(when, return_index=True)
    history = History(coin, stamps, *bars[:, 1:6].T.copy(), when, rates[index, 1])
    history.market()   # Validates prices and funding.
    return history


def load(coin: str, folder: Path) -> History:
    path = Path(folder) / f"{coin}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no history for {coin}; run: python -m scripts.strategy_check download --coins {coin}")
    with np.load(path, allow_pickle=False) as data:
        return History(coin, **{k: data[k] for k in data.files})
