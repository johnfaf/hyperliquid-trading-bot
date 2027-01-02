"""Builds the table of src/signals/moments.py from past prices, and tests it on years that it had not seen.

The prices are hourly candles and funding rates of Binance's perpetuals, from its public archive and checked against its
checksums.  Coins that are gone by now are in it too, or the past would look better than it was.

    python -m scripts.coin_dip_buyer check      # Download everything, learn and test: docs/coin-dip-buyer.md
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple
from urllib.parse import urlencode

import numpy as np
import requests

from src.backtest.history import ARCHIVE_URL, _get, _rows, symbol
from src.backtest.simulator import DAY_MS, HOUR_MS, Costs, Exits, Limits, Market, Order, simulate
from src.backtest.strategy_check import check, runs_needed
from src.data import hyperliquid_client as hl
from src.signals.crash_dips import LOOKBACK_DAYS, most_traded
from src.signals.moments import AVERAGE_HOURS, HOLD_HOURS, LEAST, MOST_TRADED, PLACES, SHARE, WEEK_HOURS

COSTS = Costs(fee_bps=4.5, slippage_bps=5.0)
COST = 2 * (COSTS.fee_bps + COSTS.slippage_bps) / 1e4
WEEK = (-.40, -.30, -.20, -.12, -.06, 0., .06, .15, .30, .60)             # Where one cell of the table ends and the next
DISTANCE = (-.10, -.07, -.05, -.035, -.02, -.01, 0., .02, .05, .10)       # begins
CLIP = .3                        # No single hour counts for more than this, or a few wild ones would decide
CAUTION = 20                     # Weeks of evidence that a cell needs to weigh more than the average of all hours
TRIED = 20                       # Ways to decide that were tried along with this one, which raises the bar for each
_WEEK_MS = 7 * DAY_MS
LISTING_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
# Shares, metals, other money, and mixtures of coins, which the archive has among the coins
NOT_COINS = frozenset("""
    AAOI AAPL ABBV ACN ADBE AGPU AKAM ALAB ALL AMAT AMC AMD AMDL AMGN AMZN ANET ANTHROPIC APLD APP ARM ARTY ARX ASML
    ASTS AUD AVGO AXTI BABA BAC BBX BE BFUSD BILL BITO BLUEBIRD BMNR BNC BOT BRKB BSP BTCDOM BTW BUSD BWET BX BYD BZ CAT
    CBRS CCJ CEG CFG CIEN CL COHR COIN COPPER COST CRCL CRDO CRM CRML CRWD CRWV CSCO CSOPSAMSUNG2L CSOPSKHYNIX2L CT CVNA
    CXMT DDOG DEFI DELL DIS DJT DKNG DOS DRAM EBAY EIDO ELSA EQT ETN EUR EWJ EWT EWY EWZ EWZS FDUSD FLEX FLNC FOOTBALL
    FRHC FWDI GBP GDX GEV GIGADEV GLW GME GOOGL GPRO GRVT GS GTLB HANMI HD HIMS HK0625 HK0700 HK0992 HK1810 HK1888 HOOD
    HPE HUT HYUNDAI IBIT IBKR IBM IGV INTC INTW INX IONQ IREN IWM JNJ JPM KLAC KO KODEX200 KORU KSTR KUAISHOU
    LGELECTRONICS LITE LLY LRCX MARA MCD MDB MEITUAN MELI META MINIMAX MP MRK MRNA MRVL MSFT MSTR MSTU MU MUU MVLL
    NATGAS NAVER NBIS NET NFLX NIO NKE NOK NOW NVDA NVDL NVO OKLO ONDS OPENAI ORCL OURA OXY PANW PATH PAXG PAYP PDD PENG
    PFE PLTR POPMART PYPL QCOM QNTX QQQ RAM RDDT RDW RIVN RKLB RLUSD RUM SAMSUNG SAMSUNGEM SECZ SHAZ SHOP SKDD SKHY
    SKHYNIX SKUU SLX SMCI SMH SMR SNDK SNOW SNPS SNXX SOFI SONY SOXL SOXS SOXX SPCX SPY SQQQ STM STRC STXX TBT TEAM TEM
    TENCENT TER TMF TQQQ TSLA TSLL TSM TTWO TUSD TWST TXN TZA UBER UNH UNITREE URNM USAR USD1 USDBRL USDC USDE USDEX
    USDP USDS UVXY VKTX VRT VST WDC WEN WET WMT XAG XAU XAUT XBI XIAOMI XLE XOM XPD XPT XUSD ZCSH ZHIPU ZHONGJI ZM ZS
""".split())


# ── Prices ────────────────────────────────────────────────────────

def archive(session: requests.Session, pool: ThreadPoolExecutor) -> Dict[str, Tuple[List[str], List[str]]]:
    """Every coin that the archive ever had, without NOT_COINS: the addresses of its price files and its funding files."""
    def inside(folder: str) -> List[str]:
        found: List[str] = []
        while True:
            where = urlencode({"prefix": f"data/futures/um/monthly/{folder}/", "delimiter": "/", "marker": found[-1] if found else ""})
            page = (_get(session, f"{LISTING_URL}?{where}", 5_000_000) or b"").decode()
            found += re.findall("<(?:Key|CommonPrefixes><Prefix)>([^<]+)", page)
            if "<IsTruncated>true" not in page:
                return [file for file in found if not file.endswith(".CHECKSUM")]

    names = [folder.split("/")[-2] for folder in inside("klines")]
    names = [name for name in names if re.fullmatch("[A-Z0-9]+USDT", name) and name[:-4] not in NOT_COINS]
    bars, rates = (pool.map(inside, [folder.format(name) for name in names]) for folder in ("klines/{}/1h", "fundingRate/{}"))
    return {name[:-4]: found for name, *found in zip(names, bars, rates)}


def download(folder: Path, say=print, workers: int = 32) -> None:
    """One file with the whole past of every coin.  Those that are there already are left alone."""
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, ThreadPoolExecutor(workers) as pool:
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
        wanted = {coin: files for coin, files in archive(session, pool).items() if files[0] and not (folder / f"{coin}.npz").exists()}
        for done, (coin, files) in enumerate(wanted.items(), 1):
            bars, rates = ([row for _, rows in pool.map(lambda file: _rows(session, file, f"{ARCHIVE_URL}/{file}"), some) for row in rows]
                           for some in files)
            np.savez(folder / f"{coin}.npz", **_arrays(bars, rates))
            if done % 50 == 0 or done == len(wanted):
                say(f"  {done} of {len(wanted)} coins")


def listed() -> Dict[str, Tuple[int, int]]:
    """From when to when Hyperliquid had each coin, by the name that the archive uses for it."""
    found = {}
    for coin in hl.get_meta()["universe"]:
        days = hl.get_candles(coin["name"], "1d", start_time=_ms("2023-01-01"))
        if days:
            found[symbol(coin["name"])[:-4]] = (
                days[0]["t"] + 3 * DAY_MS, days[-1]["t"] - DAY_MS if coin.get("isDelisted") else _ms("2100-01-01"))
    return found


def _arrays(bars: List[List[str]], rates: List[List[str]]) -> Dict[str, np.ndarray]:
    stamps = np.array([int(row[0]) for row in bars])
    stamps = np.where(stamps > 10**14, stamps // 1000, stamps)               # Some archives use microseconds
    stamps, index = np.unique(stamps, return_index=True)
    opens, highs, lows, closes, dollars = np.array([[float(row[i]) for i in (1, 2, 3, 4, 7)] for row in bars])[index].T
    traded = dollars > 0                                                     # A coin that is gone keeps its last price
    # Settlements are stamped a few milliseconds late; put them back on the hour
    when = np.array([round(float(row[0]) / HOUR_MS) * HOUR_MS for row in rates], dtype=np.int64)
    when, known = np.unique(when, return_index=True)
    return {
        "time": stamps[traded], "open": opens[traded], "high": highs[traded], "low": lows[traded],
        "close": closes[traded], "dollars": dollars[traded],
        "funding_time": when, "funding_rate": np.array([float(row[2]) for row in rates])[known],
    }


def load(folder: Path) -> Dict[str, Dict[str, np.ndarray]]:
    found = {}
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            found[path.stem] = {name: data[name] for name in data.files}
    return found


# ── Moments and what followed ─────────────────────────────────────

def hours(prices: Mapping[str, Mapping[str, np.ndarray]]) -> Dict[str, Any]:
    """Every hour of every coin while it was among the most traded: its moment, and what a long and a short brought."""
    names, end = list(prices), max(int(p["time"][-1]) for p in prices.values()) + HOUR_MS
    first = min(int(p["time"][0]) for p in prices.values()) // DAY_MS
    volume = {name: np.full(end // DAY_MS + 1 - first, np.nan) for name in names}
    for name, p in prices.items():
        day = p["time"] // DAY_MS - first
        volume[name][np.unique(day)] = np.bincount(day, p["dollars"])[np.unique(day)]
    chosen = np.zeros((end // DAY_MS + 1 - first, len(names)), dtype=bool)
    for day in range(1, len(chosen)):
        known = {name: dollars[max(0, day - LOOKBACK_DAYS):day] for name, dollars in volume.items()}
        chosen[day, [names.index(name) for name in most_traded(known, MOST_TRADED)]] = True

    parts = []
    for number, p in enumerate(prices.values()):
        time, close = p["time"], p["close"]
        if len(time) <= WEEK_HOURS + 1:
            continue
        now = np.arange(WEEK_HOURS, len(time) - 1)                           # Each of them with a whole week before it
        now = now[(time[now] - time[now - WEEK_HOURS] == WEEK_HOURS * HOUR_MS) & (time[now + 1] == time[now] + HOUR_MS)]
        now = now[chosen[time[now + 1] // DAY_MS - first, number] & (time[now + 1] + HOLD_HOURS * HOUR_MS <= end)]
        total = np.cumsum(np.r_[0.0, close])
        bought = time[now + 1]
        later = np.searchsorted(time, bought + HOLD_HOURS * HOUR_MS)         # The coin can be gone by then
        sold, paid = np.minimum(later, len(time) - 1), np.r_[0.0, np.cumsum(p["funding_rate"])]
        price = np.where(later < len(time), p["open"][sold], close[-1])
        paid = (paid[np.searchsorted(p["funding_time"], time[sold], "right")]
                - paid[np.searchsorted(p["funding_time"], bought, "right")])
        gain = price / p["open"][now + 1] - 1 - paid
        parts.append({
            "time": bought, "coin": np.full(len(now), number),
            "week": close[now] / close[now - WEEK_HOURS] - 1,
            "distance": close[now] / ((total[now + 1] - total[now + 1 - AVERAGE_HOURS]) / AVERAGE_HOURS) - 1,
            "long": gain - COST, "short": -gain - COST,
        })
    joined = {column: np.concatenate([part[column] for part in parts]) for column in parts[0]}
    order = np.argsort(joined["time"], kind="stable")
    return {"names": names, **{column: values[order] for column, values in joined.items()}}


# ── The table ─────────────────────────────────────────────────────

def cells(found: Mapping[str, Any]) -> np.ndarray:
    return (np.searchsorted(WEEK, found["week"], "right") * (len(DISTANCE) + 1)
            + np.searchsorted(DISTANCE, found["distance"], "right"))


def learn(found: Mapping[str, Any], side: str = "long", before: float = float("inf")) -> Tuple[np.ndarray, np.ndarray]:
    """(the table, in how many different weeks each of its cells was seen), from the hours that were over by then.

    Hours of the same week are no independent evidence, so weeks count.  Neighbours help: each cell takes half of the
    evidence of the cell next to it, and the less it has, the closer it stays to the average of all hours.
    """
    use = found["time"] + HOLD_HOURS * HOUR_MS <= before
    cell, gains = cells(found)[use], np.clip(found[side][use], -CLIP, CLIP)
    shape = len(WEEK) + 1, len(DISTANCE) + 1
    size = shape[0] * shape[1]
    week = np.unique(cell * 10_000 + (found["time"][use] - found["time"][0]) // _WEEK_MS) // 10_000
    count, total, weeks = (np.bincount(where, what, size).reshape(shape) for where, what in
                           ((cell, None), (cell, gains), (week, None)))

    def with_neighbours(values: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            values = np.apply_along_axis(np.convolve, axis, values, [.5, 1, .5], "same")
        return values

    evidence = with_neighbours(weeks)
    average = with_neighbours(total) / np.maximum(with_neighbours(count), 1)
    return (evidence * average + CAUTION * gains.mean()) / (evidence + CAUTION), weeks


def walk_forward(found: Mapping[str, Any], side: str = "long") -> np.ndarray:
    """For every hour what the table said that was made of the years before.  NaN in the first year."""
    years = np.array([int(y) for y in found["time"].astype("datetime64[ms]").astype("datetime64[Y]").astype(str)])
    said, cell = np.full(len(years), np.nan), cells(found)
    for year in range(years[0] + 1, years[-1] + 1):
        then = years == year
        said[then] = learn(found, side, _ms(f"{year}-01-01"))[0].ravel()[cell[then]]
    return said


def save(found: Mapping[str, Any], file: Path) -> None:
    (longs, weeks), (shorts, _) = learn(found), learn(found, "short")
    facts = {
        "from": _day(found["time"][0]), "to": _day(found["time"][-1]), "hours": len(found["time"]), "cost": COST,
        "good": round(float((longs.ravel()[cells(found)] >= LEAST).mean()), 4),              # Share of these hours at which it buys
        "week": WEEK, "distance": DISTANCE, "long": longs.round(5).tolist(), "short": shorts.round(5).tolist(),
        "weeks": weeks.tolist(), "coins": [found["names"][i] for i in np.unique(found["coin"])],
    }
    lines = []
    for name, value in facts.items():
        rows = ",\n  ".join(map(json.dumps, value)) if name in ("long", "short", "weeks") else ""
        lines.append(f'"{name}": ' + (f"[\n  {rows}\n]" if rows else json.dumps(value)))
    file.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


# ── The test ──────────────────────────────────────────────────────

def orders(found: Mapping[str, Any], said: np.ndarray, listed: Mapping[str, Tuple[int, int]] | None = None,
           least: float = LEAST) -> List[Order]:
    """A buy for every hour at which the table says at least that much, best first.

    ``listed``: when Hyperliquid had each coin.  Without it every coin counts.
    """
    exits = Exits(stop_pct=.95, max_hold_ms=HOLD_HOURS * HOUR_MS, on_reverse_signal=False)
    out = []
    for i in np.flatnonzero(said >= least):
        coin, time = found["names"][found["coin"][i]], int(found["time"][i])
        begins, ends = (listed.get(coin, (time + 1, time)) if listed is not None else (time, time))
        if begins <= time <= ends:
            out.append(Order(coin, 1, time, SHARE, exits, priority=float(said[i]), tag="coin_dip_buyer"))
    return out


def judge(prices: Mapping[str, Mapping[str, np.ndarray]], buys: List[Order], start: str, holdout: str,
          runs: int = 200) -> Dict[str, Any]:
    """The verdict of the strategy check, and the result of each year, which the years before it had decided."""
    markets = {}
    for coin in {order.coin for order in buys}:
        p = prices[coin]
        highest, lowest = (pick(p[name], pick(p["open"], p["close"])) for pick, name in ((np.maximum, "high"), (np.minimum, "low")))
        markets[coin] = Market(p["time"], p["open"], highest, lowest, p["close"],
                               funding=(p["funding_time"], p["funding_rate"]) if len(p["funding_time"]) else None)
    end = max(int(p["time"][-1]) for p in prices.values()) + HOUR_MS
    limits = Limits(max_positions=PLACES, max_exposure=SHARE * PLACES * 1.01)
    report = check(markets, buys, start=_ms(start), holdout=_ms(holdout), end=end, costs=COSTS, limits=limits,
                   runs=runs_needed(TRIED, runs), checked_together=TRIED)
    whole, years = simulate(markets, buys, costs=COSTS, limits=limits, start=_ms(start), end=end, curve_time=()), {}
    value = whole.capital
    for year in sorted({_day(t["exit_time"])[:4] for t in whole.trades}):
        gain = sum(t["net"] for t in whole.trades if _day(t["exit_time"])[:4] == year)
        years[year], value = gain / value, value + gain
    return {**report, "years": years}


def _ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _day(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d")
