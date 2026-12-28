"""Paper only. A slow research or alert cycle must not delay the next risk check."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
import math
from statistics import stdev
import threading
import time

import requests

from src.core import clock_provider
from src.core.api_manager import get_manager, request_points
from src.trading.equity_risk import opened_at
from src.trading.paper_risk import PaperEntryBlocked

LOG = logging.getLogger(__name__)
INTERVAL = 5
STALE = 15
HOUR = 3_600_000
COOLDOWN = 6 * 3600
URL = "https://api.hyperliquid.xyz/info"


def public(payload):
    limit = get_manager().bucket
    limit.spend(request_points(payload["type"]))     # It waits for nobody, but the others make room.
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(URL, json=payload, timeout=(1, 2), allow_redirects=False)
        if response.status_code == 429:
            limit.report_429()
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        limit.report_success()
        return response.json()


def why(exc):
    return str(exc) if type(exc) is ValueError else type(exc).__name__


def quote(coin):
    book = public({"type": "l2Book", "coin": coin})
    bid, ask = (float(level[0]["px"]) for level in book["levels"])
    if book["coin"] != coin or not 0 < bid <= ask or not math.isfinite(ask):
        raise ValueError("invalid book")
    return (bid + ask) / 2, int(book["time"])


class PaperWatch:
    def __init__(self):
        self.last = None
        self.covered = frozenset()
        self.last_flat = None
        self.checks = self.failures = 0
        self.longest_gap = 0.
        self.last_success = None
        self.lock = threading.Lock()

    def fresh(self):
        return self.last is not None and 0 <= time.monotonic() - self.last <= STALE

    def require(self, positions=()):
        with self.lock:
            if not self.fresh():
                raise PaperEntryBlocked("watch_stale", "Independent paper price checks are stale")
            if any(row["id"] not in self.covered for row in positions):
                raise PaperEntryBlocked("watch_uncovered", "Waiting for a fresh check of every position")

    def tick(self, trader, pool):
        from src.data import database as db

        started = time.monotonic()
        try:
            positions = db.get_open_paper_trades()
            coins = {p["coin"] for p in positions}
            mids = {}
            pending = {coin: pool.submit(quote, coin) for coin in coins}
            for coin, future in pending.items():
                try:
                    mids[coin] = future.result()
                except Exception as exc:
                    LOG.warning("Paper watch: %s quote unavailable (%s)", coin, why(exc))
            stamp = clock_provider.unix_ms()
            valid = {s: px for s, (px, t) in mids.items() if -1000 <= stamp - t <= 5000}
            # Still manage the visible legs if another symbol's feed is down.
            if positions or self.last_flat is None or started - self.last_flat >= 60:
                trader.check_open_positions(mids=valid)
                self.last_flat = None if positions else started
            if valid.keys() != coins or time.monotonic() - started > INTERVAL:
                raise ValueError("partial or late price check")
            with self.lock:
                if self.last_success is not None:
                    self.longest_gap = max(self.longest_gap, started - self.last_success)
                self.covered = frozenset(p["id"] for p in positions)
                self.last = self.last_success = started
                self.checks += 1
        except Exception:
            with self.lock:
                self.failures += 1
            raise

    def run(self, trader, running):
        from src.data import database as db

        next_log = 0
        try:
            with ThreadPoolExecutor(max_workers=6, thread_name_prefix="paper-quote") as pool:
                while running():
                    start = time.monotonic()
                    try:
                        self.tick(trader, pool)
                    except Exception as exc:
                        LOG.warning("Paper watch: this check failed (%s); no trade opens %d seconds after the last good one",
                                    why(exc), STALE)
                    if start >= next_log:
                        try:
                            db.set_bot_state("paper_watch_status", {
                                "at": clock_provider.iso_now(), "ok": self.fresh(),
                                "checks": self.checks, "failures": self.failures,
                                "max_gap_seconds": round(self.longest_gap, 2), "positions": len(self.covered),
                            })
                        except Exception:
                            LOG.warning("Paper watch telemetry unavailable")
                        next_log = start + 60
                    time.sleep(max(.1, start + INTERVAL - time.monotonic()))
        finally:
            with self.lock:
                self.last = None


WATCH = PaperWatch()


def start(trader, running):
    import config
    if config.LIVE_TRADING_ENABLED or not config.PAPER_PORTFOLIO_GUARD_ENABLED or trader is None:
        raise RuntimeError("Independent paper watch requires guarded paper-only mode")
    from src.notifications.paper_decisions import run as notify
    threading.Thread(target=WATCH.run, args=(trader, running), name="paper-price-watch", daemon=True).start()
    threading.Thread(target=notify, args=(running,), name="paper-decisions", daemon=True).start()


def hourly_state(rows, coin, boundary):
    """Reconstruct the most recent upward cross using only closed hourly bars."""
    prices = []
    for t, row in zip(range(boundary - 49 * HOUR, boundary, HOUR), rows, strict=True):
        close = float(row["c"])
        if (row["s"] != coin or row["i"] != "1h" or row["t"] != t or row["T"] != t + HOUR - 1
                or not 0 < close < math.inf):
            raise ValueError("bad hourly history")
        prices.append(close)
    return technicals(prices, boundary)


def technicals(prices, boundary):
    if len(prices) != 49:
        raise ValueError("need 49 completed hours")
    diffs = [prices[i] - math.fsum(prices[i-23:i+1]) / 24 for i in range(23, 49)]
    recent = any(a <= 0 < b for a, b in zip(diffs[-25:-1], diffs[-24:]))
    moves = [math.log(b / a) for a, b in zip(prices[-25:-1], prices[-24:])]
    sigma = stdev(moves)
    # Scale down only: a 1% hourly standard deviation halves the usual risk.
    return dict(boundary=boundary, hourly_sigma=sigma, factor=max(.25, .005 / max(.005, sigma)),
                sma24=prices[-1] - diffs[-1], close=prices[-1], long_signal=recent and diffs[-1] > 0)


def conflicts(candidates):
    """Do not let list order break a tie between opposing eligible strategies."""
    sides = {}
    for candidate in candidates:
        signal = candidate["signal"]
        sides.setdefault(signal["coin"], set()).add(signal["side"])
    return {c for c, votes in sides.items() if {"long", "short"} <= votes}


def context(coin):
    WATCH.require()
    boundary = clock_provider.unix_ms() // HOUR * HOUR
    try:
        rows = public({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                       "startTime": boundary - 49 * HOUR, "endTime": boundary - 1}})
        return hourly_state(rows, coin, boundary)
    except Exception as exc:
        raise PaperEntryBlocked("watch_history", "No complete hourly volatility and SMA history") from exc


def just_opened(trade):
    """Its entry was a fresh price.  Without this, the first trade of a round held up all others."""
    at = opened_at(trade)
    return at is not None and 0 <= clock_provider.unix_now() - at.timestamp() <= STALE


def admit(conn, coin, side, size, metadata):
    """Final check under the same admission lock as the new paper position."""
    WATCH.require([row for row in conn.execute("SELECT id, opened_at FROM paper_trades WHERE status='open'").fetchall()
                   if not just_opened(row)])
    budget = metadata.get("planned_stop") or metadata
    state = budget.get("hourly_check") or {}
    if (state.get("boundary") != clock_provider.unix_ms() // HOUR * HOUR
            or state.get("coin") != coin or state.get("quantity") != size):
        raise PaperEntryBlocked("watch_sizing", "Missing or stale volatility sizing")
    if side != "short":
        return
    row = conn.execute(
        "SELECT closed_at FROM paper_trades WHERE coin=? AND side='short' AND status='closed' "
        "AND pnl<0 ORDER BY closed_at DESC LIMIT 1", (coin,)).fetchone()
    if row:
        at = datetime.fromisoformat(str(row["closed_at"]))
        if at.tzinfo is None or clock_provider.unix_now() - at.timestamp() < COOLDOWN:
            raise PaperEntryBlocked("watch_cooldown", f"{coin} short paused for six hours after a loss")
