"""Append-only record of what each signal source said, at the moment it said it.

Copy trading, options flow and the LLM filter cannot be
backtested from price history, because nothing else keeps what they saw.  This log
does, including signals the bot went on to ignore, so ``scripts.strategy_check``
can judge them later.

It lives in its own SQLite file next to the bot's database and only observes:

* every call returns quietly on any failure, so recording can never stop a trade;
* rows cannot be changed or deleted, so a signal keeps the time it was first known;
* it stops writing when the disk runs low, because a full disk harms trading.

Copied wallets are recorded as position *changes*.  An exit is written only after a
successful look at the wallet: a failed request is not evidence that it closed.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import config
from src.core import clock_provider

logger = logging.getLogger(__name__)

SIDES = {"long": "long", "buy": "long", "bullish": "long", "short": "short", "sell": "short", "bearish": "short"}
SEEN_SAVE_MS = 600_000            # How often an unchanged wallet's "last seen" is saved
_WARN_EVERY_S = 3_600.0
_SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY,
    observed_ms INTEGER NOT NULL,
    source TEXT NOT NULL,
    actor TEXT NOT NULL,
    coin TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('long', 'short', 'flat')),
    price REAL,
    confidence REAL,
    details TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS signals_by_source ON signals (source, observed_ms);
CREATE TRIGGER IF NOT EXISTS signals_no_update BEFORE UPDATE ON signals
    BEGIN SELECT RAISE(ABORT, 'signals are append-only'); END;
CREATE TRIGGER IF NOT EXISTS signals_no_delete BEFORE DELETE ON signals
    BEGIN SELECT RAISE(ABORT, 'signals are append-only'); END;
CREATE TABLE IF NOT EXISTS watched_wallets (
    source TEXT NOT NULL, actor TEXT NOT NULL, seen_ms INTEGER NOT NULL, positions TEXT NOT NULL,
    PRIMARY KEY (source, actor)
);
CREATE TABLE IF NOT EXISTS wallet_rosters (
    day TEXT NOT NULL, source TEXT NOT NULL, observed_ms INTEGER NOT NULL, members TEXT NOT NULL,
    PRIMARY KEY (day, source)
);
CREATE TABLE IF NOT EXISTS recording_days (
    day TEXT NOT NULL, build TEXT NOT NULL, first_ms INTEGER NOT NULL, last_ms INTEGER NOT NULL,
    cycles INTEGER NOT NULL,
    PRIMARY KEY (day, build)
);
"""


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".signals.sqlite3")


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


class SignalLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.failures = 0
        self._lock = threading.RLock()
        self._ready = False
        self._warned_at = -math.inf
        self._wallets: Dict[tuple, Dict[str, Any]] = {}   # (source, actor) -> seen_ms, saved_ms, positions
        self._roster_days: Dict[str, str] = {}

    def _write(self, work) -> bool:
        """Run ``work(db)`` in one transaction.  Never raises."""
        try:
            with self._lock:
                free = shutil.disk_usage(self.path.parent).free
                if free < config.SIGNAL_LOG_MIN_FREE_MB * 1_000_000:
                    raise OSError(f"only {free // 1_000_000} MB of disk left")
                with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
                    if not self._ready:
                        db.executescript(_SCHEMA)
                        self._ready = True
                    db.execute("PRAGMA synchronous=NORMAL")
                    work(db)
            return True
        except Exception as exc:
            self.failures += 1
            self._ready = False   # The file may have been moved or replaced.
            if time.monotonic() - self._warned_at >= _WARN_EVERY_S:
                self._warned_at = time.monotonic()
                logger.warning("Signals are NOT being recorded (%s: %s). Trading is unaffected.",
                               type(exc).__name__, exc)
            return False

    @staticmethod
    def _insert(db, rows: List[tuple]) -> None:
        db.executemany(
            "INSERT INTO signals (observed_ms, source, actor, coin, side, price, confidence, details) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def record(self, source: str, signals: Iterable[Mapping[str, Any]], observed_ms: Optional[int] = None) -> int:
        """Record directional signals.  Those without a coin or a clear side are skipped.

        Each needs ``coin`` and ``side``; ``price``, ``confidence`` and ``actor`` are optional, and everything else
        is kept as details.
        """
        now = observed_ms or clock_provider.unix_ms()
        rows = []
        for signal in signals:
            extra = dict(signal)
            coin, side = str(extra.pop("coin", "") or ""), SIDES.get(str(extra.pop("side", "")).lower())
            price, confidence = _number(extra.pop("price", None)), _number(extra.pop("confidence", None))
            actor = str(extra.pop("actor", "") or "")
            if coin and side:
                rows.append((now, source, actor, coin, side, price, confidence, _json(extra)))
        return len(rows) if rows and self._write(lambda db: self._insert(db, rows)) else 0

    def observe_wallet(self, source: str, actor: str, positions: Mapping[str, Mapping[str, Any]],
                       looked_ms: Optional[int] = None, prices: Optional[Mapping[str, Any]] = None) -> int:
        """Record how a wallet's positions changed since it was last seen.

        ``positions`` must be a complete, successful look: {coin: {"side", "size", ...}}, empty when flat.
        ``looked_ms`` is when the look began, which decides which of two looks is newer.  Changes are
        stamped with the time of this call, when the bot actually knew them.
        """
        # The live feed and the scans run in different threads and may see the same change at once.
        with self._lock:
            return self._observe_wallet(source, actor.lower(), positions, looked_ms, prices)

    def _observe_wallet(self, source, actor, positions, looked_ms, prices) -> int:
        now, key = clock_provider.unix_ms(), (source, actor)
        looked = looked_ms or now
        known = self._wallets.get(key) or self._load_wallet(key)
        if known and looked <= known["seen_ms"]:
            return 0   # An older look, e.g. a slow poll arriving after a live update.
        held = {
            str(coin): {"side": SIDES.get(str(p.get("side", "")).lower()), "size": abs(_number(p.get("size")) or 0.0),
                        "entry_price": _number(p.get("entry_price")), "leverage": _number(p.get("leverage"))}
            for coin, p in positions.items()
        }
        held = {coin: p for coin, p in held.items() if p["side"] and p["size"] > 0}
        before = known["positions"] if known else {}
        rows, after = [], dict(held)

        def add(coin: str, side: str, change: str, position: Mapping[str, Any]) -> None:
            details = {"change": change, **{k: v for k, v in position.items() if k != "side"}}
            if known:
                details["unseen_s"] = round((looked - known["seen_ms"]) / 1000)
            if coin in before:
                details["previous_size"] = before[coin]["size"]
            rows.append((now, source, actor, coin, side, _number((prices or {}).get(coin)), None, _json(details)))

        for coin, position in held.items():
            old = before.get(coin)
            if old is None:
                # On the first look we cannot know when a position was opened.
                add(coin, position["side"], "open" if known else "already_open", position)
            elif old["side"] != position["side"]:
                add(coin, position["side"], "flip", position)
            elif position["size"] >= 1.5 * old["size"]:
                add(coin, position["side"], "add", position)
            elif position["size"] <= 0.5 * old["size"]:
                add(coin, "flat", "reduce", position)
            else:
                after[coin] = old   # Measure slow changes from the last recorded size, not the last look.
        for coin in before.keys() - held.keys():
            add(coin, "flat", "close", {"size": 0.0})

        saved_ms = known["saved_ms"] if known else -math.inf
        if rows or looked - saved_ms >= SEEN_SAVE_MS:
            def work(db):
                self._insert(db, rows)
                db.execute("INSERT OR REPLACE INTO watched_wallets VALUES (?, ?, ?, ?)", (source, actor, looked, _json(after)))
            if not self._write(work):
                return 0   # Keep the old state, so the change is found again next time.
            saved_ms = looked
        self._wallets[key] = {"seen_ms": looked, "saved_ms": saved_ms, "positions": after}
        return len(rows)

    def _load_wallet(self, key: tuple) -> Optional[Dict[str, Any]]:
        try:
            if not self.path.exists():
                return None
            with closing(sqlite3.connect(self.path, timeout=2)) as db:
                row = db.execute("SELECT seen_ms, positions FROM watched_wallets WHERE source = ? AND actor = ?",
                                 key).fetchone()
        except sqlite3.Error:
            return None
        return {"seen_ms": row[0], "saved_ms": row[0], "positions": json.loads(row[1])} if row else None

    def daily_roster(self, source: str, build_members) -> bool:
        """Once per UTC day, keep every wallet considered, watched or not.

        Without the wallets that were passed over, any later test of the chosen ones is biased.
        """
        now = clock_provider.unix_ms()
        if self._roster_days.get(source) == _day(now):
            return False
        members = _json(build_members())
        if self._write(lambda db: db.execute(
                "INSERT OR IGNORE INTO wallet_rosters VALUES (?, ?, ?, ?)", (_day(now), source, now, members))):
            self._roster_days[source] = _day(now)
            return True
        return False

    def beat(self) -> bool:
        """Mark that the bot was running, so a quiet day is not mistaken for a gap."""
        now, build = clock_provider.unix_ms(), os.getenv("BOT_BUILD_REVISION", "unknown")
        return self._write(lambda db: db.execute(
            "INSERT INTO recording_days VALUES (?, ?, ?, ?, 1) ON CONFLICT (day, build) DO UPDATE SET "
            "last_ms = excluded.last_ms, cycles = cycles + 1", (_day(now), build, now, now)))


def read(path: Path, source: Optional[str] = None) -> List[Dict[str, Any]]:
    """Recorded signals in the order they were known."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM signals WHERE ? IS NULL OR source = ? ORDER BY observed_ms, id",
                          (source, source)).fetchall()
    return [{**dict(row), "details": json.loads(row["details"])} for row in rows]


def summary(path: Path) -> Dict[str, Any]:
    """What has been recorded so far, by source."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        sources = [
            dict(zip(("source", "entries", "exits", "coins", "actors", "first_ms", "last_ms", "last_day"), row))
            for row in db.execute(
                "SELECT source, SUM(side != 'flat'), SUM(side = 'flat'), COUNT(DISTINCT coin), COUNT(DISTINCT actor), "
                "MIN(observed_ms), MAX(observed_ms), SUM(observed_ms >= (SELECT MAX(last_ms) FROM recording_days) - 86400000) "
                "FROM signals GROUP BY source ORDER BY source")
        ]
        days, cycles, first, last = db.execute(
            "SELECT COUNT(DISTINCT day), SUM(cycles), MIN(first_ms), MAX(last_ms) FROM recording_days").fetchone()
        rosters = db.execute("SELECT COUNT(*) FROM wallet_rosters").fetchone()[0]
    return {"sources": sources, "days": days, "cycles": cycles or 0, "first_ms": first, "last_ms": last,
            "rosters": rosters, "bytes": Path(path).stat().st_size}


# --- what the signal sources call ------------------------------------------------------------

_current: Optional[SignalLog] = None


def current() -> Optional[SignalLog]:
    """The log beside the active database, or None when recording is off."""
    global _current
    if not config.SIGNAL_LOG_ENABLED:
        return None
    path = path_for()
    if _current is None or _current.path != path:
        _current = SignalLog(path)
    return _current


def _quietly(call, default):
    """Recording is never worth an exception in a signal source."""
    try:
        log = current()
        return default if log is None else call(log)
    except Exception as exc:
        logger.warning("Signal recording failed: %s: %s", type(exc).__name__, exc)
        return default


def record(source: str, signals: Iterable[Mapping[str, Any]], observed_ms: Optional[int] = None) -> int:
    return _quietly(lambda log: log.record(source, signals, observed_ms), 0)


def observe_wallet(source: str, actor: str, positions: Mapping[str, Mapping[str, Any]],
                   looked_ms: Optional[int] = None, prices: Optional[Mapping[str, Any]] = None) -> int:
    return _quietly(lambda log: log.observe_wallet(source, actor, positions, looked_ms, prices), 0)


def daily_roster(source: str, build_members) -> bool:
    return _quietly(lambda log: log.daily_roster(source, build_members), False)


def beat() -> bool:
    return _quietly(lambda log: log.beat(), False)


def status_line() -> str:
    """One line for the bot's own status report."""
    log = current()
    if log is None:
        return "off (SIGNAL_LOG_ENABLED=false)"
    if not log.path.exists():
        return "NOT RECORDING: no signal log yet"
    with closing(sqlite3.connect(log.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # Every round asks for this line and the table grows for ever, so only the index is read: name after name.
        recent = db.execute("""
            WITH RECURSIVE known(source) AS (
                SELECT MIN(source) FROM signals
                UNION ALL SELECT (SELECT MIN(source) FROM signals WHERE source > known.source) FROM known WHERE source IS NOT NULL)
            SELECT source, (SELECT COUNT(*) FROM signals WHERE source = known.source
                            AND observed_ms >= (SELECT MAX(last_ms) FROM recording_days) - 86400000) AS last_day
            FROM known WHERE last_day > 0
        """).fetchall()
        days = db.execute("SELECT COUNT(DISTINCT day) FROM recording_days").fetchone()[0]
    counts = ", ".join(f"{source} {last_day}" for source, last_day in recent) or "none"
    trouble = f"; {log.failures} FAILED WRITES since start" if log.failures else ""
    return f"last 24h: {counts}; {days} day(s) recorded, {log.path.stat().st_size / 1e6:.1f} MB{trouble}"
