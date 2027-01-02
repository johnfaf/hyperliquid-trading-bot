"""Paper account that puts the two strategies that passed the strict check together with Hyperliquid's own pool.

Half of its money lies in the pool, which earns most in a crash.  The crash buyer and the index dip buyer trade for the
whole account, each as large as in its own one, and the half outside the pool carries their trades.
So it follows three values: on all of its money it earns what those two accounts earn in percent, and on the half in
the pool what the pool earns.  It makes no trade of its own, and there is no key and no code here that could move money.

The evidence is in ``docs/joint-account.md``.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from itertools import accumulate
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import config
from src.core import clock_provider
from src.data import hyperliquid_client
from src.trading import crash_buyer, crash_report, index_dip_buyer
from src.trading.crash_buyer import HALVE_AT, HOUR_MS, MINUTE_MS, STOP_AT

logger = logging.getLogger(__name__)

POOL = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"     # "Hyperliquidity Provider (HLP)", open to everybody
SHARE = 0.5                          # Of the account in the pool
DRIFT = 0.1                          # When the pool's part is further from that, money is moved over
WARN_AT = 0.02                       # The pool this far below its best.  Since June 2024 it was never 1% below
LOOK_MS = 5 * MINUTE_MS              # After the full hour, when the index dip buyer knows what it is worth
GAP_MS = 3 * MINUTE_MS               # Without a look for this long, it does not run
YEAR_MS = 365.25 * 24 * HOUR_MS
PARTS = {"crash": "crash buyer", "dips": "index dip buyer", "pool": "Hyperliquid's pool"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1), started_ms INTEGER NOT NULL, start REAL NOT NULL, value REAL NOT NULL,
    pool REAL NOT NULL, size REAL NOT NULL DEFAULT 1, seen_ms INTEGER NOT NULL DEFAULT 0,
    hour INTEGER NOT NULL DEFAULT 0, stopped_ms INTEGER
);
CREATE TABLE IF NOT EXISTS pool (
    id INTEGER PRIMARY KEY CHECK (id = 1), value REAL, earned REAL, yearly REAL,
    growth REAL NOT NULL DEFAULT 1, best REAL NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS buyers (
    buyer TEXT PRIMARY KEY, began_ms INTEGER, value REAL, invested REAL NOT NULL DEFAULT 0, size REAL NOT NULL DEFAULT 1,
    seen_ms INTEGER, silent INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS equity (
    hour INTEGER PRIMARY KEY, value REAL NOT NULL, crash REAL NOT NULL, dips REAL NOT NULL, pool REAL NOT NULL
);
"""


def path_for(db_path: Optional[str] = None) -> Path:
    return Path(db_path or config.DB_PATH).with_suffix(".joint_account.sqlite3")


# ── The two accounts that it follows ─────────────────────────────

def _crash_buyer(now: int) -> Optional[Dict[str, Any]]:
    """The paper account inside this bot, or the one in a container of its own, which reports once a minute."""
    if config.CRASH_BUYER_ENABLED:
        account = crash_buyer.status(crash_buyer.path_for())
        running = crash_report.is_running(account, now)
    else:
        account = crash_report.read(crash_report.FOLDER / "paper.json", now)
        running = account["running"]
    invested = sum(trade["quantity"] * trade["entry"] for trade in account["trades"] if not trade["closed_ms"])
    return {**account, "invested": invested} if running else None


def _index_dip_buyer(now: int) -> Optional[Dict[str, Any]]:
    account = index_dip_buyer.status(index_dip_buyer.path_for(), now)
    prices = {market["market"]: market["price"] for market in account["markets"]}
    invested = sum(trade["quantity"] * prices[trade["market"]] for trade in account["trades"] if not trade["closed_ms"])
    return {**account, "invested": invested} if account["state"] != "not running" else None


def _followed() -> Dict[str, Callable[[int], Optional[Dict[str, Any]]]]:
    return {"crash": _crash_buyer, **({"dips": _index_dip_buyer} if config.INDEX_DIP_BUYER_ENABLED else {})}


class JointAccount:
    def __init__(self, path: Path, balance: float = 2_000.0, feed: Any = hyperliquid_client,
                 buyers: Optional[Mapping[str, Callable[[int], Optional[Dict[str, Any]]]]] = None):
        self.path, self.feed, self.buyers = Path(path), feed, buyers or _followed()
        self._minute = -1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO account (id, started_ms, start, value, pool) VALUES (1, ?, ?, ?, ?)",
                       (clock_provider.unix_ms(), balance, balance, SHARE * balance))
            db.execute("INSERT OR IGNORE INTO pool (id) VALUES (1)")
            db.executemany("INSERT OR IGNORE INTO buyers (buyer) VALUES (?)", [(buyer,) for buyer in self.buyers])
            db.execute(f"DELETE FROM buyers WHERE buyer NOT IN ({', '.join('?' * len(self.buyers))})", list(self.buyers))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def tick(self, now: Optional[int] = None) -> None:
        """Called every few seconds.  The first call of each minute looks whether there is something to book."""
        now = clock_provider.unix_ms() if now is None else now
        minute = now // MINUTE_MS
        if minute == self._minute:
            return
        with closing(self._connect()) as db:
            with db:   # Claim this minute, so that two running copies cannot both act on it.
                claimed = db.execute("UPDATE account SET seen_ms = ? WHERE seen_ms < ?", (now, minute * MINUTE_MS)).rowcount
            self._minute = minute
            if claimed:
                self._look(db, now)

    def _look(self, db: sqlite3.Connection, now: int) -> None:
        """Book what each part brought since the last time: once an hour, and when a silent one is heard again."""
        account = db.execute("SELECT * FROM account").fetchone()
        known = {row["buyer"]: row for row in db.execute("SELECT * FROM buyers").fetchall()}
        hour = (now - LOOK_MS) // HOUR_MS
        if account["stopped_ms"]:
            with db:
                db.execute("UPDATE account SET hour = ?", (hour,))
            return
        if hour <= account["hour"] and not any(self._hear(buyer, now) for buyer in known if known[buyer]["silent"]):
            return
        pool = self.feed.get_vault(POOL)
        if not pool or pool["value"] <= 0:
            logger.warning("Joint account: no answer about the pool; trying again next minute")
            return
        gain = _pool_gain(db.execute("SELECT * FROM pool").fetchone(), pool)
        brought = {**dict.fromkeys(PARTS, 0.0), "pool": account["pool"] * gain}
        heard = {buyer: self._hear(buyer, now) for buyer in known}
        for buyer, found in heard.items():
            last = known[buyer]
            if found and found["started_ms"] == last["began_ms"]:      # Otherwise it is new, and counts from here on
                brought[buyer] = account["value"] * last["size"] * (found["value"] / last["value"] - 1)
        value, in_pool = account["value"] + sum(brought.values()), account["pool"] + brought["pool"]
        if abs(in_pool / value - SHARE) > DRIFT:
            logger.info("Joint account: moved $%.0f %s the pool on paper", abs(SHARE * value - in_pool),
                        "into" if in_pool < SHARE * value else "out of")
            in_pool = SHARE * value
        result = value / account["start"] - 1
        size = .5 if result <= -HALVE_AT else 1 if result >= -HALVE_AT / 2 else account["size"]
        with db:
            db.execute("UPDATE pool SET value = ?, earned = ?, yearly = ?, growth = growth * (1 + ?)",
                       (pool["value"], pool["earned"], pool["yearly"], gain))
            db.execute("UPDATE pool SET best = max(best, growth)")
            for buyer, found in heard.items():
                db.execute("UPDATE buyers SET silent = ? WHERE buyer = ?", (found is None, buyer))
                if found:    # A new size waits until it holds nothing, as the buyers themselves keep what they hold
                    db.execute("UPDATE buyers SET began_ms = ?, value = ?, invested = ?, size = ?, seen_ms = ? WHERE buyer = ?",
                               (found["started_ms"], found["value"], found["invested"] / found["value"],
                                known[buyer]["size"] if found["open"] else size, found["seen_ms"], buyer))
            db.execute("INSERT INTO equity VALUES (?, ?, ?, ?, ?) ON CONFLICT (hour) DO UPDATE SET value = excluded.value, "
                       "crash = crash + excluded.crash, dips = dips + excluded.dips, pool = pool + excluded.pool",
                       (hour, value, *(brought[part] for part in PARTS)))
            db.execute("UPDATE account SET value = ?, pool = ?, size = ?, hour = ?", (value, in_pool, size, hour))
            if result <= -STOP_AT:
                stop(db, now)
                logger.critical("Joint account: down %.0f%% from the start. Taking everything out and stopping.", -100 * result)

    def _hear(self, buyer: str, now: int) -> Optional[Dict[str, Any]]:
        """What this buyer is worth now, or None while it does not run or cannot be read."""
        try:
            return self.buyers[buyer](now)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return None


def _pool_gain(last: Mapping[str, Any], now: Mapping[str, float]) -> float:
    """What the pool earned on each dollar since the last look.  Others put money in and take some out meanwhile."""
    if last["value"] is None:
        return 0.0
    earned = now["earned"] - last["earned"]
    return earned / (last["value"] + (now["value"] - last["value"] - earned) / 2)


def stop(db: sqlite3.Connection, now: int) -> None:
    """Take everything out for good."""
    db.execute("UPDATE account SET stopped_ms = ?, pool = 0 WHERE stopped_ms IS NULL", (now,))


def status(path: Path, now: Optional[int] = None) -> Dict[str, Any]:
    """What the account has done so far and what each part brought, read from its file."""
    now = clock_provider.unix_ms() if now is None else now
    with closing(sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        account, pool = (dict(db.execute(f"SELECT * FROM {table}").fetchone()) for table in ("account", "pool"))
        buyers = {row["buyer"]: dict(row) for row in db.execute("SELECT * FROM buyers ORDER BY rowid")}
        hours = db.execute("SELECT * FROM equity ORDER BY hour").fetchall()
    silent, fall = [PARTS[buyer] for buyer in buyers if buyers[buyer]["silent"]], 1 - pool["growth"] / pool["best"]
    return {
        **account, "buyers": buyers, "silent": silent, "fall": fall, "yearly": pool["yearly"], "growth": pool["growth"] - 1,
        "invested": 0.0 if account["stopped_ms"] else account["value"] * sum(buyer["invested"] * buyer["size"] for buyer in buyers.values()),
        "lowest": min([account["start"], *(row["value"] for row in hours)]),
        "brought": {part: sum(row[part] for row in hours) for part in PARTS}, "weeks": _weeks(account["start"], hours),
        "gains": [(row["value"] - account["start"], without) for row, without in zip(hours, accumulate(row["crash"] + row["dips"] for row in hours))],
        "server": config.JOINT_ACCOUNT_SERVER_COST * 12 * ((account["stopped_ms"] or now) - account["started_ms"]) / YEAR_MS,
        "state": ("not running" if now - (account["seen_ms"] or account["started_ms"]) > GAP_MS else "stopped" if account["stopped_ms"]
                  else "asking" if now // HOUR_MS > account["hour"] + 1 else "pool" if fall >= WARN_AT else "waiting" if silent else "running"),
    }


def _weeks(before: float, hours: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    """What each part brought from Monday to Sunday, newest first."""
    weeks: List[Dict[str, Any]] = []
    for row in hours:
        day = datetime.fromtimestamp(row["hour"] * HOUR_MS / 1000, timezone.utc).date()
        monday = day - timedelta(days=day.weekday())
        if not weeks or weeks[-1]["monday"] != monday:
            weeks.append({"monday": monday, **dict.fromkeys(PARTS, 0.0), "before": weeks[-1]["value"] if weeks else before})
        weeks[-1].update({part: weeks[-1][part] + row[part] for part in PARTS}, value=row["value"])
    return weeks[::-1]
