"""What copying a wallet would have paid, after our costs.

The daily search hands in the trades that it has fetched of a wallet.  Every position that the wallet opened and finished
counts as one copy: in at its price, out when half of it or all of it is gone, the same amount of money each time, and
both sides pay our costs.  So a win that is smaller than the costs is a loss, as it would be for us.
"""
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List

import config
from src.analysis.sharpe import sharpe_daily
from src.core.env_utils import safe_env_float
from src.data import database as db

logger = logging.getLogger("golden_wallet")

LOOK_BACK_DAYS = 60
COPY_USD, ACCOUNT_USD = 1_000.0, 10_000.0
COST = safe_env_float("HL_GOLDEN_FEE_SLIPPAGE_BPS", 15.0, lo=0.0, hi=1_000.0) / 10_000      # Each side: the fee and a worse price.
DELAY_MS = int(safe_env_float("HL_GOLDEN_EXEC_DELAY_MS", 15_000.0, lo=0.0, hi=3_600_000.0))
MINUTE_MS, HOUR_MS, DAY_MS = 60_000, 3_600_000, 86_400_000


@dataclass(frozen=True)
class Copy:
    """One finished position of a wallet as we would have traded it."""
    coin: str
    side: str
    opened: int                     # Milliseconds, like every time here.
    closed: int
    result: float                   # What each dollar in it earned, after our costs both ways.


def copied_trades(fills: List[Dict]) -> List[Copy]:
    """A copy of each position that the wallet opened and finished.

    What it still holds is left out: valued at the present price, it told nothing about later copies in the test, while the
    finished ones did.  A position that was gone within a minute is left out too, because the bot looks once a minute.
    """
    copies, by_coin = [], {}
    for fill in fills:
        by_coin.setdefault(fill["coin"], []).append(fill)
    for coin, trades in by_coin.items():
        held = None                 # When it was opened, side, price, largest size.
        for trade in sorted(trades, key=lambda t: t["time"]):
            now, before = trade["time"], float(trade["start_position"] or 0)
            after = before + trade["size"] * (1 if trade["side"] == "buy" else -1)
            if abs(after) < 1e-9 * max(1.0, abs(before)):
                after = 0.0
            if held:
                opened, side, price, largest = held
                left = max(0.0, after * side)
                if left and now - opened <= MINUTE_MS:
                    price = trade["price"]      # It is still building the position.
                largest, held = max(largest, left), None
                if left > largest / 2:
                    held = (opened, side, price, largest)
                elif now - opened > MINUTE_MS:
                    copies.append(_copy(coin, side, opened, now, price, trade["price"]))
            if after and not held and before * after <= 0:
                held = (now, 1 if after > 0 else -1, trade["price"], abs(after))
    return sorted(copies, key=lambda copy: copy.opened)


def _copy(coin, side, opened, closed, bought, sold) -> Copy:
    return Copy(coin, "long" if side > 0 else "short", opened, closed, side * (sold / bought - 1) - 2 * COST)


def judge(copies: List[Copy], now: int) -> Dict:
    """What the copies of the last LOOK_BACK_DAYS make of an account of ACCOUNT_USD, COPY_USD in each."""
    days, coins, start = [0.0] * LOOK_BACK_DAYS, {}, now - LOOK_BACK_DAYS * DAY_MS
    for copy in copies:
        day = min(LOOK_BACK_DAYS - 1, max(0, (copy.closed - start) // DAY_MS))
        days[day] += copy.result * COPY_USD
        coins[copy.coin] = coins.get(copy.coin, 0.0) + copy.result
    account = top = ACCOUNT_USD
    fall = 0.0
    for earned in days:
        account += earned
        top = max(top, account)
        fall = max(fall, 1 - account / top)
    ranked = sorted(coins, key=coins.get, reverse=True) or [""]
    return {
        "penalised_pnl": sum(days),
        "penalised_max_drawdown_pct": 100 * fall,
        "sharpe_ratio": sharpe_daily([earned / ACCOUNT_USD for earned in days]),
        "win_rate": 100 * sum(copy.result > 0 for copy in copies) / max(1, len(copies)),
        "avg_hold_time_hours": sum(copy.closed - copy.opened for copy in copies) / max(1, len(copies)) / HOUR_MS,
        "coins_traded": json.dumps(ranked if coins else []),
        "best_coin": ranked[0], "worst_coin": ranked[-1],
    }


def store(address: str, fills: List[Dict], copies: List[Copy], now: int, bot_score: int = 0) -> Dict:
    """Judges a wallet and replaces what is stored about it.

    It is "golden" if enough copies of it paid together.  The trades of a wallet with too few copies are not kept.
    """
    judged = judge(copies, now)
    report = {
        "address": address, "bot_score": bot_score, "total_fills": len(fills),
        "trades_per_day": len(fills) / LOOK_BACK_DAYS,
        "raw_pnl": judged["penalised_pnl"] + 2 * COST * COPY_USD * len(copies),     # The same without our costs.
        "is_golden": len(copies) >= config.TRADER_MIN_CLOSED_TRADES and judged["penalised_pnl"] > 0,
        "evaluated_at": datetime.fromtimestamp(now / 1000, timezone.utc).isoformat(),
        **judged,
    }
    names = ", ".join(report)
    kept = fills if len(copies) >= config.TRADER_MIN_CLOSED_TRADES else []
    db.delete_on_each("DELETE FROM wallet_fills WHERE wallet_address = ?", (address,))
    with db.get_connection() as conn:
        conn.execute(f"INSERT INTO golden_wallets ({names}) VALUES ({', '.join('?' * len(report))}) "
                     f"ON CONFLICT (address) DO UPDATE SET {', '.join(f'{name} = EXCLUDED.{name}' for name in report)}",
                     tuple(report.values()))
        conn.executemany("""
            INSERT INTO wallet_fills
            (wallet_address, coin, side, original_price, penalised_price, size, time_ms, delayed_time_ms,
             closed_pnl, penalised_pnl, fee, is_liquidation, direction)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [_row(address, fill) for fill in kept if fill["price"] > 0 and fill["size"] > 0])
    return report


def _row(address, fill):
    """One trade as we would have had it: a worse price, a little later.  Closing it pays our costs both ways."""
    cost = fill["price"] * fill["size"] * COST
    return (address, fill["coin"], fill["side"], fill["price"], fill["price"] * (1 + (COST if fill["side"] == "buy" else -COST)),
            fill["size"], fill["time"], fill["time"] + DELAY_MS, fill["closed_pnl"],
            fill["closed_pnl"] - 2 * cost if fill["closed_pnl"] else 0.0, cost, bool(fill["is_liquidation"]), fill["direction"])


def forget(which: str, value) -> None:
    """Drops the tests for which this SQL condition holds, and the trades stored with them."""
    db.delete_on_each(f"DELETE FROM wallet_fills WHERE wallet_address IN (SELECT address FROM golden_wallets WHERE {which})", (value,))
    db.delete_on_each(f"DELETE FROM golden_wallets WHERE {which}", (value,))


def init_golden_tables():
    """Creates the tables of the tested wallets and of their trades."""
    with db.get_connection() as conn:
        if db.get_backend_name() == "postgres":
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS golden_wallets (
                address TEXT PRIMARY KEY,
                bot_score INTEGER DEFAULT 0,
                total_fills INTEGER DEFAULT 0,
                raw_pnl DOUBLE PRECISION DEFAULT 0,
                penalised_pnl DOUBLE PRECISION DEFAULT 0,
                max_drawdown_pct DOUBLE PRECISION DEFAULT 0,
                penalised_max_drawdown_pct DOUBLE PRECISION DEFAULT 0,
                sharpe_ratio DOUBLE PRECISION DEFAULT 0,
                win_rate DOUBLE PRECISION DEFAULT 0,
                trades_per_day DOUBLE PRECISION DEFAULT 0,
                is_golden BOOLEAN DEFAULT FALSE,
                coins_traded TEXT DEFAULT '[]',
                best_coin TEXT DEFAULT '',
                worst_coin TEXT DEFAULT '',
                raw_equity_curve TEXT DEFAULT '[]',
                penalised_equity_curve TEXT DEFAULT '[]',
                equity_timestamps TEXT DEFAULT '[]',
                evaluated_at TIMESTAMPTZ NOT NULL,
                connected_to_live BOOLEAN DEFAULT FALSE,
                avg_hold_time_hours DOUBLE PRECISION DEFAULT 0,
                last_fill_sync_time BIGINT DEFAULT 0
            );
            -- Migrate existing Postgres deployments that pre-date these columns.
            ALTER TABLE golden_wallets
                ADD COLUMN IF NOT EXISTS avg_hold_time_hours DOUBLE PRECISION DEFAULT 0;
            ALTER TABLE golden_wallets
                ADD COLUMN IF NOT EXISTS last_fill_sync_time BIGINT DEFAULT 0;
            CREATE TABLE IF NOT EXISTS wallet_fills (
                id BIGSERIAL PRIMARY KEY,
                wallet_address TEXT NOT NULL REFERENCES golden_wallets(address),
                coin TEXT NOT NULL,
                side TEXT NOT NULL,
                original_price DOUBLE PRECISION NOT NULL,
                penalised_price DOUBLE PRECISION NOT NULL,
                size DOUBLE PRECISION NOT NULL,
                time_ms BIGINT NOT NULL,
                delayed_time_ms BIGINT NOT NULL,
                closed_pnl DOUBLE PRECISION DEFAULT 0,
                penalised_pnl DOUBLE PRECISION DEFAULT 0,
                fee DOUBLE PRECISION DEFAULT 0,
                is_liquidation BOOLEAN DEFAULT FALSE,
                direction TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_wf_addr ON wallet_fills(wallet_address);
            CREATE INDEX IF NOT EXISTS idx_wf_time ON wallet_fills(time_ms);
            CREATE INDEX IF NOT EXISTS idx_wf_coin ON wallet_fills(coin);
            """)
        else:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS golden_wallets (
                address TEXT PRIMARY KEY,
                bot_score INTEGER DEFAULT 0,
                total_fills INTEGER DEFAULT 0,
                raw_pnl REAL DEFAULT 0,
                penalised_pnl REAL DEFAULT 0,
                max_drawdown_pct REAL DEFAULT 0,
                penalised_max_drawdown_pct REAL DEFAULT 0,
                sharpe_ratio REAL DEFAULT 0,
                win_rate REAL DEFAULT 0,
                trades_per_day REAL DEFAULT 0,
                is_golden INTEGER DEFAULT 0,
                coins_traded TEXT DEFAULT '[]',
                best_coin TEXT DEFAULT '',
                worst_coin TEXT DEFAULT '',
                raw_equity_curve TEXT DEFAULT '[]',
                penalised_equity_curve TEXT DEFAULT '[]',
                equity_timestamps TEXT DEFAULT '[]',
                evaluated_at TEXT NOT NULL,
                connected_to_live INTEGER DEFAULT 0,
                avg_hold_time_hours REAL DEFAULT 0,
                last_fill_sync_time INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS wallet_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                wallet_address TEXT NOT NULL,
                coin TEXT NOT NULL,
                side TEXT NOT NULL,
                original_price REAL NOT NULL,
                penalised_price REAL NOT NULL,
                size REAL NOT NULL,
                time_ms INTEGER NOT NULL,
                delayed_time_ms INTEGER NOT NULL,
                closed_pnl REAL DEFAULT 0,
                penalised_pnl REAL DEFAULT 0,
                fee REAL DEFAULT 0,
                is_liquidation INTEGER DEFAULT 0,
                direction TEXT DEFAULT '',
                FOREIGN KEY (wallet_address) REFERENCES golden_wallets(address)
            );
            CREATE INDEX IF NOT EXISTS idx_wf_addr ON wallet_fills(wallet_address);
            CREATE INDEX IF NOT EXISTS idx_wf_time ON wallet_fills(time_ms);
            CREATE INDEX IF NOT EXISTS idx_wf_coin ON wallet_fills(coin);
            """)
        # Migrate existing SQLite databases: add new columns if they don't exist
        # yet. Postgres is covered by idempotent DDL above plus migrations; using
        # SQLite's duplicate-column exception path on Postgres leaves the
        # connection in an aborted transaction.
        if db.get_backend_name() != "postgres":
            for col, definition in [
                ("avg_hold_time_hours", "REAL DEFAULT 0"),
                ("last_fill_sync_time", "INTEGER DEFAULT 0"),
            ]:
                try:
                    conn.execute(
                        f"ALTER TABLE golden_wallets ADD COLUMN {col} {definition}"
                    )
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
