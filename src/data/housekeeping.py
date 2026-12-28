"""Deletes stored rows that nothing reads any more, so that the database stays small.

Until December 2026 the odds of Polymarket's questions and the check-ups of the data sources added more than half a
gigabyte a day, and every backup copies the whole file.  Each step is one short transaction, so the rest of the bot
never waits long.
"""
from datetime import timedelta
import logging
import os
import time

import config
from src.core import clock_provider
from src.data import database as db

logger = logging.getLogger(__name__)

EVERY_S = 60
STEP_ROWS = 2_000
WORK_S = 10.0           # At most this long at a time.  The rest waits for the next run.
LOG_BYTES = 64 * 1024**2    # The log beside the database, through which every deletion goes, may grow this large.
SOURCE_HEALTH_DAYS = 2  # The database check reads the newest row of each source.
SCORE_DAYS = 30         # The scorer reads the newest 30 of each strategy, which is a few hours.
HOLDINGS_DAYS = 30      # What the wallets held at each daily search.  The dashboard shows the last look.


def _rules(now):
    """Table, the column in whose order it grew, the column with the time, and the oldest time to keep."""
    def ago(days):
        return now - timedelta(days=days)

    # Nothing writes or reads these any more.  The questions come last: in Postgres their looks and answers go with them.
    old = (("polymarket_price_points", "timestamp_ms"), ("polymarket_market_snapshots", "observed_at_ms"),
           ("polymarket_trades", "timestamp_ms"), ("polymarket_tokens", "last_seen_ms"), ("polymarket_markets", "last_seen_ms"),
           ("options_summary_history", "timestamp_ms"))
    return [("data_source_health_history", "id", "observed_at", ago(SOURCE_HEALTH_DAYS).isoformat()),
            ("strategy_scores", "id", "timestamp", ago(SCORE_DAYS).isoformat()),
            ("position_snapshots", "id", "timestamp", ago(HOLDINGS_DAYS).isoformat()),
            *((table, when, when, int(now.timestamp() * 1000)) for table, when in old)]


def _delete_some(table, order, when, oldest):
    """The oldest rows, STEP_ROWS of them and those stored in the same moment as the last."""
    with db.get_connection(for_read=True) as conn:
        last = conn.execute(f"SELECT MAX(place) AS last FROM (SELECT {order} AS place, {when} AS seen FROM {table} "
                            f"ORDER BY {order} LIMIT ?) AS first_rows WHERE seen < ?", (STEP_ROWS, oldest)).fetchone()["last"]
    if last is None:
        return 0
    with db.get_connection(for_read=config.DB_BACKEND == "dualwrite") as conn:  # Then only here, see below.
        return conn.execute(f"DELETE FROM {table} WHERE {order} <= ? AND {when} < ?", (last, oldest)).rowcount


def _delete_some_of_the_copy(table, order, when, oldest):
    """The copy in Postgres may miss rows or have kept more of them, so it is cleaned on its own."""
    from src.data.db import postgres

    conn = postgres.get_connection()
    try:
        count = conn.execute(f"DELETE FROM {table} WHERE ctid = ANY(ARRAY(SELECT ctid FROM {table} WHERE {when} < %s LIMIT %s))",
                             (oldest, STEP_ROWS)).rowcount
        conn.commit()
        return count
    finally:
        postgres.return_connection(conn)


def _log_is_full():
    """SQLite cannot empty its log while somebody still reads what was there before.  A check of the whole database can
    take hours, and in ten seconds the deletions add up to 0.7 GB, so without this they would fill the disk."""
    try:
        if config.DB_BACKEND == "postgres" or os.path.getsize(f"{config.DB_PATH}-wal") < LOG_BYTES:
            return False
    except FileNotFoundError:
        return False
    with db.get_connection(for_read=True) as conn:
        conn.execute("PRAGMA busy_timeout=0")       # Whoever reads or writes comes first.
        for how in ("PASSIVE", "PASSIVE", "TRUNCATE"):      # Nobody waits for the first two, so they do the work.
            busy = conn.execute(f"PRAGMA wal_checkpoint({how})").fetchone()[0]
        return bool(busy)


def tidy():
    """Returns how many rows it deleted from each table."""
    started, deleted = time.monotonic(), {}
    places = [(_delete_some, "")]
    if config.DB_BACKEND == "dualwrite":
        places.append((_delete_some_of_the_copy, " in Postgres"))
    for table, *rule in _rules(clock_provider.utc_now()):
        for delete, place in places:
            if not place and not db.table_exists(table):
                continue
            while time.monotonic() - started < WORK_S and not _log_is_full():
                step = time.monotonic()
                try:
                    count = delete(table, *rule)
                except Exception as exc:
                    logger.warning("Old rows of %s%s were not deleted: %s", table, place, exc)
                    break
                deleted[table + place] = deleted.get(table + place, 0) + count
                if count < STEP_ROWS:
                    break
                time.sleep(time.monotonic() - step)     # Half of the time belongs to the others.
    if sum(deleted.values()) >= STEP_ROWS:
        logger.info("Old rows deleted: %s", ", ".join(f"{count:,} of {name}" for name, count in deleted.items() if count))
    if _log_is_full():
        logger.info("Old rows stay until whoever has been reading the database for so long is done")
    return deleted
