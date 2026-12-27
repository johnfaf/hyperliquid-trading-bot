#!/usr/bin/env python3
"""Compare the bot's SQLite file with its copy in Postgres (DB_BACKEND=dualwrite).

    python -m scripts.check_dualwrite_parity              # Once; ends with 1 if they differ
    python -m scripts.check_dualwrite_parity --loop 60    # Every minute

A copy that is out of step is filled again by scripts.backfill_postgres.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from graphlib import TopologicalSorter
from pathlib import Path
import sqlite3
import sys
import time

import config

OWN = {"schema_migrations", "readiness_probe"}      # Each database keeps these for itself.


def shared_tables(lite, pg):
    """The tables that both databases have, parents before their children."""
    ours = {name for name, in lite.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    theirs = {row["name"] for row in pg.execute(
        "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = current_schema()")}
    parents = defaultdict(set)
    for row in pg.execute("SELECT conrelid::regclass::text AS child, confrelid::regclass::text AS parent "
                          "FROM pg_constraint WHERE contype = 'f' AND conrelid <> confrelid"):
        parents[row["child"]].add(row["parent"])
    tables = (ours & theirs) - OWN
    return list(TopologicalSorter({table: parents[table] & tables for table in sorted(tables)}).static_order())


def differences(lite, pg):
    """What the copy has otherwise: a list of (what, here, there)."""
    questions = [(table, f"SELECT count(*) AS n FROM {table}") for table in shared_tables(lite, pg)]
    questions += [("open paper trades", "SELECT count(*) AS n FROM paper_trades WHERE status = 'open'"),
                  ("newest entry of the audit trail", "SELECT max(id) AS n FROM audit_trail")]
    questions += [(f"paper account: {name}", f"SELECT {name} AS n FROM paper_account WHERE id = 1")
                  for name in ("balance", "total_pnl", "total_trades", "winning_trades")]
    found = []
    for what, question in questions:
        here, there = lite.execute(question).fetchone(), pg.execute(question).fetchone()
        here, there = here and here[0], there and there["n"]
        if here != there and (None in (here, there) or abs(here - there) >= 0.01):
            found.append((what, here, there))
    return found


def compare(looks=3):
    """The differences that are still there after a few looks: the bot may be writing right now."""
    from src.data.db.postgres import get_connection, return_connection

    pg = get_connection()
    try:
        with closing(sqlite3.connect(f"{Path(config.DB_PATH).resolve().as_uri()}?mode=ro", uri=True)) as lite:
            for look in range(looks):
                time.sleep(2 if look else 0)
                found = differences(lite, pg)
                pg.rollback()
                if not found:
                    break
            return found
    finally:
        return_connection(pg)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loop", type=int, default=0, metavar="SECONDS", help="look again and again")
    args = parser.parse_args(argv)
    if not config.POSTGRES_DSN:
        parser.error("POSTGRES_DSN is not set")
    while True:
        found = compare()
        for what, here, there in found:
            print(f"  {what}: {here} in SQLite, {there} in Postgres")
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "The copy differs." if found else "Both databases are equal.", flush=True)
        if not args.loop:
            return 1 if found else 0
        time.sleep(args.loop)


if __name__ == "__main__":
    sys.exit(main())
