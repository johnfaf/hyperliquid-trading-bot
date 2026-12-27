#!/usr/bin/env python3
"""Fill the copy in Postgres from the bot's SQLite file.  Stop the bot first.

    POSTGRES_DSN=postgresql://... python -m scripts.backfill_postgres

Needed once before DB_BACKEND=dualwrite, and again when the copy is out of step (scripts.check_dualwrite_parity), for
example because Postgres could not be reached for a while.  Every table that SQLite has too is emptied and filled anew,
in one step: if anything fails, the copy stays as it was.  SQLite is only read.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import config
from scripts.check_dualwrite_parity import compare, shared_tables


def _value(kind, value):
    """A SQLite value as the Postgres column wants it."""
    if value is None:
        return None
    if kind == "boolean":
        return bool(value)
    if kind in ("json", "jsonb"):
        try:
            return json.dumps(json.loads(value, parse_constant=lambda _: None))    # Postgres knows no NaN.
        except (TypeError, ValueError):
            return "{}"
    return value.replace("\0", "") if isinstance(value, str) else value


def copy(lite, pg):
    """Copy every shared table; returns how many rows each has now."""
    tables, copied = shared_tables(lite, pg), {}
    with pg.transaction():
        pg.execute("SET LOCAL statement_timeout = 0")
        pg.execute("SET LOCAL TIME ZONE 'UTC'")          # Times without a zone are UTC.
        for table in reversed(tables):
            pg.execute(f"DELETE FROM {table}")
        for table in tables:
            columns = {row["name"]: row for row in pg.execute(
                "SELECT column_name AS name, data_type AS kind, column_default AS preset FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = %s", (table,))}
            rows = lite.execute(f"SELECT * FROM {table}")
            names = [(at, column[0]) for at, column in enumerate(rows.description) if column[0] in columns]
            insert = f"INSERT INTO {table} ({', '.join(n for _, n in names)}) VALUES ({', '.join(['%s'] * len(names))})"
            copied[table] = 0
            while batch := rows.fetchmany(5_000):
                try:
                    pg.cursor().executemany(insert, [[_value(columns[n]["kind"], row[at]) for at, n in names] for row in batch])
                except Exception as exc:
                    exc.add_note(f"while copying the table {table}; nothing was changed")
                    raise
                copied[table] += len(batch)
            for name, column in columns.items():
                if str(column["preset"]).startswith("nextval"):      # The next new row goes on after the last one.
                    pg.execute(f"SELECT setval(pg_get_serial_sequence(%s, %s), coalesce(max({name}), 1), max({name}) IS NOT NULL) "
                               f"FROM {table}", (table, name))
    return copied


def main():
    if not config.POSTGRES_DSN:
        sys.exit("POSTGRES_DSN is not set.")
    if config.DB_BACKEND == "postgres":
        sys.exit("With DB_BACKEND=postgres Postgres is the bot's only database. Nothing was changed.")
    from src.data.db.migrations import run_migrations
    from src.data.db.postgres import get_connection, return_connection

    run_migrations()
    pg = get_connection()
    try:
        with closing(sqlite3.connect(f"{Path(config.DB_PATH).resolve().as_uri()}?mode=ro", uri=True)) as lite:
            lite.execute("BEGIN")
            for table, rows in copy(lite, pg).items():
                print(f"  {table}: {rows:,}")
        pg.commit()
    finally:
        return_connection(pg)
    found = compare()
    print("\n".join(f"  {what}: {here} in SQLite, {there} in Postgres" for what, here, there in found) or "Both databases are equal.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
