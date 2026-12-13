"""Read-only operational checks for the pinned BTC trial. Never call the outcome scorer."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time_ns

from scripts.capital_challenger_sources import funding_values, readonly
from scripts.publish_dashboard_status import load_object, publish
from scripts.run_btc_reclaim import FIELDS, FINAL_WAIT, check_registration, usable
from src.backtest.btc_reclaim import DAY, HOUR, MINUTE, RULE, SLOT, WARMUP, candidates
from src.learning.research_trials import read_pinned

STUDY = Path("/var/lib/hyperliquid-btc-reclaim")
QUOTES = Path("/var/lib/hyperliquid-absorption/data/flow.sqlite3")
STATE = Path("/var/lib/hyperliquid-btc-evidence")
REGISTRATION = "e511b512fd971ef31600641916e5d685502765706aff0e564c3c179050d84fbe"
SOURCE = "b2caf7ffb351c2477b5dbd67c6bec481942dffbeccaa1b091e3f42a7218eb7e0"


def window(study, now):
    if (study / "registration.sha256").read_text().strip() != REGISTRATION:
        raise ValueError("unexpected registration")
    return check_registration(read_pinned(study / "registration.json", REGISTRATION), now)


@contextmanager
def funding_view(path):
    """Read a small funding ledger without creating journals on the study mount."""
    with TemporaryDirectory() as folder:
        dest = Path(folder) / "funding.sqlite3"
        wal = path.with_name(path.name + "-wal")
        if wal.exists():
            # A hot WAL may contain committed rows absent from the main file.
            with closing(readonly(path)) as source, closing(sqlite3.connect(dest)) as copy:
                source.backup(copy)
        else:
            # After the hourly writer closes, SQLite drops its WAL and SHM.
            # On a read-only mount even mode=ro cannot recreate those files.
            before = path.stat()
            if before.st_size > 16 * 1024 * 1024:
                raise ValueError("unexpected funding ledger size")
            data = path.read_bytes()
            after = path.stat()
            if (wal.exists() or not before.st_size == len(data) == after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns or before.st_ino != after.st_ino
                    or path.with_name(path.name + "-journal").exists()):
                raise ValueError("funding source changed during snapshot")
            dest.write_bytes(data)
        with closing(readonly(dest)) as db:
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("invalid funding snapshot")
        yield dest


def pair_quality(event, books, funds, now):
    # Only test executability. Do not evaluate direction, price changes or returns.
    a, b = (books.get(at) for at in (event.entry, event.exit))
    if (not a or not b or a.session != event.decision.session
            or a.received_ms <= event.decision.at or b.received_ms <= event.exit - SLOT):
        return "quotes_missing"
    for h in range((a.at // HOUR + 1) * HOUR, b.at + 1, HOUR):
        if h not in funds:
            return "funding_missing" if h + FINAL_WAIT <= now else "waiting"
    for slip in RULE["slippage_bps"].values():
        for px, depth, out, out_depth, sign in ((a.ask, a.ask_usd, b.bid, b.bid_usd, 1),
                                                (a.bid, a.bid_usd, b.ask, b.ask_usd, -1)):
            size = RULE["notional_cap_usd"] / (px * (1 + sign * slip / 1e4) * (1 + RULE["fee_bps"] / 1e4))
            if min(depth / px, out_depth / out) < size:
                return "depth_missing"
    return "complete"


def observe(quotes, funding, start, end, now):
    right = min(end, now - 2 * SLOT)  # Allow the last slot to reach the ledger.
    if right <= start:
        raise ValueError("no due slots")
    with closing(readonly(quotes)) as db:
        db.execute("BEGIN")
        frames = db.execute(f"""SELECT {FIELDS} FROM frames WHERE coin='BTC' AND state='ready'
            AND at>=? AND at<? AND at % ? IN (0,?) ORDER BY at""", (start - WARMUP, right, MINUTE, SLOT))
        books = {q.at: q for frame in frames if (q := usable(frame)) and q.fresh()}
        latest = db.execute("""SELECT max(at) FROM frames WHERE coin='BTC' AND state='ready'
            AND at>=? AND at<?""", (start, min(now, end))).fetchone()[0]
    with funding_view(funding) as view:
        funds = funding_values(view, start, min(now, end + FINAL_WAIT))
    due = range(start + HOUR, min(end, now - FINAL_WAIT + 1), HOUR)
    events, _ = candidates((q for q in books.values() if q.at % MINUTE == 0), start, end)
    quality = Counter(pair_quality(e, books, funds, now) for e in events if e.exit < right)
    due_pairs = sum(quality.values()) - quality["waiting"]
    status = {"at": now, "end": end, "latest": latest, "funding_due": len(due),
              "funding": sum(h in funds for h in due), "pairs_due": due_pairs, "pairs": quality["complete"],
              "waiting": quality["waiting"], "depth_missing": quality["depth_missing"],
              "quotes_missing": quality["quotes_missing"], "funding_missing": quality["funding_missing"]}
    for label, offset in (("minute", 0), ("execution", SLOT)):
        grid = range(start + offset, right, MINUTE)
        status[label + "_due"] = len(grid)
        status[label] = sum(t in books for t in grid)
        last = next((t for t in reversed(grid) if t in books), None)
        status[label + "_lag"] = right - (last if last is not None else start)
    return status


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("observe", "archive"))
    args = parser.parse_args()
    now = time_ns() // 1_000_000
    start, end = window(STUDY, now)
    if args.action == "archive":
        from scripts.btc_study_archive import checkpoint
        checkpoint(STATE, QUOTES, STUDY, start, end, now)
        return
    receipt = load_object(STATE / "verified.json", max_bytes=4096)
    if receipt.get("registration") != REGISTRATION:
        receipt = {}
    if receipt:
        label = "final" if receipt["final"] else str(receipt["at"] // DAY)
        bundle = STATE / f"btc-{label}.zip"
        if (not bundle.is_file() or bundle.stat().st_size != receipt["size"]
                or not bundle.with_suffix(".sha256").is_file()
                or bundle.with_suffix(".sha256").read_text().strip() != receipt["sha256"]):
            receipt = {}
    if receipt.get("final"):
        # Stop following the rolling input once the final verified snapshot exists.
        status = receipt["coverage"]
    else:
        status = observe(QUOTES, STUDY / "funding.sqlite3", start, end, now)
    publish(STATE / "coverage.json", {**status, "published": now, "archive_at": receipt.get("at"),
                                     "final": bool(receipt.get("final")), "registration": REGISTRATION}, mode=0o600)


if __name__ == "__main__":
    main()
