"""Read-only capacity check shared by VPS monitoring and the guarded rollout."""
import argparse
import json
from pathlib import Path
from shutil import disk_usage

GIB = 1024**3
RUN_RESERVE = 2*GIB
SIDECARS = ("decisions", "orders", "risk", "funding", "signals", "crash_buyer", "polymarket_rewards", "index_dip_buyer",
            "coin_dip_buyer", "joint_account")


def sources(primary, stock):
    found = {"bot":primary}
    for key in SIDECARS:
        path = primary.with_suffix(f".{key}.sqlite3")
        if path.exists():
            found[key] = path
    if stock is not None and stock.exists():
        found["stock"] = stock
    return found


def copy_bytes(ledger):
    """What scripts/save_paper_copies.py makes of it: without the room of deleted rows, when that is most of the file."""
    size = ledger.stat().st_size
    with ledger.open("rb") as file:
        head = file.read(40)
    if not head.startswith(b"SQLite format 3\0"):
        return size
    page, empty = int.from_bytes(head[16:18], "big"), int.from_bytes(head[36:40], "big")
    live = size - empty*(65536 if page == 1 else page)
    return live if live < size/2 else size


def measure(primary, stock, rollback_dir, copies=2):
    ledgers = sources(primary, stock)
    logical = ledgers["bot"].stat().st_size
    source_bytes = saved = 0
    for path in ledgers.values():
        source_bytes += path.stat().st_size
        saved += copy_bytes(path)
        wal = path.with_name(path.name+"-wal")
        try:
            recent = wal.stat().st_size
        except FileNotFoundError:
            continue
        source_bytes += recent
        saved += recent
    active, rollback = disk_usage(primary.parent), disk_usage(rollback_dir)
    required = saved + (copies-1)*source_bytes + RUN_RESERVE
    return {"paper_db_bytes":logical, "source_bytes":source_bytes, "copy_bytes":saved, "active_free":active.free,
            "active_total":active.total, "rollback_free":rollback.free, "required":required,
            "shortfall":max(0,required-rollback.free,RUN_RESERVE-active.free)}


def track(sample, history, now):
    instant = int(now.timestamp())
    series = {}
    for row in history if isinstance(history,list) else []:
        if not isinstance(row,list) or len(row) != 2 or any(type(x) is not int for x in row):
            continue
        at, size = row
        if instant-48*3600 <= at <= instant and size > 0:
            series[at//3600] = row
    prior = [series[h] for h in sorted(series) if 4*3600 <= instant-series[h][0] <= 25*3600]
    growth = None
    if prior:
        at, size = prior[0]
        growth = (sample["paper_db_bytes"]-size)*86400/(instant-at)
    headroom = sample["active_free"]-RUN_RESERVE
    remaining = max(0,headroom)/growth if growth is not None and growth > 0 else None
    ratio = sample["active_free"]/sample["active_total"]
    severity = ("critical" if sample["active_free"] <= 4*GIB or ratio <= .05 else
                "low" if ratio <= .12 or (remaining is not None and remaining <= 3) else "normal")
    series.setdefault(instant//3600,[instant,sample["paper_db_bytes"]])
    return {**sample, "severity":severity, "observed_at":now.isoformat(),
            "growth_bytes_per_day":round(growth) if growth is not None else None,
            "days_to_reserve":round(remaining,2) if remaining is not None else None}, [series[h] for h in sorted(series)][-49:]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-db",type=Path,required=True)
    p.add_argument("--stock-db",type=Path)
    p.add_argument("--rollbacks",type=Path,required=True)
    p.add_argument("--copies",type=int,choices=(1,2),default=2,help="How many the update makes: one stays, one may go elsewhere")
    p.add_argument("--require-rollout-space",action="store_true")
    args=p.parse_args()
    sample=measure(args.paper_db,args.stock_db,args.rollbacks,args.copies)
    print(json.dumps(sample))
    if args.require_rollout_space and sample["shortfall"]:
        p.exit(1,f"Guarded rollout blocked: not enough space for {args.copies} copies and operating reserve.\n")


if __name__ == "__main__":
    main()
