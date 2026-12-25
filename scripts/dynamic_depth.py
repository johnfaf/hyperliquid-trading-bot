"""Export compact hourly public-flow and L2 observations from an existing read-only archive."""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import sqlite3

STEP = 300000
HOUR = 12 * STEP
SLOT = 5000


def sample(db, c, t):
    rows = db.execute("SELECT at,session,state,bid,ask,bid_usd,ask_usd,bid_depth,ask_depth,buy,sell "
                      "FROM frames WHERE coin=? AND at BETWEEN ? AND ? ORDER BY at",
                      (c, t, t+STEP)).fetchall()
    if ([r[0] for r in rows] != list(range(t, t+STEP+1, SLOT))
            or any(r[1] != rows[0][1] or r[2] != "ready" for r in rows)):
        return None
    return rows


def extract(path, start, end):
    events = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("PRAGMA query_only=ON")
        for c in ("BTC", "ETH"):
            for t in range(start, end, HOUR):
                past, future = sample(db, c, t-STEP), sample(db, c, t+STEP)
                flow = [sum(r[k] for r in past[1:]) for k in (9, 10)] if past else None
                level = None
                if future:
                    _, _, _, bid, ask, bq, aq, bd, ad, _, _ = future[0]
                    level = dict(status="observed", start=t+STEP,
                                 bid=dict(limit=bid, ahead_usd=bq, depth_usd=bd,
                                          crossed=any(r[4] < bid and r[10] > 0 for r in future[1:])),
                                 ask=dict(limit=ask, ahead_usd=aq, depth_usd=ad,
                                          crossed=any(r[3] > ask and r[9] > 0 for r in future[1:])))
                events.append([c, t, flow, level])
    return events


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    print(json.dumps(extract(args.db, args.start, args.end), separators=(",", ":"), allow_nan=False))
