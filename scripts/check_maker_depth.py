"""Read-only comparison of five-second aggregated market frames and candle fill proxies."""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import sqlite3

STEP = 300000
HOUR = 12 * STEP
SLOT = 5000


def extract(path, start, end):
    """Return only boundary prices and crossing statistics; do not copy the database."""
    samples = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("PRAGMA query_only=ON")
        for c in ("BTC", "ETH"):
            for t in range(start+STEP, end-STEP+1, HOUR):
                rows = db.execute("SELECT at,session,state,bid,ask,buy,sell FROM frames "
                                  "WHERE coin=? AND at BETWEEN ? AND ? ORDER BY at", (c, t, t+STEP)).fetchall()
                if ([r[0] for r in rows] != list(range(t, t+STEP+1, SLOT)) or
                        any(r[1] != rows[0][1] or r[2] != "ready" for r in rows)):
                    continue
                _, _, _, bid, ask, _, _ = rows[0]
                # Slot flow has no print prices. Never call this an actual fill.
                samples.append([c, t, bid, ask, min(r[4] for r in rows[1:]), max(r[3] for r in rows[1:]),
                                any(r[4] < bid and r[6] > 0 for r in rows[1:]),
                                any(r[3] > ask and r[5] > 0 for r in rows[1:])])
    return samples


def compare(samples, prices, start, end):
    from scripts.replay_pilot_execution import passive
    from src.backtest.exit_protection import COSTS

    seen = set()
    result = []
    for c, t, bid, ask, min_ask, max_bid, sell_seen, buy_seen in samples:
        if (c not in ("BTC", "ETH") or (c, t) in seen or not start+STEP <= t <= end-STEP
                or (t - start) % HOUR != STEP or not 0 < bid < ask):
            raise ValueError("invalid frame window")
        seen.add((c, t))
        for side in (1, -1):
            limit, status = passive(prices[c], t, side, COSTS[c][0], 1)
            crossing = min_ask < limit if side == 1 else max_bid > limit
            result.append(dict(coin=c, at=t, side=side, candle=status, limit=limit, bid=bid, ask=ask,
                               crossed_limit=crossing, top_cross_with_flow=sell_seen if side == 1 else buy_seen))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    print(json.dumps(extract(args.db, args.start, args.end), separators=(",", ":"), allow_nan=False))
