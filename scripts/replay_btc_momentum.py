"""Bounded historical BTC momentum-short selection and execution study. Never submit orders."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from datetime import datetime, UTC
from gzip import GzipFile
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from scripts.capital_challenger_sources import readonly
from scripts.replay_paper_execution_cost import START, END, historical_funding
from src.backtest.momentum_short_costs import (
    BUDGET, DAY, DELAY, DROP_BPS, FEE_BPS, Frame, HORIZON, HOUR, MAKER_FEE, MINUTE,
    SLIPPAGE_BPS, SLOT_MS, TTL, available_at, event, market_signal, summarize,
)
from src.learning.research_trials import canonical, read_pinned

PAPER_SHA = "54eb65f4158035556e92a3f6bc54c7672614d8dff100b57e88977caef607a892"
LEFT, RIGHT = int(START.timestamp() * 1000), int(END.timestamp() * 1000)
PROTOCOL = "historical-btc-momentum-costs-v1"
GRID = tuple(h + m * MINUTE for h in range(LEFT, RIGHT, HOUR) for m in (10, 35)
             if h + m * MINUTE - HORIZON - 2 * SLOT_MS >= LEFT
             and h + m * MINUTE + HORIZON + 2 * SLOT_MS < RIGHT)


def paper_rows(receipt):
    prior = read_pinned(receipt, PAPER_SHA)
    rows = [r for r in prior["events"] if (r["coin"], r["side"], r["strategy"]) == ("BTC", "short", "momentum_short")]
    stamps = [r["opened_ms"] for r in rows]
    if len(set(stamps)) != len(stamps) or not all(LEFT <= t < RIGHT - HORIZON - 2 * SLOT_MS for t in stamps):
        raise ValueError("invalid historical cohort")
    return rows


def slots(stamps):
    wanted = set()
    for t in stamps:
        # Preserve all paths, even those later rejected by the signal rule.
        wanted.update(range(available_at(t), (t + DELAY + TTL) // SLOT_MS * SLOT_MS + SLOT_MS, SLOT_MS))
        exit_slot = (t + HORIZON) // SLOT_MS * SLOT_MS
        wanted.update((exit_slot + SLOT_MS, exit_slot + 2 * SLOT_MS))
    wanted.update(available_at(t) - HORIZON for t in GRID)
    if min(wanted) < LEFT or max(wanted) >= RIGHT:
        raise ValueError("quote slot outside historical window")
    return wanted


def capture(receipt, quotes, funding, path):
    stamps = [r["opened_ms"] for r in paper_rows(receipt)]
    wanted = slots((*stamps, *GRID))
    rates = historical_funding(funding)["BTC"]
    with closing(readonly(quotes)) as db:
        db.execute("BEGIN")
        records = db.execute("""SELECT at,session,bid,ask,bid_usd,ask_usd,book_venue_ms,book_received_ms,buy,sell
            FROM frames WHERE coin='BTC' AND state='ready' AND at>=? AND at<? ORDER BY at""", (LEFT, RIGHT))
        frames = [tuple(row) for row in records if row[0] in wanted and None not in row]
    data = {"protocol": PROTOCOL, "receipt": PAPER_SHA, "funds": sorted(rates.items()), "frames": frames}
    with path.open("xb") as fp, GzipFile(filename="", mode="wb", fileobj=fp, mtime=0) as f:
        f.write(canonical(data).encode("ascii"))
    return sha256(path.read_bytes()).hexdigest()


def load(path, expected, stamps):
    if path.stat().st_size > 16_000_000 or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("incorrect tape size or digest")
    with GzipFile(path, mode="rb") as f:
        raw = f.read(16_000_001)
    if len(raw) > 16_000_000:
        raise ValueError("invalid tape length")
    data = json.loads(raw)
    if data["protocol"] != PROTOCOL or data["receipt"] != PAPER_SHA:
        raise ValueError("unexpected research tape")
    wanted = slots((*stamps, *GRID))
    frames = {}
    for row in data["frames"]:
        q = Frame(*row)
        if type(q.at) is not int or q.at not in wanted or q.at in frames:
            raise ValueError("unexpected or duplicate quote")
        frames[q.at] = q
    funds = dict(data["funds"])
    if len(funds) != len(data["funds"]) or any(type(h) is not int or h % HOUR or not LEFT <= h < RIGHT for h in funds):
        raise ValueError("out-of-window funding")
    return frames, funds


def check_control(prior, measured):
    # Do not accept silently changed baseline prices or a different set of unmeasured rows.
    for label in ("immediate", "wait_60s"):
        a, b = prior[label], measured[label]
        if a["state"] != b["state"] or (a["state"] == "priced" and (
                (a["entry_ms"], a["exit_ms"]) != (b["entry_ms"], b["exit_ms"])
                or any(not isclose(a[k]["net"], b[k]["net"], abs_tol=1e-10) for k in SLIPPAGE_BPS))):
            raise ValueError("paper baseline no longer reproduces the original replay")


def build(receipt, path, expected):
    prior = paper_rows(receipt)
    frames, funds = load(path, expected, [r["opened_ms"] for r in prior])
    paper = [event(frames.get, funds, r["opened_ms"]) for r in prior]
    for r, e in zip(prior, paper, strict=True):
        check_control(r, e)
    screen = [(t, market_signal(frames.get, t)) for t in GRID]
    market = [event(frames.get, funds, t) for t, signal in screen if signal]
    split = LEFT + 10 * DAY
    return {"protocol": PROTOCOL, "start": START.isoformat(), "exclusive_end": END.isoformat(),
            "tape_sha256": expected, "paper_sha256": PAPER_SHA, "paper_approved": False, "live_approved": False,
            "budget_usd": BUDGET, "maker_entry_bps": MAKER_FEE, "taker_fee_bps": FEE_BPS,
            "taker_slippage_per_leg_bps": SLIPPAGE_BPS, "market_drop_bps": DROP_BPS,
            "paper": summarize(paper), "market_proxy": summarize(market),
            "grid": dict(Counter("gap" if s is None else "decline" if s else "no_signal" for _, s in screen)),
            "market_split_utc": datetime.fromtimestamp(split / 1000, UTC).isoformat(),
            "early_proxy": summarize([e for e in market if e["at"] + HORIZON + 2 * SLOT_MS < split]),
            "late_proxy": summarize([e for e in market if e["at"] >= split]),
            "events": {"paper": paper, "market_proxy": market}}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("capture")
    record.add_argument("--quotes", required=True, type=Path)
    record.add_argument("--funding", required=True, type=Path)
    replay = commands.add_parser("run")
    replay.add_argument("--sha256", required=True)
    replay.add_argument("--out", required=True, type=Path)
    for cmd in (record, replay):
        cmd.add_argument("--receipt", required=True, type=Path)
        cmd.add_argument("--tape", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        print(capture(args.receipt, args.quotes, args.funding, args.tape))
    else:
        data = build(args.receipt, args.tape, args.sha256)
        raw = (canonical(data) + "\n").encode("ascii")
        with args.out.open("xb") as f:
            f.write(raw)
        print(canonical({"sha256": sha256(raw).hexdigest(), "paper": data["paper"]["matched"],
                         "market": data["market_proxy"]["matched"]}))


if __name__ == "__main__":
    main()
