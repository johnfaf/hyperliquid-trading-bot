"""Build a private TradingView trade map from an offline study and read-only paper ledger."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3

TEMPLATE = Path(__file__).resolve().parents[1] / "tradingview/HLTradeMap.pine"
PIN = "c87f1ba4048da51b0ab80e66e1bc4a6d5683d45724363b12a225cf7d21533329"
STEP = 300_000
PAPER = "Paper log"
REPLAY = "Dynamic ETH replay"


def millis(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("timestamp must carry UTC offset")
    return int(stamp.timestamp()) * 1000 + stamp.microsecond // 1000


def token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_.: -]{1,60}", value):
        raise ValueError("unsafe or invalid label")
    return value


def decimal(value, *, price=False):
    if type(value) not in (float, int) or not isfinite(value) or (price and value <= 0):
        raise ValueError("invalid price or P&L")
    text = f"{value:.12f}".rstrip("0").rstrip(".")
    if price and float(text) <= 0:
        raise ValueError("price below display precision")
    return text


def paper_rows(path):
    # Never export wallets, strategy metadata, credentials, or rows marked as live mirrors.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT coin, side, opened_at, closed_at, entry_price, exit_price, pnl, status,
              json_extract(metadata,'$.strategy_type') AS strategy,
              json_extract(metadata,'$.close_reason') AS reason,
              json_extract(metadata,'$.is_copy_trade') AS copied
            FROM paper_trades
            WHERE status IN ('closed','open') AND COALESCE(json_extract(metadata,'$.live_mirror'),0)=0
            ORDER BY opened_at, id
        """)
        return [dict(row) for row in rows]


def paper_trades(rows):
    for row in rows:
        if row["side"] not in ("long", "short") or row["status"] not in ("open", "closed"):
            raise ValueError("unknown paper trade")
        closed = row["status"] == "closed"
        if closed != bool(row["closed_at"]) or closed != (row["exit_price"] is not None):
            raise ValueError("inconsistent paper exit")
        yield (row["coin"], millis(row["opened_at"]), row["side"].upper(), row["entry_price"],
               token(row["strategy"] or ("copy trade" if row["copied"] else "paper")),
               millis(row["closed_at"]) if closed else None, row["exit_price"], row["pnl"],
               token(row["reason"] or "unspecified") if closed else None)


def study_trades(folder):
    def checked(name, digest):
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("backtest evidence changed")
        return json.loads(raw)
    manifest = checked("evidence.json", PIN)
    summary = checked("joined.json", manifest["hashes"]["joined"])["results"]["eth"]["billed"]
    if summary["trades"] != len(summary["fills"]):
        raise ValueError("incomplete fills")
    for trade in summary["fills"]:
        action = "LONG" if trade["side"] == 1 else "SHORT"
        entry = f"Weight {trade['weight'] * 100:.2f}%"
        reason = token(trade["reason"])
        if reason == "basis":
            action = "HEDGE"
            entry += " short perp + long spot at " + decimal(trade["spot_entry"], price=True)
            reason = "basis: perp + spot exit at " + decimal(trade["spot_exit"], price=True)
        yield (trade["symbol"], millis(trade["signal"]) + STEP, action, trade["entry"], entry,
               millis(trade["exit_time"]), trade["exit"], trade["net"], reason)


def records(trades):
    by_asset = defaultdict(list)
    for trade in trades:
        coin = trade[0]
        if not re.fullmatch("[A-Z0-9]{1,20}", coin):
            raise ValueError("invalid instrument")
        by_asset[coin].append(trade)
    result = {}
    for coin, group in sorted(by_asset.items()):
        if len(group) > 250:
            raise ValueError(f"{coin} exceeds the 250 trade drawing budget; split the export")
        events = []
        for i, (_, start, action, entry, note, end, exit_px, net, reason) in enumerate(
                sorted(group, key=lambda x: x[1]), 1):
            if action not in ("LONG", "SHORT", "HEDGE") or start <= 0:
                raise ValueError("invalid order")
            price = decimal(entry, price=True)
            events.append((start, action, price, i, note))
            if end is not None:
                if end <= start:
                    raise ValueError("exit must follow entry")
                events.append((end, "EXIT", decimal(exit_px, price=True), i, reason,
                               decimal(net), price, action))
        packed = ";".join("|".join(map(str, row)) for row in sorted(events, key=lambda x: x[0]))
        if not re.fullmatch(r"[A-Za-z0-9 .:;|%+_-]+", packed):
            raise ValueError("invalid event content")
        result[coin] = packed
    return result


def render(paper, replay, as_of):
    date = datetime.strptime(as_of, "%Y-%m-%d").date().isoformat()
    template = TEMPLATE.read_text(encoding="utf-8")
    lines = []
    for name, source in ((PAPER, paper), (REPLAY, replay)):
        for symbol, text in records(source).items():
            lines.append(f'    if source == "{name}" and coin == "{symbol}"')
            for start in range(0, len(text), 720):
                lines.append(f'        packed += "{text[start:start+720]}"')
    if not lines:
        raise ValueError("no history")
    default = PAPER if paper else REPLAY
    return (template.replace('input.string("Signals", "Source"', f'input.string("{default}", "Source"')
            .replace('string snapshot = "No embedded history"', f'string snapshot = "{date}"')
            .replace("    // BEGIN PRIVATE EVENTS", "\n".join(lines))
            .replace("//@version=6", "//@version=6\n// Private snapshot. Do not publish or commit."))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paper-json", action="store_true", help="Print only whitelisted paper fields")
    parser.add_argument("--as-of", default=datetime.now(timezone.utc).date().isoformat())
    args = parser.parse_args()
    if args.paper_json:
        if not args.paper_db or args.output or args.study:
            parser.error("--paper-json requires only --paper-db")
        print(json.dumps(paper_rows(args.paper_db), allow_nan=False, separators=(",", ":")))
    else:
        if not args.output or not (args.paper_db or args.study):
            parser.error("provide --output plus --paper-db and/or --study")
        paper = list(paper_trades(paper_rows(args.paper_db))) if args.paper_db else []
        replay = list(study_trades(args.study)) if args.study else []
        source = render(paper, replay, args.as_of)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(source)
        print(f"Paper: {len(paper)}, backtest: {len(replay)}")
