"""Read-only Hyperliquid fee and most recent order evidence. Never export account identifiers."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from decimal import Decimal
import json
import re

from scripts.fetch_hyperliquid_replay_market import post

SYMBOLS = ("BTC", "ETH", "SOL")


def amount(value):
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError("nonfinite amount")
    return value


def fee_stats(rows):
    if not rows:
        return {"fills": 0, "effective_bps": None, "builder_fills": 0, "builder_bps": None}
    notional = sum(amount(row["sz"]) * amount(row["px"]) for row in rows)
    fees = sum(amount(row["fee"]) for row in rows)
    # Hyperliquid's fee already includes builderFee.
    builder = [amount(row.get("builderFee") or 0) for row in rows]
    return {"fills": len(rows), "effective_bps": float(10000 * fees / notional),
            "builder_fills": sum(f > 0 for f in builder), "builder_bps": float(10000 * sum(builder) / notional)}


def verify_order(rows, response):
    """A recent fills page may not include the entire lifetime of an order."""
    if response.get("status") == "unknownOid":
        return "unavailable"
    if response.get("status") != "order":
        raise ValueError("unexpected order response")
    record = response["order"]
    order = record["order"]
    if any(any(order[k] != row[k] for k in ("oid", "coin", "side")) for row in rows):
        return "identity_mismatch"
    if record["status"] != "filled":
        return "not_confirmed_filled"
    return "matched" if sum(amount(r["sz"]) for r in rows) == amount(order["origSz"]) else "quantity_mismatch"


def check(user, send=post):
    if not re.fullmatch("0x[a-fA-F0-9]{40}", user) or not int(user, 16):
        raise ValueError("public account address required")
    fees = send({"type": "userFees", "user": user})
    raw = send({"type": "userFills", "user": user})
    if not isinstance(raw, list):
        raise ValueError("missing fill history")
    unique = {}
    for row in raw:
        if row["coin"] not in SYMBOLS:
            continue
        if (row["feeToken"] != "USDC" or type(row["crossed"]) is not bool or row["side"] not in ("A", "B")
                or min(amount(row["px"]), amount(row["sz"])) <= 0
                or type(row["tid"]) is not int or type(row["oid"]) is not int):
            raise ValueError("unverified fill")
        key = row["coin"], row["tid"], row["oid"], row["side"]
        if unique.setdefault(key, row) != row:
            raise ValueError("conflicting repeated fill")
    rows = list(unique.values())
    result = {"network": "mainnet", "orders_sent": 0, "recent_page_only": True,
              "taker_bps": float(10000 * amount(fees["userCrossRate"])),
              "maker_bps": float(10000 * amount(fees["userAddRate"])),
              "crossed": fee_stats([r for r in rows if r["crossed"]]),
              "resting": fee_stats([r for r in rows if not r["crossed"]]), "markets": {}}
    for s in SYMBOLS:
        subset = [r for r in rows if r["coin"] == s]
        info = result["markets"][s] = fee_stats(subset)
        if subset:
            latest = max(subset, key=lambda r: r["time"])
            info["last_day"] = datetime.fromtimestamp(latest["time"] / 1000, UTC).date().isoformat()
            status = send({"type": "orderStatus", "user": user, "oid": latest["oid"]})
            info["latest_order"] = verify_order([r for r in subset if r["oid"] == latest["oid"]], status)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True)
    print(json.dumps(check(parser.parse_args().account), sort_keys=True, allow_nan=False))
