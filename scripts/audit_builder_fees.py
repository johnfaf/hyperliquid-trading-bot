"""Read-only mainnet audit. Never treat a counterparty's order as our own."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
from time import sleep

import requests

from scripts.check_mainnet_receipts import SYMBOLS, amount
from scripts.fetch_hyperliquid_replay_market import post


def lookup(tx_hash):
    if not re.fullmatch("0x[0-9a-fA-F]{64}", tx_hash):
        raise ValueError("bad fill hash")
    for delay in (.35, 2, 5):
        sleep(delay)
        response = requests.post("https://rpc.hyperliquid.xyz/explorer",
                                 json={"type": "txDetails", "hash": tx_hash},
                                 timeout=10, allow_redirects=False)
        if response.status_code == 200:
            return (response.json() or {}).get("tx")
        if response.status_code not in (429, 502, 503, 504):
            break
    return None


def audit(user, send=post, fetch=lookup):
    if not re.fullmatch("0x[0-9a-fA-F]{40}", user) or not int(user, 16):
        raise ValueError("invalid account")
    page = send({"type": "userFills", "user": user})
    if not isinstance(page, list):
        raise ValueError("unknown receipts")
    fills = {}
    for row in page:
        if row["coin"] not in SYMBOLS:
            continue
        key = row["coin"], row["tid"], row["oid"], row["side"]
        if (row["feeToken"] != "USDC" or type(row["crossed"]) is not bool
                or min(amount(row["px"]), amount(row["sz"])) <= 0 or fills.setdefault(key, row) != row):
            raise ValueError("invalid fill")
    charged = [r for r in fills.values() if amount(r.get("builderFee") or 0) > 0]
    matched, txs, builders, unresolved = set(), {}, defaultdict(Counter), Counter()
    total = Decimal(0)
    for r in charged:
        h = r["hash"]
        if h not in txs:
            txs[h] = fetch(h)
        tx = txs[h]
        fee = amount(r["builderFee"])
        total += fee
        if not tx or tx.get("hash") != h or tx.get("error"):
            unresolved["missing_or_invalid"] += 1
            continue
        if str(tx.get("user")).lower() != user.lower():
            unresolved["other_account"] += 1
            continue
        action = tx["action"]
        builder = action.get("builder") or {}
        addr = str(builder.get("b")).lower()
        units = builder.get("f")
        if (action.get("type") != "order" or not re.fullmatch("0x[0-9a-f]{40}", addr)
                or type(units) is not int or not 0 < units <= 100
                or abs(fee - amount(r["px"]) * amount(r["sz"]) * units / 100000) > Decimal(".000002")):
            unresolved["unconfirmed_fee"] += 1
            continue
        matched.add(h)
        summary = builders[addr]
        summary["fills"] += 1
        summary["amount"] += fee
        summary[f"fills_at_{units}_tenths_bp"] += 1
    for addr, summary in builders.items():
        summary["amount"] = str(summary["amount"])
        summary["current_max_tenths_bp"] = send({"type": "maxBuilderFee", "user": user, "builder": addr})
    return {"scope": "returned BTC/ETH/SOL fill page", "fills": len(fills), "charged": len(charged),
            "fee_usdc": str(sum(amount(r["fee"]) for r in fills.values())),
            "builder_usdc_included": str(total), "transaction_hashes": len(txs), "matched_hashes": len(matched),
            "verified_builders": dict(builders), "unresolved_fills": dict(unresolved), "orders_sent": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.account), sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="ascii") as output:
            output.write(result + "\n")
    print(result)
