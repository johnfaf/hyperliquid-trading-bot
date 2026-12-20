"""Read-only venue checks plus an explicitly armed, testnet-only IOC round trip."""
from argparse import ArgumentParser
from decimal import Decimal, ROUND_DOWN
from getpass import getpass
import json
from pathlib import Path
import re
import secrets
import sys
from time import sleep, time

import requests

from src.trading.hyperliquid_order_recovery import recover_submissions
from src.trading.live_trader_signing import HyperliquidSigner, _hl_format_price, _hl_normalize_decimal
from src.trading.order_journal import OrderJournal

INFO = {"mainnet": "https://api.hyperliquid.xyz/info", "testnet": "https://api.hyperliquid-testnet.xyz/info"}
COINS = ("BTC", "ETH", "SOL")
LIMIT = Decimal("15")


def now():
    return int(time() * 1000)


class SandboxSigner(HyperliquidSigner):
    # The SDK uses the same L1 domain on both networks; only the agent source changes.
    CHAIN_ID = 1337
    DOMAIN = {**HyperliquidSigner.DOMAIN, "chainId": 1337}
    SOURCE = "b"


def post(url, body):
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(url, json=body, timeout=(4, 6), allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"venue HTTP {response.status_code}")
        return response.json()


def number(v):
    x = Decimal(str(v))
    if not x.is_finite():
        raise ValueError("invalid venue amount")
    return x


def address(value):
    if not re.fullmatch(r"0x[0-9a-fA-F]{40}", value) or int(value, 16) == 0:
        raise ValueError("invalid account")
    return value.lower()


class Venue:
    def __init__(self, network, user):
        self.network = network
        self.user = address(user)
        universe = self.info("meta")["universe"]
        self.assets = {r["name"]: (i, r["szDecimals"]) for i, r in enumerate(universe)
                       if r["name"] in COINS and not r.get("isDelisted")}
        if set(self.assets) != set(COINS) or any(type(n) is not int or not 0 <= n <= 6
                                               for _, n in self.assets.values()):
            raise ValueError("unverified markets")

    def info(self, kind, **kwargs):
        return post(INFO[self.network], {"type": kind, **kwargs})

    def account(self, kind, **kwargs):
        return self.info(kind, user=self.user, **kwargs)

    def book(self, coin):
        data = self.info("l2Book", coin=coin)
        if data["coin"] != coin or not -1000 <= now() - data["time"] <= 5000:
            raise ValueError("stale or incorrect quote")
        bids, asks = data["levels"]
        bid, ask = number(bids[0]["px"]), number(asks[0]["px"])
        if not 0 < bid < ask or min(number(bids[0]["sz"]), number(asks[0]["sz"])) <= 0:
            raise ValueError("invalid top of book")
        return bid, ask

    def positions(self):
        raw = self.account("clearinghouseState")
        if not -1000 <= now() - raw["time"] <= 10000 or not isinstance(raw["assetPositions"], list):
            raise ValueError("unverified account state")
        amounts = {}
        for row in raw["assetPositions"]:
            p = row["position"]
            if p["coin"] in amounts:
                raise ValueError("duplicate position")
            amounts[p["coin"]] = number(p["szi"])
        return amounts, number(raw["withdrawable"])

    def agents(self):
        result = self.account("extraAgents")
        if not isinstance(result, list):
            raise ValueError("unverified API agents")
        return {address(a["address"]) for a in result if int(a.get("validUntil") or 0) > now() + 60000}

    def check(self):
        spreads = {}
        for coin in COINS:
            bid, ask = self.book(coin)
            spreads[coin] = round(float(20000 * (ask - bid) / (ask + bid)), 3)
        role = self.account("userRole")["role"]
        result = {"network": self.network, "role": role, "spread_bps": spreads, "orders_sent": 0,
                  "mainnet_trading_enabled": False}
        if role == "user":
            positions, available = self.positions()
            orders = self.account("openOrders")
            if not isinstance(orders, list):
                raise ValueError("unknown resting orders")
            result.update(positions=len(positions), open_orders=len(orders), named_agents=len(self.agents()),
                          enough_perp_balance_for_drill=available >= LIMIT * 2)
        return result


def reconcile(venue, journal):
    recover_submissions(journal, lambda cid: venue.account("orderStatus", oid=cid),
                        lambda: venue.account("userFills"))
    inventory, _ = venue.positions()
    return {"pending": len(journal.unresolved()), "orders": [r["status"] for r in journal.orders()],
            "flat": not inventory and venue.account("openOrders") == [] and not journal.inventory(),
            "matched": journal.inventory() == inventory}


def submit(venue, journal, signer, coin, close_size=None):
    if venue.network != "testnet" or type(signer) is not SandboxSigner:
        raise ValueError("sandbox only")
    index, decimals = venue.assets[coin]
    buy = close_size is None
    bid, ask = venue.book(coin)
    if buy and ask / bid > Decimal("1.002"):
        raise ValueError("entry spread exceeds 20 bp")
    px = _hl_format_price(ask * Decimal("1.001") if buy else bid * Decimal(".995"), decimals)
    step = Decimal(1).scaleb(-decimals)
    qty = (LIMIT / number(px)).quantize(step, rounding=ROUND_DOWN) if buy else close_size
    if qty <= 0 or qty % step or (buy and not 10 <= number(px) * qty <= LIMIT):
        raise ValueError("outside drill limits")
    cid = "0x" + secrets.token_hex(16)
    order = {"a": index, "b": buy, "p": px, "s": _hl_normalize_decimal(qty),
             "r": not buy, "t": {"limit": {"tif": "Ioc"}}, "c": cid}
    action = {"type": "order", "orders": [order], "grouping": "na"}
    if not journal.reserve(cid, action, entry=buy, exclusive_entry=True):
        raise RuntimeError("journal blocked submission")
    nonce = now()
    expiry = nonce + 10000
    sig = signer.sign_action(action, nonce, expires_after=expiry)
    try:
        # No fallback host, redirects or retry of a possibly accepted request.
        post("https://api.hyperliquid-testnet.xyz/exchange",
             {"action": action, "nonce": nonce, "signature": sig, "expiresAfter": expiry})
    except (requests.RequestException, ValueError, RuntimeError):
        journal.observe(cid, "unknown")
    for _ in range(5):
        state = reconcile(venue, journal)
        if journal.status(cid) in {"canceled", "filled", "rejected"} and state["matched"]:
            return state
        sleep(.5)
    raise RuntimeError("unresolved testnet exposure; inspect account before continuing")


def drill(venue, path, coin, signer):
    if venue.network != "testnet" or type(signer) is not SandboxSigner or signer.address.lower() == venue.user:
        raise ValueError("dedicated testnet agent required")
    if venue.account("userRole")["role"] != "user" or signer.address.lower() not in venue.agents():
        raise ValueError("agent not verified")
    positions, cash = venue.positions()
    if positions or cash < 2 * LIMIT or venue.account("openOrders") != []:
        raise ValueError("dedicated flat funded account required")
    # Atomic, exclusive creation also blocks re-entry after a crash or unknown result.
    with path.open("xb"):
        pass
    journal = OrderJournal(path, venue.user)
    state = submit(venue, journal, signer, coin)
    if state["flat"]:
        if state["orders"] == ["filled"]:
            raise RuntimeError("missing entry inventory")
        return {**state, "round_trip": False}
    held = journal.inventory()
    if set(held) != {coin} or held[coin] <= 0 or venue.account("openOrders") != []:
        raise RuntimeError("unexpected testnet inventory")
    final = submit(venue, journal, signer, coin, held[coin])
    if not final["flat"] or final["pending"]:
        raise RuntimeError("testnet position not flat; inspect manually")
    return {**final, "round_trip": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=tuple(INFO), default="testnet")
    parser.add_argument("--account", required=True)
    parser.add_argument("--coin", choices=COINS, default="BTC")
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--action", choices=("check", "reconcile", "testnet-round-trip"), default="check")
    args = parser.parse_args()
    if args.action != "check" and (args.network != "testnet" or not args.journal):
        parser.error("only testnet with a dedicated journal is allowed")
    venue = Venue(args.network, args.account)
    if args.action == "check":
        result = venue.check()
    elif args.action == "reconcile":
        if not args.journal.is_file():
            parser.error("journal required")
        journal = OrderJournal(args.journal, venue.user)
        if not journal.orders():
            parser.error("no orders for this account")
        result = reconcile(venue, journal)
    else:
        if not sys.stdin.isatty() or args.journal.exists():
            parser.error("interactive terminal and unused testnet journal required")
        if input("Type TESTNET to authorize one simulated round trip (max $15 entry): ") != "TESTNET":
            parser.error("not authorized")
        result = drill(venue, args.journal, args.coin, SandboxSigner(getpass("Testnet agent key: ")))
    print(json.dumps(result, sort_keys=True))
    return int(not result.get("round_trip", True) or result.get("pending", 0) or not result.get("flat", True))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: check failed. Inspect any testnet positions and journal; do not retry orders.")
