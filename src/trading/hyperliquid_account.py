"""One account on Hyperliquid: prices, orders, and what became of them.

The test network (testnet.py) and real money (real_money.py) share this.  On its own it can trade nothing:
those two say where orders go, how they are signed and which keys are accepted.
"""
from __future__ import annotations

import json
import re
import time
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import requests

from src.trading.live_trader_signing import HyperliquidSigner, _hl_format_price, _hl_format_size

VALID_MS = 10_000   # The exchange refuses an order that arrives later than this


class Refused(Exception):
    """The exchange answered, and did not take the order."""


class Lost(Exception):
    """No clear answer: the order may or may not have gone through."""


def post(url: str, body: dict) -> Any:
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(url, json=body, timeout=(4, 6), allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"venue HTTP {response.status_code}")
        return response.json()


def address(value: str) -> str:
    if not re.fullmatch(r"0x[0-9a-fA-F]{40}", value) or int(value, 16) == 0:
        raise ValueError("an account address is 0x followed by 40 letters and digits")
    return value.lower()


def load_key(path: Path) -> Tuple[str, str]:
    """(account address, API wallet key) from the file the setup command wrote."""
    if Path(path).stat().st_mode & 0o077:
        raise PermissionError(f"{path} can be read by other users; run: chmod 600 {path}")
    data = json.loads(Path(path).read_text())
    return data["account"], data["key"]


def total(fills: List[dict]) -> Tuple[float, float, float]:
    """(quantity, average price, fees) of some fills."""
    quantity = sum(Decimal(f["sz"]) for f in fills)
    paid = sum(Decimal(f["sz"]) * Decimal(f["px"]) for f in fills)
    return float(quantity), float(paid / quantity) if quantity else 0.0, float(sum(Decimal(f["fee"]) for f in fills))


class HyperliquidAccount:
    """Its market data has the shape of src.data.hyperliquid_client."""
    name = money = url = ""             # As in "the test network", "play money", "https://..."
    signs: Type[HyperliquidSigner]      # What makes a signature worth something there

    def __init__(self, account: str, key: str):
        self.account = address(account)
        if not re.fullmatch(r"(0x)?[0-9a-fA-F]{64}", key):
            raise ValueError("a private key is 0x followed by 64 letters and digits")
        self.signer = self.signs(key)
        self._markets: Tuple[float, Dict[str, Tuple[int, int]]] = (0.0, {})
        self._nonce = 0

    def info(self, kind: str, url: str = "", **query) -> Any:
        url = url or f"{self.url}/info"
        try:
            return post(url, {"type": kind, **query})
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            raise Lost(f"no answer to {kind} from {url}: {exc}") from exc

    def clock(self) -> int:
        """The time of the exchange's latest block.  Orders go by it, so that a wrong clock on this computer does no harm."""
        return int(self.info("clearinghouseState", user=self.account)["time"])

    def check_key(self) -> None:
        """Accept only the key of an API wallet of this account, which can trade but not move money."""
        agent = self.signer.address.lower()
        role = self.info("userRole", user=agent)
        if agent == self.account:
            raise ValueError("the address is that of the API wallet. It takes the address of your account here" if role.get("role") == "agent" else
                             "this is the key of the account itself, which can move its money. Create an API wallet instead")
        if role.get("role") != "agent" or address(role["data"]["user"]) != self.account:
            raise ValueError(f"{self.name} does not know {agent} as an API wallet of {self.account}")

    def locked(self) -> str:
        """Why this account must not buy, or ""."""
        return ""

    def trouble(self, needs: float) -> str:
        """What keeps an account that needs this much money from buying, or will before long, or ""."""
        return self.locked() or ("its account has too little money for a crash" if self.dollars() < needs else "")

    def dollars(self) -> float:
        """The money in the account that can back trades.  Where it shows depends on the account's mode."""
        if self.info("userAbstraction", user=self.account) in ("unifiedAccount", "portfolioMargin"):
            balances = self.info("spotClearinghouseState", user=self.account)["balances"]
            return sum(float(b["total"]) for b in balances if b["coin"] == "USDC")
        return float(self.info("clearinghouseState", user=self.account)["marginSummary"]["accountValue"])

    # ── Market data ───────────────────────────────────────────────

    def get_all_mids(self) -> Dict[str, float]:
        return {coin: float(price) for coin, price in self.info("allMids").items()}

    def get_asset_contexts(self) -> Dict[str, Dict[str, Any]]:
        meta, contexts = self.info("metaAndAssetCtxs")
        return {market["name"]: {"funding": c["funding"], "oracle_price": float(c["oraclePx"]), "day_volume": float(c["dayNtlVlm"])}
                for market, c in zip(meta["universe"], contexts)}

    def get_l2_book(self, coin: str) -> Dict[str, Any]:
        return self.info("l2Book", coin=coin)

    def markets(self) -> Dict[str, Tuple[int, int]]:
        """Tradable coins as (number on the exchange, decimals of a size).  The numbers differ from the real exchange's."""
        if time.monotonic() - self._markets[0] > 3_600 or not self._markets[1]:
            universe = self.info("meta")["universe"]
            self._markets = time.monotonic(), {
                m["name"]: (i, int(m["szDecimals"])) for i, m in enumerate(universe)
                if not m.get("isDelisted") and not m.get("onlyIsolated")}   # Isolated margin could be liquidated in a crash
        return self._markets[1]

    def lots(self, coin: str, quantity: float) -> float:
        """The quantity rounded down to what the exchange can trade."""
        step = Decimal(1).scaleb(-self.markets()[coin][1])
        return float(Decimal(repr(quantity)).quantize(step, rounding=ROUND_DOWN))

    # ── Orders ────────────────────────────────────────────────────

    def place(self, order_id: str, coin: str, buy: bool, quantity: float, limit: float, sent_ms: int) -> Tuple[int, float]:
        """Trade at once at ``limit`` or better.  Returns (exchange's number, quantity filled as it reports it).

        ``sent_ms`` is the exchange's time.  Raises ``Refused`` when nothing was traded and ``Lost`` when that
        is not known.  A sell can only reduce a position.  Never sent twice: a repeat could trade twice.
        """
        if coin not in self.markets():
            raise Refused("no longer traded there")
        index, decimals = self.markets()[coin]
        action = {"type": "order", "orders": [{
            "a": index, "b": buy, "p": _hl_format_price(limit, decimals), "s": _hl_format_size(quantity, decimals),
            "r": not buy, "t": {"limit": {"tif": "Ioc"}}, "c": order_id}], "grouping": "na"}
        self._nonce = max(sent_ms, self._nonce + 1)
        signature = self.signer.sign_action(action, self._nonce, expires_after=sent_ms + VALID_MS)
        try:
            reply = post(f"{self.url}/exchange", {"action": action, "nonce": self._nonce, "signature": signature,
                                             "expiresAfter": sent_ms + VALID_MS})
            if reply["status"] == "err":
                reason = str(reply["response"])[:200]
                # "Duplicate nonce" would mean that an earlier copy of this very request did arrive.
                raise (Lost if "nonce" in reason.lower() else Refused)(reason)
            result, = reply["response"]["data"]["statuses"]
            if "error" in result:
                raise Refused(result["error"])
            filled = result["filled"]
            return int(filled["oid"]), float(filled["totalSz"])
        except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise Lost(f"{type(exc).__name__}: {exc}") from exc

    def find(self, order_id: str) -> Optional[Tuple[int, str, float]]:
        """(exchange's number, its status, quantity filled as it reports it), or None if the exchange has never seen it."""
        answer = self.info("orderStatus", user=self.account, oid=order_id)
        if answer.get("status") == "unknownOid":
            return None
        try:
            order = answer["order"]["order"]
            return int(order["oid"]), answer["order"]["status"], float(Decimal(order["origSz"]) - Decimal(order["sz"]))
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise Lost(f"unexpected order status: {exc}") from exc

    def fills(self, since_ms: int) -> List[dict]:
        """Everything the account traded since then, each fill once."""
        rows = self.info("userFillsByTime", user=self.account, startTime=since_ms)
        return list({row["tid"]: row for row in rows}.values())

    def positions(self) -> Dict[str, float]:
        rows = self.info("clearinghouseState", user=self.account)["assetPositions"]
        return {row["position"]["coin"]: float(row["position"]["szi"]) for row in rows if float(row["position"]["szi"])}
