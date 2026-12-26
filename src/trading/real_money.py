"""A real account on Hyperliquid for the crash buyer.  Its buying is locked until crash_lock.py says otherwise.

The lock is looked at before every single buy, inside the only function that sends orders, so nothing gets
around it.  Selling is never locked.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from src.backtest.simulator import DAY_MS
from src.signals.crash_dips import NOT_CRYPTO
from src.trading.crash_lock import missing
from src.trading.hyperliquid_account import HyperliquidAccount, Refused
from src.trading.live_trader_signing import HyperliquidSigner

NOTICE_MS = 7 * DAY_MS   # Tell this long before the key ends
SELL_MS = 2 * DAY_MS     # Do not buy when the key ends sooner than this: it sells a day later, and may need some tries


class RealSigner(HyperliquidSigner):
    CHAIN_ID = 1337
    DOMAIN = {**HyperliquidSigner.DOMAIN, "chainId": 1337}
    SOURCE = "a"


class RealMoney(HyperliquidAccount):
    name, money = "Hyperliquid", "real money"
    url = "https://api.hyperliquid.xyz"
    signs = RealSigner

    def __init__(self, account: str, key: str, paper: Path, test: Path, alarm: Optional[Path] = None):
        """``alarm`` is the file that shows that the email alarm is set up; only the first small trade does without."""
        super().__init__(account, key)
        self.paper, self.test, self.alarm = paper, test, alarm
        self.ends_ms: Optional[int] = None   # When the key stops working, if the exchange says so

    def locked(self) -> str:
        return "; ".join(missing(self.paper, self.test, self.alarm))

    def place(self, order_id: str, coin: str, buy: bool, quantity: float, limit: float, sent_ms: int) -> Tuple[int, float]:
        if buy and (why := self.locked()):
            raise Refused(f"locked: {why}")
        if buy and self.ends_ms and self.ends_ms < sent_ms + SELL_MS:
            raise Refused("the key ends too soon to be sure of selling again")
        return super().place(order_id, coin, buy, quantity, limit, sent_ms)

    def check_key(self) -> None:
        super().check_key()
        agent = self.signer.address.lower()
        self.ends_ms = next((int(a["validUntil"]) for a in self.info("extraAgents", user=self.account)
                             if a["address"].lower() == agent), None)

    def isolated(self, count: int = 30) -> List[str]:
        """Which of the most traded coins this account trades with isolated margin.  A crash could liquidate those."""
        coins = {coin: c["day_volume"] for coin, c in self.get_asset_contexts().items() if coin in self.markets()}
        busiest = sorted(set(coins) - NOT_CRYPTO, key=lambda coin: -coins[coin])[:count]
        return [coin for coin in busiest
                if self.info("activeAssetData", user=self.account, coin=coin)["leverage"]["type"] != "cross"]

    def trouble(self, needs: float) -> str:
        if why := self.locked():
            return f"buying is locked: {why}"
        if self.ends_ms and self.ends_ms < self.clock() + NOTICE_MS:
            return "the key of its API wallet ends within a week"
        return super().trouble(needs)
