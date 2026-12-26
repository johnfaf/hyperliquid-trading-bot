"""Hyperliquid's test network: the same exchange, with play money.

Nothing here can trade real money.  Requests that place orders go to the test network's
address only, and are signed for the test network: the real exchange would read such a
signature as coming from an unknown wallet.
"""
from __future__ import annotations

from src.trading.hyperliquid_account import HyperliquidAccount
from src.trading.live_trader_signing import HyperliquidSigner

REAL_INFO = "https://api.hyperliquid.xyz/info"   # Asked only whether it knows a key


class SandboxSigner(HyperliquidSigner):
    # The SDK uses the same L1 domain on both networks; only the agent source changes.
    CHAIN_ID = 1337
    DOMAIN = {**HyperliquidSigner.DOMAIN, "chainId": 1337}
    SOURCE = "b"


class Testnet(HyperliquidAccount):
    __test__ = False   # Not a pytest class
    name, money = "the test network", "play money"
    url = "https://api.hyperliquid-testnet.xyz"
    signs = SandboxSigner

    def check_key(self) -> None:
        """The real exchange must never have seen the key either."""
        super().check_key()
        if self.info("userRole", REAL_INFO, user=self.signer.address.lower()).get("role") != "missing":
            raise ValueError("the real exchange knows this key too. Create an API wallet only for the test network")
