"""Spell a coin the way Hyperliquid does.

Some perpetuals are priced per thousand and start with a small ``k`` (``kPEPE``).  Upper-casing the name, as most of
the signal code did, asks the exchange for a ``KPEPE`` that does not exist: no price, no candles, no funding rate, and
so no trade.  Coins of a builder's own market keep that market's small prefix (``xyz:TSLA``).
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping

PER_THOUSAND = ("kPEPE", "kSHIB", "kBONK", "kLUNC", "kFLOKI", "kDOGS", "kNEIRO")
_BY_CAPITALS = {name.upper(): name for name in PER_THOUSAND}


def exchange_coin(name: object) -> str:
    """``btc`` -> ``BTC``, ``KPEPE`` and ``kPEPE`` -> ``kPEPE``, ``XYZ:tsla`` -> ``xyz:TSLA``."""
    text = str(name or "").strip()
    if ":" in text:
        market, _, coin = text.partition(":")
        return f"{market.lower()}:{coin.upper()}"
    upper = text.upper()
    if upper in _BY_CAPITALS:
        return _BY_CAPITALS[upper]
    if text[:1] == "k" and text[1:] and text[1:] == upper[1:]:  # one that is not in the list yet, spelled correctly
        return text
    return upper


def exchange_coins(names: object) -> List[str]:
    """Coin names from a list or a single name, spelled for the exchange, without the empty ones."""
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, Iterable):
        return []
    return [coin for coin in map(exchange_coin, names) if coin]


def strategy_coins(parameters: Mapping[str, Any]) -> List[str]:
    """The coins a strategy trades; older rows keep them under another key."""
    return exchange_coins(parameters.get("coins") or parameters.get("coins_traded") or parameters.get("coin"))
