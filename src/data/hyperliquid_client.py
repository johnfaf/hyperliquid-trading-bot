"""
Hyperliquid API client for fetching leaderboard, trader positions, market data, and PnL.
Uses only the public Info endpoint - no API key required for read-only operations.

V3: All requests route through the centralized APIManager (token bucket +
    TTL cache + WebSocket feed).  The public function signatures are unchanged
    so every module that imports this file keeps working.
"""
import json
import logging
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional
import requests


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.core.api_manager import get_manager, Priority  # noqa: E402

logger = logging.getLogger(__name__)

# Hyperliquid's /info endpoint requires `user` to be a well-formed 0x-prefixed
# 40-hex-char Ethereum address.  Anything else returns HTTP 422
# "Failed to deserialize the JSON body into the target type".  The discovery
# pipeline occasionally inserts placeholder / truncated addresses into the
# DB - filter them out here instead of spamming the log with 422 warnings.
_ETH_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_WARNED_INVALID_ADDRESSES: set[str] = set()
_WARNED_INVALID_ENTRY_PRICES: set[str] = set()


def _warn_invalid_address_once(context: str, address: Optional[str]) -> None:
    """Warn once per malformed address/context pair to avoid silent skips."""
    if not isinstance(address, str):
        key = f"{context}:<non-string>"
        display = repr(address)
    else:
        normalized = address.strip()
        key = f"{context}:{normalized.lower()}"
        display = normalized if len(normalized) <= 18 else f"{normalized[:18]}..."

    if key in _WARNED_INVALID_ADDRESSES:
        return
    if len(_WARNED_INVALID_ADDRESSES) < 2048:
        _WARNED_INVALID_ADDRESSES.add(key)
    logger.warning("%s: skipping malformed address %s", context, display)


def _is_valid_eth_address(address: Optional[str]) -> bool:
    """Return True iff the string is a canonical 0x + 40-hex-char address."""
    if not address or not isinstance(address, str):
        return False
    return bool(_ETH_ADDRESS_RE.match(address.strip()))


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Best-effort numeric coercion for externally sourced payload fields."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_fill_side(side: Any, direction: Any = "") -> str:
    """Normalize Hyperliquid fill side codes to semantic buy/sell values."""
    raw = str(side or "").strip().lower()
    if raw in {"b", "buy", "bid"}:
        return "buy"
    if raw in {"a", "ask", "s", "sell"}:
        return "sell"

    direction_text = str(direction or "").strip().lower()
    if ">" in direction_text:
        target = direction_text.split(">")[-1].strip()
        if "long" in target:
            return "buy"
        if "short" in target:
            return "sell"
    if "open long" in direction_text or "close short" in direction_text:
        return "buy"
    if "open short" in direction_text or "close long" in direction_text:
        return "sell"
    if raw == "long":
        return "buy"
    if raw == "short":
        return "sell"
    return ""


def _warn_invalid_entry_price_once(address: str, coin: str, raw_entry_price: Any) -> None:
    masked_address = address[:10] if isinstance(address, str) else "<unknown>"
    symbol = str(coin or "?")
    key = f"{masked_address}:{symbol}"
    if key in _WARNED_INVALID_ENTRY_PRICES:
        return
    if len(_WARNED_INVALID_ENTRY_PRICES) < 2048:
        _WARNED_INVALID_ENTRY_PRICES.add(key)
    logger.warning(
        "get_user_state: skipping %s position for %s because entryPx=%r is invalid",
        symbol,
        masked_address,
        raw_entry_price,
    )


# --- Internal post - now delegates to APIManager -----------------

def _post(payload: dict, retries: int = 3,
          priority: Priority = None, force_fresh: bool = False) -> Optional[dict]:
    """
    POST to the Hyperliquid info endpoint.
    Routes through the global APIManager for rate limiting + caching.
    """
    mgr = get_manager()
    return mgr.post(payload, priority=priority, retries=retries, force_fresh=force_fresh)


# Legacy compatibility: modules that imported _rate_limit directly
def _rate_limit():
    """No-op - rate limiting now handled by APIManager's token bucket."""
    pass


# --- Market Metadata ---------------------------------------------

def get_meta():
    """Get exchange metadata (list of all perpetual assets)."""
    return _post({"type": "meta"}, priority=Priority.LOW)


def get_all_mids():
    """
    Get mid-prices for all assets. Returns dict like {'BTC': 67432.5, ...}.
    Served from WebSocket when available (zero REST cost).
    """
    data = _post({"type": "allMids"}, priority=Priority.HIGH)
    if not isinstance(data, dict):
        logger.warning("get_all_mids: unexpected payload type %s", type(data).__name__)
        return {}
    sanitized = {}
    for coin, price in data.items():
        try:
            parsed = float(price)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(parsed):
            continue
        sanitized[str(coin)] = parsed
    return sanitized


def get_asset_contexts():
    """Get detailed context for all assets (funding, open interest, etc.)."""
    data = _post({"type": "metaAndAssetCtxs"}, priority=Priority.NORMAL)
    if isinstance(data, list) and len(data) == 2:
        meta, contexts = data
        if not isinstance(meta, dict) or not isinstance(contexts, list):
            logger.warning(
                "get_asset_contexts: invalid payload shape meta=%s contexts=%s",
                type(meta).__name__,
                type(contexts).__name__,
            )
            return {}
        universe = meta.get("universe", [])
        result = {}
        for i, ctx in enumerate(contexts):
            if i < len(universe):
                coin = universe[i]["name"]
                result[coin] = {
                    "funding": _safe_float(ctx.get("funding")),
                    "open_interest": _safe_float(ctx.get("openInterest")),
                    "day_volume": _safe_float(ctx.get("dayNtlVlm")),
                    "mark_price": _safe_float(ctx.get("markPx")),
                    "oracle_price": _safe_float(ctx.get("oraclePx")),
                    "premium": _safe_float(ctx.get("premium")),
                }
                result[coin].update(ctx)
        return result
    return {}


def get_builder_markets(dex: str) -> Dict[str, Dict[str, Any]]:
    """Settings and live numbers of the markets that somebody else runs on Hyperliquid, such as "xyz" for "xyz:SP500"."""
    data = _post({"type": "metaAndAssetCtxs", "dex": dex}, priority=Priority.NORMAL)
    try:
        return {market["name"]: {**market, **live} for market, live in zip(data[0]["universe"], data[1])}
    except (TypeError, KeyError, IndexError):
        return {}


def get_funding_history(coin: str, start_time: int) -> Optional[List[Dict[str, Any]]]:
    """The hourly funding rates since then, oldest first, or None if the exchange does not answer."""
    data = _post({"type": "fundingHistory", "coin": coin, "startTime": start_time}, priority=Priority.NORMAL)
    return data if isinstance(data, list) else None


def get_vault(address: str) -> Optional[Dict[str, float]]:
    """What a vault is worth and what it has earned since it began, in dollars and right now.  None without an answer.

    ``yearly`` is the rate that the exchange shows for it.
    """
    data = _post({"type": "vaultDetails", "vaultAddress": address}, priority=Priority.LOW)
    try:
        ever = dict(data["portfolio"])["allTime"]        # The last point of each series is the time of the request
        return {"value": float(ever["accountValueHistory"][-1][1]), "earned": float(ever["pnlHistory"][-1][1]),
                "yearly": float(data["apr"])}
    except (TypeError, KeyError, IndexError, ValueError):
        return None


def get_user_fee_rate(address: str) -> Optional[dict]:
    """Fetch the account's current maker/taker fee rates from Hyperliquid.

    Returns a dict like ``{"makerRate": "0.00002", "takerRate": "0.000245"}``
    or *None* on failure / invalid address.  Rates are decimal strings
    (e.g. "0.000245" = 2.45 bps).
    """
    if not _is_valid_eth_address(address):
        return None
    try:
        data = _post(
            {"type": "userFees", "user": address.strip()},
            priority=Priority.LOW,
        )
        if isinstance(data, dict):
            return data
        # Some API versions nest inside a list; unwrap if needed.
        if isinstance(data, list) and data:
            return data[0] if isinstance(data[0], dict) else None
    except Exception as exc:
        logger.debug("get_user_fee_rate failed for %s: %s", address[:10], exc)
    return None


# --- User / Trader Data ------------------------------------------

def get_user_state(address: str, *, force_fresh: bool = False):
    """
    Get a trader's clearinghouse state: positions, margin, account value.
    This is the main endpoint for analyzing what a trader is doing.
    ``force_fresh`` skips the short-lived response cache.
    """
    if not _is_valid_eth_address(address):
        _warn_invalid_address_once("get_user_state", address)
        return None
    data = _post({"type": "clearinghouseState", "user": address.strip()},
                 priority=Priority.HIGH, force_fresh=force_fresh)
    if not data:
        return None
    if not isinstance(data, dict):
        logger.warning("get_user_state: unexpected payload type %s", type(data).__name__)
        return None

    positions = []
    asset_positions = data.get("assetPositions", [])
    if not isinstance(asset_positions, list):
        logger.warning(
            "get_user_state: invalid assetPositions type %s for address %s",
            type(asset_positions).__name__,
            address[:10],
        )
        return None

    for pos_data in asset_positions:
        if not isinstance(pos_data, dict):
            continue
        pos = pos_data.get("position", pos_data)
        if not isinstance(pos, dict):
            continue
        szi = _safe_float(pos.get("szi", 0))
        if szi == 0:
            continue  # Skip flat/zero positions entirely; no side to assign.
        coin = str(pos.get("coin", ""))
        raw_entry_price = pos.get("entryPx")
        entry_price = _safe_float(raw_entry_price, 0.0)
        if entry_price <= 0:
            _warn_invalid_entry_price_once(address, coin, raw_entry_price)
            continue
        leverage = pos.get("leverage", 1)
        if isinstance(leverage, dict):
            leverage = _safe_float(leverage.get("value", 1), 1.0)
        else:
            leverage = _safe_float(leverage, 1.0)
        positions.append({
            "coin": coin,
            "side": "long" if szi > 0 else "short",
            "size": abs(szi),
            "entry_price": entry_price,
            "leverage": leverage,
            "unrealized_pnl": _safe_float(pos.get("unrealizedPnl", 0)),
            "return_on_equity": _safe_float(pos.get("returnOnEquity", 0)),
            "margin_used": _safe_float(pos.get("marginUsed", 0)),
            "liquidation_price": pos.get("liquidationPx"),
        })

    margin_summary = data.get("marginSummary", data.get("crossMarginSummary", {}))
    if not isinstance(margin_summary, dict):
        logger.warning(
            "get_user_state: invalid marginSummary type %s for address %s",
            type(margin_summary).__name__,
            address[:10],
        )
        return None
    account_value = _safe_float(margin_summary.get("accountValue", 0))
    liquidation_risk = account_value < 0
    if liquidation_risk:
        logger.warning(
            "get_user_state: negative account_value %.4f for address %s; returning state with liquidation_risk",
            account_value,
            address[:10],
        )
    return {
        "positions": positions,
        "account_value": account_value,
        "total_margin_used": max(0.0, _safe_float(margin_summary.get("totalMarginUsed", 0))),
        "total_ntl_pos": abs(_safe_float(margin_summary.get("totalNtlPos", 0))),
        "withdrawable": max(0.0, _safe_float(data.get("withdrawable", 0))),
        "account_status": "negative_equity" if liquidation_risk else "ok",
        "liquidation_risk": liquidation_risk,
    }


FILLS_PER_PAGE = 2000


def get_user_fills(address: str, start_time: Optional[int] = None, most: int = 10_000) -> Optional[List[Dict]]:
    """A wallet's trades, oldest first, or None if the exchange did not answer.  An order filled in parts is one trade.

    Without ``start_time`` (milliseconds) its last 2,000.  With it every one since then, and no further page once there
    are more than ``most``: "userFills" ignores a start time, so that needs the other request.
    """
    if not _is_valid_eth_address(address):
        return []
    request = {"type": "userFillsByTime" if start_time else "userFills", "user": address.strip(), "aggregateByTime": True}
    data = []
    while True:
        # LOW priority: a wallet's history yields to prices and open positions
        page = _post({**request, "startTime": int(start_time)} if start_time else request, priority=Priority.LOW)
        if not isinstance(page, list):
            logger.warning("No trades of %s: the exchange did not answer", address[:10])
            return None
        data.extend(page)
        if not start_time or len(page) < FILLS_PER_PAGE or len(data) > most:
            break
        start_time = max(_safe_int(row.get("time")) for row in page) + 1

    fills = []
    for fill in data:
        if not isinstance(fill, dict):
            continue
        direction = fill.get("dir", "")
        fills.append({
            "coin": fill.get("coin", ""),
            "side": normalize_fill_side(fill.get("side", ""), direction),
            "price": _safe_float(fill.get("px", 0)),
            "size": _safe_float(fill.get("sz", 0)),
            "time": _safe_int(fill.get("time", 0)),
            "fee": _safe_float(fill.get("fee", 0)),
            "is_liquidation": fill.get("liquidation", False),
            "start_position": fill.get("startPosition", ""),
            "direction": direction,
            "closed_pnl": _safe_float(fill.get("closedPnl", 0)),
            "hash": fill.get("hash", ""),
            "oid": _safe_int(fill.get("oid", 0)),
            "crossed": fill.get("crossed", False),
        })
    return sorted(fills, key=lambda fill: fill["time"])


# --- Leaderboard -------------------------------------------------

def get_leaderboard():
    """Every wallet with a sizeable account: its profit and its volume of the day, the week, the month and ever.

    That is about 50,000 rows and 40 MB, and does not count towards the limit.  None if there is no answer.
    """
    try:
        answer = requests.get("https://stats-data.hyperliquid.xyz/Mainnet/leaderboard", timeout=30)
        answer.raise_for_status()
        return answer.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("The exchange sent no leaderboard: %s", exc)
        return None


# --- Order Book & Market Data ------------------------------------

def get_l2_book(coin: str):
    """Get L2 order book for a coin."""
    return _post({"type": "l2Book", "coin": coin}, priority=Priority.NORMAL)


def get_candles(coin: str, interval: str = "1h", start_time: Optional[int] = None,
                end_time: Optional[int] = None, priority: Priority = Priority.NORMAL, retries: int = 3):
    """
    Get candlestick data.
    interval: '1m', '5m', '15m', '1h', '4h', '1d'
    """
    payload = {"type": "candleSnapshot", "req": {"coin": coin, "interval": interval}}
    if start_time:
        payload["req"]["startTime"] = start_time
    if end_time:
        payload["req"]["endTime"] = end_time
    return _post(payload, priority=priority, retries=retries) or []        # A decision waits for these


def get_recent_trades(coin: str):
    """Get recent trades for a coin."""
    return _post({"type": "recentTrades", "coin": coin}, priority=Priority.NORMAL)


# --- Utility -----------------------------------------------------

def get_all_coins():
    """Get list of all available perpetual coins."""
    meta = get_meta()
    if meta and "universe" in meta:
        return [asset["name"] for asset in meta["universe"]]
    return []


# --- Manager access for other modules ----------------------------

def start_websocket(coins: list = None):
    """Start the WebSocket feed. Call from main.py during init."""
    mgr = get_manager()
    mgr.start_websocket(coins=coins)


def stop_websocket():
    """Stop the shared WebSocket feed."""
    mgr = get_manager()
    mgr.stop_websocket()


def get_api_stats() -> dict:
    """Get API manager stats for dashboard/logging."""
    mgr = get_manager()
    return mgr.get_stats()


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)
    print("Testing Hyperliquid API client (V3 -- via APIManager)...")

    coins = get_all_coins()
    print(f"Available coins ({len(coins)}): {coins[:10]}...")

    mids = get_all_mids()
    if mids:
        print(f"BTC mid: {mids.get('BTC', 'N/A')}")
        print(f"ETH mid: {mids.get('ETH', 'N/A')}")

    # Test with a known active address (Hyperliquid's own vault)
    state = get_user_state("0xdfc24b077bc1425ad1dea75bcb6f8158e3df2f0f")
    if state:
        print(f"Test account value: ${state['account_value']:,.2f}")
        print(f"Open positions: {len(state['positions'])}")

    stats = get_api_stats()
    print(f"\nAPI Manager stats: {json.dumps(stats, indent=2)}")
    print("API client test complete.")
