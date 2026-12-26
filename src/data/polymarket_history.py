"""The last prices of Polymarket's questions, so that a restart does not forget which of them just moved.

``src/data/housekeeping.py`` deletes them after POLYMARKET_HISTORY_RETENTION_DAYS.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional


def _as_list(value: Any) -> List[Any]:
    """Polymarket sends some lists as text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _price(value: Any) -> Optional[float]:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def _first(record: Dict[str, Any], *names: str) -> Any:
    return next((record[name] for name in names if record.get(name) not in (None, "")), None)


def _prices(market: Dict[str, Any]) -> Dict[str, float]:
    """The price of every answer, by its token, from either of Polymarket's two formats."""
    prices = {}
    for token in market.get("tokens") if isinstance(market.get("tokens"), list) else ():
        if isinstance(token, dict):
            prices[str(_first(token, "token_id", "tokenId", "id") or "").strip()] = _price(
                _first(token, "price", "last_price", "lastTradePrice"))
    prices = {token: price for token, price in prices.items() if token and price is not None}
    if not prices:
        tokens = _as_list(_first(market, "clobTokenIds", "clobTokenIDs", "tokenIds", "token_ids"))
        for token, price in zip(tokens, map(_price, _as_list(market.get("outcomePrices")))):
            if str(token or "").strip() and price is not None:
                prices[str(token).strip()] = price
    return prices


def store_prices(raw_markets: Iterable[Dict[str, Any]], observed_at_ms: int) -> int:
    """Returns how many prices were stored."""
    from src.data import database as db

    rows = [(token, int(observed_at_ms), price, "polymarket_scan")
            for market in raw_markets or [] if isinstance(market, dict)
            for token, price in _prices(market).items()]
    if rows:
        with db.get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO polymarket_price_points (token_id, timestamp_ms, price, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(token_id, timestamp_ms, source) DO UPDATE SET price = EXCLUDED.price
                """,
                rows,
            )
    return len(rows)


def latest_price_points_before(
    token_ids: Iterable[str],
    *,
    before_ms: int,
    max_age_ms: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return the latest persisted price point for each token before a timestamp."""
    from src.data import database as db

    ids = [str(token_id or "").strip() for token_id in token_ids or []]
    ids = [token_id for token_id in ids if token_id]
    if not ids:
        return {}
    before = int(before_ms or 0)
    if before <= 0:
        return {}
    lower_bound = before - int(max_age_ms or 0) if max_age_ms else 0
    placeholders = ",".join(["?"] * len(ids))
    params: List[Any] = list(ids) + [before, lower_bound]
    with db.get_connection(for_read=True) as conn:
        rows = conn.execute(
            f"""
            SELECT p.token_id, p.timestamp_ms, p.price
            FROM polymarket_price_points p
            JOIN (
                SELECT token_id, MAX(timestamp_ms) AS timestamp_ms
                FROM polymarket_price_points
                WHERE token_id IN ({placeholders})
                  AND timestamp_ms < ?
                  AND timestamp_ms >= ?
                GROUP BY token_id
            ) latest
              ON latest.token_id = p.token_id
             AND latest.timestamp_ms = p.timestamp_ms
            """,
            tuple(params),
        ).fetchall()
    return {str(row["token_id"]): dict(row) for row in rows}
