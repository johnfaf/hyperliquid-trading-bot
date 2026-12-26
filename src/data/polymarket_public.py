"""Polymarket's public data: which questions pay for resting offers, order books, trades and prices.

Everything here is read without an account or a key, so nothing here can place an order.
Prices are always those of a question's first outcome ("Yes"), between 0 and 1.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import requests

CLOB = "https://clob.polymarket.com"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
LAST_PAGE = "LTE="             # What the reward list answers when there is no next page
BOOKS_PER_CALL, DETAILS_PER_CALL, TRADES_PER_CALL = 250, 50, 20
MOST_PAGES = 20                # Of trades, in one call

Levels = List[Tuple[float, float]]   # (price, shares), best price first


class Question(NamedTuple):
    condition: str      # Polymarket's id
    text: str
    page: str           # polymarket.com/event/<page>
    event: str          # Questions about the same event share this
    token: str          # The "Yes" side, whose order book also shows every offer on the "No" side
    price: float
    pool: float         # Dollars a day for all makers together
    reach: float        # Offers further than this from the middle earn nothing
    smallest: float     # Shares an offer needs before it counts
    rivals: float       # Points of all makers together, as Polymarket last counted them
    ends: float         # Unix seconds


class Book(NamedTuple):
    bids: Levels
    asks: Levels
    tick: float


class Details(NamedTuple):
    fee: float                  # Taking an offer costs fee * price * (1 - price) a share; resting is free
    topics: Tuple[str, ...]
    starts: Optional[float]     # When the match begins, for sports
    delayed: bool               # Orders wait some seconds here, and do not earn meanwhile


class PolymarketPublic:
    def __init__(self, timeout: float = 10.0):
        self.timeout, self._http = timeout, requests.Session()

    def _get(self, url: str, params: Any) -> Any:
        response = self._http.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def paying_questions(self, cursor: str = "") -> Tuple[List[Question], Optional[str]]:
        """One page of open questions, best paid first, and the cursor of the next page."""
        params = {"order_by": "rate_per_day", "position": "DESC", "page_size": 500}
        answer = self._get(f"{CLOB}/rewards/markets/multi", {**params, "next_cursor": cursor} if cursor else params)
        today, page = datetime.now(timezone.utc).date().isoformat(), []
        for row in answer["data"]:
            pool = sum(float(r["rate_per_day"]) for r in row["rewards_config"] if r["start_date"] <= today <= r["end_date"])
            page.append(Question(
                row["condition_id"], row["question"], row["event_slug"], str(row["event_id"]), row["tokens"][0]["token_id"],
                float(row["tokens"][0]["price"]), pool, float(row["rewards_max_spread"] or 0) / 100,
                float(row["rewards_min_size"] or 0), float(row["market_competitiveness"] or 0) * pool, _seconds(row["end_date"]) or 0.0))
        following = answer.get("next_cursor")
        return page, following if page and following != LAST_PAGE else None

    def books(self, tokens: Sequence[str]) -> Dict[str, Book]:
        found = {}
        for start in range(0, len(tokens), BOOKS_PER_CALL):
            response = self._http.post(f"{CLOB}/books", json=[{"token_id": t} for t in tokens[start:start + BOOKS_PER_CALL]],
                                       timeout=self.timeout)
            response.raise_for_status()
            for book in response.json():
                bids, asks = ([(float(x["price"]), float(x["size"])) for x in book[side]] for side in ("bids", "asks"))
                found[book["asset_id"]] = Book(sorted(bids, reverse=True), sorted(asks), float(book.get("tick_size") or 0.01))
        return found

    def details(self, conditions: Sequence[str]) -> Dict[str, Details]:
        found = {}
        for start in range(0, len(conditions), DETAILS_PER_CALL):
            chunk = conditions[start:start + DETAILS_PER_CALL]
            for row in self._get(f"{GAMMA}/markets", [("condition_ids", c) for c in chunk] + [("include_tag", "true"), ("limit", "100")]):
                found[row["conditionId"]] = Details(
                    float((row.get("feeSchedule") or {}).get("rate") or 0), tuple(t["label"] for t in row.get("tags") or []),
                    _seconds(row.get("gameStartTime")), bool(row.get("secondsDelay")))
        return found

    def settled(self, conditions: Sequence[str]) -> Dict[str, float]:
        """What a share came to be worth, for those of these questions that are decided."""
        rows = self._get(f"{GAMMA}/markets", [("condition_ids", c) for c in conditions] + [("closed", "true"), ("limit", "100")])
        return {row["conditionId"]: float(json.loads(row["outcomePrices"])[0]) for row in rows
                if row.get("umaResolutionStatus") == "resolved"}

    def prices(self, token: str, start: float, end: float, every: int = 300) -> List[Tuple[float, float]]:
        """[(unix seconds, middle price)] between two moments, oldest first."""
        answer = self._get(f"{DATA}/prices-history",
                           {"token_id": token, "start": int(start), "end": int(end), "bucket_seconds": every})
        return [(float(point["timestamp"]), float(point["price"])) for point in answer["data"]]

    def trades(self, conditions: Sequence[str], since: float, rows: int = 100) -> Dict[str, List[Tuple[float, float, float]]]:
        """Resting offers taken since then: {question: [(unix seconds, price, shares)]}, oldest first."""
        seen: Dict[Tuple[str, str], List[Tuple[float, float, float]]] = defaultdict(list)
        for start in range(0, len(conditions), TRADES_PER_CALL):
            params: Dict[str, Any] = {"condition": ",".join(conditions[start:start + TRADES_PER_CALL]),
                                      "taker_only": "false", "limit": rows}
            for _ in range(MOST_PAGES):
                answer = self._get(f"{DATA}/trades", params)
                for row in answer["data"]:
                    price = float(row["price"]) if row["outcome_index"] == 0 else 1 - float(row["price"])
                    seen[row["condition_id"], row["transaction_hash"]].append((float(row["timestamp"]), price, float(row["size"])))
                params["cursor"] = (answer.get("pagination") or {}).get("next_cursor")
                if not params["cursor"] or not answer["data"] or answer["data"][-1]["timestamp"] < since:
                    break
        found: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
        for (condition, _), fills in seen.items():
            if len(fills) > 1:   # Every maker has a row, and so has the taker: the largest one, at its average price
                fills.remove(max(fills, key=lambda fill: fill[2]))
            found[condition] += [fill for fill in fills if fill[0] >= since]
        return {condition: sorted(fills) for condition, fills in found.items()}


def _seconds(text: Optional[str]) -> Optional[float]:
    """Unix seconds of "2027-01-01T04:59:00Z" or "2027-01-01 04:59:00+00"."""
    if not text:
        return None
    moment = datetime.fromisoformat(text.replace("Z", "+00:00").replace(" ", "T"))
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()
