"""Which way large option trades in Bitcoin and Ether lean on Deribit, the largest crypto exchange for options.

Buying a call or selling a put is a bet on a higher price, the other two are bets on a lower one.  A trade counts when it
cost enough and is large beside the contracts that are open, because then it is likely to be a new bet.  The bets of the
last 24 hours are added up.  What following them was worth on past trades is in docs/strategy-check.md.
"""
import logging
import math
import threading
import time
from typing import Dict, List, Optional

import requests

import config
from src.core import clock_provider
from src.data import signal_log

logger = logging.getLogger(__name__)

DERIBIT = "https://www.deribit.com/api/v2/public/"
COINS = ("BTC", "ETH")
DAY_MS = 86_400_000
PAGE = 1_000            # The most trades that Deribit gives at once.
PAUSE_S = 0.2           # Between two pages.
OPEN_CONTRACTS_S = 600  # How long the numbers of open contracts are used,
NEW_CONTRACT_S = 60     # and how long if a contract is missing from them.


def flow_confidence(conviction_pct: float, prints: int) -> float:
    """How far a one-sided flow can be trusted: the share that went one way, less for a small sample.

    A single trade is always 100% one-sided, so its share says nothing: it counts for 0.14 of it, 13 trades for
    half and 50 trades in full.
    """
    return round(float(conviction_pct or 0) / 100.0 * math.sqrt(min(max(int(prints or 0), 0), 50) / 50.0), 4)


def cost_of(trade: Dict) -> float:
    """What was paid, in dollars.  Deribit gives the price of an option in coins."""
    return trade["price"] * trade["amount"] * trade["index_price"]


def bet_of(trade: Dict, open_contracts: Optional[float]) -> float:
    """What a trade cost, below zero for a bet on a lower price.  0: it does not count."""
    if open_contracts is None or trade["amount"] < config.OPTIONS_FLOW_MIN_VOL_OI_RATIO * open_contracts:
        return 0.0
    bought, call = trade["direction"] == "buy", trade["instrument_name"].endswith("-C")
    return cost_of(trade) if bought == call else -cost_of(trade)


class OptionsFlowScanner:
    def __init__(self, source_registry=None):
        self.source_registry = source_registry
        self.session = requests.Session()
        self.top_convictions: List[Dict] = []       # Replaced as a whole, so it can be read at any time.
        self.min_conviction_pct = float(config.OPTIONS_FLOW_MIN_CONVICTION_PCT)
        self._bets: Dict[str, Dict[str, tuple]] = {coin: {} for coin in COINS}      # trade: (time, dollars)
        self._seen_until: Dict[str, int] = {}
        self._open_contracts: Dict[str, tuple] = {}                                 # coin: (time, {contract: number})
        self._one_look = threading.Lock()           # The trading round and the background task both look.

    def _ask(self, what: str, **params):
        """Deribit's answer, or None if it gives none in three tries."""
        problem = ""
        for wait in (1, 3, 0):
            try:
                answer = self.session.get(DERIBIT + what, params=params, timeout=10)
                if answer.status_code == 200:
                    return answer.json()["result"]
                problem = f"HTTP {answer.status_code}"
                if answer.status_code != 429 and answer.status_code < 500:
                    break
            except (requests.RequestException, ValueError, KeyError) as exc:
                problem = type(exc).__name__
            time.sleep(wait)
        logger.warning("Deribit did not answer %s: %s", what, problem)
        return None

    def _trades_since_the_last_look(self, coin: str, now: int) -> Optional[Dict[str, Dict]]:
        """After a start these are the trades of the last 24 hours."""
        start, trades = max(self._seen_until.get(coin, 0), now - DAY_MS), {}
        while True:
            page = self._ask("get_last_trades_by_currency_and_time", currency=coin, kind="option", sorting="asc",
                             start_timestamp=start, end_timestamp=now, count=PAGE)
            if page is None:
                return None
            known = len(trades)
            trades.update((trade["trade_id"], trade) for trade in page["trades"])
            if not page["has_more"] or len(trades) == known:
                return trades
            start = page["trades"][-1]["timestamp"]
            time.sleep(PAUSE_S)

    def _open_by_contract(self, coin: str, needed) -> Dict[str, float]:
        """How many contracts of each option are open, asked for in one request.  Empty: unknown."""
        seen, found = self._open_contracts.get(coin, (-math.inf, {}))
        age = time.monotonic() - seen
        if age > OPEN_CONTRACTS_S or (age > NEW_CONTRACT_S and not needed <= found.keys()):
            rows = self._ask("get_book_summary_by_currency", currency=coin, kind="option")
            if rows:
                found = {row["instrument_name"]: row["open_interest"] for row in rows}
                self._open_contracts[coin] = (time.monotonic(), found)
        return found

    def _look(self, coin: str, now: int) -> Optional[Dict]:
        """The bets of the last 24 hours in one coin.  None: Deribit did not answer, and the next look starts here again."""
        trades = self._trades_since_the_last_look(coin, now)
        index = self._ask("get_index_price", index_name=f"{coin.lower()}_usd") if trades is not None else None
        if not index:
            return None
        large = {number: trade for number, trade in trades.items() if cost_of(trade) >= config.OPTIONS_FLOW_MIN_NOTIONAL}
        contracts = self._open_by_contract(coin, {trade["instrument_name"] for trade in large.values()}) if large else {}
        if large and not contracts:
            return None
        bets = self._bets[coin]
        for number, trade in large.items():
            dollars = bet_of(trade, contracts.get(trade["instrument_name"]))
            if dollars:
                bets.setdefault(number, (trade["timestamp"], dollars))
        self._bets[coin] = bets = {number: bet for number, bet in bets.items() if bet[0] > now - DAY_MS}
        if trades:
            self._seen_until[coin] = max(trade["timestamp"] for trade in trades.values())
        up = sum(dollars for _, dollars in bets.values() if dollars > 0)
        down = -sum(dollars for _, dollars in bets.values() if dollars < 0)
        net = up - down
        return {"ticker": coin, "net_flow": net, "direction": "BULLISH" if net > 0 else "BEARISH" if net < 0 else "NEUTRAL",
                "bullish_notional": up, "bearish_notional": down, "total_prints": len(bets), "seen": len(trades),
                "conviction_pct": round(100 * abs(net) / (up + down), 1) if bets else 0.0,
                "spot_price": float(index["index_price"])}

    def scan_flow(self) -> Dict:
        """Look at the new trades and say how the bets of the last 24 hours lean."""
        with self._one_look:
            now = clock_provider.unix_ms()
            looks = [look for look in (self._look(coin, now) for coin in COINS) if look]
            # A coin whose trades are missing has no lean until Deribit answers again.
            self.top_convictions = sorted((look for look in looks if look["total_prints"]), key=lambda look: -abs(look["net_flow"]))
        leans = {look["ticker"]: f"{look['total_prints']} bets, {look['conviction_pct']:.0f}% net "
                                 f"{'down' if look['net_flow'] < 0 else 'up'}" for look in looks}
        summary = {"trades_seen": sum(look["seen"] for look in looks), "leans": leans}
        if self.source_registry:
            missing = len(COINS) - len(looks)
            mark = (self.source_registry.mark_up if not missing else self.source_registry.mark_degraded if looks
                    else self.source_registry.mark_down)
            mark("options_flow", reason=f"Deribit did not answer for {missing} of {len(COINS)} coins." if missing else "",
                 metadata=summary)
        signal_log.record("options_flow", [
            {"coin": look["ticker"], "side": look["direction"], "price": look["spot_price"],
             "confidence": look["conviction_pct"] / 100, "net_flow": look["net_flow"], "prints": look["total_prints"],
             "bullish_notional": look["bullish_notional"], "bearish_notional": look["bearish_notional"]}
            for look in self.top_convictions
        ])
        logger.info("Options: %d new trades; in 24 hours: %s", summary["trades_seen"],
                    "; ".join(f"{coin} {lean}" for coin, lean in leans.items()) or "unknown")
        return summary

    def get_flow_signal(self, coin: str) -> Optional[Dict]:
        """Which way the bets in a coin lean, or None if they do not lean far enough."""
        for look in self.top_convictions:
            if look["ticker"] == coin and look["conviction_pct"] >= self.min_conviction_pct and look["direction"] != "NEUTRAL":
                return {"side": "long" if look["direction"] == "BULLISH" else "short",
                        "confidence": flow_confidence(look["conviction_pct"], look["total_prints"])}
        return None
