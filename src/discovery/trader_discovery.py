"""The daily search for wallets that are worth following.

The exchange's leaderboard names every wallet with a sizeable account, about 50,000.  Most of the trading there is done by
machines that nobody can follow.  So the search takes the wallets that trade as much as a person can and that have made
money over their whole life, looks at what each of them holds and did in the last 60 days, and stores the result.
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import config
from src.data import database as db
from src.data import hyperliquid_client as hl
from src.discovery import golden_wallet
from src.discovery.adaptive_bot_detector import AdaptiveBotDetector
from src.discovery.wallet_automation_evidence import detector_receipt

logger = logging.getLogger(__name__)

MIN_ACCOUNT = 10_000
MIN_VOLUME = 1_000_000              # Over its whole life.  Profit on less than that may be luck.
MONTH_TURNOVER = (0.5, 40)          # The month's volume over the account.  Above that are machines.
MIN_WEEK_TURNOVER = 0.01            # It still trades.
MAX_POSITIONS = 15                  # A person does not follow more at a time.
MAX_FILLS = 4_000                   # Nor trade more often in 60 days.
FORGET_BOTS_DAYS = 30               # Then a wallet taken for a bot gets another chance.
KEEP_DAYS = 3                       # A wallet that the searches no longer find is dropped after that.


def candidates(board) -> List[Dict]:
    """The wallets on the leaderboard that trade like a person and have made money, the best first."""
    found = []
    for row in board.get("leaderboardRows", []) if isinstance(board, dict) else []:
        try:
            windows, account = dict(row["windowPerformances"]), float(row["accountValue"])
            week, month, volume, profit = (float(windows[window][what]) for window, what in (
                ("week", "vlm"), ("month", "vlm"), ("allTime", "vlm"), ("allTime", "pnl")))
            address = row["ethAddress"].lower()
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if (account >= MIN_ACCOUNT and volume >= MIN_VOLUME and profit > 0 and week >= MIN_WEEK_TURNOVER * account
                and MONTH_TURNOVER[0] <= month / account <= MONTH_TURNOVER[1]):
            found.append({"address": address, "account_value": account, "lifetime_pnl": profit, "lifetime_volume": volume})
    return sorted(found, key=lambda wallet: wallet["lifetime_pnl"] / wallet["lifetime_volume"], reverse=True)


def can_be_copied(coin: str) -> bool:
    """The bot trades the exchange's own perpetuals.  Spot, other builders' markets and bets on events have such marks."""
    return not coin.startswith(("@", "#")) and "/" not in coin and ":" not in coin


def analyze_positions(positions: List[Dict]) -> Dict:
    """How a wallet is placed: its side, its leverage and whether it bets on few coins."""
    if not positions:
        return {"bias": "neutral", "num_positions": 0, "coins": []}
    worth = {side: sum(p["size"] * p["entry_price"] for p in positions if p["side"] == side) for side in ("long", "short")}
    total = sum(worth.values())
    long = worth["long"] / total if total else 0.5
    leverage = sum(p["leverage"] for p in positions) / len(positions)
    coins = sorted({p["coin"] for p in positions})
    return {
        "bias": ("strongly_long" if long > 0.7 else "slightly_long" if long > 0.55 else "strongly_short" if long < 0.3
                 else "slightly_short" if long < 0.45 else "neutral"),
        "num_positions": len(positions), "num_longs": sum(p["side"] == "long" for p in positions),
        "num_shorts": sum(p["side"] == "short" for p in positions), "total_notional": total, "long_pct": long,
        "avg_leverage": leverage, "max_leverage": max(p["leverage"] for p in positions),
        "coins": coins, "concentration": "concentrated" if len(coins) <= 2 else "diversified",
        "total_unrealized_pnl": sum(p["unrealized_pnl"] for p in positions),
    }


def analyze_fills(fills: List[Dict]) -> Dict:
    """What a wallet's own trades earned it, and how often it trades.  A trade that closed something has a result."""
    results = [fill["closed_pnl"] for fill in fills if fill["closed_pnl"]]
    won, lost = [r for r in results if r > 0], [r for r in results if r < 0]
    volume = sum(fill["size"] * fill["price"] for fill in fills)
    times = [fill["time"] for fill in fills]
    a_day = len(fills) / max(1.0, (max(times) - min(times)) / 86_400_000) if fills else 0.0
    average = volume / len(fills) if fills else 0.0
    return {
        "total_trades": len(results), "closed_trade_count": len(results), "raw_fill_count": len(fills),
        "winning_trades": len(won), "losing_trades": len(lost), "win_rate": len(won) / len(results) if results else 0.0,
        "total_closed_pnl": sum(results), "avg_win": sum(won) / len(won) if won else 0.0,
        "avg_loss": sum(lost) / len(lost) if lost else 0.0,
        "profit_factor": sum(won) / -sum(lost) if lost else None,       # Without a loss nobody knows it.
        "avg_roi": sum(results) / (average * len(results)) if results else 0.0,
        "avg_trade_size": average, "trades_per_day": a_day,
        "trading_frequency": ("inactive" if not fills else "scalper" if a_day > 50 else "day_trader" if a_day > 10
                              else "swing_trader" if a_day > 2 else "position_trader"),
        "coins_traded": sorted({fill["coin"] for fill in fills}),
        "liquidations": sum(bool(fill["is_liquidation"]) for fill in fills), "sample_is_capped": len(fills) > MAX_FILLS,
    }


class TraderDiscovery:
    """Looks for wallets once a day."""

    def __init__(self):
        self.detector = AdaptiveBotDetector()

    def run_discovery_cycle(self) -> List[Dict]:
        """One search.  Returns the wallets that are worth following, and raises if the exchange does not answer."""
        now = datetime.now(timezone.utc)
        found = candidates(hl.get_leaderboard())
        if not found:
            raise RuntimeError("The exchange sent no leaderboard to search for wallets")
        skip = {row["address"].lower() for row in db.traders_left_out()}
        skip |= {address.lower() for address in db.get_known_bot_addresses((now - timedelta(days=FORGET_BOTS_DAYS)).isoformat())}
        todo = [wallet for wallet in found if wallet["address"] not in skip][:config.MAX_TRACKED_TRADERS]
        logger.info("%d wallets trade like a person and have made money. Looking at %d of them", len(found), len(todo))

        people, bots, silent = [], 0, 0
        for number, wallet in enumerate(todo, 1):
            profile = self.look_at(wallet)
            if profile is None:
                silent += 1
                if silent > max(20, number / 2):
                    raise RuntimeError(f"The exchange did not answer for {silent} of {number} wallets")
            elif profile["bot_score"]:
                bots += 1
            else:
                people.append(profile)
            if number % 50 == 0:
                logger.info("%d of %d wallets looked at: %d people, %d bots", number, len(todo), len(people), bots)

        old = (now - timedelta(days=KEEP_DAYS)).isoformat()
        dropped = db.retire_traders(old)
        golden_wallet.forget("evaluated_at < ?", old)
        text = (f"{len(todo)} of {len(found)} wallets looked at: {len(people)} people, {bots} bots, "
                f"{silent} without an answer, {dropped} older ones dropped")
        db.log_research_cycle(cycle_type="discovery", summary=text, traders_analyzed=len(people) + bots, details={
            "found": len(found), "looked_at": len(todo), "people": len(people), "bots": bots, "no_answer": silent, "dropped": dropped})
        logger.info("Search done. %s", text)
        return people

    def look_at(self, wallet: Dict) -> Optional[Dict]:
        """Judges one wallet and stores it.  None if the exchange did not answer; what is stored about it then stays."""
        address, now = wallet["address"], datetime.now(timezone.utc)
        state = hl.get_user_state(address)
        if state is None:
            return None
        positions = [position for position in state["positions"] if position["size"] > 0]
        fills = []
        if len(positions) <= MAX_POSITIONS:
            since = int((now - timedelta(days=golden_wallet.LOOK_BACK_DAYS)).timestamp() * 1000)
            fills = hl.get_user_fills(address, start_time=since, most=MAX_FILLS)
            if fills is None:
                return None
        busy = (f"{len(positions)} positions at a time" if len(positions) > MAX_POSITIONS
                else f"More than {MAX_FILLS:,} trades in {golden_wallet.LOOK_BACK_DAYS} days" if len(fills) > MAX_FILLS else "")
        fills = [fill for fill in fills if can_be_copied(fill["coin"])]
        trades, placed = analyze_fills(fills), analyze_positions(positions)
        if busy:
            evidence = {"method": "too_busy", "flagged": True, "reason": busy, "observed_utc": now.isoformat()}
        else:
            seen = self.detector.detect(fills, positions, trades, address)
            evidence = {**detector_receipt(seen, self.detector.threshold, len(fills)), "observed_utc": now.isoformat()}
        bot = evidence["flagged"]
        copies = [] if bot else golden_wallet.copied_trades(fills)
        db.upsert_trader(
            address=address, total_pnl=trades["total_closed_pnl"], roi_pct=trades["avg_roi"],
            account_value=wallet["account_value"],       # What the exchange says of the perpetuals alone is 0 for many.
            win_rate=trades["win_rate"], trade_count=trades["total_trades"],
            metadata={
                "status": "bot_detected" if bot else "active_candidate", "bot_score": config.BOT_THRESHOLD if bot else 0,
                "bot_detector": evidence, "last_profile": placed,
                "copies": len(copies), "copies_result": sum(copy.result for copy in copies),      # See db.copy_score().
                "lifetime_pnl": wallet["lifetime_pnl"], "lifetime_volume": wallet["lifetime_volume"],
                **{key: trades[key] for key in ("raw_fill_count", "closed_trade_count", "sample_is_capped", "trading_frequency",
                                                "avg_trade_size", "trades_per_day", "liquidations", "avg_win", "avg_loss")}},
            is_active=not bot)
        if bot:
            golden_wallet.forget("address = ?", address)
            tested = {"sharpe_ratio": 0.0}
        else:
            tested = golden_wallet.store(address, fills, copies, int(now.timestamp() * 1000))
        for position in positions[:MAX_POSITIONS]:      # The wallet itself has to be stored first.
            db.save_position_snapshot(
                trader_address=address, coin=position["coin"], side=position["side"], size=position["size"],
                entry_price=position["entry_price"], leverage=position["leverage"],
                unrealized_pnl=position["unrealized_pnl"], margin_used=position["margin_used"])
        return {"address": address, "positions": positions, "position_analysis": placed, "trade_analysis": trades,
                "bot_score": config.BOT_THRESHOLD if bot else 0, "sharpe_ratio": tested["sharpe_ratio"]}
