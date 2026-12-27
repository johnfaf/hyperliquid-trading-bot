"""Prices and sizes of paper trades; no live order behavior."""
import math
import random

import config


class PaperEntryBlocked(ValueError):
    """An intentional admission denial, not a failed execution."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

    @property
    def reason(self) -> str:
        """For the journal, which sums up what stands before the colon."""
        return f"{self.code}: {self}"


def paper_fill(price: float, side: str, is_entry: bool = True, half_spread: float = 0.0) -> float:
    """The price a paper order gets: a little worse than the middle, and by no less than half the spread of the coin."""
    least = max(config.PAPER_TRADING_SLIPPAGE_MIN_BPS, 0.0)
    worse = max(random.uniform(least, max(config.PAPER_TRADING_SLIPPAGE_MAX_BPS, least)) / 10_000, half_spread)
    return price * (1 + worse if (side == "long") == is_entry else 1 - worse)


def slippage_cost(side: str, intended: float, filled: float, size: float, leverage: float, is_entry: bool = True) -> float:
    """What the difference between the middle and the fill cost, in dollars."""
    if min(intended, filled, size, leverage) <= 0:
        return 0.0
    return max((filled - intended) * (1 if (side == "long") == is_entry else -1) * size * leverage, 0.0)


def size_for_planned_stop(
    *, balance: float, side: str, entry: float, stop: float, size: float,
    leverage: float, execution_role: str, coin: str = "", half_spread: float = 0.0,
) -> tuple[float, dict]:
    """Cap size using planned stop distance, modeled exit slippage and fees."""
    if not all(math.isfinite(v) and v > 0 for v in (balance, entry, stop, size, leverage)):
        raise PaperEntryBlocked("invalid_position_or_stop", "invalid paper position or stop")
    if not ((side == "long" and stop < entry) or (side == "short" and stop > entry)):
        raise PaperEntryBlocked("wrong_side_stop", "initial stop is on the wrong side of the paper fill")

    slippage = max(config.PAPER_TRADING_SLIPPAGE_MIN_BPS / 10_000, config.PAPER_TRADING_SLIPPAGE_MAX_BPS / 10_000, half_spread)
    stop_fill = stop * (1 - slippage if side == "long" else 1 + slippage)
    exit_fee = max(config.PAPER_TRADING_TAKER_FEE_BPS, 0.0) / 10_000
    entry_fee = max(config.PAPER_TRADING_MAKER_FEE_BPS, 0.0) / 10_000 if execution_role == "maker" else exit_fee
    loss_per_unit = leverage * (abs(entry - stop_fill) + entry * entry_fee + stop_fill * exit_fee)
    budget = balance * config.PAPER_MAX_PLANNED_STOP_LOSS_PCT
    capped_size = min(size, budget / loss_per_unit) if budget > 0 else size
    extra = {}
    if config.PAPER_WATCH_ENABLED:
        from src.trading.paper_watch import context
        check = context(coin)
        capped_size *= check["factor"]
        extra["hourly_check"] = dict(check, coin=coin, quantity=capped_size)
    return capped_size, {
        **extra,
        "proposed_notional_usd": entry * size * leverage,
        "entry_notional_usd": entry * capped_size * leverage,
        "planned_stop_loss_usd": loss_per_unit * capped_size,
        "planned_stop_budget_usd": budget,
    }
