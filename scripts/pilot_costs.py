"""Execution estimates in basis points. No order placement."""
from decimal import Decimal
from statistics import mean

from scripts.check_hyperliquid_execution import number
from scripts.pilot_execution import FEE

MAKER = Decimal(".00015")
SLIP_BPS = 4
MIN_SAMPLE = 20
LOOKBACK = 26


def score(history, spread_bps):
    """One fixed screening rule, evaluated only on earlier settled outcomes."""
    sample = history[-LOOKBACK:]
    cost = 2 * (float(FEE) * 10000 + SLIP_BPS) + float(spread_bps)
    edge = mean(max(-500., min(500., value)) for value in sample) if sample else None
    return dict(sample=len(sample), expected_bps=edge, cost_bps=cost,
                eligible=len(sample) >= MIN_SAMPLE and edge > 2 * cost)


def through(limit, opposite, side, bps=1):
    """An ask below our bid (or bid above our ask); touching the price is insufficient."""
    return side * (limit - opposite) > limit * bps / 10000


def valuation(open_px, close_px, qty, side, opening_fee=FEE):
    open_px, close_px, qty = map(number, (open_px, close_px, qty))
    if min(open_px, close_px, qty) <= 0 or side not in (-1, 1):
        raise ValueError("invalid mark")
    fees = qty * (open_px * opening_fee + close_px * FEE)
    gross = side * qty * (close_px - open_px)
    even = open_px * (1 + side * opening_fee) / (1 - side * FEE)
    return dict(gross=gross, fees=fees, exit_fee=qty * close_px * FEE, net=gross - fees, even=even)
