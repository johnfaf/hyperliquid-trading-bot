"""Evaluate prospective BTC/ETH decisions at captured quotes. No broker interface."""

from collections import Counter
from math import fsum, isfinite

from src.backtest.candle_exit_replay import Bar
from src.backtest.slow_trend_study import (
    BAR,
    HOLD,
    HOUR,
    SLOPE,
    SLEEVE,
    TREND,
    features,
)

PROTOCOL = "slow_trend_quote_shadow_v1"
COINS = ("BTC", "ETH")
CONTEXT_BARS = TREND + SLOPE
SLOT_MS = 90_000
QUOTE_AGE_MS = 5_000
FEE = 0.00045
STRESS = 0.0012


def read_feature_input(rows, coin, slot):
    normalized = []
    for row in rows:
        t = row["t"]
        o, h, low, c, v = (float(row[k]) for k in "ohlcv")
        if (
            type(t) is not int
            or row["T"] != t + BAR - 1
            or row["s"] != coin
            or row["i"] != "4h"
            or not all(map(isfinite, (o, h, low, c, v)))
            or not 0 < low <= min(o, c)
            or h < max(o, c)
            or v < 0
        ):
            raise ValueError("invalid completed candle payload")
        normalized.append(Bar(t, o, h, low, c, v))
    normalized.sort(key=lambda b: b.t)
    if [b.t for b in normalized] != list(range(slot - CONTEXT_BARS * BAR, slot, BAR)):
        raise ValueError("missing, duplicated, or future candle")
    return normalized


def setup(bars):
    side, direction, prior_range = features(bars)[-1]
    return {
        "signal": side,
        "trend": direction,
        "prior_range_fraction": prior_range,
        "close": bars[-1].close,
        "last_closed_ms": bars[-1].t + BAR,
    }


def read_quote(payload, coin, slot, decision_received, received):
    when = payload["time"]
    if (
        type(when) is not int
        or payload["coin"] != coin
        or not slot <= decision_received <= when <= received
        or received > slot + SLOT_MS
        or received - when > QUOTE_AGE_MS
    ):
        raise ValueError("outside contemporaneous quote window")
    bid, ask = payload["levels"][0][0], payload["levels"][1][0]
    bp, ap, bs, az = (float(x) for x in (bid["px"], ask["px"], bid["sz"], ask["sz"]))
    if not all(isfinite(x) and x > 0 for x in (bp, ap, bs, az)) or bp > ap:
        raise ValueError("unusable top of book")
    return {
        "exchange_ms": when,
        "received_ms": received,
        "bid": bp,
        "ask": ap,
        "bid_size": bs,
        "ask_size": az,
    }


def book_price(quote, side):
    return (
        (quote["ask"], quote["ask_size"])
        if side == 1
        else (quote["bid"], quote["bid_size"])
    )


def execution(entry, exit_, side, payments, extra):
    buy, depth = book_price(entry, side)
    sell, exit_depth = book_price(exit_, -side)
    buy *= 1 + side * extra
    sell *= 1 - side * extra
    qty = SLEEVE / (buy * (1 + FEE))
    if depth < qty or exit_depth < qty:
        return None
    mid = (entry["ask"] + entry["bid"]) / 2
    end_mid = (exit_["ask"] + exit_["bid"]) / 2
    fee = qty * (buy + sell) * FEE
    start, end = entry["received_ms"], exit_["received_ms"]
    required = range(start // HOUR * HOUR, end // HOUR * HOUR + HOUR, HOUR)
    complete = all(t in payments for t in required)
    funding = (
        fsum(
            side * rate * qty * mid
            for t in required
            if t in payments
            for observed, rate in (payments[t],)
            if start <= observed < end
        )
        if complete
        else None
    )
    gross = qty * side * (sell - buy)
    mid_move = qty * side * (end_mid - mid)
    return {
        "entry_px": buy,
        "exit_px": sell,
        "quantity": qty,
        "mid_move": mid_move,
        "spread_and_extra_cost": mid_move - gross,
        "fees": fee,
        "funding": funding,
        "net": gross - fee - funding if complete else None,
    }


def replay(observations, payments, start, last, end):
    """Use only the registered slot's quote. Missing exits freeze the virtual sleeve."""
    coverage = Counter()
    trace = []
    position = None
    for slot in range(start, last + 1, BAR):
        row = observations.get(slot, {})
        side = row.get("signal")
        quote = row.get("quote")
        coverage["expected_slots"] += 1
        coverage["recorded_slots"] += int(bool(row))
        coverage["usable_books"] += int(quote is not None)
        coverage["unmeasured_signals"] += int(side is None)
        coverage["signals"] += int(side in (-1, 1))
        if position:
            entry_slot, direction, entered, qty = position
            exit_slot = entry_slot + HOLD * BAR
            if slot >= exit_slot:
                valid = quote is not None and book_price(quote, -direction)[1] >= qty
                if slot == exit_slot and valid:
                    base = execution(entered, quote, direction, payments, 0.0)
                    stress = execution(entered, quote, direction, payments, STRESS)
                    trace.append(
                        {
                            "state": "exit_observed",
                            "entry_slot": entry_slot,
                            "exit_slot": slot,
                            "side": direction,
                            "entry": entered,
                            "exit": quote,
                            "quoted": base,
                            "stress": stress,
                        }
                    )
                    position = None
                elif slot == exit_slot:
                    trace.append(
                        {
                            "state": "unresolved_exit",
                            "entry_slot": entry_slot,
                            "exit_slot": slot,
                            "side": direction,
                            "reason": "missing_or_thin_scheduled_book",
                        }
                    )
            if side in (-1, 1):
                coverage["blocked_signals"] += 1
            continue
        if side not in (-1, 1):
            continue
        if slot + HOLD * BAR >= end:
            coverage["outside_full_horizon"] += 1
            continue
        if quote is None:
            coverage["missed_entries"] += 1
            continue
        price, depth = book_price(quote, side)
        sized = SLEEVE / (price * (1 + FEE))
        if depth < sized:
            coverage["missed_entries"] += 1
            continue
        position = (slot, side, quote, sized)
        trace.append(
            {"state": "entry_observed", "slot": slot, "side": side, "quote": quote}
        )
    closes = [row for row in trace if row["state"] == "exit_observed"]
    unknown_exit = any(row["state"] == "unresolved_exit" for row in trace)
    data = {}
    for case in ("quoted", "stress"):
        priced = [
            r[case]
            for r in closes
            if r[case] is not None and r[case]["net"] is not None
        ]
        values = [r["net"] for r in priced]
        subtotal = fsum(values)
        complete = bool(values) and len(values) == len(closes) and not unknown_exit
        data[case] = {
            "priced_closes": len(values),
            "wins": sum(p > 0 for p in values),
            "realized_subtotal": subtotal if values else None,
            "net_closed": subtotal if complete else None,
            "attribution": {
                key: fsum(r[key] for r in priced)
                for key in (
                    "mid_move",
                    "spread_and_extra_cost",
                    "fees",
                    "funding",
                )
            }
            if priced
            else None,
        }
    return {
        "coverage": dict(coverage),
        "exits_observed": len(closes),
        "open_sleeve": position is not None,
        "unresolved_exit": unknown_exit,
        "awaiting_funding": sum(r["quoted"]["net"] is None for r in closes),
        "results": data,
    }, trace
