"""One cash account across simultaneous BTC, ETH and SOL weekly signals."""
from calendar import monthrange
from datetime import UTC, datetime
from itertools import combinations
from math import floor, fsum, sqrt
from statistics import correlation

from src.backtest.exit_protection import (
    ARMS, BLOCK, CAPITAL, COSTS, DAY, FEE_BPS, SLIPPAGE_BPS, STEP, WEEK,
    Trail, advance, settlements, signal, width,
)
from src.backtest.lower_turnover import Candle, daily, returns, utc

SYMBOLS = tuple(COSTS)
SELECTED = {"BTC": "adaptive", "ETH": "direction", "SOL": "both"}
EQUAL = dict.fromkeys(SYMBOLS, 1 / 3)
REDUCED = {"BTC": .2, "ETH": .2, "SOL": .1}
# Only signaled seats are used. Never redistribute an idle allocation.
POLICIES = {
    "weekly": (dict.fromkeys(SYMBOLS, "direction"), EQUAL),
    "fixed": (dict.fromkeys(SYMBOLS, "trail"), EQUAL),
    "selected": (SELECTED, EQUAL),
    "half": (SELECTED, dict.fromkeys(SYMBOLS, 1 / 6)),
    "reduced": (SELECTED, REDUCED),
    "quarter": (SELECTED, {k: v / 2 for k, v in REDUCED.items()}),
    "guarded": (SELECTED, REDUCED),
}
TARGET = .02
SOFT = .04
HALT = .08
MONTHLY = 20.
FEE = FEE_BPS / 1e4


def bills(start, count):
    origin = datetime.fromtimestamp(start / 1000, UTC)
    dates = []
    for offset in range(count):
        year, index = divmod(origin.year * 12 + origin.month - 1 + offset, 12)
        day = min(origin.day, monthrange(year, index + 1)[1])
        dates.append(int(origin.replace(year=year, month=index + 1, day=day).timestamp()) * 1000)
    return dates


def history(tapes, w):
    return {s: {"days": [tapes[s][w - i * DAY - STEP].close for i in range(30, -1, -1)],
                "blocks": [tapes[s][w - i * BLOCK - STEP].close for i in range(6, -1, -1)]}
            for s in SYMBOLS}


def opportunities(w, inputs):
    selected, moves, pairs = {}, {}, {}
    for s in SYMBOLS:
        days, blocks = inputs[s]["days"], inputs[s]["blocks"]
        if len(days) != 31 or len(blocks) != 7 or [blocks[0], blocks[-1]] != days[-2:]:
            raise ValueError("inconsistent warmup")
        prices = {w - (30 - i) * DAY - STEP: Candle(x, x, x, x) for i, x in enumerate(days)}
        p = signal(prices, w, s)
        if p:
            selected[s] = {"side": p.weights[s], "sigma": max(p.features["vol_7d"], p.features["vol_30d"]),
                           "blocks": blocks}
            moves[s] = returns(daily(prices, w))
    for a, b in combinations(selected, 2):
        pairs[a + b] = correlation(moves[a], moves[b]) if min(len(set(moves[x])) for x in (a, b)) > 1 else 1.
    return selected, pairs


def allocate(policy, signals, pairs, loss):
    weights = {s: POLICIES[policy][1][s] for s in SYMBOLS if s in signals}
    if policy == "guarded" and weights:
        risk = {s: weights[s] * signals[s]["sigma"] for s in weights}
        # Never credit negative covariance as a guaranteed hedge.
        variance = fsum(x * x for x in risk.values())
        for a, b in combinations(weights, 2):
            rho = pairs[a + b] * signals[a]["side"] * signals[b]["side"]
            variance += 2 * risk[a] * risk[b] * max(0., rho)
        multiplier = min(1., TARGET / sqrt(7 * variance)) if variance else 1.
        multiplier *= min(1., max(0., (HALT - loss) / (HALT - SOFT)))
        weights = {s: w * multiplier for s, w in weights.items() if w * multiplier > 0}
    if not 0 <= fsum(weights.values()) <= 1.:
        raise ValueError("invalid gross allocation")
    return weights


def new_book(policy, mode, dates):
    return {"policy": policy, "mode": mode, "cash": CAPITAL, "peak": CAPITAL, "dd": 0.,
            "halted": None, "bills": dates[:], "paid": 0., "positions": {}, "max_used": 0.,
            "dd_at": None, "max_open": 0}


def mark(book, at, best, worst):
    book["peak"] = max(book["peak"], best)
    loss = 1 - worst / book["peak"]
    if loss > book["dd"]:
        book.update(dd=loss, dd_at=at)
    if worst <= 0:
        raise ValueError("depleted account")


def charge(book, t):
    while book["bills"] and book["bills"][0] <= t:
        book["bills"].pop(0)
        book["cash"] -= MONTHLY
        book["paid"] += MONTHLY
        if not book["positions"]:
            mark(book, t, book["cash"], book["cash"])


def begin(book, w, signals, pairs):
    if book["positions"]:
        raise ValueError("overlapping weekly cohorts")
    charge(book, w)
    loss = 1 - book["cash"] / book["peak"]
    if book["policy"] == "guarded" and loss >= HALT and book["halted"] is None:
        book["halted"] = w
    if book["halted"] is not None:
        return {}
    weights = allocate(book["policy"], signals, pairs, loss)
    for s, weight in weights.items():
        sig = signals[s]
        book["positions"][s] = {**sig, "blocks": sig["blocks"][:], "week": w, "weight": weight,
                                "budget": book["cash"] * weight, "rule": POLICIES[book["policy"]][0][s],
                                "out": w + WEEK - STEP, "reason": "weekly", "carry": 0., "trail": Trail()}
    return weights


def enter(pos, s, mid, impact):
    sign = pos["side"]
    half, scale = COSTS[s]
    px = (mid + sign * half) * (1 + sign * impact)
    qty = floor(pos["budget"] / (px * (1 + FEE)) * scale) / scale
    slope = qty * (sign - FEE) * (1 - sign * impact)
    pos.update(anchor=mid, entry=px, qty=qty, slope=slope,
               constant=-qty * px * (sign + FEE) - slope * sign * half)
    return qty * px * (1 + FEE)


def close(pos, s, u, mid, impact):
    sign, qty, entry = pos["side"], pos["qty"], pos["entry"]
    half = COSTS[s][0]
    px = (mid - sign * half) * (1 - sign * impact)
    fees = qty * FEE * (entry + px)
    net = sign * qty * (px - entry) - fees - pos["carry"]
    return {"symbol": s, "signal": utc(pos["week"]), "side": sign, "weight": pos["weight"],
            "quantity": qty, "entry": entry, "exit": px, "exit_time": utc(u), "reason": pos["reason"],
            "gross": sign * qty * (mid - pos["anchor"]), "fees": fees, "spread": 2 * half * qty,
            "slippage": qty * (pos["anchor"] + mid) * impact, "funding": pos["carry"], "net": net}


def update_exit(pos, bar, u):
    style, early, _ = ARMS[pos["rule"]]
    if style == "none" or pos["out"] <= u + 2 * STEP:
        return
    sign, anchor = pos["side"], pos["anchor"]
    if "multiple" not in pos or u % BLOCK == 0:
        # The seven block closes end at the last completed 4h boundary.
        levels = {i * BLOCK - STEP: Candle(x, x, x, x) for i, x in enumerate(pos["blocks"])}
        pos["multiple"] = width(levels, 6 * BLOCK, sign) if style == "adaptive" else 1.
    state, reason = advance(Trail(*pos["trail"]), bar, sign, anchor,
                            pos["sigma"] * anchor, pos["multiple"], early)
    pos["trail"] = state
    if (u + STEP) % BLOCK == 0:
        pos["blocks"] = pos["blocks"][1:] + [bar.close]
    if reason:
        pos.update(out=u + 2 * STEP, reason=reason)


def step(book, u, bars, funding):
    """Process one completed interval, closing scheduled legs at its open before marking others."""
    charge(book, u)
    positions = book["positions"]
    impact = SLIPPAGE_BPS[book["mode"]] / 1e4
    used = 0.
    fills = []
    for s, pos in list(positions.items()):
        bar = bars[s]
        if u == pos["week"] + STEP:
            used += enter(pos, s, bar.open, impact)
            if not pos["qty"]:
                del positions[s]
                continue
        if s in funding:
            pos["carry"] += pos["side"] * pos["qty"] * bar.open * funding[s]
        if u == pos["out"]:
            trade = close(pos, s, u, bar.open, impact)
            fills.append(trade)
            book["cash"] += trade["net"]
            del positions[s]
    if used:
        if used > book["cash"] + 1e-7:
            raise ValueError("shared capital exceeded")
        book["max_used"] = max(book["max_used"], used / book["cash"])
        book["max_open"] = max(book["max_open"], len(positions))
    high = low = current = book["cash"]
    for s, pos in positions.items():
        bar = bars[s]
        m, c = pos["slope"], pos["constant"] - pos["carry"]
        high += c + m * (bar.high if m > 0 else bar.low)
        low += c + m * (bar.low if m > 0 else bar.high)
        current += c + m * bar.close
        update_exit(pos, bar, u)
    mark(book, u, high, low)
    if (book["policy"] == "guarded" and book["halted"] is None
            and current <= book["peak"] * (1 - HALT)):
        book["halted"] = u + STEP
        for pos in positions.values():
            if pos["out"] > u + 2 * STEP:
                pos.update(out=u + 2 * STEP, reason="portfolio_halt")
    return fills


def summarize(book, trades, weeks):
    if book["positions"] or book["bills"]:
        raise ValueError("account still open or unbilled")
    losses = -fsum(x["net"] for x in trades if x["net"] < 0)
    gains = fsum(x["net"] for x in trades if x["net"] > 0)
    if abs(CAPITAL + gains - losses - book["paid"] - book["cash"]) > 1e-6:
        raise ValueError("account did not reconcile")
    return {"balance": book["cash"], "hosting": book["paid"], "drawdown_pct": book["dd"] * 100,
            "worst_at": utc(book["dd_at"]) if book["dd_at"] else None,
            "halted": utc(book["halted"]) if book["halted"] else None,
            "peak_exposure_pct": book["max_used"] * 100, "max_open": book["max_open"],
            "trades": len(trades), "wins": sum(x["net"] > 0 for x in trades),
            "profit_factor": gains / losses if losses else None, "fills": trades, "weeks": weeks,
            "attribution": {s: fsum(x["net"] for x in trades if x["symbol"] == s) for s in SYMBOLS}}


def play(tapes, rates, cohort, policy, mode, dates, end, omit=()):
    book = new_book(policy, mode, dates)
    trades, weeks = [], []
    for w, signals, pairs in cohort:
        if w in omit:
            signals = {}
        weights = begin(book, w, signals, pairs)
        start_cash = book["cash"]
        if weights:
            grid = {s: set(settlements(s, w + STEP, w + WEEK - STEP)) for s in weights}
            for u in range(w + STEP, w + WEEK, STEP):
                active = book["positions"].keys()
                bars = {s: tapes[s][u] for s in active}
                funding = {s: rates[s][u] for s in active if u in grid[s]}
                trades.extend(step(book, u, bars, funding))
                if not book["positions"]:
                    break
        weeks.append({"week": utc(w), "balance": book["cash"], "weights": weights,
                      "net": book["cash"] - start_cash, "dd_pct": book["dd"] * 100})
    charge(book, end - 1)
    return summarize(book, trades, weeks)
