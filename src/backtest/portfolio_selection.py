"""Monday-only strategy candidates and quarterly selection for a shared research account."""
from datetime import UTC, datetime
from itertools import combinations
from math import fsum, log, sqrt
from statistics import correlation, stdev
from typing import NamedTuple

from src.backtest.direction_pair import direction
from src.backtest.exit_protection import WEEK, signal
from src.backtest.lower_turnover import daily, returns, utc
from src.backtest.shared_portfolio import POLICIES, SELECTED, SYMBOLS

TRAIN = 52
MIN_ACTIVE = 6
VOL_TARGET = .015
MAX_GROSS = .60
MAX_ASSET = .25
CONFIDENCE_RISK = .0125
CANDIDATES = {"trend": ("direction", "trail", "adaptive", "both"), "range": ("fade", "pair")}
REPORT = ("quarter", "selected", "risk", "fade", "pair", "regime", "mix", "walk")
CASH = "cash"


class Order(NamedTuple):
    asset: str
    side: int
    weight: float
    rule: str
    days: int


def corr(a, b):
    return correlation(a, b) if min(len(set(a)), len(set(b))) > 1 else 0.


def risk_weights(sides, moves, sigma, strength, days):
    """Forecast heat from completed daily data. Do not assume offsets are reliable."""
    raw = {s: min(MAX_ASSET, CONFIDENCE_RISK * strength[s] / (sigma[s] * sqrt(days)))
           for s in sides if sigma[s] > 0}
    if not raw:
        return {}
    loads = {s: w * sigma[s] for s, w in raw.items()}
    var = fsum(v * v for v in loads.values())
    for a, b in combinations(raw, 2):
        rho = sides[a] * sides[b] * corr(moves[a], moves[b])
        var += 2 * max(0., rho) * loads[a] * loads[b]
    multiplier = min(1., MAX_GROSS / fsum(raw.values()), VOL_TARGET / sqrt(days * var))
    return {s: w * multiplier for s, w in raw.items()}


def candidates(prices, t):
    """No reference to entry bars, P&L or prior leaders in the walk-forward menu."""
    moves, sigma, stats, sides, fade = {}, {}, {}, {}, {}
    fast_market = 0
    for s in SYMBOLS:
        data = prices[s]
        changes = moves[s] = returns(daily(data, t))
        fast, slow = stdev(changes[-7:]), stdev(changes)
        sigma[s] = max(fast, slow)
        features = stats[s] = direction(data, t)
        fast_market += fast > 1.5 * slow or abs(changes[-1]) > 2.5 * slow
        p = signal(data, t, s)
        if p and sigma[s] > 0:
            sides[s] = int(p.weights[s])
        impulse = sum(changes[-2:])
        if (sigma[s] > 0 and abs(features["efficiency"]) < .25
                and abs(impulse) >= 1.5 * sqrt(2) * sigma[s]):
            fade[s] = -1 if impulse > 0 else 1

    votes = sum(1 if sum(x) > 0 else -1 if sum(x) < 0 else 0 for x in moves.values())
    consensus = 1 if votes > 0 else -1 if votes < 0 else 0
    aligned = {s: side for s, side in sides.items() if side == consensus}
    regime = "shock" if fast_market >= 2 else "trend" if aligned else "range"
    strength = {s: min(1.5, .75 + abs(stats[s]["efficiency"])) for s in SYMBOLS}
    weights = risk_weights(sides, moves, sigma, strength, 7)
    filtered = risk_weights(aligned, moves, sigma, strength, 7)
    simple = risk_weights(fade, moves, sigma, dict.fromkeys(SYMBOLS, 1.), 2)
    menus = {CASH: [], "fade": [Order(s, fade[s], w, "direction", 2) for s, w in simple.items()]}
    for name, allocation in (("quarter", POLICIES["quarter"][1]),
                             ("selected", POLICIES["selected"][1]), ("risk", weights)):
        menus[name] = [Order(s, sides[s], allocation[s], SELECTED[s], 7) for s in sides]

    # Dollar-neutral convergence; no outright directional position if either leg is unavailable.
    lag, _, lead = sorted(SYMBOLS, key=lambda s: sum(moves[s][-7:]))
    spread = [x - y for x, y in zip(moves[lead], moves[lag], strict=True)]
    menus["pair"] = []
    if (corr(moves[lag], moves[lead]) >= .5 and stdev(spread) > 0
            and sum(spread[-7:]) >= 1.5 * sqrt(7) * stdev(spread)):
        size = min(risk_weights({lag: 1, lead: -1}, moves, sigma, dict.fromkeys(SYMBOLS, 1.), 3).values())
        menus["pair"] = [Order(lag, 1, size, "direction", 3), Order(lead, -1, size, "direction", 3)]
    for name in ("regime", *CANDIDATES["trend"]):
        menus[name] = [Order(s, aligned[s], w, SELECTED[s] if name == "regime" else name, 7)
                       for s, w in filtered.items()] if regime == "trend" else []
    menus["mix"] = (menus["regime"] if regime != "range" else menus["fade"] or menus["pair"])
    return regime, menus


def quarter(t):
    dt = datetime.fromtimestamp(t / 1000, UTC)
    return dt.year, (dt.month - 1) // 3


def choose(history, cutoff):
    """Input is past-only. No fitting on the current quarter or unfinished weekly labels."""
    sample = history[-TRAIN:]
    if any(w + WEEK > cutoff for w, _, _ in sample) or any(
            b[0] - a[0] != WEEK for a, b in zip(sample, sample[1:])):
        raise ValueError("noncausal or discontinuous training tape")
    chosen, scores = {}, {}
    for regime, arms in CANDIDATES.items():
        chosen[regime] = CASH
        scores[regime] = {}
        if len(sample) < TRAIN:
            continue
        best = 0.
        for name in arms:
            equity = peak = 1.
            dd = active = 0
            for _, state, outcomes in sample:
                if state != regime:
                    continue
                r, high, low, inside, traded = outcomes[name]
                active += traded
                dd = max(dd, inside, 1 - equity * low / peak)
                peak = max(peak, equity * high)
                equity *= r
            score = log(equity) / max(.03, dd)
            scores[regime][name] = {"active": active, "score": score}
            if active >= MIN_ACTIVE and score > best:
                best, chosen[regime] = score, name
    return {"at": utc(cutoff), "start": utc(sample[0][0]) if sample else None,
            "through_exclusive": utc(sample[-1][0] + WEEK) if sample else None,
            "weeks": len(sample), "scores": scores, "chosen": chosen}
