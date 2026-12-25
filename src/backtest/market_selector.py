"""Price-only candidates and an abstaining, cost-aware paper policy."""
from collections import defaultdict
from math import fsum, isfinite, log, sqrt
from statistics import stdev

from src.trading.paper_watch import HOUR, technicals

COINS = ("BTC", "ETH", "SOL")
WINDOW = 365 * 24 * HOUR
MIN_TRADES = 30
FLOOR_BPS = 5.
EFFICIENCY = .20
ARMS = ("sma", "momentum", "regime", "selector", "cost", "walk")
DIRECTION = {"sma": 1, "breakout": 1, "breakdown": -1}


def observe(closes, at):
    """Exactly 49 closed hourly levels. No entry candle or trade outcome."""
    if (at % HOUR or len(closes) != 49
            or any(not isfinite(x) or x <= 0 for x in closes)):
        raise ValueError("expected 49 completed hourly closes")
    price = closes[-1]
    fast = fsum(closes[-24:]) / 24
    slow = fsum(closes[1:]) / 48
    path = fsum(abs(log(b/a)) for a, b in zip(closes, closes[1:]))
    efficiency = log(price / closes[0]) / path if path else 0.
    if price > fast > slow and efficiency >= EFFICIENCY:
        regime = "uptrend"
    elif price < fast < slow and efficiency <= -EFFICIENCY:
        regime = "downtrend"
    elif price > fast and fast <= slow:
        regime = "recovery"
    else:
        regime = "sideways"
    prior = closes[-25:-1]
    cross = prior[-1] <= fsum(prior) / 24 and price > fast
    momentum = "breakout" if price > max(prior) else "breakdown" if price < min(prior) else None
    factor = technicals(closes, at)["factor"] if cross or momentum else 1.
    return dict(at=at, regime=regime, price=price, sma24=fast, sma48=slow,
                efficiency=efficiency, cross=cross, momentum=momentum, factor=factor)


def fit(labels, cutoff, *, minimum=MIN_TRADES):
    """Train from non-overlapping trades per source and coin, never unrealized P&L."""
    groups = defaultdict(list)
    latest = None
    for item in labels:
        start, end = item["at"], item["end"]
        if not start <= end < cutoff or not isfinite(item["net_bps"]):
            raise ValueError("invalid or unfinished training trade")
        if start < cutoff - WINDOW:
            continue
        groups[item["key"]].append(item["net_bps"])
        latest = end if latest is None else max(latest, end)
    estimates = {}
    for key, sample in sorted(groups.items()):
        n = len(sample)
        mean = fsum(sample) / n
        # A deliberately conservative ranking adjustment, not a confidence interval.
        score = mean - .5 * stdev(sample) / sqrt(n) if n >= minimum else None
        estimates[key] = dict(n=n, mean_bps=mean, score_bps=score)
    return dict(cutoff=cutoff, last_exit=latest, estimates=estimates)


def decide(row, arm, model=None, *, minimum=MIN_TRADES, floor_bps=FLOOR_BPS):
    """One action or cash. Only a current candidate can win the comparison."""
    regime, momentum = row["regime"], row["momentum"]
    sma = "sma" if row["cross"] else None
    if arm == "sma":
        return sma
    if arm == "momentum":
        return momentum
    if arm not in ARMS:
        raise ValueError("unknown policy")
    if regime not in ("uptrend", "recovery"):
        sma = None
    if arm == "regime":
        return sma
    leader = {"uptrend": "breakout", "downtrend": "breakdown"}.get(regime)
    aligned = momentum if momentum == leader else None
    fixed = sma if regime == "recovery" else aligned
    if arm == "selector":
        return fixed
    if not model or model["cutoff"] > row["at"]:
        raise ValueError("missing or future calibration")
    # Frozen cost test follows the fixed router; rolling selection can also
    # take a trend pullback crossover when it has enough recent evidence.
    choices = (fixed,) if arm == "cost" else (aligned, sma)
    best, floor = None, floor_bps
    for name in choices:
        if name:
            value = model["estimates"].get(regime + ":" + name, {})
            score = value.get("score_bps")
            if value.get("n", 0) >= minimum and score is not None and isfinite(score) and score >= floor:
                best, floor = name, score
    return best
