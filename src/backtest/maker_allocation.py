"""Fixed market specialists and timing rules, fitted only on completed reference trades."""
from src.backtest.market_selector import DIRECTION, MIN_TRADES, WINDOW, decide, fit


def regime(row):
    # The factor on eligible observations is 0.5% divided by trailing hourly sigma.
    if row["factor"] <= .625:
        return "volatile"
    return "trend" if row["regime"] in ("uptrend", "downtrend") else "range"


def train(records, cutoff):
    closed = [r for r in records if r["at"] >= cutoff - WINDOW and r["end"] < cutoff]
    by_market = [dict(r, key=r["market"] + ":" + r["key"].split(":")[1]) for r in closed]
    return dict(cutoff=cutoff, pooled=fit(closed, cutoff), specialist=fit(by_market, cutoff))


def choose(row, models):
    pooled = decide(row, "walk", models["pooled"])
    market = regime(row)
    if market == "range":
        candidate = "sma" if row["cross"] else None
    else:
        aligned = {"uptrend": "breakout", "downtrend": "breakdown"}.get(row["regime"])
        candidate = aligned if row["momentum"] == aligned else None
    model = models["specialist"]
    if model["cutoff"] > row["at"]:
        raise ValueError("future market model")
    if candidate:
        stat = model["estimates"].get(market + ":" + candidate, {})
        threshold = 10 if market == "volatile" else 5
        if stat.get("n", 0) < MIN_TRADES or stat["score_bps"] < threshold:
            candidate = None
    return dict(pooled=pooled, specialist=candidate, market=market,
                sma=decide(row, "sma"), momentum=decide(row, "momentum"))


def pullback(side, reference, closed):
    # Wait for a modest move against the signal, measured before posting.
    return .0005 <= DIRECTION[side] * (reference - closed) / reference <= .005
