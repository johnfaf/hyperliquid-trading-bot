"""Fixed, monthly paper challengers. No account state or order submission."""
from src.backtest.market_selector import COINS, FLOOR_BPS, HOUR, WINDOW, decide, fit

RECENT = 90 * 24 * HOUR
MIN_RECENT = 12
RECENT_FLOOR = 10.
BASE = 750.
CEILING = 10000 / 3


def train(records, boundary):
    # All reference outcomes use taker costs, including those that train passive arms.
    by_coin = {c: [] for c in COINS}
    eligible = []
    for r in records:
        if r["at"] >= boundary - WINDOW and r["end"] < boundary:
            by_coin[r["coin"]].append(r)
            eligible.append(r)
    return dict(cutoff=boundary, pooled=fit(eligible, boundary),
                local={c: fit(rows, boundary) for c, rows in by_coin.items()},
                recent={c: fit((r for r in rows if r["at"] >= boundary - RECENT),
                               boundary, minimum=MIN_RECENT) for c, rows in by_coin.items()})


def select(row, coin, models):
    pooled = decide(row, "walk", models["pooled"])
    model = models["local"][coin]
    local = decide(row, "walk", model)
    extra = None
    cap = 0.
    if local:
        stats = model["estimates"][row["regime"] + ":" + local]
        confidence = min(1., (stats["score_bps"] - FLOOR_BPS) / 45) * min(1., stats["n"] / 90)
        cap = BASE + (CEILING - BASE) * confidence
    else:
        extra = decide(row, "walk", models["recent"][coin],
                       minimum=MIN_RECENT, floor_bps=RECENT_FLOOR)
        if extra:
            cap = BASE / 2
    return dict(pooled=pooled, local=local, extra=extra, fraction=cap / CEILING * row["factor"],
                sma=decide(row, "sma"), momentum=decide(row, "momentum"))
