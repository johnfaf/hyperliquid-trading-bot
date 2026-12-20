"""Predeclared portfolio overlays, using only completed price changes and risk labels."""
from itertools import combinations
from math import ceil, fsum, sqrt
from statistics import stdev

from src.backtest.direction_pair import direction
from src.backtest.exit_protection import WEEK
from src.backtest.lower_turnover import daily, returns
from src.backtest.portfolio_regime import allocate
from src.backtest.portfolio_selection import Order, corr
from src.backtest.shared_portfolio import SYMBOLS

CONTROL = "eth"
PRIMARY = "blend"
ARMS = ("combined_off", CONTROL, "asymmetric", "forecast", "relative", "reversion",
        "diversified", PRIMARY, "cautious")
LOOKBACK = 104
MIN_ACTIVE = 12
BUDGET = .04
TIGHT = .015


def alternatives(moves, efficiency, regime):
    """Unlevered spread convergence or a two-day reversal. No doubling down on an open trend."""
    if regime != "range":
        return [], []
    lag, _, lead = sorted(SYMBOLS, key=lambda s: fsum(moves[s][-7:]))
    spread = [x - y for x, y in zip(moves[lead], moves[lag], strict=True)]
    pair = []
    if (corr(moves[lag], moves[lead]) >= .5 and stdev(spread) > 0
            and fsum(spread[-7:]) >= 1.5 * sqrt(7) * stdev(spread)):
        pair = [Order(lag, 1, .25, "direction", 3), Order(lead, -1, .25, "direction", 3)]
    fade = []
    for s in SYMBOLS:
        impulse = fsum(moves[s][-2:])
        sigma = stdev(moves[s])
        if sigma > 0 and abs(efficiency[s]) < .25 and abs(impulse) >= 1.5 * sqrt(2) * sigma:
            fade.append(Order(s, -1 if impulse > 0 else 1, .2, "direction", 2))
    return pair, fade


def directional(legs, state):
    """Full short and hedge allocations. Longs need persistent and broad confirmation."""
    confirmed = state["persistent"] == 1 and state["votes"].count(1) >= 5
    return [p._replace(weight=p.weight * .5) if p.side == 1 and not confirmed else p for p in legs]


def heat(legs, moves):
    """Volatility in portfolio units. No credit for negative covariance."""
    risks = {}
    for p in legs:
        r = moves[p.asset]
        sigma = .005 if p.rule == "basis" else max(stdev(r), stdev(r[-7:]))
        risks[p.asset] = p.weight * sigma * sqrt(p.days)
    variance = fsum(x * x for x in risks.values())
    for a, b in combinations(legs, 2):
        if "basis" not in (a.rule, b.rule):
            rho = corr(moves[a.asset], moves[b.asset]) * a.side * b.side
            variance += 2 * max(0., rho) * risks[a.asset] * risks[b.asset]
    return sqrt(variance)


def calibration(labels, w):
    """Estimate the 80th percentile of realized intraweek drawdown per unit of advance risk."""
    recent = labels[-LOOKBACK:]
    if any(t + WEEK > w for t, _ in recent) or any(
            b[0] != a[0] + WEEK for a, b in zip(recent, recent[1:])) or (recent and recent[-1][0] + WEEK != w):
        raise ValueError("non-causal or incomplete risk training window")
    ratios = sorted(r for _, r in recent if r is not None)
    count = len(ratios)
    # No fitted labels at inception. A conservative prior prevents full-size cold starts.
    return (max(1., ratios[ceil(.8 * count) - 1]) if count >= MIN_ACTIVE else 2.), count


def resize(legs, risk, budget):
    if risk < 0 or budget <= 0:
        raise ValueError("invalid risk budget")
    fraction = min(1., budget / risk) if risk else 1.
    return [p._replace(weight=p.weight * fraction) for p in legs]


def decide(w, prices, state, labels):
    moves = {s: returns(daily(prices[s], w)) for s in SYMBOLS}
    efficiency = {s: direction(prices[s], w)["efficiency"] for s in SYMBOLS}
    pair, fade = alternatives(moves, efficiency, state["regime"])
    base = allocate(CONTROL, state)
    asym = directional(base, state)
    # Only use the complementary book in weeks that would otherwise be fully idle.
    extra = pair or fade
    combined = asym or extra
    multiplier, count = calibration(labels, w)
    scale = heat(base, moves)
    risk = multiplier * scale
    blended = multiplier * heat(combined, moves)
    legs = {"combined_off": allocate("combined_off", state), CONTROL: base, "asymmetric": asym,
            "forecast": resize(base, risk, BUDGET), "relative": pair, "reversion": fade,
            "diversified": base or extra, PRIMARY: resize(combined, blended, BUDGET),
            "cautious": resize(combined, blended, TIGHT)}
    return {"legs": legs, "regime": state["regime"], "samples": count, "multiplier": multiplier,
            "base_heat": scale, "forecast": risk, "blend_forecast": blended}
