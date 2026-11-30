# TSLA daily pullback research

**Decision: not qualified.** No orders were placed; live and paper
execution remain unchanged.

Transfer the unchanged [SPY next-session pullback rule](stock-pullback-holdout.md)
to TSLA without choosing a new filter. TSLA must be above a rising
50-session average, close back over its 10-session average after a
pullback, and find a next-morning quote that satisfies the original
spread, chase and reward-to-risk filters. The exit rules and single
$75 budget are unchanged. Price data is from completed IEX daily bars
with a raw-versus-split check; fills use
[Alpaca's historical consolidated quote feed](https://docs.alpaca.markets/us/reference/stockquotesingle-1).
Quotes are an execution proxy, not routed broker fills.

Calibration: June 2 through December 31, 2025. Historical holdout:
January 2 through August 31, 2026. The source and both windows were
pinned before requesting data. The two periods do not overlap; neither
constitutes prospective evidence. All 32 requested quote windows were
captured. Cash is $0. Passive uses the same $75 notional after modeled
costs.

| Window | Sessions / signals | Stress trades / wins | Base net | Stress net | Stress passive |
|---|---:|---:|---:|---:|---:|
| Calibration | 148 / 11 | 5 / 2 | -$3.04 | -$3.85 | +$23.01 |
| Holdout | 166 / 4 | 1 / 0 | -$0.96 | -$1.12 | -$16.94 |

The more adverse combined case closed one trade per window and also
lost (-$3.72 and -$1.57 respectively). In the holdout, two signals
missed the entry filter and one was blocked by the occupied sleeve.
The one trade held for ten sessions. The forced outage left it unresolved,
with no invented sale. Losing less than passive TSLA in one window is
not a positive edge. Too few trades cleared the filters to justify
retuning or promotion.
