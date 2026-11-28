# Slow trend research: BTC and ETH perpetuals

**Decision: reject for promotion.** The slower rule produced winning trades.
BTC still lost after costs, and ETH's small positive result disappeared
without its best trade. Neither qualifies for automatic paper or live entry.

## Research Design

- Academic work documents time-series momentum in [traditional futures](https://pages.stern.nyu.edu/~lpederse/papers/TimeSeriesMomentum.pdf)
  and [historical cryptocurrencies](https://www.nber.org/system/files/working_papers/w24877/w24877.pdf).
  That gives a reason to test trend persistence, not evidence for this
  exact channel, filter, or holding period.
- Market data: four-hour Hyperliquid BTC and ETH perpetual candles and
  recorded hourly funding. Warm-up starts October 1, 2024 UTC. The
  calibration window is November 15, 2024 through November 14, 2025;
  the chronological historical holdout is November 15, 2025 through
  November 14, 2026. These are historical folds, not new forward data.
- Go long on a completed close above the preceding 30 bars' highest high
  when price is above its 180-bar (30-day) average and that average is
  higher than 60 bars (10 days) earlier. Mirror for shorts. Enter at the
  next four-hour opening-price proxy; exit at the opening-price proxy
  48 hours later. Use one fee-inclusive $75 sleeve per independent
  experiment, no compounding, and no other exits. Exclude overlaps and
  trades whose full horizon would cross the fold boundary.
- Fees are modeled at 4.5 bp per side from the
  [Hyperliquid base perpetual fee schedule](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees).
  Market execution is charged 5 bp adverse price movement per leg in base
  and 12 bp in stress. Include recorded funding rates using four-hour
  opens as a proxy for the unavailable historical oracle prices. Delayed
  exchange timestamps are retained; capture rejects missing or conflicting
  hourly records. These are modeled fills, not order-book or routing proof.
- Benchmark against cash and passive long exposure on the same sleeve
  with modeled fees and funding. Compare matched signals to earlier
  no-signal windows on the same asset, UTC slot, trend backdrop, and
  similar trailing ranges. Controls use the same direction and costs,
  must close before the signal, and do not overlap other selected windows.
  The two-week moving-block bands are exploratory, not prospective proof.
- Dates, rule and code are locked before data collection. No parameter,
  side, asset or regime was selected from the holdout. ETH is a correlated
  robustness check, not a statistically independent confirmation.

## Results

All figures are per $75 sleeve. BTC and ETH were separate experiments,
not a portfolio. The passive benchmark is the corresponding long perpetual
suited to this instrument comparison, not a spot return.

| Window and market | Wins / closed, stress | Gross net before all costs | Base net | Stress net | Stress passive |
|---|---:|---:|---:|---:|---:|
| Calibration BTC | 14 / 38 | -$2.88 | -$9.47 | -$13.50 | -$5.23 |
| Calibration ETH | 16 / 38 | +$26.59 | +$18.57 | +$14.55 | -$6.81 |
| Holdout BTC | 15 / 36 | +$2.41 | -$2.76 | -$6.53 | -$26.65 |
| Holdout ETH | 13 / 37 | +$9.64 | +$4.28 | +$0.41 | -$34.67 |

| Holdout at stressed costs | BTC | ETH |
|---|---:|---:|
| Win rate | 41.7% | 35.1% |
| Average winner / loser | +$2.26 / -$1.93 | +$3.45 / -$1.85 |
| Net long / short | -$4.75 / -$1.78 | -$5.95 / +$6.36 |
| Profit factor | 0.84 | 1.01 |
| Net without largest winner | -$12.58 | -$10.34 |
| Closed-trade drawdown | $26.08 | $18.91 |
| Matched pairs / incremental net | 23 / -$2.75 | 23 / +$10.85 |
| Exploratory net band | -$46.37 to +$29.93 | -$37.87 to +$38.02 |

BTC shows weak gross direction and negative net in both test regimes.
ETH beat cash by only $0.41 over the holdout year before infrastructure
costs. ETH shorts were positive in the holdout but negative in calibration
(-$2.13), and their holdout net drops to -$1.50 without their largest
short winner. That subgroup is a diagnostic; do not switch to ETH shorts
using the same inspected sample.

The fixed gate required positive BTC calibration, at least 30 BTC closes
and 20 matched pairs, stressed BTC net above cash and passive after removing
the best trade, positive BTC results in at least three quarters, positive
lower bounds for BTC net and matched lift, and positive ETH net without
its best trade. Only the BTC sample-size requirement passed. Closed-trade
drawdown does not capture intratrade risk. Costs of operating the bot are
not deducted from these trade-level results.

## Next Research Question

Do less extended entries preserve any trend persistence and reduce
execution costs? Freeze one trend-pullback or delayed-confirmation rule
before opening another data window. Require better net results than cash,
the current breakout, and a comparable no-signal control, and check that
the result does not rely on a single winner. Do not tune this holdout.

Run `python -I -B scripts/run_slow_trend_study.py --state-dir /private/trend-study`
with an existing dedicated state directory. Use `--offline` with the
sealed `study.sqlite3` to reproduce `latest.json` and `trades.json`
without querying the exchange. No orders, schedules, or strategy settings
are changed by this tool.
