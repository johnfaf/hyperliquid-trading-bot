# BTC entry validation, protocol 1

**Decision: keep cash.** Not a trading signal. This is a one-time, offline
rejection screen. No new service, order interface, broker credentials,
worker configuration changes or reads from the two running BTC studies.

## Fixed experiment

Use SHA-256 checked [Binance public USD-M archives](https://github.com/binance/binance-public-data)
for BTCUSDT 1m, ETHUSDT 5m and BTCUSDT funding. Prices are not
Hyperliquid quotes. Require every bar and settlement, reject duplicate slots,
normalize funding stamps less than one minute late to their scheduled
eight-hour boundary, and lag their use in decisions by at least ten minutes.
Require 24 hours of warm-up before each year. The preflight checks inspect
data coverage, not strategy returns.

1. Write the source and data hashes, roles of the time windows and gates.
2. Use 2024 only to select at most one taker rule passing every gate;
   rank eligible rules by stressed net. If none passes, choose cash.
   Write the choice and evidence digests before loading 2025 for scoring.
3. Reject a nominee if it fails in 2025 or January-November 2026. Other
   rules are diagnostics only. These are historical checks, **not** untouched
   forward data. 2026 was already examined; December is excluded entirely.
   Every window and rule starts with its own $10,000 account. Do not add
   or compound the different rules or years together.
4. No outcome grants paper or live approval. Do not search alternative
   thresholds on these years after seeing the results.

### Rules

Check at :10 and :35 UTC (t). Use a confirmation candle [t, t+1 min)
and model a market entry at the next open. All ranges and returns below
end at t unless explicitly referring to the confirmation candle.
Use high-low ranges, and buy share of taker quote notional for flow.
No exit decision uses future prices. Reserve a single position per rule
until its exit, reject overlapping decisions and censor trades whose
exit reaches the next window. Keep counts of these exclusions.

| Rule | Condition | Exit |
| --- | --- | --- |
| Pressure short / long | Original 17 bp drop in 15 min, confirmation down 2 bp, at least 60% seller flow and modeled spread at most 1 bp. Same events, opposite sides. | t + 15 min |
| Exhaustion | 17 bp 15-min move, 60% confirming flow in that direction but price moves 2 bp against it in the confirmation minute. Fade the shock. | t + 15 min |
| Sweep | Confirmation breaches a prior hour extreme by over 2 bp and returns over 2 bp inside. Fade that side; skip double sweeps. | t + 15 min |
| Compression | Prior 15-min range under half the median of the preceding four ranges. Follow a close outside the range with 60% aligned flow. | t + 15 min |
| Relative strength | BTC outperforms ETH by at least 1 percentage point over 4h and BTC is up: long BTC. Mirror for shorts. No ETH leg. | entry + 4h |
| Funding fade | Oppose the sign of the most recent settled rate with magnitude at least 2 bp. | entry + 4h |
| Slow momentum | Follow a 24h BTC move of at least 2% with same-direction 4h return. | entry + 4h |

For the existing passive order diagnostic, reuse the historical high-cross
fill proxy in [the earlier comparison](btc-pressure-forward.md). No signal
is conditioned on which orders subsequently filled. Compare all eligible
posts with market shorts, separating selection (the negative of skipped
taker P&L) from the remaining execution and compounded sizing effect.
Also show gross short moves from **after** the order minute to the same
exit. These are outcome groups, never controls available at entry time.

### Accounting and rejection

Use 1x current equity including the opening fee, rounded down to 5 BTC
decimal places. Assume USD/USDT parity, $1 total spread, 1 or 4 bp adverse
impact per taker leg and [Hyperliquid base fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)
of 4.5 bp taker or 1.5 bp maker. At crossed Binance settlements apply
signed funding using the opening minute price as a mark proxy. These are
cost sensitivities, not reconstructions of either exchange's fills. Assumed
liquidity, next-open latency, queue position and impact are unverified.

The taker screen requires at least 100 trades across 30 active UTC days,
stressed profit above $20 per month of infrastructure (also after removing
the five largest positive dollar trades and resizing the remaining path),
profit factor over 1.25, marked drawdown under 10% and stressed return
divided by marked drawdown above both zero and the same ratio for a
passive long BTC perpetual. Drawdown includes taker exit costs and assumes
favorable then adverse extremes within each minute. The passive long
runs from the second to last minute opens of the window (one continuous
position, not the passive-entry short). Reported trading returns exclude
the fixed infrastructure cost; the gate separately requires covering it.

Require positive lower endpoints of exploratory 95% two-day block
resampling bands (1,000 draws) for average stressed net basis points per
trade and lift over the opposite side on identical timestamps. These are
not multiplicity-adjusted significance tests. Buy-and-hold, reverse, cash
and the old passive diagnostic are not additional candidates. Candle-only
data cannot establish execution quality, a safe leverage ratio or a
positive live expectancy.

## Reproduce

Run in a private scratch directory outside any worker or active study.
The capture command can resume partial downloads. The replay is offline
and refuses to overwrite an existing results directory.

```sh
python -B -m scripts.entry_validation_data "$ARCHIVES"
python -B -m scripts.run_entry_validation --archives "$ARCHIVES" \
  --digest "$MANIFEST_SHA256" --out "$FRESH_OUT"
```

The output contains a frozen protocol, a per-year JSON ledger (including
marked risk, reservations and all modeled fills), a discovery decision and
a verdict with evidence hashes. Retain the original archives and pins;
exchanges can revise their historical files.

## First run

| Model | 2024 | 2025 | Jan-Nov 2026 |
| --- | ---: | ---: | ---: |
| Pressure short, market | -60.55% | -46.59% | -49.16% |
| Pressure short, passive diagnostic | -46.65% | -29.65% | -36.45% |
| Pressure long | -46.20% | -45.48% | -37.73% |
| Exhaustion | -5.22% | -15.41% | -13.39% |
| Sweep | -10.51% | -18.75% | -14.62% |
| Compression | -21.80% | -17.53% | -23.34% |
| Relative strength | -34.60% | -57.96% | -17.29% |
| Funding fade | -26.53% | No trades | No trades |
| Slow momentum | -58.56% | -59.29% | -43.27% |

Base modeled returns on $10,000. The passive-fill grouping gap reversed
sign in 2025 after excluding the fill minute. It is not evidence that
switching to market orders fixes this strategy. There was no 2024 nominee,
so 2025 and 2026 provide no independent confirmation of a selected edge.
