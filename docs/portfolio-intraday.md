# BTC, ETH and SOL: drawdown controls and mainnet execution

Research only. No order, leverage, transfer, trading approval, scheduler or
live configuration changes. The new market collector and optional receipt
checker use the public Hyperliquid mainnet /info endpoint only.

## What changed

Compare one shared $10,000 account per policy, January 2022 through November
2026. Each row includes $1,180 hosting, archived funding, modeled half
spreads, 4.5 bp perpetual and 7 bp spot fees and 4 bp impact per side.
The second cost scenario uses 1 bp impact. No credit for idle cash.
Sources: [Binance history](https://github.com/binance/binance-public-data),
[Hyperliquid fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees).
Calculate drawdown on the full joint book using favorable then adverse
five-minute extremes, including open trades. This conservative ordering is
not an observed intrabar sequence.

| Portfolio | Final balance | CAGR | Max drawdown |
|---|---:|---:|---:|
| Prior equal thirds | $18,900.09 | 13.82% | 26.88% |
| Prior combined, weekly sizing | $9,301.80 | -1.46% | 12.46% |
| Same combined, sizing off | $23,691.13 | 19.18% | 29.61% |
| Original breadth, weekly sizing | $9,303.58 | -1.46% | 12.28% |
| Original breadth, sizing off | $21,336.69 | 16.67% | 24.80% |
| Original breadth, only weekly time exits | $17,030.19 | 11.44% | 41.17% |
| Five-of-six breadth | $19,793.90 | 14.90% | 22.00% |
| Persistent breadth | $20,417.75 | 15.63% | 23.82% |
| Original breadth with intraday exit | $10,932.56 | 1.83% | 26.07% |
| Persistent breadth with intraday exit | $11,038.47 | 2.03% | 26.06% |
| Persistent breadth with volatility sizing | $12,734.64 | 5.04% | 17.51% |
| Volatility sizing plus intraday exit (primary) | $11,488.62 | 2.86% | 15.24% |

1. Original breadth requires four of six markets aligned over seven and
   30 days. Strong needs five. Persistent needs four today and agreement on
   at least one of the two preceding days. All data precede entry.
2. The old weekly account brake cuts to 10% of normal exposure at 7% drawdown
   and depends on actual equity recovering. Combined spent 251 of 256 weeks
   at minimum. Disabling it retains exactly the same 188 trades or paired
   hedges, entry decisions and exit times, including asset-level trail exits.
   Only the separate time-only diagnostic removes those exits.
3. Volatility sizing limits the sum of weight times the larger of seven-
   and 30-day daily volatility to 1.5%, without increasing individual seats.
   The intraday policy monitors liquidation value at completed five-minute
   closes. Exit all remaining legs after a 2.5% loss from that week's start
   or 3.5% from that week's closing high. Fill one full bar after observation;
   preserve earlier scheduled exits. No re-entry before the next Monday.
   The trigger resets weekly, but measured drawdown never resets.
4. Historical hypotheses reuse overlapping data. The sole annualized target
   hit was volatility-sized persistent breadth in Jan-Nov 2026 (9.65% earned,
   10.57% annualized, 7.90% drawdown). It returned 8.22% annually with 7.78%
   drawdown since Jan 2024. Neither window is independent forward evidence.

## Mainnet observations

Dec 7-13, 2026: seven complete days of Hyperliquid five-minute candles
(2,016 per asset), hourly funding (168 per asset), local perpetual warm-up
and breadth from six Hyperliquid perpetual markets. The matched Binance
week uses spot breadth and USD-M prices. Each starts with $10,000; no
hosting invoice fell in this week. Three directional legs are not enough
to infer profitability. Simulated mainnet P&L: original breadth +$12.59,
intraday exit -$280.53, volatility sizing +$2.62. The original breadth
proxy made $4.88. Candle prices model executions, not actual account fills.

Separate liquidity check: 10 ordered snapshot pairs per symbol. Estimate
marketable prices across displayed depth for just under $10,000 total,
split equally. Both sides priced from the same snapshot plus modeled
taker fees cost around $9.47 per theoretical round trip. A second snapshot
measures price drift, not confirmed latency, fill probability or queue position.
No historical strategy decision uses this sample.

Optional receipt check: on the returned fills page, deduplicate trade
identities, verify most recent order identity and filled quantity for each
market, and calculate fee / notional. [Hyperliquid's fee field already
includes builderFee](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint).
These historical fees are not an attribution to this strategy. Builder
charges are [order-specific](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/builder-codes).

## Reproduction

Use the pinned local archives from [the prior study](portfolio-breadth.md)
and an unused output directory. The original mainnet feed is time-limited;
replay the stored snapshot, not a fresh capture, for identical inputs.

```sh
python -m scripts.run_portfolio_intraday ROOT ROOT/portfolio-intraday/mainnet e0172519e9d866c76efff98a4f51dadab1d31f499f9f836d45aa5bd12a485f81 OUT
python -m scripts.check_mainnet_receipts --account PUBLIC_ACCOUNT
```

To capture the same fixed week while still available and a new liquidity
sample, use `python -m scripts.portfolio_mainnet NEW_FOLDER`. It prints a new
manifest digest. Gaps, incomplete funding or insufficient depth abort the run.
No credentials are required. Do not use a private key as the public address.

Verified report manifest SHA-256: f9f067a464e56e259cc3388145042c0439eb6e0ed1fff9c3f54ac9e13c712b41.
