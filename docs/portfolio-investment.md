# BTC, ETH and SOL investment readiness

Snapshot dated 20 December 2026. Research only. No live order release, key,
account access, or promotion. The [prior comparison](portfolio-regime.md)
is the source of the controls. Every policy starts with one $10,000
unlevered account shared by all three assets. Inactive capital earns zero.

## Historical results

January 2022 to November 2026, same 59-month Binance USD-M and spot proxy.
Stressed impact is 4 bp per side, plus half spreads, fees, funding and
$20 monthly hosting. Higher fees change the perpetual rate from 4.50 to
11.17 bp. The normal-impact case uses 1 bp. Drawdown includes unrealized
P&L and simultaneous favorable then adverse five-minute extremes. The
simulation does not cover legging, liquidation, custody or guaranteed fills.

| Policy | Final USD | Annual growth | Maximum drawdown | Higher fee annual |
|---|---:|---:|---:|---:|
| Original combined | 23,691.13 | 19.18% | 29.61% | 17.06% |
| Prior dynamic ETH | 24,599.68 | 20.09% | 22.59% | 18.18% |
| Asymmetric | 24,570.35 | 20.06% | 25.20% | 18.27% |
| Forecast sizing | 11,744.85 | 3.33% | 17.73% | 2.51% |
| Relative value alone | 9,012.63 | -2.09% | 14.20% | -2.58% |
| Mean reversion alone | 8,310.83 | -3.69% | 24.04% | -3.82% |
| Dynamic ETH plus idle-week trades | 23,865.42 | 19.35% | 30.84% | 17.00% |
| Combined rules (primary) | 11,663.32 | 3.18% | 26.48% | 2.02% |
| Cautious combined | 9,522.84 | -0.99% | 15.36% | -1.58% |

No policy met both targets. The asymmetric rule also failed the 10%
drawdown target in all 10,000 resampled histories. Four-week blocks
resample synchronized, already sized weekly paths, not independent trades
or new training sequences. Results are sensitivity checks, not probabilities.
The controls must reproduce prior fills, fees, funding, balances and drawdowns.
The windows overlap; all historical data has been used before.

### Asymmetric exposure sensitivity

Exploratory, selected after the main runs. Same signals, sizes rounded on
entry, with the same hosting bill regardless of activity.

| Fraction | Final USD | Annual growth | Drawdown |
|---|---:|---:|---:|
| 75% | 19,314.27 | 14.33% | 20.23% |
| 50% | 15,034.74 | 8.65% | 14.89% |
| 25% | 11,580.68 | 3.03% | 9.11% |
| 20% | 10,976.79 | 1.91% | 7.89% |

## Decisions

1. Start from dynamic ETH. Keep short and carry weights. Halve long weights
   unless five of six markets confirm and breadth persists.
2. Forecast **intraweek** drawdown, not cumulative loss from the account
   peak. Use the trailing 104 completed weeks of dynamic ETH labels. Scale
   gross volatility for positive covariance; use a 0.5% daily basis proxy.
   Use twice projected volatility until 12 active weeks, then the empirical
   80th percentile of realized drawdown divided by projected risk (floor 1).
   Cap at 4% forecast risk, or 1.5% for the cautious variant. Never increase
   size. Current week returns cannot influence its decision. Same labels for
   all cost cases. On 81 eligible active weeks, 38 of 43 breaches above 4%
   were flagged, with 22 false alarms. This is not a hard stop.
3. In a range, test a three-day equal-dollar laggard/leader pair or
   two-day reversal. The combined book uses these only if the main book is
   entirely idle, pair first. The combined and cautious versions also apply
   asymmetric sizing and forecast caps. Risk learned on the original book
   is a proxy, not separately calibrated to these new positions.
4. Separate mainnet rehearsal: ten fresh paired perpetual book observations
   per coin. Use BTC/ETH/SOL budgets of $2,000/$6,000/$2,000. Freeze quantities
   on the first book, reprice both sides on the second and check the modeled
   spread, impact and cash limits. Capture is not simultaneous across assets.
   All 30 pairs fit. This does not validate live fills. The separate Dec 7-13
   historical mainnet replay starts cold with no monthly charge.
5. The dated readiness page uses verified aggregate evidence only. Full-period
   gates ignore the selected chart window. Independent forward results,
   actual fills, emergency closure and explicit operator approval remain
   outstanding. No check can authorize orders.

## Reproduction and dashboard

Use the existing frozen input root and new output directories. The locked
book input is ROOT/portfolio-investment/books.json. A new capture needs
its own review and digest; never overwrite the prior evidence.

```sh
python -m scripts.run_investment_study ROOT ROOT/portfolio-investment/run-v1
python -m scripts.score_regime_sizes --investment ROOT ROOT/portfolio-investment/run-v1 ROOT/portfolio-investment/size-v1
python -m scripts.rehearse_investment_depth ROOT/portfolio-investment/books.json
python -m scripts.build_investment_readiness ROOT/portfolio-investment
```

Open Readiness.html offline. The authenticated v2 Backtest page links to
/investment when the updated dashboard release is active. Install only the
verified aggregate investment.json in the read-only /research-status mount.
Missing or changed evidence yields an unavailable page, never live readiness.
Do not bypass the paper rollout guard to update the dashboard.

- Historical manifest: c87f1ba4048da51b0ab80e66e1bc4a6d5683d45724363b12a225cf7d21533329
- Sensitivity manifest: 1e0ce6fb88870c94cfd5c69c991fb9c5001eb386ef33f668da94a436b0abbdf0
- Paired books: 4b7c314d5c60e5587c54d26bf8aed872b0c36682fa5bb07812ebfaae4b31a883
- Dashboard aggregate: a1a3fe7e2a7d6b0e425b6fd5bf8426aff74250168404dfef8d23cb566da5a86e
