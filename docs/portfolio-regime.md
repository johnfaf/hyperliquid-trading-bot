# BTC, ETH and SOL: frozen exposure and exit tests

One unlevered $10,000 book per policy, shared by all three instruments.
These are research results, not orders or live authorization. Compare
[the original study](portfolio-recovery.md). Its market inputs and control
are pinned. All price history used here has been seen before.

## Results

January 2022 to November 2026. The Binance USD-M and spot proxy includes
funding, modeled spreads, fees, 4 bp impact per side and $20 monthly hosting.
Conservative joint drawdown includes intrabar extremes and open positions.
Do not infer precise simultaneous executions from candle highs and lows.

| Policy | Balance | Annual growth | Drawdown | Higher fee annual growth |
|---|---:|---:|---:|---:|
| Prior combined | $23,691.13 | 19.18% | 29.61% | 17.06% |
| Market regime | $19,508.59 | 14.56% | 27.11% | 12.97% |
| ETH confirmation | $24,599.68 | 20.09% | 22.59% | 18.18% |
| Correlation adjustment | $18,345.18 | 13.14% | 24.81% | 11.49% |
| Intraday profit lock | $15,299.88 | 9.03% | 30.04% | 7.08% |
| All overlays (fixed primary) | $12,502.79 | 4.65% | 16.80% | 3.57% |
| Quarterly selector including warm-up | $15,274.72 | 9.00% | 19.50% | 7.49% |

The higher fee scenario changes modeled perpetual taker costs from 4.50
to 11.17 bp. The 1 bp impact scenario is separate. The December 7-13
Hyperliquid mainnet week is scored separately without hosting or annualizing.

## Rules

1. A 2-of-3 trend consensus confirms direction. Skip opposing or unstable
   markets, halve directional positions in ranges. Instability takes priority
   if two assets have 7-day volatility above 1.5 times 30-day volatility or
   an absolute one-day log return above 2.5 times 30-day volatility.
2. Full ETH directional size requires a positive side-adjusted three-day
   return and outperformance versus the mean of BTC and SOL on that side.
   Use a quarter if both oppose, half otherwise. No cash redistribution.
3. Scale total directional risk by the square root of independent variance
   divided by variance including positive side-adjusted 30-day covariance.
   Never increase exposure. Do not split spot/perpetual carry trades.
4. After one daily volatility unit of favorable closing movement, retain at
   least half the best move and trail no further than one unit. Keep earlier
   original exits. Wait a full extra five-minute bar after confirmation.
   This is not a guaranteed fill price or exchange stop.
5. Pick one of the six fixed rules each quarter using the trailing 52
   completed weeks of stressed return minus joint drawdown, before fixed
   invoices. Training uses normalized weekly factors at $10,000. Replay
   with compounding, actual rounding and bills. The combined overlays are
   the warm-up default. The first choice was January 2, 2023.

The 16 rolling selections from January 2023 produced $15,372.36 (11.60%
annual growth, 19.50% drawdown). The static ETH rule over the same period
returned 19.18% with 15.23% drawdown, versus 19.70% and 22.29% for the
control. Selecting a winner from reused data does not establish an edge.
All 10,000 resampled ETH paths breached 10% drawdown. Four-week circular
blocks reuse cross-asset weeks and approximate bill timing, not forecasts.
No bootstrap of a preselected quarterly path.

Exploratory ETH sizing after the main comparison, same 59 months:

| Fraction | Balance | Annual growth | Drawdown |
|---|---:|---:|---:|
| 75% | $19,354.76 | 14.37% | 18.11% |
| 50% | $15,067.93 | 8.70% | 13.36% |
| 25% | $11,598.81 | 3.06% | 8.28% |
| 20% | $10,991.30 | 1.94% | 7.22% |

## Reproduction

Use the original frozen inputs and new output directories:

```sh
python -m scripts.run_portfolio_regime ROOT OUT
python -m scripts.score_regime_sizes ROOT OUT SIZE
```

- OUT evidence: e689744b8c8fba88674b27fbaa08cee4302007cac2d12db516d3ab1ad9e355f9
- SIZE evidence: ba704f7b7bccf9734e64201d1911eb49c156ef3154a3ce009790cdd5b6d63847

Control balances, fills, funding and drawdown must match the pinned
parent. Check the manifests before use. Never replace source snapshots
with later data. The decisions ledger stores input features, allocations
and selection cutoffs. Post-hoc sizes do not change the forward study.

## Prospective study

Use the dedicated hyperliquid-regime-shadow service and timer with
the same isolated setup as the recovery study. Use a **new** state path,
host user and env file. Register once with scripts.run_recovery_shadow
and --regime; require that flag also for tick, status and report.
Do not point a new release at an existing study. Registration pins the
code, all six static arms, primary stack, start and fee model. The selector
requires a full prior year and is not traded or retrained by this study.
The service reads only public Hyperliquid mainnet data. A missed deadline
invalidates the sequence. The 13-week checkpoints replay the committed
inputs and plans. Never backfill or reset. No keys or order transport.
