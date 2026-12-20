# Shared BTC / ETH / SOL portfolio: selection and risk

Research only. No connection to an exchange, production configuration, forward study
or order worker. No policy qualified for deployment. This experiment asks whether
10-15% compound annual growth and **strictly less than 10%** peak-to-trough loss
occur together on the same account. The return hurdle is not a per-trade target.

## Results

January 2022 through November 2026 inclusive. Each row restarts with one $10,000
account across all three assets. Figures use stressed impact and $1,180 of fixed
costs. Breach and joint hits are frequencies in 10,000 synthetic paths, not
predicted probabilities. A hit requires both the return band and the drawdown limit.

| Policy | Final USD | CAGR | Max drawdown | Breach frequency | Joint hits |
|---|---:|---:|---:|---:|---:|
| Previous 10/10/5 | 10,829.22 | 1.63% | 8.59% | 40.32% | 9 |
| Previous equal thirds | 18,900.09 | 13.82% | 26.88% | 100.00% | 0 |
| Risk-weighted trend | 10,235.73 | 0.48% | 9.58% | 59.28% | 3 |
| Two-day reversal | 8,114.49 | -4.16% | 20.74% | 98.09% | 0 |
| Relative value | 9,730.29 | -0.55% | 11.05% | 51.69% | 0 |
| Trend with regime filter | 10,243.65 | 0.49% | 10.19% | 54.86% | 2 |
| Regime blend | 9,677.53 | -0.66% | 15.59% | 87.00% | 3 |
| Quarterly selector, including training | 8,759.66 | -2.66% | 15.11% | 89.45% | 0 |

- The selector starts in cash and pays hosting while learning. Starting afresh
  after the training year (Jan 2023 to Nov 2026), it finished at $8,997.55,
  -2.66% annualized, 14.96% drawdown. No rule met both constraints in any of
  the five overlapping windows, including under normal impact after hosting.
- At normal impact equal thirds returned 14.79% annually with 26.57% drawdown;
  10/10/5 returned 1.85% with 8.40% drawdown. Lower costs alone did not solve it.
  Omitting the five best positive pre-hosting stressed weeks, then replaying
  with bills and unchanged decisions, reduced 10/10/5 to $9,566.34.
- Relative value had -0.07 weekly correlation with risk-weighted trend, including
  inactive weeks. It earned 1.42% annually with 4.91% drawdown from Jan 2024,
  but lost 3.14% annually in 2022-23. Low correlation was not sufficient.
  Two-day reversal had only 18 individual trades across the full period.

## Design

1. Keep both prior controls, including their previously selected exits. Risk
   sizing scales trend exposure by directional efficiency and inverse volatility
   (larger of 7 and 30 days). Forecast holding-period volatility target 1.5%;
   no credit for negatively correlated risk. New allocations cap each leg at
   25% and total gross at 60%. These are sizing rules, not drawdown guarantees.
2. Test a contrarian two-day move in choppy conditions and an equal-budget
   three-day long-laggard/short-leader pair following a large seven-day spread
   between correlated markets. No redistribution of unused capacity.
3. Filter trend by 30-day majority direction. Two volatility or return shocks
   force cash in regime policies. The blend uses reversal, then pairs if no
   reversal, in a range. Standalone challengers do not use the shock filter.
4. Stress each policy with paired circular four-week blocks, sampling joint
   portfolio returns including flat weeks, internal drawdowns and extremes.
   Apply fixed bills separately at evenly spaced intervals. Paths condition on
   recorded decisions; they do not refit, reround quantities or model new shocks.
5. At the first Monday each quarter, evaluate the preceding 52 completed weeks.
   Within each regime choose positive stressed log growth divided by the larger
   of 3% and drawdown, with at least six active weeks, or hold cash. Compare
   common trend exits or the two range policies on normalized $10,000 weeks
   before common monthly bills. Record each training cutoff, score and choice.
   The full history informed the hypotheses; this is not an untouched holdout.

Only complete Monday weeks are traded. Decisions precede the 00:05 UTC open.
Use the parent study's archived [Binance USD-M data](https://github.com/binance/binance-public-data),
signed funding, size increments, fixed half-spreads, 1 or 4 bp impact per side
and 4.5 bp [modeled taker fee](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees).
These are not observed Hyperliquid fills. Debit $20 once per calendar month,
including cash months. Mark all open legs together at favorable then adverse
five-minute extremes, a conservative ordering not necessarily tradable.
CAGR uses calendar months, including partial weeks held in cash.

## Reproduction

From the repository root, use the pinned inputs and prior study outputs
(paths below relative to an evidence root). Choose an unused output folder.

```sh
python -m scripts.run_portfolio_walk \
  --original btc-entry-validation/data --inputs lower-turnover/inputs \
  --prior lower-turnover/run-v1 --earlier direction-pair/earlier \
  --direction direction-pair/run-v1 --sol exit-protection/sol \
  --parent shared-portfolio/verified-v1 --out portfolio-walk/run-v1
```

The runner checks source and input hashes, verifies overlapping control
ledgers against the parent (including every fill), and writes protocol, folds,
five window reports and a hash manifest. The reviewed run used Python 3.14.3,
NumPy 2.4.4, seed 20261220. SHA-256 of evidence.json:
`9d905a2c62af52802f78452304b2d1af62dced52d17ea286d8ac29b02efe6eba`.
