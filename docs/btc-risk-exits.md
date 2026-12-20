# BTC risk and exit replay

Offline only. No exchange connection, new worker, paper orders or live capital. This uses historical
Binance USD-M candles and 8-hour funding, not Hyperliquid fills or the two active forward studies.
The periods were seen before. Neither the first comparison nor its sizing follow-up is a holdout.

## Reproduction

Use Python 3.11+ and the archived inputs from the lower-turnover and direction-pair studies.
From the repository root, replace the paths below with the local evidence directories.
The supplied prior studies, source files, manifests and raw inputs must match their SHA-256 pins.
Each output folder must be new. Keep LF line endings. The second command is pinned to the
first run's exact JSON bytes (including floating point values); it fails closed on drift.

```sh
python -m scripts.run_btc_risk_exits \
  --original btc-entry-validation/data --inputs lower-turnover/inputs \
  --prior lower-turnover/run-v1 --earlier direction-pair/earlier \
  --direction direction-pair/run-v1 --out btc-risk-exits/run-v1
python -m scripts.check_btc_risk_budget \
  --original btc-entry-validation/data --inputs lower-turnover/inputs \
  --prior lower-turnover/run-v1 --earlier direction-pair/earlier \
  --direction direction-pair/run-v1 --first btc-risk-exits/run-v1 --out btc-risk-exits/budget-v1
```

The first protocol is written before pricing. It requires the previous BTC decisions and
both entire cost ledgers to reproduce in all seven windows. Initial equity is $10,000 per
window and arm. Weekly BTC direction entries stay fixed. There is no leverage, re-entry or
interest on idle cash. The second experiment checks fixed 25%, 50% and 100% allocations
**after** observing the trailing rule. It verifies that the full-size controls are unchanged
and checks the December 2023 data overlap before running a continuous 59-month account.
Annual rows reset and exclude unfinished positions; do not sum them or treat overlaps as new samples.

- Daily volatility is the larger sample standard deviation from 7 and 30 completed daily log returns.
  Dynamic allocation = min(1, 0.0125 / (daily volatility times sqrt(7))). This is a volatility
  target, not a stop or drawdown guarantee. A constant 25% position is the smaller-size control.
- A daily close at or through the 10-day moving average against the trade triggers a trend exit.
  A trailing exit arms one daily volatility unit from the entry bar open in the favorable direction.
  A completed 5-minute close one unit back from the **prior** favorable extreme triggers an exit.
  The distance in dollars is fixed at entry. No within-bar order of highs and lows is assumed.
  The daily rule wins ties. Early fills use the open five minutes after confirmation, never the line.
- Charge 4.5 bps taker fee, $0.50 half-spread and 1 bp impact (stress: 4 bps) on each side;
  charge signed funding through the actual exit using settlement-bar opens as mark proxies.
  Deduct $20 per month from each ending balance separately, not during trading. Intrabar
  drawdown is a conservative bound before overhead, marking a favorable then adverse extreme.
  Recompound after omitting the five best positive stressed trades to check dependence on outliers.
  No order book, queue position, liquidation, outages or guaranteed fills are modeled.

## Historical evidence

Jan 2024 through Nov 2026, 35 entries. USD ending balances before overhead except the
stress-net column, which deducts $700. Stress DD includes open positions.

| Rule | Base | Stress net | Stress DD |
| --- | ---: | ---: | ---: |
| Original direction | 10,724.97 | 9,802.99 | 33.76% |
| Quarter size | 10,277.59 | 9,524.07 | 9.35% |
| Dynamic | 9,773.12 | 9,034.92 | 10.70% |
| Daily trend exit | 10,909.29 | 9,984.12 | 34.66% |
| Trailing exit | 12,321.22 | 11,366.67 | 17.93% |
| Both exits | 11,766.90 | 10,823.94 | 20.64% |
| Dynamic + trend | 9,907.33 | 9,168.67 | 9.85% |
| Dynamic + trail | 10,151.44 | 9,411.85 | 4.66% |
| Dynamic + both | 10,182.41 | 9,442.69 | 4.39% |
| Follow-up: half + trail | 11,170.43 | 10,354.31 | 9.13% |
| Follow-up: quarter + trail | 10,585.75 | 9,830.38 | 4.61% |

The trail converted eight losses to wins in this period but gave up much of the earlier
2022-23 return ($11,496.94 vs $12,957.03). Across Jan 2022 to Nov 2026 the full-size trail
earned only $269.48 more than the original before hosting. At half size, stressed drawdown
was 12.53%, not under 10%. All arms fail the stressed concentration and minimum sample checks:
only 63 distinct entries across 59 months versus 100 required. Do not promote on this evidence.
