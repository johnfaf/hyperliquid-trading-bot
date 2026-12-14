# Weekly BTC direction and BTC/ETH execution

Offline research only. No network calls during scoring, no order interfaces,
no access to active trial state. No strategy is selected or promoted.

## Comparison design

- Reuse the [lower-turnover experiment](lower-turnover-study.md) archive pins,
  $10,000 independent starting balances, 1x total entry budget, causal
  observation times, original exit times and cost scenarios. Recompute both
  prior strategies for 2024, 2025, January-November 2026 and the uninterrupted
  35-month run. Fail if any original strategy ledger differs, including the
  stressed and concentration checks. These dates have already been reviewed.
- Reserve every baseline opportunity even after a filter veto or expired
  post. Do not take other signals in the freed time. Test the fixed rules on
  2022-23 separately as an earlier historical check, not prospective evidence.
  Use [Binance USD-M monthly archives](https://github.com/binance/binance-public-data)
  with a full December 2021 warm-up, five-minute BTC and ETH and eight-hour
  funding. No cross-period equity transfer or threshold search.
- **BTC direction:** at the weekly decision use 31 completed daily closes.
  Divide the signed 30-day log change by the sum of absolute daily log moves.
  Bullish requires at least +0.25 efficiency and close above the 10-day
  simple mean above the 30-day mean. Bearish reverses these tests at -0.25.
  Otherwise classify as sideways. Keep only original entries matching this
  direction; no flips. The prior quiet-week filter is not applied.
- **Wider spread:** require the absolute ETH/BTC residual z-score to reach
  2.5 instead of 2 on the original reserved opportunities. This is a turnover
  test, not a discounted exchange fee.
- **Passive ETH:** for each original pair signal attempt a post-only ETH
  entry at 00:05 UTC. Use the preceding completed five-minute close minus
  $0.05 for a buy or plus $0.05 for a sell. Reject a modeled marketable
  first open. Require the opposite quote proxy to clear the resting limit
  by strictly more than 1 bp within that five-minute bar. No credit for
  touching, no chasing and no market fallback. A missed post leaves the
  account in cash. Only if crossed, model a full fill at the limit and
  enter the BTC hedge at the next five-minute open (00:10). Hold both
  to the original exit. Also test one more bar of hedge delay under stress.
- **Combined:** require both the wider spread and passive ETH entry.

## Costs and uncertainty

Use [Hyperliquid base perpetual fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)
as modeling assumptions: 1.5 bp on the modeled maker fill, 4.5 bp on
every taker leg, 1 or 4 bp taker impact plus half-spreads. Both legs pay
or receive funding. The wait for the hedge cannot straddle settlement.
Both legs share one fee-inclusive equity budget. Track hypothetical exit
drawdown on five-minute extremes, including the full unhedged ETH bar.
After hedging, assume simultaneous favorable then adverse extremes. This
is a conservative bound, not a sequence of confirmed quotes.

Attribute the change to omitted baseline net P&L (by reason), entry fee
savings and signed execution price changes on the retained original
quantities, then a residual from resizing and compounding. Entry pricing
includes hedge timing; it is not fee savings. Exits and funding times
are the same for each retained signal. Recompute the stressed account
without its best five positive trades. Report the effect of charging the
entire $20/month overhead separately, not once per leg.

Candles cannot verify post acceptance, queue, partial fills, market
depth, latency or a simultaneous hedge. The earlier comparison uses
the same synthetic cost model, not historical Hyperliquid trades.

## Reproduction

Keep the original run directory and raw data. The baseline evidence
digest is embedded in the runner; verify it before using any earlier
report. Capture additional archives once (its final hash is EARLIER_SHA).
Use a fresh private output directory, not any worker or study directory.

```sh
python -B -m scripts.earlier_pair_inputs "$EARLIER"
python -B -m scripts.run_direction_pair --original "$ORIGINAL" --inputs "$INPUTS" \
  --prior "$PREVIOUS_RUN" --earlier "$EARLIER" --earlier-sha "$EARLIER_SHA" --out "$NEW_RUN"
```

## Results

| Strategy | Jan 2024-Nov 2026 | Stressed | Jan 2022-Dec 2023 |
| --- | ---: | ---: | ---: |
| Prior weekly BTC | -9.35% | -13.07% | +35.85% |
| Direction filter | +7.25% | +5.03% | +29.57% |
| Prior BTC/ETH | -2.44% | -7.09% | -2.74% |
| Passive ETH only | -0.07% | -3.41% | -7.22% |
| Wider only | -7.08% | -8.75% | +13.55% |
| Wider + passive | -4.72% | -5.96% | +6.61% |

The BTC filter improved 2024 but worsened 2025. In the 35-month
comparison its 35 trades earned $724.97 before infrastructure, or $24.97
after. The pair's passive-only improvement included just $98.34 of entry
fee savings at baseline quantities. Neither improvement held in the
earlier comparison. No variant passed the 35-month stressed checks.

Evidence digest: `634dd392092b0df9f8a53df315d2724accec0a9e1a3aaca95903beb19b1b3dd0`.
