# Breakout losses and confirmed-pullback test

**Decision: do not replace the breakout with this retest.** The retest lagged
immediate entry on both assets in the fresh historical window. This is
research only and changes no workers, orders, or execution settings.

## Why The Hyperliquid Breakout Lost

The prior [fixed BTC/ETH study](slow-trend-research.md) used a separate
$75 sleeve per instrument. Its holdout accounting, in dollars:

| Component under stressed costs | BTC | ETH |
|---|---:|---:|
| Gross price P&L with no modeled costs | +$2.41 | +$9.64 |
| Adverse fills and their position-size effect | -$6.47 | -$6.63 |
| Taker fees | -$2.43 | -$2.49 |
| Net funding paid | -$0.04 | -$0.10 |
| **Net** | **-$6.53** | **+$0.41** |

Rounding can affect displayed sums. Execution costs were modeled, not
observed. BTC's 15 wins averaged $2.26, but its 21 losses averaged $1.93;
the margin in the underlying signal was too small. It also trailed the
matched no-signal controls by $2.75 at stressed costs. ETH's largest winner
was $10.75; without it, ETH lost $10.34. Its longs lost $5.95 and shorts
made $6.36, but shorts also became negative after removing their largest
winner. Neither finding justifies making the bot long-only or short-only.

## New Test

- Reuse the fixed five-day channel breakout and slow trend filter. Compare
  its original immediate entry with a confirmed retest of the *original*
  breakout level. The retest has three completed four-hour bars (12 hours).
  A touch must close back on the trend side. Enter at the next modeled open
  only if that open remains on the trend side. A close through the level,
  an opening gap through it, or expiration leaves cash untouched.
- Both arms keep the same signal, direction, $75 fee-inclusive budget and
  exit timestamp: 48 hours after the immediate-entry decision. No overlapping
  sleeve use. A later entry naturally has less exposure time. The comparison
  includes every paired opportunity, including missed retests.
- Hyperliquid's [public candle API](https://hyperliquid.gitbook.io/Hyperliquid-docs/for-developers/api/info-endpoint)
  limits its history. Use earlier, non-overlapping 4h BTCUSDT and ETHUSDT data
  from [Binance's public futures archive](https://github.com/binance/binance-public-data).
  Validate each ZIP against the published SHA-256 and require complete
  candles and all scheduled funding payments. Unscheduled hours incur no
  funding. Source, rules, and dates are pinned before the holdout is loaded.
- Calibration is January through December 2023; holdout January through
  August 2024 UTC, with warm-up starting October 2022. Same common fee and
  modeled fill assumptions as the Hyperliquid study, plus **Binance's
  historical** funding for these contracts. This is a cross-venue historical
  robustness test, not evidence about current Hyperliquid liquidity or fills.

## Results

| Window and market | Immediate wins / opportunities | Immediate net, stress | Retest wins / fills | Retest net, stress | Retest lift |
|---|---:|---:|---:|---:|---:|
| Calibration BTC | 13 / 32 | +$10.68 | 2 / 9 | -$2.91 | -$13.59 |
| Calibration ETH | 11 / 34 | -$5.48 | 0 / 9 | -$14.69 | -$9.21 |
| Holdout BTC | 11 / 20 | +$13.74 | 2 / 6 | -$7.76 | -$21.50 |
| Holdout ETH | 15 / 23 | +$32.23 | 7 / 12 | +$26.58 | -$5.65 |

Cash returned $0 in every comparison. In the holdout, BTC lost $17.32 of
relative performance by skipping trades and another $4.18 from retiming
the six entries it made. Ten BTC setups expired without retesting and
four closed through their breakout level. ETH lost $5.06 of relative
performance from skips and $0.59 from changed timing. The BTC exploratory
lift band was -$50.82 to -$2.61; the ETH band was -$33.24 to +$19.75.

The old Hyperliquid result and the earlier Binance result differ in both
venue and time, so this comparison cannot identify which one drove the
difference. It does falsify this specific retest as a dependable upgrade.
Keep the original breakout as a **research** benchmark. The next useful
measurement is prospective Hyperliquid quotes on frozen breakout signals:
estimate usable entry price and net directional move before revising the
entry again. Do not choose a new expiry or subgroup from this holdout.

Run `python -I -B scripts/run_trend_pullback_study.py --state-dir /private/retest-study`
with an existing dedicated state directory. Use `--offline` to reproduce
`latest.json` and `trades.json` from the sealed `study.sqlite3`.
