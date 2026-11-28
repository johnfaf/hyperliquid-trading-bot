# BTC Entry Timing Lab

**Decision: keep the failed-breakout signal disabled for trading.** Changing
entry timing reduced losses in this replay, but none of the tested entry
policies beat cash after modeled costs.

## Frozen Study

- Market: Hyperliquid BTC perpetual, 15-minute candles and hourly funding.
  Calibration: October 17 through November 6, 2026, UTC. Historical holdout:
  November 7 through November 27, UTC. Both had full candle and funding
  coverage, including 100 warm-up candles before each capture. This is a
  chronological retrospective test, not an independent prospective result.
- Reuse the frozen failed-breakout signal: a completed, high-volume candle
  rejects one edge of the prior eight-hour range and closes back inside it.
  Replay the same signal and direction four ways: immediate next-bar open,
  wait one candle, a 0.25-prior-ATR retracement limit, or skip.
- Each comparison reserves the same single $75 fee-inclusive sleeve until
  the same exit, four hours after the signal. A shared reservation excludes
  overlaps even if a particular arm never fills. Trades that would cross
  a fold boundary are excluded from that fold's scoring. There is no stop,
  take-profit, leverage, or compounding in this entry-only experiment.
- Opening and exiting prices are candle proxies. The limit expires after
  two candles; a touch does not count. Price must trade strictly beyond the
  limit by the scenario's buffer. Even then the fill is modeled at the
  limit with no favorable gap improvement, rebates, or queue position.
  Model 4.5 basis points of fees per side, 5 or 12 bp of adverse costs on
  market legs, and historical funding. The same adverse rates determine the
  limit trade-through buffer. An uncertain entry-bar funding rebate is not
  credited to a modeled limit fill.
- The ledger pins the source and dates before capture and commits a choice
  before requesting holdout candles. Calibration requires at least 12
  fills, positive net without the biggest winner, and positive net and
  lift versus immediate entry every week. Without a viable candidate it
  freezes cash. A research candidate still needs more holdout evidence and
  quote-based checks; the lab never grants paper or live approval.

## Results

Calibration paired 41 of 64 signals and selected **skip**. Stressed
calibration net was -$14.49 immediate, -$11.45 waiting, and -$5.72 for the
retracement limit.

The holdout paired 34 of 54 signals. The non-selected policies below are
diagnostics, not alternate chances to claim a successful experiment.

| Entry policy | Modeled fills | Base net | Stressed net | Stressed net per opportunity |
|---|---:|---:|---:|---:|
| Immediate | 34 / 34 | -$8.89 | -$12.46 | -$0.37 |
| Wait one candle | 34 / 34 | -$6.41 | -$9.98 | -$0.29 |
| Retracement limit | 23 / 34 | -$3.74 | -$4.95 | -$0.15 |
| Skip | 0 / 34 | $0.00 | $0.00 | $0.00 |

The limit improved stressed net by $7.51 versus immediate entry, but its
exploratory two-day block band for absolute net was -$14.36 to +$3.01.
The sample does not show a positive edge. Treat the historical ranking as
a way to reject or prioritize ideas, not a basis for executing trades.

### Long Versus Short

Neither direction beat cash under stressed costs. These were the same
paired opportunities split by the rule's original direction, with no new
parameter selection:

| Entry policy | Long opportunities / fills | Long net | Short opportunities / fills | Short net |
|---|---:|---:|---:|---:|
| Immediate | 26 / 26 | -$9.09 | 8 / 8 | -$3.37 |
| Wait one candle | 26 / 26 | -$6.67 | 8 / 8 | -$3.30 |
| Retracement limit | 26 / 20 | -$4.00 | 8 / 3 | -$0.95 |

As a diagnostic, removing fees, funding, and slippage from the candle-open
entries still produced losses: immediate entry was -$2.62 long and -$1.41
short; waiting was -$0.21 long and -$1.34 short. These are not executable
P&L estimates. They show that costs were not the only problem in this sample.

Eight short opportunities are too few to assess a short strategy broadly.
This result does not say that trading BTC long or short is inherently
unprofitable; it rejects changing the entry timing of this particular rule
on this sample. Flipping direction because the original lost would be a
new hypothesis and would require separate evidence.

## Reproduce And Collect

```bash
mkdir -p /private/btc-entry-study
python -I -B scripts/run_btc_entry_timing_lab.py --state-dir /private/btc-entry-study --end 2026-11-28
# With the original study.sqlite3 retained, reproduce without market requests:
python -I -B scripts/run_btc_entry_timing_lab.py --state-dir /private/btc-entry-study --end 2026-11-28 --offline
# Across different Python/NumPy versions, verify the sealed outputs without overwriting them:
python -I -B scripts/verify_btc_entry_timing_lab.py --state-dir /private/btc-entry-study
```

`latest.json` contains the comparison and decision. `opportunities.json`
contains known-at-decision fields, reservation or boundary reasons, and
modeled outcomes. Historical candle arrival timestamps are unmeasured,
not inferred from the theoretical close. The private SQLite archive binds
both captures and the selection; use new state for different dates or source.

The forward recorder separately logs the real receipt time, the latest
completed-signal features, and a current public L2 quote where available.
Run it within two minutes of a 15-minute close, within 14 days of the
study cutoff, with its own SQLite output path:

```bash
python -I -B scripts/capture_btc_entry_timing_shadow.py \
  --study /private/btc-entry-study/study.sqlite3 --shadow-db /private/btc-entry-shadow.sqlite3
```

It records at most one observation per close and does not send orders.
No automatic collection or trading is enabled. An L2 observation is not
a fill receipt; quote-based forward replay and the authenticated dashboard
view can build on these outputs.
