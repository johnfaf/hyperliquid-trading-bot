# Dynamic allocation: shared BTC, ETH and SOL research

This is an independent public-data study, not a trading configuration. No signing,
broker access, live capital, existing observer ledger or approval channel.
One $10,000 ledger per arm shared across the three coins. Fees, assumed spreads,
taker slippage and signed funding are included; infrastructure is separate.

## Design

- Monthly rolling models use only reference trades entered within the chosen
  lookback and closed strictly before the month. Compare 30, 60, 90 and 365 days,
  all with at least 30 trades per score. The 365-day arms use the same evidence
  as the earlier allocation study. 2022 is initial training, never scored.
- When pooled and market-specialist signals agree on direction, request up to
  $3,333.33. If only one votes, cap at $750 times its volatility factor;
  opposite votes stay flat. From 3% to 8% drawdown reduce new allocations
  linearly from 100% to 30%, using only previous peak and current opening marks.
  No forced exits or hard drawdown guarantee. Never double-count two votes.
- Range-only: absolute 48h path efficiency below 0.2, trailing hourly standard
  deviation below 0.8%, at least 1.5 standard deviations from the 24h mean.
  Fade the move. Compare price alone against a last-five-minute signed volume
  reversal of at least 10%. No imputation of unknown buy or sell volume.
- The combined challenger uses the **90-day** model set before viewing results,
  adding the range rule only on a double abstention. The execution screen
  requires recent turnover at least 20x requested size and no more than 20%
  adverse flow. This historical proxy is not an order book. The execution-only
  comparison applies the screen to the same 90-day models without range.
- All strategies wait five minutes. Maker-first uses the existing post, chase,
  stop, target and timeout rules. Historical stress requires 5 bp trade-through
  and doubles taker slippage to 10 bp per leg. The 365-day taker, strict and
  stress runs are additional sensitivity checks, not optimization folds.
- For depth scoring, quote at the observed top only if spread is at most 2 bp,
  top five levels on our side total at least 3x allocation, and price lies
  within 20 bp of the reference. In forward observations require through
  volume covering the order or at-price volume covering visible queue plus
  size. Legacy five-second frames require opposite quote penetration and
  simultaneous directional flow instead. Neither proves actual fills.
  Coverage-matched control keeps the candle proxy; missing depth is not filled.
  Compare only under the same coverage mask, not as a full executable history.

## Reproduction

Use the evidence root from the prior studies. Export public aggregate frames
from the existing BTC/ETH archive read-only with `scripts/dynamic_depth.py DB
START_MS END_MS` over Dec 10 00:00 through Dec 24 21:00 UTC exclusive. The
compact JSON is pinned at `dynamic-allocation/flow.json`. No archived SOL book.
Run `python -B -m scripts.replay_dynamic_allocation --evidence ROOT --out NEW`.
The long history uses Binance futures proxies, not Hyperliquid fills. Verify
the prior SMA trade hash and three portfolio controls for every period.

Use `python -B -m scripts.dynamic_december NEW` for a separate, non-overlapping
Binance rejection audit extension. Re-evaluate the original frozen sample:
`python -B -m scripts.dynamic_december NEW --pin 34aa01d1f7695daf52b47425e9de36b10e54e2c8f644f96039aaca6ff1163347 --seed SEED --seed-pin 0849c374f905a12309748139fc414e2dc979e437d9a8b51c61962416faa70353`.
Do not concatenate its reset returns with earlier windows. Rejected candidates
are the previous pooled model's unselected SMA and momentum candidates, not
all possible market orders. Individual outcomes overlap and are never training
features. The separately funded veto book takes momentum first on simultaneous
candidates and only when the original model is flat. Open terminal marks are
not realized labels. The independent Hyperliquid check overlaps December.

## Results

Net USD and maximum drawdown. 47 months (Jan 2023-Nov 2026), plus the Jan-Nov
2026 reset. The reset is not an independent out-of-sample test.

| Arm | Matched | 2026 reset |
| :--- | ---: | ---: |
| Previous aggressive +5 | +4137.98 / 12.24% | +1075.11 / 9.11% |
| Previous risk +5 | +1657.67 / 7.26% | +495.56 / 5.87% |
| Previous specialist +5 | +2189.59 / 7.20% | +74.80 / 5.71% |
| Dynamic 365 | +2608.37 / 5.31% | +124.34 / 6.25% |
| Dynamic 90 | -994.27 / 14.65% | -332.79 / 11.09% |
| Dynamic 60 | -782.78 / 11.87% | -307.60 / 10.46% |
| Dynamic 30 | +774.94 / 7.90% | +175.32 / 7.86% |
| Range with flow | -1676.16 / 20.85% | -1024.86 / 11.02% |
| Combined | -1127.19 / 16.06% | -349.28 / 11.33% |

The best new risk-adjusted candidate still returned only 6.10% annualized before
hosting. At $20/month, subtract $940 for the long period. On Hyperliquid,
only 11 trades filled in each depth comparison, far too few for a conclusion.
Rejected-signal portfolio: -$794.82 from April through November; +$122.25 in
the separate December Binance reset through Dec 25 07:00 UTC exclusive.

## Isolated observer

Dedicated `hyperliquid-dynamic-allocation.timer`, UID, read-only release and
registration, writable private records only. Register once with
`python -B -m scripts.run_dynamic_allocation register --state NEW --seed SEED`.
Use `status` or `report` with the same state and release. No live deployment.
The 28-day timer collects public trades in the five minutes before the hour,
commits closed-hour decisions before minute five and records an independent
five-minute opening depth window starting at minute five. Daily settlement
replays full prefixes and checks frozen choices. Missing flow blocks gated
strategies; reported depth and decision coverage are distinct. Only completed
reference labels from a clean decision prefix can update a future monthly model.
