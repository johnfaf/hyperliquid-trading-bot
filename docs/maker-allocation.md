# Higher-allocation maker-first research

Public-data paper books only. No broker, balance, live account, Telegram or signing access.
Run `python -B -m scripts.replay_maker_allocation --evidence ROOT --out FRESH_DIR`.
Requires the prior archived inputs and summaries. Reproduces the SMA trade hash and
four prior controls (scaled taker, scaled maker, delayed scaled maker, thirds taker)
for each of the three separate periods. Every arm has **one** $10,000 ledger with
one open position per coin. No leverage or reinvestment above $10,000.

## Comparison design

2022 is initial training only. Monthly fits include only reference trades opened
in the previous 365 days and closed strictly before the UTC month boundary.
Reusing these archives is a chronology check, not independent proof of an edge.
The first 47 scored months use Binance futures prices and funding as proxies,
not historical Hyperliquid fills. The Jan-Nov 2026 reset is a subset of the
first window, not an additional independent period. The separate Dec 10-24
Hyperliquid archive generated no orders for these variants.

- Thirds: raise the $750 entry ceiling to $10,000 / 3, subject to reserves
  including entry fees, shared cash, available equity, lot precision and minimums.
  Maker-first rules and costs use the prior execution selector: 1.5 bp maker,
  4.5 bp taker, 5 bp taker slippage, spread, signed funding, one five-minute
  post and guarded fallback. All exits taker. Stress requires 5 bp penetration
  instead of 1 and doubles taker slip. No fill-bar profit targets.
- Risk target: cap new commitments at two thirds of opening equity less held
  notional. Apply trailing volatility sizing. Scale new sizes from 100% at
  3% drawdown to 25% at 7% using only prior peak and opening marks. The 6-8%
  drawdown objective is not a liquidation rule or loss guarantee.
- Timing: test immediate, +5, +15, +30 minutes. Pullback versions additionally
  require a 5-50 bp adverse move in the last completed close before posting.
- Specialists: hourly volatility of 0.8% or higher gets a half-size aligned
  breakout/breakdown model. Otherwise trend uses aligned momentum, range uses
  SMA24 recross. Each bucket requires at least 30 trailing taker observations
  per action with adjusted score >=5 bp (10 bp volatile), else cash.
  Only trend passed the gates for executed trades in the matched history.

## Net USD / maximum drawdown

| Policy | Jan 2023-Nov 2026 | Jan-Nov 2026 reset |
| :-- | --: | --: |
| Prior delayed maker $750 | +938.56 / 2.89% | +242.84 / 2.27% |
| Prior thirds taker | +2138.01 / 14.77% | +1269.71 / 9.11% |
| Thirds maker | +3171.84 / 11.15% | +1031.17 / 10.17% |
| Thirds taker +5 | +2526.21 / 12.45% | +766.26 / 8.58% |
| Thirds maker +5 | +4137.98 / 12.24% | +1075.11 / 9.11% |
| Risk +5 | +1657.67 / 7.26% | +495.56 / 5.87% |
| Risk +15 | +659.08 / 8.83% | -190.06 / 7.59% |
| Risk +30 | +1841.31 / 7.16% | +144.78 / 6.78% |
| Pullback +5 | +1564.62 / 6.56% | -78.82 / 5.81% |
| Pullback +15 | +1569.16 / 7.17% | +80.79 / 5.89% |
| Pullback +30 | +1139.81 / 8.00% | -279.78 / 7.00% |
| Specialist immediate | +2537.91 / 6.82% | +139.49 / 6.16% |
| Specialist +5 | +2189.59 / 7.20% | +74.80 / 5.71% |
| Thirds +5 stress | +1570.57 / 12.78% | +266.37 / 11.56% |
| Risk +5 stress | -483.24 / 8.73% | -139.76 / 6.86% |
| Specialist +5 stress | +1066.76 / 7.53% | -315.43 / 6.68% |

Hosting excluded: subtract $940 for 47 months at $20/month. Thirds +5 returned
9.24% annualized before hosting and breached 10% drawdown. About 70% of its
net came from 2025 entries. No arm demonstrated the joint return and risk target.

## Execution quality and forward controls

`scripts/check_maker_depth.py DB START_MS END_MS` uses SQLite read-only mode.
It exports only complete 61-frame windows within one capture session, sampled at
five seconds from minute 5 to minute 10 each hour. Pair its JSON with the pinned
December archive using `compare`. Of 357 scheduled windows per coin, 232 each
were complete for BTC and ETH. Testing both directions, 536 of 540 modeled
passive fills also saw the recorded opposite quote move through the modeled
price. These were mechanical probes, not strategy trades; missing windows and
SOL are not classified. Slot volume does not reveal execution price or priority.

The separate `hyperliquid-maker-allocation.timer` uses a pinned release, isolated
UID, empty state, public channels and no credentials. Register once with
`python -B -m scripts.run_maker_allocation register --seed SEED --state NEW_STATE`.
The same module supports `status` and `report` with the registered state.
For 28 days, freeze each decision before minute five; no backfilling or
immediate-entry arms. At :04:35 connect to public L2 and trades for all three
markets, freeze the best bid/ask at :05 and monitor prints until :10.
Deduplicate by coin, venue timestamp and trade ID. At each initial best price,
mark size support only if opposite prints strictly beyond it reach a full
$3,333.33 sleeve, or prints at that level cover displayed size plus a sleeve.
Do not mix that test with the candle limit price. Stale or missing book windows
do not provide positive or negative execution evidence. No queue priority,
partial fills, latency or actual fills are established. Daily reports keep
coverage separate from strategy outcomes and learning labels. No live promotion.
