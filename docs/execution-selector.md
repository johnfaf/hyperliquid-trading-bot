# Shared BTC / ETH / SOL maker-first research

No credentials, broker calls, portfolio writes, Telegram approvals or live execution.
Run `python -B -m scripts.replay_execution_selector --evidence ROOT --out NEW_DIRECTORY`
with the pinned archives from the market-selector and shared SMA studies. Each arm
has its own **one** $10,000 ledger across all three markets. Previous pooled taker
results are checked for exact equality (net, fees, funding, drawdown, trades, coins).
The SMA reference trade digest must match before fitting. Output includes the full
trade record for each arm, monthly models, a forward seed, hashes and summary.

## Frozen comparisons

- 2022 trains the initial model. Monthly refresh uses taker reference outcomes
  opened in the trailing 365 days and closed strictly before the boundary.
  No changes to the original direction, regime or cost thresholds.
- Post at last completed five-minute close less half spread for buys, plus
  half spread for sells. Reject marketable posts, otherwise require the opposite
  quote proxy to cross through the price by more than 1 bp within one bar.
  Rejection falls back at the open; expiry at the next open. Do not chase over
  20 bp, including costs embedded in the fill. No re-use of pending allocations.
  Count an immediate stop, never book a target on the passive fill candle.
  Fill-bar extremes remain in the conservative drawdown envelope.
- 1.5 bp maker, 4.5 bp taker, modeled half spreads, 5 bp taker slip per leg,
  observed signed funding. All exits taker, 2% stop, 4% target, 24h timeout.
  Strict: 5 bp penetration. Stress: strict plus 10 bp taker slippage.
  These are candle proxies, not evidence of queue position or actual fills.
- Coin-specific arm keeps the same minimum 30 trades and 5 bp adjusted score
  separately per coin. No fallback to pooled signals. Adaptive scales $750 to
  $3,333.33 before volatility sizing using adjusted edge and sample size,
  limits new allocations to 44% aggregate opening equity less current exposure,
  and tapers sizing from 100% to 25% between 4% and 8% drawdown. No DD guarantee.
- Opportunity arm adds a recent (90 day) coin-specific check only after a local
  veto: minimum 12 trades, 10 bp adjusted score, $375 before risk scaling.
  Extra trade P&L is not portfolio uplift: positions may crowd out later entries.

## Results (net USD / max drawdown)

Binance futures proxy, Jan 2023 through Nov 2026 (47 months), and a separate
Jan-Nov 2026 reset. Hosting excluded. This is repeated historical research,
not an untouched live sample.

| Arm | 47 months | 2026 reset |
| :--- | ---: | ---: |
| Prior pooled taker | +479.18 / 3.49% | +285.71 / 2.34% |
| Pooled maker-first | +715.37 / 2.65% | +233.81 / 2.59% |
| Pooled maker, volatility sized | +694.88 / 2.08% | +163.34 / 1.86% |
| Maker with per-coin models | +116.83 / 3.95% | +99.25 / 2.54% |
| Add adaptive size | +368.39 / 6.39% | +106.45 / 3.50% |
| All four | +245.90 / 6.41% | -75.96 / 5.17% |
| Pooled maker, strict | +426.90 / 3.29% | +182.88 / 2.60% |
| Pooled maker, stress | +197.51 / 4.28% | +176.71 / 2.67% |
| All four, stress | -572.31 / 8.40% | -250.48 / 6.09% |

A separate Dec 10-24 Hyperliquid window had no pooled trades and nine all-four
trades (-$10.39, 0.50% drawdown). No stitching of disconnected periods.
Do not promote based on these tests. Check delayed variants against the observer.

## Independent observer

Use the separate `hyperliquid-execution-selector.timer` only with a pinned
release and image, dedicated UID and new state directory. Register once with
`python -B -m scripts.run_execution_selector register --seed SEED --state NEW_STATE`.
Use `status` or `report` with the same state and release. Do not repoint another
observer. Starts next UTC hour for 28 days. Hourly decisions use 49 closed levels,
are committed in the first five minutes, and enter the simulation no earlier than
minute five. The second timer slot retries only missing decisions. Daily scoring
uses complete five-minute bars and hourly funding; open marks are never labels.
Only a clean prefix settled before a new month can augment the seed. Missing
hours are reported and cannot be backfilled. The timer does not send orders.
