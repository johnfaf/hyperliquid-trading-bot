# Paper risk worker and shared SMA24 study

## Paper worker only

Keep the current VPS config files in order, append deploy/vps/compose.paper-watch.yaml
from the attested release and set PAPER_WATCH_REV to that release's commit.
Check for an empty open book first. Use compose up -d --no-deps --no-build bot.
Do not rebuild the base image, restart the approval bot, change a study timer or
attach any research ledger. Roll back by removing just this overlay from the
compose invocation while flat. Existing forward workers keep their registered
code. The watch is opt-in; it requires paper-only mode and the portfolio guard.

- A price thread, independent of the research schedule, targets a five-second
  period and fetches public Hyperliquid books for open positions concurrently.
  It uses validated midpoints, not guaranteed order fills. The old scheduled
  exit calls stand down for this worker. Incomplete or slow cycles block new
  entries; valid quotes still get processed. In-process health expires after
  15 seconds; this is not an exchange-native stop or a loss guarantee.
- Inspect bot_state.paper_watch_status for successful checks, missed checks
  and maximum start-to-start gap since boot. It is a minute snapshot, not
  the admission signal. Each entry must also pass the existing equity check.
  A recently opened position must be covered before adding another.
- A losing short blocks same-coin shorts for six hours. Opposite eligible
  directions on one coin in a strategy batch are both rejected. A completed
  hourly upward SMA24 cross within 24 hours, still above SMA24, vetoes shorts.
  This comparator does not buy. Non-atomic strategy rotations are deferred
  while guarded, so a veto cannot force liquidation of the prior holding.
- Use the last 24 completed hourly log returns. Multiply risk-capped quantity
  by min(1, max(0.25, 0.005 / hourly sample volatility)), taking 1 for zero
  volatility. Missing hourly data blocks the entry. No widening of stops.
- Existing paper opening notifications include sizing context. A separate
  notifier summarizes the latest completed UTC hour with a five-minute
  recording grace, aggregating rejections without relaying provider text.
  A failed send is retried within that reporting window. No Telegram polling,
  order approval or trading credentials are added.

## Offline comparison

    python -m scripts.replay_shared_sma --evidence EVIDENCE_ROOT --out NEW_DIRECTORY

Uses the pinned history loader, December 2021 warm-up, January 2022 through
November 2026 inclusive. A separate Jan-Nov 2026 slice starts fresh. Excludes
fixed infrastructure costs. No optimization, compounding or live orders.
One $10,000 balance; simultaneous entries split available unreserved cash
without reusing intrabar proceeds. Initial allocations are capped at $75,
$750 (7.5% each), volatility-scaled $750, or one-third per asset. Only one
long per asset. New entries reserve fees and use venue precision.

An hourly close crosses above its 24-hour SMA; use the following open,
not the signal close. Exit after 24 hours, a 2% stop or 4% target, whichever
comes first. Opening gaps use the open. If both barriers trade inside one
five-minute bar, use the stop. Cumulative funding follows historical Binance
settlements; 4.5 bp taker fee per fill and 5 bp adverse slippage plus fixed
half-spread. Stress doubles slippage. This is a historical proxy, not a
tick-level reconstruction of the Hyperliquid pilot. Drawdown uses simultaneous
favorable then adverse liquidation extremes, bounded by exits. summary.json
includes per-asset contributions and hashes for full-period trade traces.
