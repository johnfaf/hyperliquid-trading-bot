# Stop and execution comparison

This is a research-only comparison. It cannot submit, cancel or modify orders. It
does not replace the Telegram rehearsal, change a pilot stop, or write to any
existing forward study.

## Reproduce

Use the existing pinned portfolio-investment archive and the regime study's
validated market inputs. Both the new output directory and HTML must be absent.

    python -m scripts.replay_stop_routes --evidence EVIDENCE_ROOT --out NEW_RUN
    python -m scripts.render_stop_routes NEW_RUN comparison.html

The two primary trade traces include missed orders. Their SHA-256 hashes are in
summary.json. The renderer checks those hashes, arm coverage and net accounting.
The 2026 slice starts with fresh cash, not profits or losses from earlier years.
It is a diagnostic, not an untouched holdout. All 40 settings use the same
archived directional opportunities; no carry or hedge trades, extra trading
filters, human approval delays or operating costs are included.

## Mechanics

- Pilot: one highest-weight eligible symbol per week, maximum $12 notional,
  minimum $10. Shared: $10,000 total allocated by original weights. Quantities
  round down. No leverage, recycling missed entries or reinvesting gains.
- The old pilot taker reference has a 2% emergency stop off a 20 bp buffered
  limit. The old shared reference has only strategy exits. Compare 1%, 2%,
  3%, 4%, 6%, 2% off the simulated fill, and the greater trailing 7/30-day
  daily return standard deviation clipped to 2-6%. All retain model exits.
  A gap through a trigger uses the worse opening price. A same-bar breach
  counts. These are trade candles, not a reconstruction of mark-price triggers.
- Taker entries cross immediately. Maker-first posts for one five-minute bar
  at last close less half-spread for buys (plus for sells). Require opposite
  price penetration over 1 bp; otherwise cross within a 20 bp price guard or
  skip. Rejected posts cross immediately. All exits are taker. Asset routing
  takes ETH and tries passive BTC/SOL. Adaptive crosses if signed 15-minute
  momentum exceeds estimated spread, slippage and the fee difference combined
  AND either exceeds half an estimated 15-minute standard deviation or the
  one-hour return volatility exceeds 1.5 times the day estimate. Hybrid takes
  ETH and uses adaptive BTC/SOL. Only completed returns feed these inputs.
- Historical Binance data and funding with fixed spread estimates, 4 bp adverse
  slippage per taker fill, 1.5/4.5 bp maker/taker fees. Sensitivities separately
  require 5 bp penetration or reduce realized slippage to 1 bp. Routing stays
  fixed. Passive queue priority and latency cannot be inferred from candles.
- Mark open positions together on a five-minute clock after estimated costs to
  liquidate and accrued funding. Assume simultaneous favorable extremes before
  adverse extremes, including the stop candle but not after exit. This is a
  conservative drawdown estimate, not the observed tick sequence. Gross P&L
  embeds spread and slippage; net subtracts both commissions and signed funding.

## Independent observer

Register once in a fresh dedicated directory with the attested release mounted
read-only. Pin the image ID, release and unprivileged UID:GID in the service's
own environment file. The isolated timer runs only public market reads; the
container's only persistent writable mount is its records directory. No existing
worker needs a reload or a new mount.

Monday UTC: collect completed signals after 00:10, freeze the decisions and
observed quote spread before 00:15, model entry at 00:15 (five minutes later
than the historical replay). An empty signal week is valid. Late decisions
are refused, not backfilled. After 00:20 the next Monday, fetch completed
Hyperliquid five-minute bars and hourly funding plus the Binance strategy exit
inputs. Reuse the captured spread as a proxy, not as a guaranteed execution.
Retry on the same timer; missing data is an error, not zero funding. The
52-week registration ends without automatic parameter changes.

The module scripts.run_stop_routes_shadow accepts register, tick, status or
report plus --state /study in the dedicated container. The latter two use a
read-only SQLite connection. Check the journal of hyperliquid-stop-routes.service
for missed windows. A missed decision requires review and a fresh registration,
never editing the recorded timeline. To pause just this experiment, disable
and stop hyperliquid-stop-routes.timer; preserve the ledger.
