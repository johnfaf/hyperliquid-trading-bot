# Hourly market selector: research only

This experiment has no order channel. The active paper bot, Telegram pilot
and existing registered observers do not load this release.

## Compare like with like

    python -m scripts.replay_market_selector --evidence EVIDENCE_ROOT --out NEW_RUN

Use the pinned SMA24 archive, the historical price and funding archives and
the separate December Hyperliquid files. The run first reproduces the exact
original scaled SMA24 trade hash. Do not replace the inputs or overwrite a
prior run. The matched test is January 2023 through November 2026 (47 months).
2022 initializes the training window, not the score. Jan-Nov 2026 and Dec
10-24 2026 (through 21:00 UTC, exclusive) start with independent fresh cash.
These dates and strategies have been examined before. The temporal split
prevents training on the next month's outcomes, not research selection bias.

All policies use one $10,000 unlevered balance, up to $750 per entry unless
otherwise labeled, a 2% stop, 4% target and 24h maximum hold. Gaps execute
at the opening price. A simultaneous stop and target takes the stop. Price
signals use only completed hourly closes. The historical proxy enters at
the next open. Compare maximum open-equity drawdown using five-minute
favorable then adverse extremes together across the book. Actual intrabar
order is unknown. Simulated exits include liquidation costs. Historical
funding follows the Binance settlement calendar; the December sample uses
hourly Hyperliquid rates. A positive funding bill is a cost. Use 4.5 bp
commission per side, fixed half-spreads and 5 bp slippage per fill. Stress
uses 10 bp slippage with the same models, not retrained models. Real order
queues, latency and mark triggers are not reconstructed. Hosting excluded.

## Decisions

1. From 49 consecutive hourly closes, take the signed 48h log move over
   accumulated absolute hourly log moves. Price above SMA24 above SMA48
   with efficiency at least 0.20 is uptrend; reverse for downtrend. Above
   SMA24 while SMA24 <= SMA48 is recovery; remaining hours are sideways.
2. SMA buys a fresh upward SMA24 cross. Momentum trades a break of the
   prior 24 closing extremes in either direction. Regime-only permits SMA
   in uptrends and recoveries. The fixed selector uses aligned momentum
   in trends, SMA in recoveries, and otherwise stays in cash.
3. The cost filter adds a fixed 2022 score to the selector. Scores pool
   three assets by regime and signal. Build two separate reference books
   (SMA, momentum) with at most one open trade per coin per book. Use only
   realized net basis points per entry notional after commissions, slippage,
   spread and funding. Require 30 observations and a mean minus half a
   standard error of at least 5 bp. This is a ranking heuristic, not a
   statistical guarantee or a statement of independence.
4. Walk-forward recalculates those scores every UTC month from the last
   365 days of entries closed strictly before the cutoff. A trend pullback
   SMA entry can compete with an uptrend breakout. Pick the highest eligible
   current candidate, otherwise cash. Open positions keep their exits.
   Volatility sizing scales the cap down only, using the existing SMA study
   rule. Fixed ($75) and thirds are sizing sensitivities, not recommendations.

The rolling variant changes both calibration and the allowed trend crossover;
do not attribute its entire difference from the fixed cost arm to refitting.

## Independent VPS observation

Stage the attested source and the reproducible seed.json from NEW_RUN. The
observer checks a pinned SHA-256 digest of the seed before registration and
each tick. Register in a new dedicated directory with no network; preserve
the registration, seed and release read-only. Only records is writable.
The dedicated systemd service uses an unprivileged user and public data.
Run scripts.run_market_selector with register --seed FILE, tick, status or
report and --state DIR. The status and report actions use SQLite read-only.

For 28 days, freeze all three forecasts in the first five minutes of each
hour. The simulated entry is one bar later than the historical replay.
Missed hours stay empty and flag an incomplete sample. Each completed 24h
block adds five-minute candles and hourly funding, then replays the entire
observed prefix. The daily books include liquidation marks for open positions;
marked trades are excluded from training. The next month may add clean
completed forward outcomes committed before the cutoff to the dated archive
seed. There is no backfill between the archive and registration. Monthly
estimates therefore have an explicit coverage gap. The current policy and
all six controls stay in shadow. Stop only hyperliquid-market-selector.timer
to pause; never edit a frozen decision or restart another study.
