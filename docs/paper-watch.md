# Price watch of the paper trades

With `PAPER_WATCH_ENABLED=true` a thread of its own looks at the prices of all open paper trades every five seconds,
so a slow round of the bot cannot delay a stop. The server's settings
(`deploy/dashboard/hyperliquid-dashboard.compose.yml`) turn it on. It needs `PAPER_PORTFOLIO_GUARD_ENABLED=true` and
starts only while real trading is off. The dashboard page **Status** says how it is doing.

- **Prices** are the middle of Hyperliquid's public order book, not a promise that an order would be filled there. This
  is no stop at the exchange and no guarantee against larger losses.
- **No new trade without a fresh look.** When the last complete look is older than 15 seconds, new trades wait. When a
  price was missing in the last look, they wait for the next one, because the loss limits need to know what the account
  is worth. Prices that did arrive still close trades. A trade that has just opened counts as seen for 15 seconds,
  because its entry was a fresh price. Until December 2026 it did not, so only the first idea of a round could become a
  trade.
- **After a gap.** A stop or a target stands for an order that waits at the exchange. If nobody saw a price for more
  than two minutes, because the bot was down or the exchange did not answer, the one-minute prices of that time decide
  whether the trade was closed, when and at what price. That also holds without this watch.
- **Size:** the size that the loss limit allows, times `0.005 / hourly swing` of the last 24 hours, at least 0.25 and at
  most 1. Without those 24 hours there is no trade. Stops do not move because of it.
- **After a losing short** the same coin takes no new short for six hours.
- **A long and a short for one coin in the same round** cancel each other out.
- One trade does not make room for another while the watch is on.
- With Telegram set up, it sends one summary for each full hour in which something opened or was refused.

Until December 2026 it also refused every short within 24 hours of a rise above the 24-hour average. That is true in 43%
of all hours, and those shorts did as well as the others, see [the entry rules](entry-rules.md).

`paper_watch_status` in the table `bot_state` holds the number of looks and the longest gap, renewed once a minute.

# The shared SMA24 study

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
