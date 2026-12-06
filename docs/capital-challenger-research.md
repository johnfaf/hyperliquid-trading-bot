# Capital challenger research

This runner is research only. It never submits or cancels orders, never writes
to a running bot database, and cannot approve paper or live entry. Each
comparison lane independently uses a $75 notional sleeve, one shared
reservation at a time, and a cash benchmark. Do not sum lanes as a portfolio.
All reports are retrospective screens, not untouched evidence of profitability.

- **BTC entries:** compare the frozen direct-strategy BTC short with the latest
  prior same-UTC-time no-signal window of matching four-hour trend and
  amplitude. Controls must end before the candidate is observed, cannot contain
  or overlap known direct signals, and cannot be reused within the cohort.
  Exact rule versions are scored separately; entry eligibility is not selected
  on close P&L. Same eight-hour horizon and next observed quote in both arms.
- **BTC exits:** at the same initial quote and with the same funding model,
  compare eight-hour close against a 0.75% short stop that trails by one risk
  unit after a one-unit favorable excursion. Gaps in protection coverage are
  unmeasured, not assumed fills. A price trigger is priced on the next book.
- **BTC perp vs spot:** test a 30 bp fifteen-minute displacement relative to
  Coinbase and Bitstamp BTC/USD, with a one-hour holding time. The confirmation
  arm also requires unconfirmed broad spot movement, cross-spot agreement,
  lower open interest, and recovered depth. Historical spot bars have a
  conservative modeled publication delay; this is not a live synchronized
  feed or proof that a move was caused by forced selling.
- **U.S. sector ETFs:** after a daily SPY loss of at least 1%, select the most
  resilient of the six fixed sectors if it beat SPY by at least 0.75 percentage
  points. Enter at a SIP quote after 09:35 New York time on the next session;
  exit after three sessions at the same time. The SPY control gets the same
  notional and window. Known corporate-action windows without modeled cash
  adjustments are unmeasured. Neither quotes nor historical stock bars are
  independent proof of broker fills.
- **BTC aligned continuation:** in a distinct lane, require both spot venues
  to move at least 30 bp in the same 15-minute direction and the perp to move
  at least 20 bp without an outsized premium move. With the same spread and
  depth restrictions, compare following the move with fading that exact event
  and cash. This is not another variant of the frozen dislocation rule.
- **SPY recovery:** trade only SPY after a 1% or larger index selloff,
  regardless of sector signals. Compare buying the next morning against waiting
  for at least a 0.25% next-close recovery and buying the following morning.
  Both close on the original exit date; a delayed entry has less exposure.

BTC trades use logged depth, bid/ask, 4.5 bp taker fees per side, and matched
settled funding receipts. A separate historical sensitivity uses the venue's
published hourly rate and an earlier two-venue spot price when the original
oracle receipt is unavailable. It is not a verified funding amount and never
replaces the strict scorecard. All lanes stress entry and exit by eight additional
bp per side. Equity results are before broker-specific costs and VPS overhead.
Stale/missing prices, missing cost receipts, benchmark gaps, unfilled entries,
and blocked slots are kept distinct. Pairwise comparisons use only common
resolved opportunities, and the report preserves denominators and diagnostics
for unpaired rows. Never treat a missing result as cash.

Run from a pinned checkout on a host with the three source ledgers and the
existing **read-only** Alpaca Paper environment. Use a fresh private output
directory. The protocol (with source hashes) is written before data is loaded.
The result includes per-opportunity decisions and available execution timing.

```sh
python3 -I -B scripts/run_capital_challengers.py --out /private/new-trial \
  --crypto-start 2026-11-16 --crypto-end 2026-12-06 \
  --stock-start 2026-01-05 --stock-end 2026-12-05
```

## Forward BTC Trial

Register once in a fresh private VPS state directory with
`scripts/run_capital_forward.py --state /var/lib/hyperliquid-capital-forward --register 30`.
The registered start is after registration. The timer is registered separately
from either trading worker. It records Coinbase and Bitstamp candles only when
received before the original decision slot, together with receipt-timed BTC
open interest. The next book after the actual journaled decision is the entry
proxy, not the quote from before any reporting delay. Every outcome is separate
from its immutable decision. Missing slots are counted, not reconstructed.

The dislocation and continuation lanes stay independent. The forward collector
uses only prospectively sampled Hyperliquid oracle prices and published hourly
rates; there is no historical two-spot funding proxy in the forward score. The
recorder has no stock or crypto credentials and cannot read the trading ledger.
It writes only private research state, stops collecting after its registered
end, and seals outcomes after the settlement grace period. No output from this
runner can grant paper or live approval.

## Forward SPY Trial

The SPY-only selloff/recovery comparison runs independently as
`hyperliquid-spy-recovery-forward.timer`. Register once with the existing
read-only stock data profile and a private state directory. The frozen Alpaca
session calendar determines opens, closes, early closes, and common exit dates.
After each completed close the runner records the daily raw/adjusted comparison
and seals any next-session decision. The recovery arm needs a second, later
close receipt before its own opening quote. Both arms reserve the same sleeve
until the original exit, even if one never fills.

The runner reads the historical SIP quote window after the data delay, but only
when the corresponding commitment predates that window. It does not substitute
today's latest quote or use a later quote to create an earlier intent. It does
not backfill missed decisions, treats missing receipts as unmeasured, and
scores neither arm on position windows with an unmodeled corporate action.
Adjusted/raw prices for both days are requested together to detect a dividend
or split without mixing adjustment vintages. The isolated ledger cannot
authorize broker orders or modify the existing stock pilot or BTC study.
