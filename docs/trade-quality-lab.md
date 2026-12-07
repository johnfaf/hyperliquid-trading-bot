# Trade Quality

The private dashboard page at `/trade-quality` separates crypto roster
evaluations from stock worker cycles. An unavailable feed is **Unmeasured**,
not zero. Crypto empty rosters include disabled/skipped routes; only explicit
`no_signal` checkpoints are reported as no signal. The order row counts
rejected or canceled orders with no matching fill in the local journal. It
uses exact client IDs, ignores pending orders, and does not replace
reconciliation against the broker. Stock activity requires the updated VPS
status publisher; missing fields are not inferred from earlier logs.

## BTC scalping audit

```sh
python -m scripts.audit_btc_scalping --db /private/bot.db --days 30
```

Opens the SQLite ledger read-only. Use `--immutable` only for a standalone
restored snapshot, never for the active WAL-backed ledger. The close cohort
is grouped by route and side. The decision cohort instead uses decision
creation time and counts linked paper opens, explicit rejection, simulated
execution failure and unresolved evidence. These are independent cohorts,
not a broker fill ratio. In particular, no linked trade does not imply a
rejected or unfilled order.

The ledger's net P&L already includes recorded modeled fees, slippage and
funding. The audit adds half the incremental round-trip bps to each leg's
notional (including leverage once). It reports the trade and UTC-day
concentration checks separately and reports the subset whose modeled cost
arithmetic and funding coverage can be cross-checked. No live spread,
slippage or fees are certified. Missing cost evidence, small cohorts or
positive P&L concentrated in one day are not promotion evidence.

### Funding coverage

```sh
python -m scripts.report_paper_funding --paper-db /private/bot.db --days 30 \
  --coin BTC --strategy-type scalping --source strategy
```

Unmarked cross-hour trades are reported separately from trades opened
under the recorder. A modeled trade that closed before any settlement was
due is counted separately from a cross-hour close. The Research page shows
the last 24 hours. Its close-gap breakdown distinguishes a missing oracle
or rate, a conflict, and a rate actually received after the close.

The public collector can retry missing settlements for closes within the
last two hours when it already has a valid pre-settlement oracle sample.
It prioritizes open positions and caps extra assets per run. It writes the
actual receipt time to the public-data sidecar; it never edits the close,
account balance, or verification outcome. An offline import, an unavailable
oracle, and a late receipt cannot certify the original paper P&L. This is
not an account's actual broker funding.

## Matched BTC replay

One independent opportunity per UTC day. All arms get the first eligible
completed-candle Arena trend signal in the first 23 bars, the same BTC tape,
the same next-open fill model, and the same initial $50 notional per
opportunity. The entry-only challenger skips candidates below 0.60
confidence with no substitution. The exit-only challenger uses the exact
same entry and the existing bounded 2x ATR exit with favorable stop
tightening effective on subsequent candles. Cash has zero exposure.
Fees, historical funding and base/stressed slippage are applied. The
earliest daily cutoff leaves room for the full 18-hour time limit.
Results do not describe the VPS portfolio; they are modeled research
round trips. The restricted daily slot is intentional and is not an
estimate of an unrestricted strategy's return.

Use `rehearse` to run an already observed period. This does not lock or
validate a forward holdout:

```sh
python -m scripts.run_matched_trade_lab rehearse --from "$START" --until "$END" \
  --market "$CAPTURE" --market-sha256 "$CAPTURE_SHA256"
```

Use `freeze` to make a new exclusive plan at least a full day before its first
UTC midnight. Save the printed plan SHA-256 in an independent timestamped
change record before the window starts. The local declaration is not an
independent timestamp attestation. Editing pinned replay code or inspecting
a period before declaring it requires a new, unobserved window.

```sh
python -m scripts.run_matched_trade_lab freeze --from "$START" --until "$END" --plan "$PLAN"
# After END, capture the whole period using scripts.fetch_hyperliquid_replay_market.
python -m scripts.run_matched_trade_lab run --plan "$PLAN" --plan-sha256 "$PLAN_SHA256" \
  --market "$CAPTURE" --market-sha256 "$CAPTURE_SHA256"
```

Start and end are UTC midnight ISO 8601 values. Capture candles with the
existing Hyperliquid collector; the loader refuses missing BTC candles,
funding hours, and warmup. Reports include paired day-by-day outcomes and
deltas vs. the control and cash. No timer, broker order, or trade setting is
modified by either report. A separate prospective paper run is still
required for measured execution and for comparison to the live paper arm.
