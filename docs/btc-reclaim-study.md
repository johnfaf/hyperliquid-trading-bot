# BTC reclaim and continuation study

This is a read-only experiment, not a bot strategy. It needs the existing
BTC bid/ask capture and paper funding/oracle ledger. Neither Kronos nor the
execution worker participates. Assets, thresholds, costs, and the primary
comparison are frozen in `btc-reclaim-two-hour-v1`.

## What competes

- Observe BTC midpoints at one-minute boundaries. When its 15-minute move
  first crosses 50 basis points in either direction, pin the pre-move
  midpoint and the median spread of the preceding 15 minute observations.
- In the next 45 minutes, require a 2 bp reclaim beyond that pinned midpoint
  against the shock direction. The spread must be at most 3 bp and at most
  1.5 times its pre-move median. A gap or reconnect before confirmation
  invalidates the pending shock.
- Reversal trades against the shock; continuation trades with the shock.
  Both wait for the same reclaim, enter using the same next five-second
  book slot, and exit on the same book slot two hours later. Cash takes no
  exposure. They are three alternate policies, not simultaneous positions.
- Reserve the window at signal time even if later price or funding evidence
  is missing. Both sides must have enough displayed depth at both endpoints.
  Quotes must be fresh and actually received after the corresponding
  decision/exit instruction time. Intermediate books are not required once
  the position is open because the study has no intrawindow exit.
- The models use bid/ask, a $75 fee-inclusive cap, 4.5 bp fees and 1 or
  4 bp additional slippage per side. Signed funding uses the existing
  immutable settled-rate and pre-hour oracle receipts for both hours.
  Missing/unusable inputs are explicit unmeasured events, not zero returns.
  Observed quotes and depth do not guarantee fills or reproduce latency.

## How to run

From the verified release (`REVISION` is the full Git hash):

```sh
QUOTES=/var/lib/hyperliquid-absorption/data/flow.sqlite3
FUNDING=/srv/hyperliquid-bot/paper/bot.funding.sqlite3
STATE=/var/lib/hyperliquid-btc-reclaim
python3 -B -m scripts.run_btc_reclaim rehearse \
  --quotes-db "$QUOTES" --funding-db "$FUNDING" \
  --start 2026-11-17T00:00:00Z --end 2026-12-07T00:00:00Z --out historical.json
python3 -B -m scripts.run_btc_reclaim register --revision "$REVISION" --out "$STATE/registration.json"
python3 -B -m scripts.run_btc_reclaim forward \
  --quotes-db "$QUOTES" --funding-db "$STATE/funding.sqlite3" \
  --registration "$STATE/registration.json" --registration-sha256 "$REGISTRATION_SHA" --out forward.json
```

Use a private report directory separate from both input ledgers. Outputs
are append-only and registration returns the SHA-256 needed for `forward`.
Keep that digest independently. Registration starts the following UTC hour.
The existing collector supplies public books without a restart. The separate
`hyperliquid-btc-reclaim-funding.timer` records the study's own public oracle
and rate evidence and needs no order credentials or live-paper position.
Pin the verified release at `/opt/hyperliquid-btc-reclaim/current`, save the
returned digest to `$STATE/registration.sha256`, then enable the timer. The
service stops observing at the end of the registered window. The forward
command exposes no interim P&L, and the result is only available after the
fixed 35-day window and 20-minute funding publication buffer. Score promptly
before the source capture rotates out its 60-day data. Revising the rule
requires a fresh registration and a new observation window.

Only the reversal-versus-continuation and reversal-versus-cash tests are
primary. Research review requires at least 30 priced pairs on 10 dates,
90% minute and paired coverage, positive stressed reversal net after
removing its largest winner, and positive lower two-day block bands for
both reversal net and lift over continuation. Historical replays never
pass this forward gate. No result grants paper or live permission, and
neither this gate nor the P&L includes infrastructure overhead.

## Evidence monitor and restore

Research > Investment scorecard shows four operational checks (quotes,
funding, mature pairs and verified archive). These are display-only rows,
not additional investment gates. The separate monitor uses the original
registration digest, source pins and read-only SQLite connections. It counts
the minute and +5 second slots after a 10-second ingestion allowance. It
never settles a position. A rate gets the full 20-minute publication grace.
The dashboard publisher flags stale inputs, overdue hours, coverage below
90%, an archive older than 27 hours or a missing final snapshot. Telegram
delivery is deduplicated after acknowledgement and reports recovery.

The independent `hyperliquid-btc-evidence@observe.timer` runs every two
minutes. The `@archive.timer` restores a new checkpoint daily at 00:42 UTC,
with an extra run at 21:25 UTC on January 11, 2027. Both use the tools release
at `/opt/hyperliquid-btc-evidence/current`, **not** the trial directory.
The private state directory `/var/lib/hyperliquid-btc-evidence` must contain
the attested original release tarball as `paper-source.tar.gz`.

Each ZIP holds the original source archive, registration, exact BTC inputs
for every rule-readable quote slot including warmup, oracle and settled rate
tables, and a manifest with source row counts and digests. The archive
does not contain the trading ledger, API tokens or strategy outcomes.
The ZIP is checked against source rows, SQLite integrity and recomputed
coverage before publication. Daily files are retained independently.
Verification establishes reproducibility, not gap-free data. Keep the
SHA-256 separately and check the transferred copy on a trusted machine:

```sh
python -B -m scripts.btc_study_archive /private/btc-final.zip --sha256 "$KNOWN_DIGEST"
```

Use only verified bundles. To reproduce a final result, unpack in a fresh
private directory, verify the embedded source attestation for the registered
release, and use the original forward command there with the bundled
`quotes.sqlite3`, `funding.sqlite3` and `registration.json`. Daily snapshots
are for recovery, not interim scoring.

## Historical execution comparison

```sh
python3 -B -m scripts.replay_paper_execution_cost --paper /private/bot.db \
  --quotes /private/flow.sqlite3 --funding /private/bot.funding.sqlite3 --out /private/replay.json
```

This standalone diagnostic takes uniquely linked approved direct-strategy
BTC and ETH paper opens from November 17, 2026 through December 7 at 21:00
UTC (exclusive). It never reads the forward funding database or post-cutoff
quotes. Compare the first book observed after the recorded paper open with
the first book after a 60-second wait, at a common exit 15 minutes after
the open. No limit fills or order placement. A maximum of two five-second
slots is allowed, both venue and receipt must follow the target, and an
undersized first book is not replaced. Only fully priced pairs contribute
to the comparison. Reports show missing and shallow books separately, with
net = midpoint move - spread - slippage - fees - signed funding. Figures
are independent $75 capped opportunities, not a portfolio or actual fills.
