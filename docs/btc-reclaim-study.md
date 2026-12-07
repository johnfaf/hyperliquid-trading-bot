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
