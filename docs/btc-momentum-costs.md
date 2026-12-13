# BTC momentum shorts: selection versus execution

Read-only retrospective comparison, not a trading rule. The interval is
17 November 2026 00:00 through 7 December 2026 21:00 UTC (exclusive).
No entries, quotes or funding settlements from the ongoing BTC reclaim
study are eligible. The study worker, registration and timers are not used.

## Two separate cohorts

1. Recorded BTC short opens from the previous, SHA-256-pinned paper execution
   report, limited to the direct momentum strategy. Replay refuses to score
   if the previous immediate and delayed controls cannot be reproduced,
   including missing evidence. This sample has already been examined.
2. A market proxy, not additional paper trades. Look at :10 and :35 UTC
   each hour, using the most recent completed five-second book slot with
   two seconds allowed for recording. Require a trailing 15-minute midpoint
   decline of at least 17 bp (the prior stressed round-trip fee and slippage
   budget excluding spread) with both endpoints from one feed session.
   Report the first ten days and remainder separately. This market sample
   shares dates with the first, is not an independent holdout, and must
   never be added to it.

## Fixed policies

- Enter immediately, or wait 60 seconds. Use the first fresh two-sided book
  observed after the request, allowing at most two five-second slots.
- Sell pressure: after 60 seconds require a 2 bp or larger one-minute drop,
  at least 60% seller-initiated notional and a spread no wider than 1 bp.
- Failed bounce: at the same decision time require an intermediate rise
  of at least 2 bp, followed by a drop of at least 2 bp from the peak and
  the same spread cap. Both filters require a complete same-session minute.
- Passive entry: at 60 seconds post at the last available ask instead of
  crossing the spread. Cancel a marketable initial book, or expire after
  60 seconds without chasing. A later fresh bid must be strictly more than
  1 bp above the limit with enough displayed depth. Model entry at the
  posted price with no improvement. Also test this conditional on sell
  pressure. A sampled book cannot prove queue position, intervening fills
  or broker acceptance. Quote-through is a proxy, not a confirmed fill.
- All arms compare to cash, share the exit 15 minutes after the original
  timestamp and use independent $75 capped positions. Model [Hyperliquid
  base perpetual fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)
  of 4.5 bp per taker leg or 1.5 bp per maker entry. Taker legs add 1 bp
  base or 4 bp stress slippage. Include the observed spread and strictly
  supported signed funding. Fee assumptions are not account-specific.

For all policies use a common denominator. Count explicit skips, rejected
posts and expiries as no exposure. Missing observations, ambiguous funding
and insufficient exit evidence are unmeasured. Show raw coverage even for
excluded rows. Selection effect is the delayed baseline on retained rows
minus the full matched delayed baseline. Execution effect compares each
policy against delayed entry on those same retained rows. Their sum equals
the change in net. A zero-fee diagnostic is a sensitivity, not an offer.
Cash-only results and one-winner dependence are not evidence of an edge.
No optimization loop, model update, promotion or trading permission.

## Reproduction

Use a dedicated output directory outside every study and worker directory.
Capture once before the quote archive rotates; retain the digest, compressed
input and original paper receipt independently. The run step is offline.

```sh
python3 -B -m scripts.replay_btc_momentum capture \
  --receipt "$RECEIPT" --quotes "$FLOW_DB" --funding "$PAPER_FUNDING_DB" \
  --tape "$OUT/quotes.json.gz"
python3 -B -m scripts.replay_btc_momentum run \
  --receipt "$RECEIPT" --tape "$OUT/quotes.json.gz" --sha256 "$DIGEST" \
  --out "$OUT/results.json"
```
