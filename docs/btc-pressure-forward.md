# BTC pressure + post-only: forward shadow

This is an independent no-order market screen, not a mirror of paper
approvals. Do not use the BTC reclaim registration, outcome store, funding
ledger, runtime settings, trading credentials or worker deployment. The only
common live input is a read-only mount of public BTC flow frames. A service
with no IP network access writes a new private SQLite ledger.

## Protocol

* Freeze one attested release and its source hashes before the first slot.
  Take the next :10 or :35 UTC at least two minutes after registration,
  then both each hour for 60 days, exclusive end (2,880 slots). Pre-start
  observations are for trailing features only. No tuning or early scoring.
* Use the market screen and conditional passive rule in
  [the retrospective comparison](btc-momentum-costs.md): 17 bp decline
  over 15 min, then 2 bp further decline, at least 60% seller notional and
  at most 1 bp spread. Use completed five-second frames through t+55 s.
  At t+58 s record the decision, inputs, assumed equity and order size.
  Require a durable commit before t+60 s. No backfill of missed decisions.
* Post at the recorded ask at t+60 s. Reject a marketable first observation,
  then require a bid strictly over 1 bp through with sufficient size within
  60 s. Model a cover on the first fresh ask after t+15 min. Resolve at
  t+15 min 20 s or later. No interval crosses hourly funding. A sampled
  quote cannot verify queue position or a fill.
* Start each cost path with $10,000, no other exposure or leverage. Use
  floor(equity / (ask * 1.00015), 5 BTC decimals), reserving the maker
  fee. Compound independently. Primary: 4 bp exit impact; secondary:
  1 bp. Maker/taker fees: 1.5/4.5 bp. Compare with idle cash. This is
  distinct from the unchanged $75 retrospective comparison and bot limits.
* Count missing, stale, late or unsupported exits as unmeasured. Continue
  with the last measured balance for diagnostics, never call this a
  complete portfolio if any slots are unknown. The drawdown uses closed
  trades only. No automatic approval regardless of results.

## Operation

Use only a fresh release path ending in its full Git revision and a new
nonexistent state directory. Pin the release in the study's own
`/opt/hyperliquid-pressure-forward/current` link; never retarget it.
As root, from that path:

```sh
state=/var/lib/hyperliquid-pressure-forward
python3 -E -s -B -m scripts.run_pressure_forward register --state "$state"
chown ubuntu:ubuntu "$state" "$state/shadow.db"
chmod 0444 "$state/registration.json"
install -m 0644 deploy/research/hyperliquid-pressure-forward.{service,timer} /etc/systemd/system/
systemctl daemon-reload
systemctl start hyperliquid-pressure-forward.service
systemctl enable --now hyperliquid-pressure-forward.timer
python3 -E -s -B -m scripts.run_pressure_forward status --state "$state"
```

Retain the registration, its digest, and the verified release off host.
Status reports coverage, never interim performance. After the end the
next tick writes `final.json` and subsequent service invocations are skipped.
The `final` command checks the full schedule before returning a report.

## Historical diagnostic only

The same sizing can be applied to the sealed **pre-study** Hyperliquid
sample (17 November through 7 December 2026, exclusive 21:00 UTC) and a
separate January-to-date BTCUSDT perpetual candle proxy:

```sh
python -B -m scripts.pressure_bars "$FRESH_DIR"
python -B -m scripts.replay_pressure_equity --bars "$FRESH_DIR" --digest "$MANIFEST_SHA" \
  --tape "$PRE_STUDY_GZIP" --tape-digest "$TAPE_SHA" --receipt "$PAPER_RECEIPT" --out "$NEW_REPORT"
```

Use [Binance public data](https://github.com/binance/binance-public-data)
USD-M 1m archives with published SHA-256 checksums, and timestamp-bounded
public futures klines for warmup and the incomplete month. Pin the local
manifest, check continuity, never include an open bar. Approximate the
two endpoints with completed minute closes, sell share with quote volume
less taker buy volume, and bid/ask with price minus/plus $0.50. Assume
USD/USDT parity, full depth and [Hyperliquid base perpetual fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees).
Use the following minute's open for post rejection, then high for a
trade-through proxy or close for a stricter sensitivity, and t+15 min
open plus half spread for cover. Entry and exit within a bar cannot be
resolved; do not equate these results to Hyperliquid. Report same-window
fill overlap to expose that mismatch. The separate infrastructure estimate
deducts $20 per month pro rata at the end, not from the trading balance.
No annualization, extrapolation, retraining or execution permissions.
