# Verified BTC short learning

The learner tests one change in shadow: skipping an already-approved direct BTC scalping short below a frozen raw-confidence threshold. It cannot submit orders, change trade sizing or exits, modify the paper ledger, or approve promotion. Its comparison does not model portfolio effects that would follow from skipping a trade, such as a newly available position slot.

- Training reads only actual paper trades from the preceding 180 days. Exact rule identity, build, and a unique, approved decision snapshot captured before entry are required. It excludes synthetic or reconciliation closes, unreconciled fees or funding, and all replay or hypothetical labels.
- Outcomes are normalized to $75 entry notional and stressed by an additional 16 basis points round trip. A fixed set of thresholds (0.50, 0.60, 0.70) is tested on one rule instance and version, after a one-day outcome embargo. At least 30 trades across 10 UTC close dates must be available, including at least 15 keeps and 5 skips. To qualify, the challenger must improve stressed net, stay positive without its best trade and not worsen realized drawdown.
- The winner and its training sample are sealed once. For 90 days, the learner saves keep-or-skip receipts only for newly opened paper trades on the same rule, observed while still open and within five minutes of entry. Missing observations are not reconstructed. Paired scoring requires the same original score and a verified later close. An unchanged cohort, seven-day settlement window, minimum trade counts, and 95% coverage are required before a human review can be recommended. Changing rules does not start a new trial automatically.

On the VPS, `hyperliquid-btc-short-learning.timer` runs the read-only learner each minute. The private `/var/lib/hyperliquid-btc-short-learning` directory holds the verified dataset, trial ledger, and aggregate report. Only aggregate status is shown on the authenticated Research page.
The service keeps the main paper database file mounted read-only and uses a read-only SQLite connection. SQLite can recreate its WAL/SHM files when no trading connection is open.

## Copy-wallet evidence

Wallet behavior is not proof of ownership or automation. A zero legacy score means the detector did not flag that wallet; it does not establish a human trader. Unknown, excluded, flagged, and low-evidence wallets are kept distinct. Discovery stores the adaptive score, confidence, sample count, and threshold for new scans; older rows are not backfilled with guessed labels. Detection thresholds and copy eligibility are unchanged.
