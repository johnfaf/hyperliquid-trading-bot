# Paper VPS storage

The dashboard publisher measures filesystem space and the paper SQLite
ledger size without walking the database. It keeps bounded hourly samples
to estimate primary database growth and alerts on low space, or on a
trend that would reach the operating reserve within three days. The trend
is an estimate, not guaranteed runway. Alerts are deduplicated for one day
per severity. It never deletes, compacts, or resets a ledger.

The rollout checks capacity before the Docker build, and again before
the SQLite backup. It still reserves two copies of the ledgers plus a
2 GiB operating buffer. Existing WAL bytes are included. Correct a
capacity shortfall before a full rollout; do not override the check.
Keep the newest raw rollback and the independently verified encrypted
off-host copy. Only archive selected inactive older rollback files,
using the existing round-trip hash verifier. Archive savings do not
change the size of the running database.

New Polymarket market snapshots compress the opaque raw JSON payload
losslessly when the versioned JSON envelope is smaller. The replay
reader supports both formats and declines corrupt compressed records
instead of substituting current market data. This does not alter scan
cadence, timestamps, numeric price/liquidity columns, market metadata,
trade history, or historical database rows. Older application versions
should not be used to replay snapshots created with the new codec;
they cannot decode the new evidence format. No migration or automatic
VACUUM is part of this release.

## Off-host restore drill

On the trusted recovery computer, `scripts/capture_offhost_paper.py` pulls a
fresh replica of each existing SQLite ledger using the same pinned version
of SQLite's remote-copy tool at both ends. The remote service mounts the
source database file read-only and aborts below 4 GiB of server free space.
It stages no full copy on the server. Separately captured journals are not a
single cross-database transaction. The only retained capture is compressed
and encrypted with the recovery keyring's public recipient.

The live capture and its restore verifier both support `--max-ledger-gib`.
It defaults to 20 GiB and accepts integer limits up to 64 GiB. Use the same
explicit limit on both commands when a ledger exceeds the default. Capture
checks the current database and WAL sizes before transferring, sizes local
scratch space from that measured total, and keeps checking server and local
free space during transfer. Restore still reserves its selected limit plus
2 GiB locally, or two copies plus 2 GiB for the compaction experiment.

Use `scripts/verify_offhost_paper.py` with the reported encrypted SHA-256.
Feed the existing recovery identity through stdin only. It authenticates and
restores the archive into off-host scratch, hashes the contents, and checks
the required SQLite tables. With `--compact`, it also tests the current
Polymarket codec on that disposable restore, measures the compact candidate,
and compares the decoded snapshot data and core trading tables. Scratch is
discarded; the encrypted archive is retained unchanged. Neither command
changes the running database, worker version, or rollout capacity gate.
