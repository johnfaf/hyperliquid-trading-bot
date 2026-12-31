# Paper VPS storage

The dashboard publisher measures filesystem space and the paper SQLite
ledger size without walking the database. It keeps bounded hourly samples
to estimate primary database growth and alerts on low space, or on a
trend that would reach the operating reserve within three days. The trend
is an estimate, not guaranteed runway. Alerts are deduplicated for one day
per severity. It never deletes, compacts, or resets a ledger.

The rollout checks capacity before the Docker build, and again before
the SQLite backup. It reserves two copies of the ledgers plus a
2 GiB operating buffer, or one copy when none goes to another machine.
Existing WAL bytes are included. When most of the database file is the
room of deleted rows, the copy on the server goes without that and needs
less. Correct a
capacity shortfall before a full rollout; do not override the check.
Keep the newest raw rollback and the independently verified encrypted
off-host copy. Archive savings do not change the size of the running
database.

Copies that earlier updates made can be compressed. Each is compared with the
original before that goes. This compresses the oldest first and stops as soon
as the next update has room. `deploy/update-server.sh` does it by itself when
there is too little:

```bash
sudo python3 -I -B /opt/hyperliquid-releases/FULL_SHA/scripts/archive_sqlite_rollback.py \
  --until-room-for /srv/hyperliquid-bot/paper/bot.db
```

The bot deletes what nothing reads any more, a few thousand rows a minute, in
short steps (`src/data/housekeeping.py`): check-ups of the data sources after
2 days, scores of strategies and what the wallets held after 30 days. Until
December 2026 it also stored every look at every Polymarket question, which was
three quarters of the database and which nothing read; all of those rows go the
same way. Trades, decisions, wallets and studies are never deleted. While
something reads the whole database, such as the check after a start, SQLite
cannot empty its log. Then the deletions wait as soon as the log has 64 MB.

SQLite keeps the room of deleted rows inside the file. The Status page of the
dashboard says when most of the file is empty. This says how much, and changes
nothing:

```bash
sudo docker exec hyperliquid-bot python -m scripts.vacuum_runtime_db --dry-run
```

This makes the file small. The paper bot is off for that time, which can take
some minutes. Its trades stay open, and at its next start it closes those that
reached a stop or a target meanwhile. `trap true HUP` lets the command go on
when the connection breaks; without it the bot would stay off then:

```bash
trap true HUP; sudo docker stop -t 120 hyperliquid-bot && sudo docker run --rm --user bot --network none --volumes-from hyperliquid-bot hyperliquid-bot:vps python -m scripts.vacuum_runtime_db --db-path /data/bot.db; sudo docker start hyperliquid-bot
```

It needs free room for two copies of what is left, and refuses to start without
it. Do not run it beside the running bot: nothing else can write until it is
done, so the bot's own work fails, for example the daily search for wallets.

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
the required SQLite tables. With `--compact`, it also compresses the Polymarket
questions that older versions stored, measures the compact candidate, and
compares the decoded questions and core trading tables, all on that disposable
restore. Scratch is
discarded; the encrypted archive is retained unchanged. Neither command
changes the running database, worker version, or rollout capacity gate.
