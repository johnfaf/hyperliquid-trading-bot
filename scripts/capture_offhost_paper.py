#!/usr/bin/env python3
"""Seal live, read-only SQLite snapshots off-host without staging them on the VPS."""

from argparse import ArgumentParser
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recovery_bundle import (
    GIB,
    LEDGERS,
    LIMIT,
    REQUIRED,
    REVISION,
    add_ledger_limit,
    bundle_paths,
    pack,
)

MIN_SERVER_FREE = 4 * GIB
MIN_LOCAL_FREE = 2 * GIB
ARCHIVE_OVERHEAD = 64 * 1024**2
ORIGIN_TOOL = "/opt/hyperliquid-recovery/sqlite-3.54.1/sqlite3_rsync"
PAPER_DIR = "/srv/hyperliquid-bot/paper"
ORIGINS = {
    "bot.db": f"{PAPER_DIR}/bot.db",
    "decisions.db": f"{PAPER_DIR}/bot.decisions.sqlite3",
    "orders.db": f"{PAPER_DIR}/bot.orders.sqlite3",
    "risk.db": f"{PAPER_DIR}/bot.risk.sqlite3",
    "funding.db": f"{PAPER_DIR}/bot.funding.sqlite3",
    "signals.db": f"{PAPER_DIR}/bot.signals.sqlite3",
    "crash.db": f"{PAPER_DIR}/bot.crash_buyer.sqlite3",
    "rewards.db": f"{PAPER_DIR}/bot.polymarket_rewards.sqlite3",
    "dips.db": f"{PAPER_DIR}/bot.index_dip_buyer.sqlite3",
    "coindips.db": f"{PAPER_DIR}/bot.coin_dip_buyer.sqlite3",
    "joint.db": f"{PAPER_DIR}/bot.joint_account.sqlite3",
    "stock.db": "/var/lib/hyperliquid-stock-paper/orders.sqlite3",
}


def ssh_args(host, key):
    if not re.fullmatch(r"[a-z][a-z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("expected an explicit user@host")
    return [
        "ssh",
        "-T",
        "-C",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        "-i",
        str(key.resolve(strict=True)),
        host,
    ]


def remote_state(ssh, *, byte_limit=LIMIT):
    # stat() is cheap even while a large snapshot is transferring.
    probe = """from pathlib import Path
from shutil import disk_usage
import json,sys
def bytes_on_disk(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0
present = {x: bytes_on_disk(Path(x)) + bytes_on_disk(Path(x+'-wal'))
           for x in sys.argv[2:] if Path(x).is_file()}
print(json.dumps([disk_usage(sys.argv[1]).free,present]))
"""
    remote = shlex.join(
        ["sudo", "-n", "python3", "-I", "-B", "-c", probe, PAPER_DIR, *ORIGINS.values()]
    )
    free, present = json.loads(
        subprocess.check_output([*ssh, remote], timeout=18, stdin=subprocess.DEVNULL)
    )
    if free < MIN_SERVER_FREE:
        raise ValueError(
            "VPS free space is below the capture floor; stopped to protect trading writes"
        )
    ledgers = {
        name: present[source] for name, source in ORIGINS.items() if source in present
    }
    total = sum(ledgers.values())
    if total > byte_limit:
        raise ValueError(
            f"source ledgers plus WAL need {total / GIB:.2f} GiB; "
            f"--max-ledger-gib currently allows {byte_limit / GIB:g}"
        )
    return ledgers


def require_local_space(directory, size, stage):
    if shutil.disk_usage(directory).free < size:
        raise ValueError(f"off-host drive needs {size / GIB:.2f} GiB free for {stage}")


def capture_space(directory, present):
    if not REQUIRED <= present.keys():
        raise ValueError("required paper or stock ledgers are missing")
    source_bytes = sum(present.values())
    # The receiving SQLite tool may hold a full temporary copy during replication.
    needed = 2 * source_bytes + MIN_LOCAL_FREE + ARCHIVE_OVERHEAD
    available = shutil.disk_usage(directory).free
    return {"ready": available >= needed, "source_bytes_with_wal": source_bytes,
            "local_required_bytes": needed, "local_free_bytes": available,
            "local_shortfall_bytes": max(0, needed-available)}


def transfer_budget(size):
    return max(900, min(3600, ((size + GIB - 1) // GIB) * 60))


def copy_one(ssh, executable, name, destination, *, byte_limit=LIMIT, expected_bytes=0):
    if destination.exists():
        raise FileExistsError(destination)
    path = ORIGINS[name]
    timeout = transfer_budget(expected_bytes)
    # Pin both ends to the same SQLite tool version. Crossed pipes are binary on Windows.
    # The database inode is mounted read-only while SQLite can maintain WAL/SHM sidecars.
    command = shlex.join(
        [
            "sudo",
            "-n",
            "systemd-run",
            "--pipe",
            "--wait",
            "--quiet",
            "--collect",
            "-p",
            "NoNewPrivileges=yes",
            "-p",
            "ProtectSystem=strict",
            "-p",
            "PrivateNetwork=yes",
            "-p",
            "ProtectHome=yes",
            "-p",
            "PrivateTmp=yes",
            "-p",
            f"RuntimeMaxSec={timeout}s",
            "-p",
            f"ReadWritePaths={Path(path).as_posix().rsplit('/', 1)[0]}",
            "-p",
            f"ReadOnlyPaths={path}",
            ORIGIN_TOOL,
            "--origin",
            path,
            name,
        ]
    )
    jobs = []
    try:
        with ExitStack() as pipes:
            incoming, origin_out = os.pipe()
            outgoing, replica_out = os.pipe()
            for fd in (incoming, origin_out, outgoing, replica_out):
                pipes.callback(os.close, fd)
            jobs.append(
                subprocess.Popen([*ssh, command], stdin=outgoing, stdout=origin_out)
            )
            jobs.append(
                subprocess.Popen(
                    [str(executable), "--replica", name, str(destination)],
                    stdin=incoming,
                    stdout=replica_out,
                )
            )
        start = monotonic()
        deadline = start + timeout
        check = start + 25
        local_check = start
        while any(job.poll() is None for job in jobs):
            if any(job.poll() not in (None, 0) for job in jobs):
                raise RuntimeError(f"snapshot transfer failed for {name}")
            now = monotonic()
            if now >= deadline:
                raise TimeoutError(f"snapshot transfer timed out for {name}")
            if now >= local_check:
                require_local_space(
                    destination.parent, MIN_LOCAL_FREE, "snapshot transfer reserve"
                )
                local_check = now + 5
            if now >= check:
                remote_state(ssh, byte_limit=byte_limit)
                check = now + 25
            sleep(0.3)
        if any(job.returncode for job in jobs):
            raise RuntimeError(f"snapshot transfer failed for {name}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait(timeout=10)
    # Close and checkpoint the *local replica*, never the source.
    with closing(sqlite3.connect(destination.as_uri() + "?mode=rw", uri=True)) as db:
        names = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        }
        if not LEDGERS[name] <= names:
            raise ValueError(f"snapshot {name} is missing its required tables")
        if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise ValueError(f"replica {name} could not be checkpointed")
            if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise ValueError(f"replica {name} is not standalone")
    print(
        f"Captured {name}: {destination.stat().st_size:,} bytes",
        file=sys.stderr,
        flush=True,
    )


def seal(root, revision, target, age, recipient, captured, *, byte_limit=LIMIT):
    if not re.fullmatch(r"age1[0-9a-z]{58}", recipient):
        raise ValueError("invalid age recipient in the existing recovery keyring")
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=target.parent, prefix="live-encrypted-", suffix=".partial", delete=False
        ) as out:
            temporary = Path(out.name)
            with subprocess.Popen(
                [str(age), "-r", recipient], stdin=subprocess.PIPE, stdout=out
            ) as cipher:
                try:
                    with cipher.stdin as plaintext:
                        pack(
                            root,
                            revision,
                            plaintext,
                            captured_after=captured,
                            byte_limit=byte_limit,
                        )
                    if cipher.wait(timeout=60) != 0:
                        raise RuntimeError("age did not seal the backup")
                finally:
                    if cipher.poll() is None:
                        cipher.kill()
                        cipher.wait(timeout=10)
            out.flush()
            os.fsync(out.fileno())
        if not 128 < temporary.stat().st_size <= byte_limit + ARCHIVE_OVERHEAD:
            raise ValueError("unexpected encrypted archive size")
        os.link(temporary, target)
        with target.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--rsync", type=Path)
    parser.add_argument("--age", type=Path)
    parser.add_argument(
        "--revision", help="Exact revision running the VPS paper worker"
    )
    parser.add_argument("--preflight", action="store_true", help="Measure only; do not transfer or write files")
    add_ledger_limit(parser)
    args = parser.parse_args()
    directory = args.directory.resolve(strict=True)
    if not directory.is_dir():
        parser.error("--directory must be an existing off-host directory")
    if not args.preflight and not (args.rsync and args.age and REVISION.fullmatch(args.revision or "")):
        parser.error("capture requires --rsync, --age and an exact --revision")
    ssh = ssh_args(args.host, args.key)
    present = remote_state(ssh, byte_limit=args.byte_limit)
    capacity = capture_space(directory, present)
    if args.preflight:
        print(json.dumps({"mode": "read_only_preflight", "ledger_limit_bytes": args.byte_limit, **capacity}))
        parser.exit(0 if capacity["ready"] else 1)
    if not capacity["ready"]:
        raise ValueError(f"off-host drive needs {capacity['local_required_bytes'] / GIB:.2f} GiB free for capture and encryption")
    executable, age = args.rsync.resolve(strict=True), args.age.resolve(strict=True)
    recipient = (directory / "recipient.txt").read_text(encoding="ascii").strip()
    captured = datetime.now(UTC)
    stamp = captured.strftime("%Y%m%dT%H%M%SZ")
    archive = directory / f"paper-live-recovery-{stamp}-{args.revision}.tar.gz.age"
    with TemporaryDirectory(dir=directory, prefix="live-replica-") as scratch:
        root = Path(scratch)
        # Copy the small volatile journals first and the primary ledger last.
        for name in sorted(present, key=lambda name: (name == "bot.db", name)):
            copy_one(
                ssh,
                executable,
                name,
                root / f"{name[:-3]}-pre-{args.revision}.db",
                byte_limit=args.byte_limit,
                expected_bytes=present[name],
            )
        raw_bytes = sum(
            path.stat().st_size
            for path in bundle_paths(
                root, args.revision, byte_limit=args.byte_limit
            ).values()
        )
        require_local_space(
            directory,
            raw_bytes + MIN_LOCAL_FREE + ARCHIVE_OVERHEAD,
            "backup encryption",
        )
        sha = seal(
            root,
            args.revision,
            archive,
            age,
            recipient,
            captured,
            byte_limit=args.byte_limit,
        )
    print(
        json.dumps(
            {
                "archive": str(archive),
                "revision": args.revision,
                "capture_started_utc": captured.isoformat(),
                "raw_bytes": raw_bytes,
                "ledger_limit_bytes": args.byte_limit,
                "archive_bytes": archive.stat().st_size,
                "sha256": sha,
                "restore_verified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
