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
    LEDGERS,
    LIMIT,
    REQUIRED,
    REVISION,
    bundle_paths,
    pack,
)

GIB = 1024**3
MIN_SERVER_FREE = 4 * GIB
ORIGIN_TOOL = "/opt/hyperliquid-recovery/sqlite-3.54.1/sqlite3_rsync"
PAPER_DIR = "/srv/hyperliquid-bot/paper"
ORIGINS = {
    "bot.db": f"{PAPER_DIR}/bot.db",
    "decisions.db": f"{PAPER_DIR}/bot.decisions.sqlite3",
    "orders.db": f"{PAPER_DIR}/bot.orders.sqlite3",
    "risk.db": f"{PAPER_DIR}/bot.risk.sqlite3",
    "funding.db": f"{PAPER_DIR}/bot.funding.sqlite3",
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


def remote_state(ssh):
    # stat() is cheap even while a large snapshot is transferring.
    probe = (
        "from pathlib import Path; from shutil import disk_usage; import json,sys;"
        "print(json.dumps([disk_usage(sys.argv[1]).free,"
        "[x for x in sys.argv[2:] if Path(x).is_file()]]))"
    )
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
    return {name for name, source in ORIGINS.items() if source in present}


def copy_one(ssh, executable, name, destination):
    if destination.exists():
        raise FileExistsError(destination)
    path = ORIGINS[name]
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
            "RuntimeMaxSec=15min",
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
        deadline = monotonic() + 900
        check = monotonic() + 25
        while any(job.poll() is None for job in jobs):
            if any(job.poll() not in (None, 0) for job in jobs):
                raise RuntimeError(f"snapshot transfer failed for {name}")
            if monotonic() >= deadline:
                raise TimeoutError(f"snapshot transfer timed out for {name}")
            if monotonic() >= check:
                remote_state(ssh)
                check = monotonic() + 25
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


def seal(root, revision, target, age, recipient, captured):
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
                        pack(root, revision, plaintext, captured_after=captured)
                    if cipher.wait(timeout=60) != 0:
                        raise RuntimeError("age did not seal the backup")
                finally:
                    if cipher.poll() is None:
                        cipher.kill()
                        cipher.wait(timeout=10)
            out.flush()
            os.fsync(out.fileno())
        if not 128 < temporary.stat().st_size <= LIMIT:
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
    parser.add_argument("--rsync", type=Path, required=True)
    parser.add_argument("--age", type=Path, required=True)
    parser.add_argument(
        "--revision", required=True, help="Exact revision running the VPS paper worker"
    )
    args = parser.parse_args()
    if not REVISION.fullmatch(args.revision):
        parser.error("expected a full deployment SHA")
    directory = args.directory.resolve(strict=True)
    executable, age = args.rsync.resolve(strict=True), args.age.resolve(strict=True)
    ssh = ssh_args(args.host, args.key)
    if shutil.disk_usage(directory).free < 2 * LIMIT + 6 * GIB:
        raise ValueError(
            "off-host drive needs 46 GiB free for capture, encryption and the test restore"
        )
    present = remote_state(ssh)
    if not REQUIRED <= present:
        raise ValueError("required paper or stock ledgers are missing")
    recipient = (directory / "recipient.txt").read_text(encoding="ascii").strip()
    captured = datetime.now(UTC)
    stamp = captured.strftime("%Y%m%dT%H%M%SZ")
    archive = directory / f"paper-live-recovery-{stamp}-{args.revision}.tar.gz.age"
    with TemporaryDirectory(dir=directory, prefix="live-replica-") as scratch:
        root = Path(scratch)
        # Copy the small volatile journals first and the primary ledger last.
        for name in sorted(present, key=lambda name: (name == "bot.db", name)):
            copy_one(
                ssh, executable, name, root / f"{name[:-3]}-pre-{args.revision}.db"
            )
        raw_bytes = sum(
            path.stat().st_size for path in bundle_paths(root, args.revision).values()
        )
        sha = seal(root, args.revision, archive, age, recipient, captured)
    print(
        json.dumps(
            {
                "archive": str(archive),
                "revision": args.revision,
                "capture_started_utc": captured.isoformat(),
                "raw_bytes": raw_bytes,
                "archive_bytes": archive.stat().st_size,
                "sha256": sha,
                "restore_verified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
