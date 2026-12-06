"""Snapshot a naturally flat paper book on the backup volume; save only ciphertext off-host."""
from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timezone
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
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.capture_offhost_paper import ARCHIVE_OVERHEAD, MIN_LOCAL_FREE, MIN_SERVER_FREE, ORIGINS, PAPER_DIR, ssh_args
from scripts.recovery_bundle import GIB, REQUIRED, REVISION, add_ledger_limit, file_sha256, pack, paper_book

ROLLBACKS = Path("/srv/hyperliquid-bot/rollbacks")


def snapshot_one(source, destination, *, check, flat_book=False):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as origin:
        # Anchor the copy to one SQLite read transaction even while trading continues.
        origin.execute("BEGIN")
        origin.execute("SELECT 1 FROM sqlite_master").fetchone()
        if flat_book and ((before := paper_book(origin)) is None or before["open_trades"] != 0):
            raise ValueError("authoritative paper book is not naturally flat")
        with closing(sqlite3.connect(destination)) as replica:
            origin.backup(replica, pages=4096, progress=lambda *_: check(), sleep=0.05)
            if flat_book and paper_book(replica) != before:
                raise ValueError("staged paper book differs from its pinned source snapshot")
        destination.chmod(0o600)


def verify_running_revision(revision):
    raw = subprocess.check_output(["docker", "inspect", "--type=container", "hyperliquid-bot"], timeout=10)
    container, = json.loads(raw)
    config = container["Config"]
    env = dict(item.split("=", 1) for item in config.get("Env", ()) if "=" in item)
    if (container["State"]["Running"] is not True
            or config["Labels"].get("org.opencontainers.image.revision") != revision
            or env.get("BOT_RUN_MODE") != "paper"
            or env.get("DB_BACKEND", "sqlite") not in {"sqlite", "dualwrite"}
            or env.get("HL_BOT_DB", "/data/bot.db") != "/data/bot.db"
            or any(env.get(key, "false").lower() not in {"false", "0", "no", "off", ""} for key in
                   ("LIVE_TRADING_ENABLED", "LIGHTER_LIVE_TRADING_ENABLED"))
            or not any(mount.get("Source") == PAPER_DIR and mount.get("Destination") == "/data"
                       for mount in container["Mounts"])):
        raise ValueError("requested running revision and authoritative paper scope could not be verified")


def send(revision, stream, *, byte_limit, preflight=False):
    verify_running_revision(revision)
    if (not ROLLBACKS.is_mount() or ROLLBACKS.is_symlink() or ROLLBACKS.stat().st_uid != 0
            or ROLLBACKS.stat().st_mode & 0o077
            or ROLLBACKS.stat().st_dev == Path(PAPER_DIR).stat().st_dev):
        raise ValueError("backup volume must be a separate private mount")
    sources = {name: Path(path) for name, path in ORIGINS.items() if Path(path).is_file()}
    if not REQUIRED <= sources.keys() or any(path.is_symlink() for path in sources.values()):
        raise ValueError("required regular operating ledgers are not all available")
    total = sum(path.stat().st_size + (wal.stat().st_size if (wal := Path(str(path)+"-wal")).is_file() else 0)
                for path in sources.values())
    reserve = 2*GIB

    def check_space():
        if shutil.disk_usage(PAPER_DIR).free < MIN_SERVER_FREE:
            raise ValueError("active paper filesystem fell below its write reserve")
        if shutil.disk_usage(ROLLBACKS).free < reserve:
            raise ValueError("backup volume fell below its write reserve")

    check_space()
    if not 0 < total <= byte_limit or shutil.disk_usage(ROLLBACKS).free < total + reserve:
        raise ValueError("insufficient backup volume space or ledger size cap")
    if preflight:
        with closing(sqlite3.connect(sources["bot.db"].as_uri()+"?mode=ro", uri=True, timeout=3)) as conn:
            book = paper_book(conn)
        result = {"source_bytes_with_wal": total, "paper_book_flat": bool(book and book["open_trades"] == 0),
                  "backup_volume_free_bytes": shutil.disk_usage(ROLLBACKS).free}
        stream.write(json.dumps(result).encode() + b"\n")
        return

    started = monotonic()
    next_check = 0

    def check():
        nonlocal next_check
        now = monotonic()
        if now-started > 600:
            raise ValueError("online SQLite snapshot exceeded its time budget")
        if now >= next_check:
            check_space()
            next_check = now + 2

    with TemporaryDirectory(dir=ROLLBACKS, prefix="offhost-flat-") as temporary:
        root = Path(temporary)
        # The trading ledger is copied last. Its own read transaction is consistent;
        # there is no claim of one transaction spanning different SQLite files.
        for name in sorted(sources, key=lambda item: (item == "bot.db", item)):
            check()
            if name == "bot.db":
                captured = datetime.now(timezone.utc)
            snapshot_one(sources[name], root / f"{name[:-3]}-pre-{revision}.db",
                         check=check, flat_book=name == "bot.db")
        pack(root, revision, stream, captured_after=captured, byte_limit=byte_limit)


def receive(args):
    path = args.directory.resolve(strict=True)
    if not path.is_dir() or not REVISION.fullmatch(args.tools_revision):
        raise ValueError("existing off-host directory and full trusted tool revision required")
    shell = ssh_args(args.host, args.key)
    tool = f"/opt/hyperliquid-releases/{args.tools_revision}/scripts/capture_vps_staged_paper.py"
    remote = shlex.join(["sudo", "-n", "python3", "-I", "-B", tool, "send", args.revision,
                         "--max-ledger-gib", str(args.byte_limit//GIB)])
    planned = json.loads(subprocess.check_output([*shell, remote+" --preflight"], timeout=25, stdin=subprocess.DEVNULL))
    local_free = shutil.disk_usage(path).free
    # Budget the configured maximum even if the measured source grows before capture.
    local_min = args.byte_limit + ARCHIVE_OVERHEAD + MIN_LOCAL_FREE
    ready = planned["paper_book_flat"] and local_free >= local_min
    if args.preflight:
        print(json.dumps({**planned, "ready": ready, "local_free_bytes": local_free,
                          "local_capture_floor_bytes": local_min, "transferred": False}))
        return 0 if ready else 1
    if not ready or args.age is None:
        raise ValueError("a flat book, off-host capacity and local age binary are required")
    age = args.age.resolve(strict=True)
    recipient = (path/"recipient.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"age1[a-z0-9]{58}", recipient):
        raise ValueError("invalid age recipient")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = path/f"paper-staged-{stamp}-{args.revision}.tar.gz.age"
    partial = None
    try:
        with NamedTemporaryFile(dir=path, prefix="paper-staged-", suffix=".partial", delete=False) as output:
            partial = Path(output.name)
            with subprocess.Popen([*shell, remote], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as source:
                try:
                    with subprocess.Popen([str(age), "-r", recipient], stdin=source.stdout, stdout=output) as cipher:
                        source.stdout.close()
                        try:
                            if cipher.wait(timeout=1800) or source.wait(timeout=15):
                                raise ValueError("SSH snapshot or local age encryption failed")
                        finally:
                            if cipher.poll() is None:
                                cipher.kill()
                finally:
                    source.stdout.close()
                    if source.poll() is None:
                        source.kill()
            output.flush()
            os.fsync(output.fileno())
        if not 128 < partial.stat().st_size <= args.byte_limit + ARCHIVE_OVERHEAD:
            raise ValueError("encrypted capture size out of bounds")
        os.link(partial, target)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    print(json.dumps({"archive": str(target), "encrypted_sha256": file_sha256(target),
                      "revision": args.revision, "restore_verified": False}))
    return 0


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sender, receiver = commands.add_parser("send"), commands.add_parser("receive")
    for options in (sender, receiver):
        options.add_argument("revision")
        options.add_argument("--preflight", action="store_true")
        add_ledger_limit(options)
    receiver.add_argument("--directory", required=True, type=Path)
    receiver.add_argument("--key", required=True, type=Path)
    receiver.add_argument("--host", required=True)
    receiver.add_argument("--tools-revision", required=True)
    receiver.add_argument("--age", type=Path)
    args = parser.parse_args(argv)
    if not REVISION.fullmatch(args.revision):
        parser.error("exact running worker revision required")
    if args.action == "receive":
        return receive(args)
    send(args.revision, sys.stdout.buffer, byte_limit=args.byte_limit, preflight=args.preflight)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
