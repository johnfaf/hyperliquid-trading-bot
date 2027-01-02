"""Stream immutable rollout ledgers and verify a decrypted copy in scratch."""
from argparse import ArgumentParser, ArgumentTypeError
from contextlib import closing
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


LEDGERS = {
    "bot.db": {"paper_account", "paper_trades", "decision_snapshots"},
    "decisions.db": {"evidence"},
    "orders.db": {"orders", "fills"},
    "risk.db": {"account_equity_samples"},
    "funding.db": {"paper_oracle_samples", "paper_funding_rates"},
    "signals.db": {"signals", "wallet_rosters", "recording_days"},
    "crash.db": {"account", "trades", "equity"},
    "rewards.db": {"account", "questions", "offers", "trades", "days", "equity"},
    "dips.db": {"account", "markets", "days", "trades", "equity"},
    "coindips.db": {"account", "coins", "prices", "trades", "equity"},
    "joint.db": {"account", "pool", "buyers", "equity"},
    "stock.db": {"orders", "fills"},
}
REQUIRED = {"bot.db", "decisions.db", "risk.db", "funding.db", "stock.db"}
GIB = 1024**3
LIMIT = 20 * GIB
MAXIMUM_GIB = 64
RESTORE_RESERVE = GIB
MANIFEST = "manifest.json"
REVISION = re.compile("[a-f0-9]{40}")
TRADE = ("id", "coin", "side", "status", "entry_price", "exit_price", "size", "leverage", "pnl", "opened_at", "closed_at")
CRYPTO_CAPTURE = re.compile(r"crypto-pre-([a-f0-9]{40})\.[A-Za-z0-9]{8}")
FLAT_CAPTURE = re.compile(r"flat-[0-9]+")


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def signature(path):
    stamp = path.stat()
    return stamp.st_ino, stamp.st_size, stamp.st_mtime_ns


def file_sha256(path):
    with path.open("rb") as stream:
        reader = HashReader(stream)
        while reader.read(1024*1024):
            pass
    return reader.hash.hexdigest()


def immutable(path):
    return (path.is_file() and not path.is_symlink()
            and not any(Path(str(path)+suffix).exists() for suffix in ("-wal", "-journal", "-shm")))


def finished_trades(conn, last_id, open_ids):
    """Fingerprint the trades up to this id, without those still open.  It stays the same while others open and close."""
    digest = sha256(b"finished-trades-v1")
    for row in conn.execute(f"SELECT {','.join(TRADE)} FROM paper_trades WHERE id <= ? ORDER BY id", (last_id,)):
        if row[0] not in open_ids:
            digest.update(b"\n")
            digest.update(json.dumps(list(row), separators=(",", ":"), allow_nan=False).encode())
    return {"sha256": digest.hexdigest(), "last_id": last_id, "open_ids": open_ids}


def paper_book(conn):
    """Fingerprint authoritative order state, close accounting and account totals."""
    has_fields = {row[1] for row in conn.execute("PRAGMA table_info(paper_trades)")}
    if not set(TRADE) <= has_fields:
        return None
    account = conn.execute("""SELECT balance,total_pnl,total_trades,winning_trades
                              FROM paper_account WHERE id=1""").fetchone()
    if account is None:
        return None
    digest = sha256(b"paper-book-v1\n")
    digest.update(json.dumps(list(account), separators=(",", ":"), allow_nan=False).encode())
    last, rows, opens = 0, 0, []
    for row in conn.execute(f"SELECT {','.join(TRADE)} FROM paper_trades ORDER BY id"):
        digest.update(b"\n")
        digest.update(json.dumps(list(row), separators=(",", ":"), allow_nan=False).encode())
        last, rows = row[0], rows + 1
        if row[3] == "open":
            opens.append(row[0])
    return {"sha256": digest.hexdigest(), "trades": rows, "open_trades": len(opens),
            "finished": finished_trades(conn, last, opens)}


def ledger_limit(value):
    try:
        gib = int(value)
    except ValueError as exc:
        raise ArgumentTypeError("expected an integer GiB limit") from exc
    if not 1 <= gib <= MAXIMUM_GIB:
        raise ArgumentTypeError(f"ledger size limit must be between 1 and {MAXIMUM_GIB} GiB")
    return gib * GIB


def add_ledger_limit(parser):
    parser.add_argument("--max-ledger-gib", dest="byte_limit", type=ledger_limit, default=LIMIT,
                        metavar="GIB", help=f"Maximum total restored ledger size (default 20; max {MAXIMUM_GIB})")


def bundle_paths(root, revision, *, byte_limit=LIMIT):
    if not REVISION.fullmatch(revision):
        raise ValueError("a full rollout revision is required")
    paths = {name: root / f"{name[:-3]}-pre-{revision}.db" for name in LEDGERS}
    paths = {k: v for k, v in paths.items() if v.exists()}
    if not REQUIRED <= paths.keys() or not all(immutable(p) for p in paths.values()):
        raise ValueError("required immutable rollout ledgers are not available")
    if sum(p.stat().st_size for p in paths.values()) > byte_limit:
        raise ValueError("bundle exceeds the configured restore size limit")
    return paths


def _select_capture(root, revision, capture_id):
    if not REVISION.fullmatch(revision):
        raise ValueError("invalid capture revision")
    nested = CRYPTO_CAPTURE.fullmatch(capture_id)
    if nested and nested.group(1) == revision:
        directory = root / capture_id
        if directory.is_dir() and not directory.is_symlink():
            return directory
    elif FLAT_CAPTURE.fullmatch(capture_id):
        primary = root / f"bot-pre-{revision}.db"
        if primary.is_file() and capture_id == f"flat-{primary.stat().st_mtime_ns}":
            return root
    raise ValueError("rollout capture no longer available")


def pack(root, revision, stream, *, captured_after=None, byte_limit=LIMIT, capture_id=None):
    if capture_id is not None:
        root = _select_capture(root, revision, capture_id)
    paths = bundle_paths(root, revision, byte_limit=byte_limit)
    snapshot = captured_after or datetime.fromtimestamp(paths["bot.db"].stat().st_mtime, timezone.utc)
    if snapshot.utcoffset() is None:
        raise ValueError("backup capture timestamp must have a timezone")
    manifest = {"version": 1, "revision": revision, "sealed_at": datetime.now(timezone.utc).isoformat(),
                "snapshot_at": snapshot.isoformat(), "files": {}}
    if capture_id is not None:
        manifest["capture_id"] = capture_id
    packed_bytes = 0
    with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|") as bundle:
            for name, path in sorted(paths.items()):
                before = signature(path)
                info = tarfile.TarInfo(name)
                info.size = before[1]
                packed_bytes += info.size
                if info.size <= 0 or packed_bytes > byte_limit:
                    raise ValueError("bundle exceeds the configured restore size limit")
                with path.open("rb") as raw:
                    reader = HashReader(raw)
                    bundle.addfile(info, reader)
                if not immutable(path) or before != signature(path):
                    raise ValueError("a rollout source changed during capture")
                manifest["files"][name] = {"bytes": info.size, "sha256": reader.hash.hexdigest()}
            encoded = json.dumps(manifest, sort_keys=True).encode()
            info = tarfile.TarInfo(MANIFEST)
            info.size = len(encoded)
            bundle.addfile(info, BytesIO(encoded))


def restore(stream, scratch, revision, *, byte_limit=LIMIT, capture_id=None):
    started = monotonic()
    observed, expected, used = {}, None, 0
    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024*1024) as bundle:
        for member in bundle:
            if not member.isfile() or expected is not None:
                raise ValueError("unexpected member in recovery bundle")
            with closing(bundle.extractfile(member)) as source:
                if member.name == MANIFEST and 0 < member.size <= 4096:
                    expected = json.load(source)
                    continue
                used += member.size
                if member.name not in LEDGERS or member.name in observed or member.size <= 0 or used > byte_limit:
                    raise ValueError("invalid or oversized ledger member")
                if shutil.disk_usage(scratch).free < member.size + RESTORE_RESERVE:
                    raise ValueError("restore scratch cannot hold the next ledger and its disk reserve")
                reader = HashReader(source)
                with (scratch/member.name).open("xb") as target:
                    shutil.copyfileobj(reader, target, length=1024*1024)
                observed[member.name] = {"bytes": member.size, "sha256": reader.hash.hexdigest()}
    if (not isinstance(expected, dict) or expected.get("version") != 1
            or not REVISION.fullmatch(expected.get("revision") or "") or expected["revision"] != revision
            or (capture_id is not None and expected.get("capture_id") != capture_id)
            or not REQUIRED <= observed.keys() or expected.get("files") != observed):
        raise ValueError("recovery manifest or hash mismatch")
    book = None
    for name in observed:
        with closing(sqlite3.connect((scratch/name).resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not LEDGERS[name] <= tables or conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError(f"restored {name} failed its SQLite checks")
            if name == "bot.db":
                book = paper_book(conn)
    return {"verified": True, "revision": revision, "files": sorted(observed), "bytes_restored": used,
            "duration_seconds": round(monotonic()-started, 1), "snapshot_at": expected.get("snapshot_at"),
            "capture_id": expected.get("capture_id"), "paper_book": book}


def latest(root):
    candidates = [(p, p.stem.removeprefix("bot-pre-"), None) for p in root.glob("bot-pre-*.db")]
    for directory in root.glob("crypto-pre-*"):
        match = CRYPTO_CAPTURE.fullmatch(directory.name)
        if match and directory.is_dir() and not directory.is_symlink():
            revision = match.group(1)
            candidates.append((directory / f"bot-pre-{revision}.db", revision, directory.name))
    available = []
    for path, revision, capture in candidates:
        try:
            bundle_paths(path.parent, revision)
            stamp = path.stat()
        except (OSError, ValueError):
            continue
        available.append((stamp.st_mtime_ns, revision, capture or f"flat-{stamp.st_mtime_ns}",
                          datetime.fromtimestamp(stamp.st_mtime, timezone.utc).isoformat()))
    if available:
        _, revision, capture_id, snapshot_at = max(available)
        return {"revision": revision, "capture_id": capture_id, "snapshot_at": snapshot_at}
    raise ValueError("no complete rollout bundle found")


def smoke_restored_dashboard(path, image, revision, *, run=subprocess.run):
    """Boot an unprivileged, network-disabled dashboard against the restore."""
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image) or not REVISION.fullmatch(revision):
        raise ValueError("an immutable local image ID and expected build revision are required")
    source = path.resolve(strict=True)
    if "," in str(source):
        raise ValueError("invalid restore mount path")
    uid, gid = (os.geteuid(), os.getegid()) if hasattr(os, "geteuid") else (1000, 1000)
    if uid == 0:
        raise ValueError("run the restore drill as an unprivileged user")
    launcher = [
        "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
        "--user", f"{uid}:{gid}", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--memory=1g", "--pids-limit=128", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=128m",
        "--mount", f"type=bind,source={source},target=/recovery,readonly",
        "--env", "HL_BOT_DB=/recovery/bot.db", "--env", "DB_BACKEND=sqlite",
        "--env", "BOT_RUN_MODE=paper", "--env", "PYTHON_DOTENV_DISABLED=1",
        "--env", "DASHBOARD_TRUSTED_ORIGIN=https://restore.test",
        "--entrypoint", "python", image, "-B", "-m", "scripts.paper_restore_service_probe", revision,
    ]
    try:
        completed = run(launcher, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=True)
        proof = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError("isolated restored dashboard did not complete its smoke check") from None
    if (not isinstance(proof, dict) or proof.get("passed") is not True
            or proof.get("check") != "restored_dashboard_smoke" or proof.get("revision") != revision):
        raise ValueError("isolated dashboard returned no matching proof")
    return {**proof, "image_id": image}


def pull(root, host, key):
    """Fetch an encrypted-only backup; this machine never sends the identity."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("expected an explicit user@host")
    recipient = (root/"recipient.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"age1[a-z0-9]{58}", recipient):
        raise ValueError("invalid age recipient")
    ssh = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oIdentitiesOnly=yes",
           "-oConnectTimeout=8", "-oServerAliveInterval=30", "-oServerAliveCountMax=3", "-i", str(key), host]
    remote = "sudo -n python3 /opt/hyperliquid-recovery/recovery_bundle.py"
    sources = "--rollbacks /srv/hyperliquid-bot/rollbacks"
    state = json.loads(subprocess.check_output(ssh+[f"{remote} latest {sources}"], timeout=25))
    revision = state["revision"]
    capture_id = state["capture_id"]
    nested = CRYPTO_CAPTURE.fullmatch(capture_id)
    if not REVISION.fullmatch(revision) or not (
        FLAT_CAPTURE.fullmatch(capture_id) or (nested and nested.group(1) == revision)
    ):
        raise ValueError("invalid remote revision")
    target = root/f"paper-recovery-{revision}-{capture_id}.tar.gz.age"
    if target.exists():
        return {**state, "downloaded": False}
    if shutil.disk_usage(root).free < 12 * 1024**3:
        raise ValueError("insufficient local free space for backup and restore scratch")
    publisher = "/opt/hyperliquid-recovery/age/age"
    action = (f"bash -c 'set -o pipefail; {remote} pack {sources} --revision {revision} "
              f"--capture-id {capture_id} | {publisher} -r {recipient}'")
    temporary = None
    try:
        with NamedTemporaryFile(dir=root, prefix="encrypted-", suffix=".partial", delete=False) as output:
            temporary = Path(output.name)
            subprocess.run(ssh+[action], check=True, stdout=output, stdin=subprocess.DEVNULL, timeout=1500)
            output.flush()
            os.fsync(output.fileno())
        if not 128 < temporary.stat().st_size <= LIMIT:
            raise ValueError("invalid encrypted archive size")
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {**state, "downloaded": True, "bytes": target.stat().st_size}


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    exporter = command.add_parser("pack")
    exporter.add_argument("--rollbacks", type=Path, required=True)
    exporter.add_argument("--revision", required=True)
    exporter.add_argument("--capture-id")
    finder = command.add_parser("latest")
    finder.add_argument("--rollbacks", type=Path, required=True)
    puller = command.add_parser("pull")
    puller.add_argument("--directory", type=Path, required=True)
    puller.add_argument("--host", required=True)
    puller.add_argument("--key", required=True, type=Path)
    verifier = command.add_parser("verify")
    verifier.add_argument("--archive", type=Path, required=True)
    verifier.add_argument("--age", type=Path, required=True)
    verifier.add_argument("--scratch", type=Path, required=True)
    verifier.add_argument("--revision", required=True)
    verifier.add_argument("--capture-id")
    verifier.add_argument("--service-image", help="Optional local sha256 image ID for the isolated dashboard smoke")
    verifier.add_argument("--service-revision", help="Expected Git revision baked into the image")
    verifier.add_argument("--receipt-out", type=Path, help="Write a new receipt bound to ciphertext, after successful restore")
    add_ledger_limit(verifier)
    args = parser.parse_args()
    if bool(getattr(args, "service_image", None)) != bool(getattr(args, "service_revision", None)):
        parser.error("--service-image and --service-revision must be supplied together")
    if args.action == "pack":
        pack(args.rollbacks.resolve(strict=True), args.revision, sys.stdout.buffer, capture_id=args.capture_id)
        return
    if args.action == "latest":
        print(json.dumps(latest(args.rollbacks.resolve(strict=True))))
        return
    if args.action == "pull":
        print(json.dumps(pull(args.directory.resolve(strict=True), args.host, args.key)))
        return
    encrypted_hash = file_sha256(args.archive) if args.receipt_out else None
    with TemporaryDirectory(prefix="restore-drill-", dir=args.scratch) as tmp:
        with subprocess.Popen([str(args.age), "-d", "-i", "-", str(args.archive)], stdout=subprocess.PIPE) as age:
            try:
                result = restore(age.stdout, Path(tmp), args.revision, capture_id=args.capture_id,
                                 byte_limit=args.byte_limit)
                while age.stdout.read(1024*1024):
                    pass  # Finish authentication before accepting the report.
                if age.wait(timeout=30):
                    raise ValueError("archive failed age authentication")
            finally:
                if age.poll() is None:
                    age.kill()
        if args.service_image:
            result["service_smoke"] = smoke_restored_dashboard(Path(tmp), args.service_image, args.service_revision)
    if args.receipt_out:
        if file_sha256(args.archive) != encrypted_hash:
            raise ValueError("encrypted archive changed during restore verification")
        result.update(encrypted_sha256=encrypted_hash, verified_at=datetime.now(timezone.utc).isoformat())
        fd = os.open(args.receipt_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True)
            out.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
