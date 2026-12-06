"""Test a paper image against a fresh synthetic restore, optionally exporting it."""
from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.recovery_bundle import (REVISION, REQUIRED, file_sha256, pack, restore,
                                     smoke_restored_dashboard)

IMAGE = re.compile(r"sha256:[a-f0-9]{64}")
SYNTHETIC = "synthetic_clean_runner"


def seed(directory, revision):
    """Create only new, synthetic ledgers inside a dedicated fixture mount."""
    if directory != Path("/fixture") or not directory.is_dir() or any(directory.iterdir()):
        raise ValueError("seed fixture requires an empty dedicated /fixture mount")
    if not REVISION.fullmatch(revision) or os.getenv("BOT_BUILD_REVISION") != revision:
        raise ValueError("fixture build identity mismatch")
    db_path = str(directory / f"bot-pre-{revision}.db")
    os.environ.update(
        HL_BOT_DB=db_path, DB_BACKEND="sqlite", BOT_RUN_MODE="paper",
        LIVE_TRADING_ENABLED="false", LIGHTER_LIVE_TRADING_ENABLED="false",
        PAPER_PORTFOLIO_GUARD_ENABLED="false", PYTHON_DOTENV_DISABLED="1",
    )
    from src.data import database as db
    from src.data.decision_coverage import Cycle
    from src.trading.equity_risk import EquityRiskLedger
    from src.trading.order_journal import OrderJournal
    from src.trading.paper_funding import FundingLedger, millis

    if db.get_db_path() != db_path or db.config.DB_BACKEND != "sqlite":
        raise ValueError("fixture path did not bind")
    db.init_db()
    db.init_paper_account(1000)
    opened = db.open_paper_trade(None, "BTC", "long", 100, 1, stop_loss=98, take_profit=103)
    if not db.close_paper_trade_and_credit_account(opened, 103, 3, metadata_updates={"close_reason": "take_profit"}):
        raise ValueError("synthetic paper accounting did not close")
    if not Cycle(directory / f"decisions-pre-{revision}.db", 1).usable:
        raise ValueError("synthetic decision ledger unavailable")
    now = datetime.now(timezone.utc)
    EquityRiskLedger(directory / f"risk-pre-{revision}.db").observe(SYNTHETIC, now=now, equity=1003)
    FundingLedger(directory / f"funding-pre-{revision}.db").record(observed_ms=millis(now))
    OrderJournal(directory / f"stock-pre-{revision}.db", SYNTHETIC)
    with closing(sqlite3.connect(db_path)) as ledger:
        ledger.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()


def inspect_candidate(image, revision, *, run=subprocess.run):
    if not IMAGE.fullmatch(image) or not REVISION.fullmatch(revision):
        raise ValueError("full image ID and source revision required")
    result = run(["docker", "image", "inspect", image], check=True, capture_output=True, text=True, timeout=20)
    metadata, = json.loads(result.stdout)
    config = metadata["Config"]
    size = metadata["Size"]
    if (metadata["Id"] != image or metadata["Os"] != "linux" or metadata["Architecture"] != "amd64"
            or config["User"] != "bot" or config["Labels"].get("org.opencontainers.image.revision") != revision
            or type(size) is not int or size < 1):
        raise ValueError("image user, platform, source revision or size did not match")
    return size


def drill(image, revision):
    size = inspect_candidate(image, revision)
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        raise ValueError("run the candidate drill as an unprivileged Linux user")
    with TemporaryDirectory(prefix="paper-candidate-") as temporary:
        root = Path(temporary).resolve()
        fixture, restored = root / "fixture", root / "restore"
        for directory in (fixture, restored):
            directory.mkdir(mode=0o700)
        subprocess.run([
            "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
            "--user", f"{os.geteuid()}:{os.getegid()}", "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true", "--memory=1g", "--pids-limit=128",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=128m",
            "--mount", f"type=bind,source={fixture},target=/fixture",
            "--entrypoint", "python", image, "-B", "-m", "scripts.paper_candidate_drill", "seed", revision,
        ], stdin=subprocess.DEVNULL, check=True, timeout=120)
        with (root / "fixture.tar.gz").open("w+b") as archive:
            pack(fixture, revision, archive)
            archive.seek(0)
            receipt = restore(archive, restored, revision)
        if set(receipt["files"]) != REQUIRED or receipt["paper_book"]["trades"] != 1 or receipt["paper_book"]["open_trades"] != 0:
            raise ValueError("restored fixture did not contain the expected closed paper book")
        def run_synthetic(command, **kwargs):
            try:
                return subprocess.run(command, **kwargs)
            except subprocess.CalledProcessError as exc:
                # This source contains fixture data only.
                if exc.stderr:
                    print(exc.stderr[-2000:], file=sys.stderr)
                raise

        dashboard = smoke_restored_dashboard(restored, image, revision, run=run_synthetic)
        if dashboard.get("trade_rows") != 1:
            raise ValueError("restored dashboard did not read the fixture trade")
    return {
        "version": 1, "evidence_class": SYNTHETIC, "source_revision": revision, "image_id": image,
        "image_bytes": size, "verified_ledgers": receipt["files"], "restored_dashboard": dashboard,
        "actual_trading_data_used": False, "live_approved": False,
    }


def export_image(image, revision, directory, receipt):
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    archive = directory / f"paper-image-{revision}.tar.gz"
    with subprocess.Popen(["docker", "image", "save", image], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as process:
        with closing(process.stdout), archive.open("xb") as target:
            with gzip.GzipFile(fileobj=target, mode="wb", compresslevel=1, mtime=0) as zipped:
                shutil.copyfileobj(process.stdout, zipped, length=1024*1024)
        if process.wait(timeout=30):
            raise ValueError("image archive export failed")
    return {**receipt, "archive": archive.name, "archive_bytes": archive.stat().st_size,
            "archive_sha256": file_sha256(archive)}


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fixture = sub.add_parser("seed")
    fixture.add_argument("revision")
    check = sub.add_parser("verify")
    check.add_argument("revision")
    check.add_argument("image")
    check.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    if args.action == "seed":
        seed(Path("/fixture"), args.revision)
        return
    result = drill(args.image, args.revision)
    if args.export_dir is not None:
        result = export_image(args.image, args.revision, args.export_dir, result)
        with (args.export_dir / "paper-image-proof.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
