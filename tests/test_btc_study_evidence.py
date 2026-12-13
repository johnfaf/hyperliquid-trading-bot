from contextlib import closing
from datetime import UTC, datetime
import json
import sqlite3
from zipfile import ZipFile

import pytest

from scripts import btc_study_archive as archive
from scripts import btc_study_evidence as monitor
from scripts import publish_dashboard_status as dashboard
from scripts.run_btc_reclaim import FINAL_WAIT, freeze, write_once
from src.backtest.btc_reclaim import HOUR, MINUTE, SLOT, WARMUP


START = HOUR * 500
NOW = START + 3 * HOUR + FINAL_WAIT
ASOF = datetime.fromtimestamp(NOW / 1000, UTC)


def fixtures(root):
    quotes, funding = root / "quotes.sqlite3", root / "funding.sqlite3"
    with closing(sqlite3.connect(quotes)) as db, db:
        db.executescript(archive.BOOK_SCHEMA)
        for t in range(START - WARMUP, NOW, MINUTE):
            price = 101 if t == START else 99.9 if t == START + MINUTE else 100
            for at in (t, t + SLOT):
                db.execute("INSERT INTO frames VALUES ('BTC',?,'s','ready',?,?,500,500,?,?)",
                           (at, price - .01, price + .01, at - 1000, at - 900))
    with closing(sqlite3.connect(funding)) as db, db:
        db.executescript(archive.SCHEMA)
        for h in range(START + HOUR, NOW, HOUR):
            db.execute("INSERT INTO paper_oracle_samples VALUES ('BTC',?,?,100)", (h, h - 1000))
            db.execute("INSERT INTO paper_funding_rates VALUES ('BTC',?,?,?,0,0)", (h, h + 1, h + 50))
    return quotes, funding


def test_due_coverage_excludes_pending_funding_and_never_scores(tmp_path, monkeypatch):
    import scripts.run_btc_reclaim as runner
    monkeypatch.setattr(runner, "paired_net", lambda *args: pytest.fail("holdout outcome inspected"))
    q, f = fixtures(tmp_path)
    status = monitor.observe(q, f, START, NOW + HOUR, NOW)
    assert status["pairs"] == status["pairs_due"] == 1
    assert status["funding"] == status["funding_due"] == 3
    assert monitor.observe(q, f, START, NOW + HOUR, NOW - 1)["funding_due"] == 2
    with closing(sqlite3.connect(f)) as db, db:
        db.execute("UPDATE paper_funding_rates SET conflicted=1 WHERE hour_ms=?", (START + HOUR,))
    with closing(sqlite3.connect(q)) as db, db:
        db.execute("DELETE FROM frames WHERE at>?", (NOW - 5 * MINUTE,))
    status = monitor.observe(q, f, START, NOW + HOUR, NOW)
    assert status["pairs"] == 0 and status["funding"] == 2
    status.update(archive_at=None, registration=dashboard.BTC_PIN, published=NOW, final=False)
    rows, flags = dashboard.btc_checks(status, ASOF)
    assert flags == ["quotes", "funding", "pairs", "archive"]
    assert all(row["status"] == "Alert" for row in rows)
    assert dashboard.btc_checks({**status, "published": NOW - 400000}, ASOF)[1] == ["monitor"]
    assert dashboard.btc_checks({**status, "pairs": 5}, ASOF)[1] == ["monitor"]


def test_depth_is_not_mistaken_for_a_missing_rate(tmp_path):
    q, f = fixtures(tmp_path)
    with closing(sqlite3.connect(q)) as db, db:
        db.execute("UPDATE frames SET ask_usd=1 WHERE at=?", (START + MINUTE + SLOT,))
    status = monitor.observe(q, f, START, NOW + HOUR, NOW)
    assert (status["pairs"], status["pairs_due"], status["depth_missing"]) == (0, 1, 1)


def test_deduplicate_only_after_delivery_and_send_recovery(tmp_path, monkeypatch):
    messages = []
    responses = iter((False, True, True))
    def deliver(_, message):
        messages.append(message)
        return next(responses)
    monkeypatch.setattr(dashboard, "send_telegram", deliver)
    for flags in (["funding"], ["funding"], ["funding"], [], []):
        dashboard.notify_btc(flags, None, tmp_path / "seen.json")
    assert len(messages) == 3 and messages[0] == messages[1] and "recovered" in messages[-1]


def test_archive_verifies_restored_data_and_rejects_corruption(tmp_path, monkeypatch):
    q, f = fixtures(tmp_path)
    study = tmp_path
    state = tmp_path / "private"
    state.mkdir()
    reg = freeze("1" * 40, START - 9)
    pin = write_once(study / "registration.json", reg)
    source = state / "paper-source.tar.gz"
    source.write_bytes(b"fixture source")
    monkeypatch.setattr(archive, "REGISTRATION", pin)
    monkeypatch.setattr(archive, "SOURCE", archive.file_hash(source))
    before = [archive.file_hash(file) for file in (q, f)]
    archive.checkpoint(state, q, study, START, reg["end_ms"], NOW)
    archive.checkpoint(state, q, study, START, reg["end_ms"], NOW + MINUTE)
    assert [archive.file_hash(file) for file in (q, f)] == before
    saved, = state.glob("*.zip")
    receipt = json.loads((state / "verified.json").read_bytes())
    assert receipt["coverage"]["pairs"] == 1 and receipt["at"] == NOW
    assert archive.verify(saved, receipt["sha256"]) == receipt
    with pytest.raises(ValueError, match="SHA-256"):
        archive.verify(saved, "0" * 64)
    changed = tmp_path / "changed.zip"
    with ZipFile(saved) as old, ZipFile(changed, "x") as bad:
        for name in old.namelist():
            data = old.read(name)
            if name == "manifest.json":
                meta = json.loads(data)
                meta["tables"]["frames"]["count"] -= 1
                data = json.dumps(meta)
            bad.writestr(name, data)
    with pytest.raises(ValueError, match="differ"):
        archive.verify(changed, archive.file_hash(changed))
