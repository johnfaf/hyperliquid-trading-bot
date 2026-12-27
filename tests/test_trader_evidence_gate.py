"""Which of the stored wallets are worth a copy, and which are taken for bots."""
import json

import pytest

import config
import src.data.database as db


def _row(address, copies=None, result=None, **changes):
    tested = {} if copies is None else {"copies": copies, "copies_result": result}
    return {"address": address, "trade_count": 500, "total_pnl": 1.0, "win_rate": 1.0, "metadata": json.dumps(tested), **changes}


@pytest.mark.parametrize("row, score", [
    (_row("too few copies", 9, 5.0), None),
    (_row("ten are enough", 10, 1.0), 0.05),
    (_row("a loss says something too", 40, -2.0), -0.04),
    (_row("found by an earlier version"), None),
    (_row("cannot be read", metadata="?"), None),
])
def test_a_wallet_is_judged_by_its_finished_copies(row, score):
    assert db.copy_score(row) == score


def test_the_setting_says_how_many_are_enough(monkeypatch):
    monkeypatch.setattr(config, "TRADER_MIN_CLOSED_TRADES", 12)
    assert [db.copy_score(_row("0xe", copies, 0.0)) for copies in (11, 12)] == [None, 0.0]


def test_the_wallet_whose_average_copy_paid_most_comes_first(monkeypatch):
    wallets = [
        _row("one lucky copy", 10, 0.5, total_pnl=9e6, win_rate=0.1),       # 2.5% on average, after the ten empty ones
        _row("best", 90, 4.0, total_pnl=-10.0),                             # 4%
        _row("too few", 3, 9.0), _row("lost", 400, -0.1, total_pnl=9e6), _row("earned nothing", 30, 0.0), _row("never tested"),
    ]
    monkeypatch.setattr(db, "get_active_traders", lambda **_which: list(wallets))
    assert [row["address"] for row in db.get_copyable_traders()] == ["best", "one lucky copy"]


def test_only_bots_and_wallets_left_out_by_hand_are_skipped_by_the_search(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    db.init_db()
    states = {"1": "bot_detected", "2": db.LEFT_OUT, "3": "low_evidence", "4": db.NOT_FOUND, "5": None}
    for digit, status in states.items():
        db.upsert_trader("0x" + digit * 40, is_active=False, metadata={"status": status} if status else None)
    db.upsert_trader("0x" + "6" * 40, metadata={"status": "active_candidate"})
    assert {address[-1] for address in db.get_known_bot_addresses()} == {"1", "2", "5"}
    with db.get_connection() as conn:
        conn.execute("UPDATE traders SET last_updated = '2026-11-01T00:00:00+00:00' WHERE address = ?", ("0x" + "1" * 40,))
    assert {address[-1] for address in db.get_known_bot_addresses("2026-11-27T00:00:00+00:00")} == {"2", "5"}
