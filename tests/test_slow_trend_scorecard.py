from contextlib import closing
from datetime import UTC, datetime
import sqlite3

import pytest

from scripts import build_slow_trend_scorecard as runner
from scripts import publish_dashboard_status as publisher
from src.backtest.slow_trend_scorecard import BAR, match, score_coin


def row(signal=0, vol=0.02):
    return {
        "signal": signal,
        "trend": 1,
        "prior_range_fraction": vol,
        "quote": {"ask": 100.0, "bid": 99.0, "ask_size": 2.0, "bid_size": 2.0},
    }


def test_matching_uses_completed_earlier_neutral_windows_without_reuse():
    by_slot = {i * BAR: row() for i in (0, 12, 24, 36, 42, 54)}
    by_slot[24 * BAR] = row(1)
    by_slot[54 * BAR] = row(1)
    trace = [{"state": "entry_observed", "slot": i * BAR, "side": 1} for i in (24, 54)]
    # Candidate 42 would exit at the second signal and cannot be used.
    assert match(by_slot, trace, 0) == {24 * BAR: 0}


def test_missing_slot_alerts_without_inventing_zero_returns():
    result, alerts = score_coin({}, {}, BAR, BAR, BAR * 40)
    assert result["verdict"] == "Insufficient evidence"
    assert result["results"]["quoted"]["net_closed"] is None
    assert alerts == [("capture_gap", BAR)]


def test_benchmark_cannot_be_backdated_or_replaced(tmp_path):
    manifest = {"source_sha256": "fixed", "start_ms": BAR, "end_ms": BAR * 30}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table decisions(slot)")
        with pytest.raises(ValueError, match="before"):
            runner.freeze(db, tmp_path, manifest, BAR, True)
        definition = runner.freeze(db, tmp_path, manifest, BAR - 1, True)
        assert runner.freeze(db, tmp_path, manifest, BAR + 1, False) == definition
        with pytest.raises(ValueError, match="another"):
            runner.freeze(
                db, tmp_path, {**manifest, "source_sha256": "changed"}, BAR, True
            )


def test_new_tranche_excludes_collected_slots(tmp_path):
    manifest = {"source_sha256": "fixed", "start_ms": BAR, "end_ms": BAR * 30}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table decisions(slot)")
        db.execute("insert into decisions values(?)", (BAR,))
        definition = runner.freeze(
            db, tmp_path, manifest, 2 * BAR + 1, True, next_slot=True
        )
        assert definition["start_ms"] == 3 * BAR
        assert definition["collector_start_ms"] == BAR


def test_research_alerts_are_claimed_once_even_after_unknown_response(
    tmp_path, monkeypatch
):
    state = tmp_path / "alerts.json"
    fake = {
        "alerts": [
            {
                "id": "BTC:capture_gap:1795896000000",
                "coin": "BTC",
                "kind": "capture_gap",
                "utc": "2026-11-28T20:00:00+00:00",
            },
            {
                "id": "invalid",
                "coin": "ETH",
                "kind": "capture_gap",
                "utc": "2026-11-28T20:00:00+00:00",
            },
        ]
    }
    called = []

    def send(config, message):
        called.append(message)
        raise TimeoutError("suppressed")

    monkeypatch.setattr(publisher, "send_telegram", send)
    assert (
        publisher.notify_slow_trend(fake, tmp_path / "config", state)
        == "delivery_unavailable"
    )
    assert publisher.notify_slow_trend(fake, tmp_path / "config", state) == "quiet"
    assert len(called) == 1 and "no broker orders" in called[0]
    assert "ETH" not in called[0]


def test_scorecard_stale_evidence_is_not_used_for_alerting(tmp_path):
    path = tmp_path / "latest.json"
    payload = {
        "protocol": runner.PROTOCOL,
        "paper_approval": False,
        "live_approval": False,
        "reported_utc": "2026-11-28T18:00:00+00:00",
        "markets": {"BTC": {"results": {}}, "ETH": {"results": {}}},
        "alerts": [{}],
    }
    publisher.publish(path, payload)
    fresh = publisher.slow_trend_scorecard(
        path, datetime(2026, 11, 28, 18, 20, tzinfo=UTC)
    )
    stale = publisher.slow_trend_scorecard(
        path, datetime(2026, 11, 28, 19, 0, tzinfo=UTC)
    )
    assert fresh == payload and stale["stale"] and stale["alerts"] == []
