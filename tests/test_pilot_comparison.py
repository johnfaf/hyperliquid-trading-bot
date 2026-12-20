"""Execution comparisons only use synthetic candles and isolated SQLite ledgers."""
from contextlib import closing
from decimal import Decimal as D
import json
import sqlite3
from types import SimpleNamespace

import pytest

from scripts import pilot_lab as lab
from scripts import pilot_report as report
from scripts import replay_pilot_execution as replay
from scripts.pilot_costs import score, valuation
from scripts.pilot_execution import digest
from scripts.render_pilot_dashboard import render
from src.backtest.lower_turnover import Candle
from tests.test_telegram_pilot import worker  # noqa: F401


def test_screen_requires_sufficient_prior_evidence_and_cost_margin():
    assert not score([200] * 19, 1)["eligible"]
    assert not score([36] * 26, 1)["eligible"]
    assert score([37] * 26, 1)["eligible"]
    assert not score([200] * 100 + [-3] * 26, 1)["eligible"]
    assert not score([0] * 25 + [50000], 1)["eligible"]
    with closing(sqlite3.connect(":memory:")) as db:
        lab.initialize(db)
        t = {"issued": lab.PRIOR[0][0], "bid": 10, "ask": 11}
        assert lab.screen(db, t)["sample"] == 0
        t["issued"] += 1
        assert lab.screen(db, t)["sample"] == 1


@pytest.mark.parametrize("side", (1, -1))
def test_costs_break_even_and_timing(side):
    even = valuation(100, 101, ".1", side)["even"]
    assert abs(valuation(100, even, ".1", side)["net"]) < D("1e-20")
    t = dict(coin="BTC", issued=200, buy=side == 1, ask=100, bid=100, qty=".1", parent=None)
    data = report.timing(t, 100 - side, 1300)
    assert D(data["impact"]) > 0 and data["delay_ms"] == 1100
    assert D(report.timing(t, 100 + side, 300)["impact"]) < 0


@pytest.mark.parametrize("side", (1, -1))
def test_passive_touch_and_penetration(side):
    bar = Candle(100, 100.02, 99.98, 100)
    tape = {0: bar, replay.STEP: bar}
    assert replay.passive(tape, replay.STEP, side, .01, 1)[1] == "expired"
    tape[replay.STEP] = Candle(100, 100.05, 99.95, 100)
    assert replay.passive(tape, replay.STEP, side, .01, 1)[1] == "filled"
    assert replay.passive(tape, replay.STEP, side, .01, 5)[1] == "expired"
    tape[replay.STEP] = Candle(100 - side, 102, 98, 100)
    assert replay.passive(tape, replay.STEP, side, .01, 1)[1] == "rejected"


def test_unfilled_entry_fallback_and_stops():
    step = replay.STEP
    bar = Candle(100, 100, 100, 100)
    tape = {i * step: bar for i in range(8)}
    row = dict(at=step, end=5*step, symbol="SOL", side=1, weight=.2, reason="weekly")

    def run(arm):
        return replay.trade(row, .11, tape, {}, True, arm)

    assert run("post_skip") == {"miss": "expired"}
    assert run("post_cross")["start"] == 2*step
    tape[2*step] = Candle(102, 102, 102, 102)
    assert run("post_cross")["miss"] == "chase_limit"
    tape[step] = Candle(100, 101, 95, 100)
    for arm in replay.ARMS:
        result = run(arm)
        assert result["reason"] == "stop" and not result["maker_exit"]
        assert result["net"] < 0


def test_private_drill_is_excluded_and_delay_is_measured(worker):  # noqa: F811
    worker.practice(5)
    worker.venue.prices = (D(49990), D(49991))
    worker.callback(worker.tg.tap(0))
    assert "Break-even" in report.positions(worker)
    worker.venue.prices = (D(49970), D(49971))
    worker.callback(worker.tg.tap(1))
    data = report.report(worker.state)
    assert data["all"]["n"] == 0 and data["taps"] == []
    assert [i["leg"] for i in data["practice"]] == ["entry", "exit"]
    assert D(data["practice"][0]["impact"]) > 0 and D(data["practice"][1]["impact"]) < 0
    assert "No open" in report.positions(worker)
    assert worker.policy.account not in json.dumps(data)


def test_read_only_forward_observer_and_rejection(worker, monkeypatch):  # noqa: F811
    worker.tick()
    worker.callback(worker.tg.tap(button=1))
    monkeypatch.setattr(lab, "now", lambda: worker.clock.at)
    monkeypatch.setattr(lab, "follow", lambda *a: {})
    monkeypatch.setattr(lab, "fetch_funding", lambda *a: {})
    with closing(lab.read_only(worker.state / "approvals.sqlite")) as source, closing(
            sqlite3.connect(worker.state / "execution-study.sqlite")) as db:
        with pytest.raises(sqlite3.OperationalError):
            source.execute("DELETE FROM forward_weeks")
        before = [tuple(r) for r in source.execute("SELECT * FROM forward_weeks")]
        lab.initialize(db)
        worker.clock.at += 5000
        worker.venue.prices = (D(49989), D(49990))
        lab.step(source, db, worker.venue)
        assert report.report(worker.state)["rows"][0]["maker"] == "filled"
        worker.clock.at += 31000
        worker.venue.prices = (D(48000), D(48001))
        lab.step(source, db, worker.venue)
        worker.clock.at += 31000
        lab.step(source, db, worker.venue)
        lab.step(source, db, worker.venue)
        assert before == [tuple(r) for r in source.execute("SELECT * FROM forward_weeks")]
        data = report.report(worker.state)
        assert data["outcomes"]["rejected"]["n"] == 1
        assert data["selected"]["n"] == 1 and D(data["selected"]["taker"]) < 0
        assert "Rejected: 1" in report.dashboard(data)


def test_approval_delay_and_empty_marker(worker):  # noqa: F811
    worker.tick()
    worker.clock.at += 12000
    worker.callback(worker.tg.tap())
    active = worker.box.get("active")
    assert worker.box.get("entry_mark")["ticket"] == digest(active)
    assert "simulated" in report.positions(worker)
    assert report.report(worker.state)["taps"][0]["delay_ms"] == 12000
    report.monitor(worker)
    assert worker.box.get("position_message")
    worker.propose_exit(active, "weekly", 99)
    worker.callback(worker.tg.tap(2))
    report.monitor(worker)
    assert not worker.box.get("position_message")
    assert len(report.report(worker.state)["taps"]) == 2


def test_missing_observation_is_not_a_fill(monkeypatch):
    row = dict(last=0, plan={"coin": "BTC", "side": 1}, maker="resting", trail={})
    monkeypatch.setattr(lab, "now", lambda: 70000)
    monkeypatch.setattr(lab, "follow", lambda *a: {})
    assert lab.observe(row, SimpleNamespace(book=lambda _: (D(100), D(101)))) == "gap"


def test_portable_report_escapes_snapshots(tmp_path):
    out = tmp_path / "report.html"
    render({}, dict(value="</script><script>bad()"), out)
    assert "</script><script>bad()" not in out.read_text(encoding="utf-8")
