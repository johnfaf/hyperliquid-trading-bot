from contextlib import closing
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import rollback_mount as mount
from scripts import run_trailing_shadow as shadow
from scripts.sol_exit_inputs import funding
from src.backtest.exit_protection import (
    ARMS, COSTS, DAY, STEP, WEEK, Trail, advance, compare, schedule_exit, settlements, signal, width,
)
from src.backtest.lower_turnover import Candle, Position


def flat(v):
    return Candle(v, v, v, v)


T = 100 * DAY


@pytest.mark.parametrize("side", [1, -1])
def test_exit_direction_latency_and_anchor(side):
    p = Position(T, T + STEP, T + 10 * STEP, {"ETH": side}, {"vol_7d": .02, "vol_30d": .01})
    tape = {i: flat(100) for i in range(p.entry, p.exit + STEP, STEP)}
    tape[p.entry] = Candle(100, 104, 96, 100)
    tape[p.entry + STEP] = flat(100 + side)
    prior = {k: v for k, v in tape.items() if k <= p.entry + STEP}
    plan = schedule_exit(p, prior, "trail")
    assert plan.reason == "trail" and plan.position.exit == p.entry + 3 * STEP
    tape[plan.position.exit] = flat(100 - side * 10)
    assert schedule_exit(p, tape, "trail") == plan
    assert compare([plan], tape, {}, "ETH", 0)["base"]["net"] < 0
    tape[p.entry] = flat(100)
    tape[p.entry + STEP] = flat(100 - side * 2)
    assert schedule_exit(p, tape, "early").position.exit == p.entry + 3 * STEP
    assert schedule_exit(p, tape, "trail").reason == "weekly"


@pytest.mark.parametrize("side", [1, -1])
def test_adaptive_is_causal_and_never_loosens(side):
    tape = {T - STEP - i * DAY // 6: flat(100 - side * i) for i in range(7)}
    assert width(tape, T, side) == 1.5 and width(tape, T, -side) == .75
    tape[T] = flat(100000)
    assert width(tape, T, side) == 1.5
    state, reason = advance(Trail(), flat(100 + side * 4), side, 100, 2, .75, True)
    assert not reason and state.line == 2.5
    next_state, reason = advance(state, flat(100 + side * 3), side, 100, 2, 1.5, True)
    assert not reason and next_state.line == state.line
    assert advance(next_state, flat(100 + side * 2), side, 100, 2, 1.5, True)[1] == "trail"


def test_sol_settlement_transition_and_strict_missing():
    t = 1668009600000
    h = DAY // 24
    assert list(settlements("SOL", t, t + 14 * h)) == [t + n * h for n in (4, 8, 12, 14)]
    assert list(settlements("BTC", t, t + 14 * h)) == [t + 8 * h]
    rows = [["calc_time"], [t + 4 * h + 1, 4, -.02], [t + 8 * h, 4, .003]]
    assert len(dict(funding(rows, t + 1, t + 9 * h))) == 2
    with pytest.raises(ValueError):
        list(funding(rows[:-1], t + 1, t + 9 * h))
    p = Position(t, t + STEP, t + 8 * h, {"SOL": 1}, {})
    tape = {i: flat(100) for i in range(p.entry, p.exit + STEP, STEP)}
    plans = [schedule_exit(p, tape, "direction")]
    with pytest.raises(KeyError):
        compare(plans, tape, {p.exit: .003}, "SOL", 20)
    result = compare(plans, tape, dict(funding(rows, t + 1, t + 9 * h)), "SOL", 20)["base"]
    assert result["funding"] == pytest.approx(result["fills"][0]["legs"][0]["quantity"] * -1.7)


@pytest.mark.parametrize("asset", COSTS)
def test_asset_specific_budget_and_side(asset):
    tape = {T - i * DAY - STEP: flat(200 - i) for i in range(31)}
    p = signal(tape, T, asset)
    assert p.weights == {asset: 1}
    tape.update({T - STEP - i * DAY // 6: flat(200) for i in range(1, 6)})
    tape.update({u: flat(200) for u in range(p.entry, p.exit + STEP, STEP)})
    rates = {u: .0001 for u in settlements(asset, p.entry, p.exit)}
    for arm in ARMS:
        price = compare([schedule_exit(p, tape, arm)], tape, rates, asset, 20)["base"]
        leg = price["fills"][0]["legs"][0]
        assert leg["symbol"] == asset
        assert leg["quantity"] * leg["entry"] * 1.00045 <= 10000 * ARMS[arm][2]
        assert leg["quantity"] * COSTS[asset][1] == pytest.approx(round(leg["quantity"] * COSTS[asset][1]))
        assert price["after_overhead"] == pytest.approx(9980 - sum(
            price[k] for k in ("slippage", "spread", "fees", "funding")))


def test_missed_or_late_decisions_never_backfilled(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(shadow.SCHEMA)
        reg = {"start": T, "end": T + WEEK}
        monkeypatch.setattr(shadow, "candles", lambda *_: pytest.fail("no retrospective requests"))
        shadow.tick(db, reg, T + 2 * STEP)
        assert shadow.coverage(db, reg, T + STEP)["missing"] == 1
        monkeypatch.setattr(shadow, "now", lambda: T + STEP)
        shadow.store(db, T, T, {"position": None})
        assert shadow.row_at(db, T, T) is None
        with pytest.raises(ValueError, match="sealed"):
            shadow.final(db, reg, T + WEEK)
        assert shadow.final(db, reg, T + WEEK + STEP)["results"] is None


def test_shadow_week_matches_recorded_exit_and_no_duplicate_ticks(monkeypatch):
    reg = {"start": T, "end": T + WEEK, "overhead": 0}
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(shadow.SCHEMA)

        def candle_feed(t, step, count):
            if step == DAY:
                return [flat(170 + i) for i in range(31)]
            return [flat(205 if t == T + 3 * STEP else 200)]

        monkeypatch.setattr(shadow, "candles", candle_feed)
        monkeypatch.setattr(shadow, "funding", lambda w: {u: 0. for u in settlements("BTC", w, w + WEEK - STEP)})
        monkeypatch.setattr(shadow, "now", lambda: clock)
        for clock in range(T, T + WEEK + STEP, STEP):
            shadow.tick(db, reg, clock)
            shadow.tick(db, reg, clock)
        stats = shadow.coverage(db, reg, T + WEEK)
        assert stats["completed"] == 1 and "results" not in stats
        results = shadow.final(db, reg, T + WEEK + STEP)["results"]
        assert results["trail"]["base"]["fills"][0]["reason"] == "trail"
        assert results["half_trail"]["base"]["fees"] < results["trail"]["base"]["fees"]
        assert results["direction"]["base"]["fills"][0]["reason"] == "weekly"


def test_guard_refuses_to_mask_files_or_use_unexpected_volume(monkeypatch):
    path = Mock()
    path.resolve.return_value = path
    path.stat.return_value = SimpleNamespace(st_uid=0, st_mode=0o700)
    path.is_mount.return_value = False
    path.iterdir.return_value = ["newer"]
    with pytest.raises(ValueError, match="hide"):
        mount.check_target(path, "abc")
    path.is_mount.return_value = True
    monkeypatch.setattr(mount, "check_output", lambda *a, **kw: "bad ext4 rw,nodev,nosuid,noexec")
    with pytest.raises(ValueError, match="unexpected"):
        mount.check_target(path, "abc")
    monkeypatch.setattr(mount, "check_output", lambda *a, **kw: "abc ext4 rw,nodev,nosuid,noexec")
    assert mount.check_target(path, "abc")


def test_mount_retry_uses_configured_unit_and_rechecks(monkeypatch):
    check = Mock(side_effect=[False, True])
    invoke = Mock()
    lookup = Mock(side_effect=["UUID=00000000-0000-0000-0000-000000000001 ext4 nodev,nosuid,noexec", "volume.mount"])
    monkeypatch.setattr(mount, "check_target", check)
    monkeypatch.setattr(mount, "check_output", lookup)
    monkeypatch.setattr(mount, "run", invoke)
    from unittest.mock import MagicMock
    device = MagicMock()
    device.__truediv__.return_value = device
    device.resolve.return_value = "/dev/test"
    device.is_block_device.return_value = True
    factory = Mock(return_value=device)
    monkeypatch.setattr(mount, "Path", factory)
    mount.ensure(mount.TARGET)
    assert check.call_count == 2
    invoke.assert_called_once_with(["systemctl", "start", "volume.mount"], check=True, timeout=90)
