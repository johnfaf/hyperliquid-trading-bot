from contextlib import closing
from dataclasses import replace
from gzip import GzipFile
from hashlib import sha256
import sqlite3

import pytest

from scripts import replay_btc_momentum as cli
from scripts.replay_btc_momentum import GRID, LEFT, RIGHT, PAPER_SHA, PROTOCOL, check_control, load, slots
from src.backtest.momentum_short_costs import (
    BUDGET, DELAY, FEE_BPS, Frame, HORIZON, HOUR, MAKER_FEE, MINUTE, SLOT_MS,
    available_at, classify, event, market_signal, passive_price, post, summarize,
)
from src.learning.research_trials import canonical
from src.data.absorption_feed import SCHEMA as BOOKS
from src.trading.paper_funding import SCHEMA as RATES


T = 30 * HOUR + 10 * MINUTE


def quote(at, mid=100., **kwargs):
    return replace(Frame(at, "a", mid - .002, mid + .002, 500., 500., at - 1200, at - 1000, 2., 8.), **kwargs)


def path(t=T):
    at = available_at(t + DELAY)
    tape = {s: quote(s) for s in range(at - MINUTE, t + DELAY + MINUTE + SLOT_MS, SLOT_MS)}
    tape[at] = quote(at, 99.96)
    tape[t + HORIZON + SLOT_MS] = quote(t + HORIZON + SLOT_MS, 99.8)
    tape[t + DELAY + SLOT_MS] = quote(t + DELAY + SLOT_MS, 99.96)
    return tape


def test_causal_filters_do_not_look_at_fill_or_exit():
    tape = path()
    last = available_at(T + DELAY)
    def bounded(at):
        assert at <= T + DELAY - 2000
        return tape.get(at)
    a = classify(bounded, T)
    assert a["sell_pressure"] and not a["failed_bounce"]
    tape[last - SLOT_MS] = quote(last - SLOT_MS, 100.05)
    assert classify(bounded, T)["failed_bounce"]
    tape[last] = replace(tape[last], buy=100.)
    assert not classify(bounded, T)["sell_pressure"]
    tape[last] = replace(tape[last], session="b")
    assert classify(bounded, T) is None


def test_proxy_requires_earlier_drop_not_later_prices():
    at = available_at(T)
    frame = {at - HORIZON: quote(at - HORIZON), at: quote(at, 99.8)}
    assert market_signal(frame.get, T)
    frame[at] = quote(at, 99.95)
    assert not market_signal(frame.get, T)
    assert market_signal({}.get, T) is None


def test_touch_depth_gap_and_marketable_submission():
    tape = path()
    target = T + DELAY
    reference = tape[available_at(target)]
    for at in range(target + 2 * SLOT_MS, target + MINUTE + SLOT_MS, SLOT_MS):
        tape[at] = replace(quote(at, 100.1), bid=reference.ask)
    assert post(tape.get, target)[0] == "expired"
    tape[target + 2 * SLOT_MS] = quote(target + 2 * SLOT_MS, 100.1, bid_usd=10.)
    assert post(tape.get, target)[0] == "expired"
    del tape[target + 3 * SLOT_MS]
    assert post(tape.get, target)[0] == "missing_post_path"
    tape[target + SLOT_MS] = quote(target + SLOT_MS, 100.1)
    assert post(tape.get, target)[0] == "post_rejected"


def test_maker_fill_does_not_credit_gap_or_an_exit_rebate():
    tape = path()
    order = post(tape.get, T + DELAY)
    leave = tape[T + HORIZON + SLOT_MS]
    result = passive_price(order, leave, {})
    limit = tape[available_at(T + DELAY)].ask
    assert result["limit"] == limit and result["entry_ms"] == T + DELAY + 2 * SLOT_MS
    qty = BUDGET / (limit * (1 + MAKER_FEE / 10000))
    exit_fill = leave.ask * 1.0004
    expected = qty * (limit - exit_fill - (limit * MAKER_FEE + exit_fill * FEE_BPS) / 10000)
    assert result["stress"]["net"] == pytest.approx(expected)
    assert passive_price(order, replace(leave, ask_usd=1.), {})["state"] == "unmeasured_exit_depth"
    assert passive_price(order, None, {})["state"] == "missing_exit"


def test_settlement_never_treated_as_zero_without_evidence():
    t = 31 * HOUR - 8 * MINUTE
    tape = path(t)
    order = post(tape.get, t + DELAY)
    leave = tape[t + HORIZON + SLOT_MS]
    assert passive_price(order, leave, {})["state"] == "missing_funding"
    assert passive_price(order, leave, {31 * HOUR: .01})["base"]["funding"] < 0
    crossing = 31 * HOUR - DELAY - 2 * SLOT_MS
    assert post(path(crossing).get, crossing + DELAY)[0] == "ambiguous_funding_boundary"


def test_identical_exit_cash_abstention_and_common_denominator():
    tape = path()
    row = event(tape.get, {}, T)
    assert row["post_only"]["exit_ms"] == row["immediate"]["exit_ms"] == row["sell_pressure"]["exit_ms"]
    assert row["failed_bounce"]["state"] == "skip"
    del tape[T + DELAY + SLOT_MS]
    gap = event(tape.get, {}, T)
    report = summarize([row, gap])
    assert report["matched"] == 1 and report["candidates"] == 2
    assert report["policies"]["failed_bounce"]["stress"]["net"] == 0
    assert report["policies"]["failed_bounce"]["filled"] == 0
    for item in report["policies"].values():
        costs = item["stress"]
        assert costs["selection_effect"] + costs["execution_effect"] == pytest.approx(costs["lift_vs_wait"])
        assert costs["zero_fee_net"] == pytest.approx(costs["net"] + costs["fees"])
    assert report["policies"]["post_only"]["stress"]["fee_saving_same_entries"] > 0
    assert summarize([gap])["policies"]["immediate"]["stress"] is None
    broken = {**row, "immediate": {"state": "missing_funding"}}
    with pytest.raises(ValueError, match="baseline"):
        check_control(row, broken)


def test_tape_rejects_cutoff_or_duplicate_records(tmp_path):
    assert max(slots(GRID)) < RIGHT and min(slots(GRID)) >= LEFT
    with pytest.raises(ValueError, match="outside"):
        slots([RIGHT - 100])
    file = tmp_path / "tape.gz"
    with pytest.raises(ValueError, match="digest"):
        file.write_bytes(b"")
        load(file, "wrong", [])
    q = quote(available_at(GRID[0]))
    for rows in ([list(vars(q).values())] * 2, [list(vars(replace(q, at=RIGHT)).values())]):
        with GzipFile(file, "wb") as f:
            f.write(canonical({"protocol": PROTOCOL, "receipt": PAPER_SHA, "frames": rows, "funds": []}).encode())
        with pytest.raises(ValueError, match="duplicate"):
            load(file, sha256(file.read_bytes()).hexdigest(), [])


def test_capture_replays_offline_and_never_includes_reclaim_window(tmp_path, monkeypatch):
    book_db, fund_db, tape, receipt = (tmp_path / name for name in ("books", "rates", "tape", "prior"))
    stamp = GRID[0]
    frames = path(stamp)
    signal_start = available_at(stamp) - HORIZON
    frames[signal_start] = quote(signal_start, 101)
    frames[RIGHT] = quote(RIGHT)
    with closing(sqlite3.connect(book_db)) as db, db:
        db.executescript(BOOKS)
        db.executemany("""INSERT INTO frames (coin,state,at,session,bid,ask,bid_usd,ask_usd,book_venue_ms,
                       book_received_ms,buy,sell) VALUES ('BTC','ready',?,?,?,?,?,?,?,?,?,?)""",
                       (tuple(vars(q).values()) for q in frames.values()))
    with closing(sqlite3.connect(fund_db)) as db:
        db.executescript(RATES)
    old = event(frames.get, {}, stamp)
    raw = canonical({"events": [{"coin": "BTC", "side": "short", "strategy": "momentum_short", "opened_ms": stamp,
                                 "immediate": old["immediate"], "wait_60s": old["wait_60s"]}]}).encode()
    receipt.write_bytes(raw)
    monkeypatch.setattr(cli, "PAPER_SHA", sha256(raw).hexdigest())
    digest = cli.capture(receipt, book_db, fund_db, tape)
    assert RIGHT not in load(tape, digest, [stamp])[0]
    result = cli.build(receipt, tape, digest)
    assert result["paper"]["matched"] == result["market_proxy"]["matched"] == 1
    assert not result["paper_approved"] and not result["live_approved"]
    with pytest.raises(FileExistsError):
        cli.capture(receipt, book_db, fund_db, tape)
