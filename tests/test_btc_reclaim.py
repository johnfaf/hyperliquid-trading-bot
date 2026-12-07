from dataclasses import replace
from pathlib import Path
import sqlite3

import pytest

from scripts.capital_challenger_sources import funding_values
from scripts.run_btc_reclaim import check_registration, collect_funding, freeze, result, write_once
from src.backtest.btc_reclaim import DAY, HOUR, MINUTE, RULE, WARMUP, Quote, candidates, paired_net, summarize
from src.data.absorption_feed import SCHEMA as FEED_SCHEMA
from src.trading.paper_funding import SCHEMA as FUNDING_SCHEMA


START = 100 * HOUR
END = START + 3 * HOUR


def book(at, mid=100, spread=1, session="a"):
    half = mid * spread / 20_000
    return Quote(at, session, mid - half, mid + half, 1000, 1000, at - 1100, at - 1000)


def sequence(side):
    history = [book(t) for t in range(START - WARMUP, START, MINUTE)]
    return [*history, book(START, mid=100 + .6 * side), book(START + MINUTE, mid=100 - .03 * side, spread=4),
            book(START + 2 * MINUTE, mid=100 - .04 * side)]


@pytest.mark.parametrize("side", (-1, 1))
def test_confirmation_requires_reclaim_and_normalized_spread(side):
    data = sequence(side)
    assert candidates(data[:-1], START, END)[0] == []
    rows, counts = candidates(data, START, END)
    assert len(rows) == counts["shocks"] == counts["confirmed"] == 1
    event = rows[0]
    assert event.shock.side == side
    assert event.decision.at == START + 2 * MINUTE
    assert event.exit - event.entry == 2 * HOUR
    assert event.shock.spread_limit == pytest.approx(1.5)


@pytest.mark.parametrize("change", ("gap", "session", "late"))
def test_lost_continuity_never_confirms_old_shock(change):
    rows = sequence(1)
    if change == "gap":
        del rows[-2]
    elif change == "session":
        rows[-1] = replace(rows[-1], session="b")
    else:
        rows[-1] = replace(rows[-1], received_ms=rows[-1].at)
    events, counts = candidates(rows, START, END)
    assert not events
    assert counts["interrupted_shocks"] == 1


def test_candidate_reserves_window_before_outcomes_and_wont_cross_study_end():
    data = sequence(1)
    t = data[-1].at
    more = [book(at) for at in range(t + MINUTE, t + 20 * MINUTE, MINUTE)]
    more.extend([book(t + 20 * MINUTE, 100.6), book(t + 21 * MINUTE, 99.97)])
    events, counts = candidates(data + more, START, END)
    assert len(events) == 1
    assert counts["reserved_minutes"] == len(more)
    assert candidates(data, START, events[0].exit)[1]["outside_window"] == 1


def test_paired_cost_applies_full_spread_stress_and_both_funding_hours():
    event = candidates(sequence(-1), START, END)[0][0]
    entry, exit_ = book(event.entry), book(event.exit, mid=101)
    h1, h2 = START + HOUR, START + 2 * HOUR
    flat, _ = paired_net(event, entry, exit_, {h1: 0., h2: 0.})
    funding = {h1: .1, h2: .05}
    priced, err = paired_net(event, entry, exit_, funding)
    assert err is None
    assert priced["stress"]["cash"] == 0
    assert 0 < priced["stress"]["reversal"] < priced["base"]["reversal"] < flat["base"]["reversal"]
    assert priced["base"]["continuation"] > flat["base"]["continuation"]
    assert paired_net(event, entry, exit_, {h1: .1}) == (None, "funding_unmeasured")
    assert paired_net(event, replace(entry, bid_usd=20), exit_, funding) == (None, "insufficient_quoted_depth")
    assert paired_net(event, entry, replace(exit_, received_ms=exit_.at), funding) == (None, "quote_missing_or_stale")


def test_registered_rules_are_pinned_and_only_start_in_future(tmp_path):
    plan = freeze("1" * 40, START)
    start, end = check_registration(plan, START)
    assert start > START and end == start + 35 * DAY
    with pytest.raises(ValueError, match="match"):
        check_registration({**plan, "end_ms": end + DAY}, START)
    with pytest.raises(ValueError, match="predate"):
        check_registration(plan, START - 1)
    path = tmp_path / "registration.json"
    write_once(path, plan)
    with pytest.raises(FileExistsError):
        write_once(path, plan)


def test_capture_records_public_pre_hour_oracle_and_post_hour_funding(tmp_path):
    class Public:
        def btc_context(self):
            return 10., 100.

        def funding(self, left, right):
            assert left + HOUR == right
            return [{"coin": "BTC", "time": left + 1000, "fundingRate": .001}]

    path, book = tmp_path / "funding.sqlite3", Public()
    hour = START + HOUR
    almost = hour - MINUTE
    after = hour + 2 * MINUTE
    assert collect_funding(path, START - 1, START, END, book, lambda: 0) == "outside_window"
    assert not path.exists()
    with pytest.raises(ValueError, match="missed"):
        collect_funding(path, almost, START, END, book, lambda: hour)
    assert collect_funding(path, almost, START, END, book, lambda: almost + 1000) == "oracle_observed"
    assert collect_funding(path, after, START, END, book, lambda: after + 1000) == "funding_observed"
    assert funding_values(path, START, END) == {hour: .1}


def test_read_only_quote_and_funding_integration(tmp_path):
    quotes_file, funding_file = (tmp_path / name for name in ("quotes.sqlite3", "funding.sqlite3"))
    data = sequence(-1)
    event = candidates(data, START, END)[0][0]
    data += [book(event.entry), book(event.exit, mid=101)]
    db = sqlite3.connect(quotes_file)
    with db:
        db.executescript(FEED_SCHEMA)
        db.executemany("""INSERT INTO frames (coin,at,session,state,bid,ask,bid_usd,ask_usd,book_venue_ms,book_received_ms)
                       VALUES ('BTC',?,?,'ready',?,?,?,?,?,?)""",
                       [(q.at, q.session, q.bid, q.ask, q.bid_usd, q.ask_usd, q.venue_ms, q.received_ms) for q in data])
    db.close()
    db = sqlite3.connect(funding_file)
    with db:
        db.executescript(FUNDING_SCHEMA)
        for h in (START + HOUR, START + 2 * HOUR):
            db.execute("INSERT INTO paper_funding_rates VALUES ('BTC',?,?,?,?,0)", (h, h + 3, h + 5000, .001))
            db.execute("INSERT INTO paper_oracle_samples VALUES ('BTC',?,?,?)", (h, h - 2000, 100.))
    db.close()
    before = {file: file.read_bytes() for file in (quotes_file, funding_file)}
    scored = result(quotes_file, funding_file, START, END, END, forward_complete=False)
    assert scored["pairs"] == 1 and scored["state"] == "historical_diagnostic_only"
    assert scored["events"][0]["net"]["stress"]["reversal"] > 0
    assert {file: Path(file).read_bytes() for file in before} == before


def test_research_review_requires_positive_bounds_not_one_big_winner():
    values = [{"decision_ms": START + i * DAY, "net": {cost: {"reversal": 1., "continuation": -.1, "cash": 0.}
               for cost in RULE["slippage_bps"]}} for i in range(30)]
    end = START + 30 * DAY
    counts = {"ready_minutes": (end - START) // MINUTE, "confirmed": 30, "outside_window": 0}
    passed = summarize(values, start=START, end=end, counts=counts, forward_complete=True)
    assert passed["state"] == "review_only" and not passed["paper_approved"] and not passed["live_approved"]
    assert summarize(values, start=START, end=end, counts=counts, forward_complete=False)["state"] == "historical_diagnostic_only"
    for i, row in enumerate(values):
        row["net"]["stress"]["reversal"] = 40. if i == 0 else -1.
    failed = summarize(values, start=START, end=end, counts=counts, forward_complete=True)
    assert failed["outcomes"]["stress"]["reversal"]["usd"] > 0 and failed["state"] == "failed_screen"
