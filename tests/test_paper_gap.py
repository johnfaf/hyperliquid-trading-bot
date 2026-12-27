"""A paper trade's stop and target act while the bot is down, as an order at the exchange would."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from src.core import clock_provider
from src.data import database as db
from src.data import hyperliquid_client as hl
from src.trading.paper_gap import catch_up, first_fill
from src.trading.paper_trader import PaperTrader

NOW = datetime(2026, 12, 27, 23, 2, 53, tzinfo=timezone.utc)
SEEN = NOW - timedelta(hours=3, minutes=20)
LONG = {"id": 1, "coin": "XPL", "side": "long", "stop_loss": 95., "take_profit": 105., "opened_at": (SEEN - timedelta(hours=1)).isoformat(),
        "metadata": {"initial_stop_loss": 95.}}
SHORT = {**LONG, "id": 2, "coin": "BTC", "side": "short", "stop_loss": 105., "take_profit": 95., "metadata": {"initial_stop_loss": 105.}}


def bars(*prices, begin=SEEN):
    """One-minute candles (open, high, low) from the minute of ``begin`` on."""
    start = int(begin.replace(second=0, microsecond=0).timestamp() * 1000)
    return [{"t": start + n * 60_000, "o": str(o), "h": str(h), "l": str(low), "c": str(o)} for n, (o, h, low) in enumerate(prices)]


@pytest.mark.parametrize("trade, prices, price, reason, minute", [
    (LONG, [(100, 101, 99), (97, 98, 94.9), (100, 106, 100)], 95., "stop_loss", 1),
    (LONG, [(100, 101, 99), (93, 98, 92)], 93., "stop_loss", 1),                      # it fell past the stop: a worse price
    (LONG, [(100, 105.5, 99)], 105., "take_profit", 0),
    (LONG, [(100, 106, 94)], 95., "stop_loss", 0),                                    # both in one minute: the worse one
    (SHORT, [(100, 101, 99), (103, 105, 100)], 105., "stop_loss", 1),
    (SHORT, [(108, 109, 107)], 108., "stop_loss", 0),
    (SHORT, [(100, 101, 94)], 95., "take_profit", 0),
    ({**LONG, "stop_loss": 101.}, [(103, 104, 100.5)], 101., "trailing_stop", 0),     # the bot had moved it up
])
def test_the_first_order_that_the_prices_reach_is_filled(trade, prices, price, reason, minute):
    fill = first_fill(trade, bars(*prices))
    assert (fill["price"], fill["reason"]) == (price, reason)
    assert fill["at"] == SEEN.replace(second=0) + timedelta(minutes=minute)


def test_no_order_is_filled_between_them():
    assert first_fill(LONG, bars((100, 104.9, 95.1))) is None
    assert first_fill({**LONG, "stop_loss": None, "take_profit": None}, bars((100, 500, 1))) is None


def test_only_minutes_that_nobody_watched_count():
    asked = []

    def candles(coin, interval, start, end):
        asked.append((coin, interval, datetime.fromtimestamp(start / 1000, timezone.utc), datetime.fromtimestamp(end / 1000, timezone.utc)))
        return bars((100, 101, 90), (100, 101, 99), begin=SEEN)       # The first of them began before the last look

    marks = {"XPL": 100., "BTC": 100.}
    state = {"observed_at": SEEN.isoformat(), "mids": marks, "seen": {"XPL": SEEN.isoformat(), "BTC": (NOW - timedelta(seconds=5)).isoformat()}}
    fills, seen = catch_up([LONG, SHORT], marks, state, NOW, candles)
    assert (fills, seen) == ({}, {"XPL": NOW.isoformat(), "BTC": NOW.isoformat()})
    assert asked == [("XPL", "1m", SEEN.replace(second=0) + timedelta(minutes=1), NOW)]

    asked.clear()                                                     # Opened after the last look at this coin
    catch_up([{**LONG, "opened_at": (NOW - timedelta(seconds=30)).isoformat()}], marks, state, NOW, candles)
    catch_up([LONG], marks, None, NOW, candles)                       # Nothing is known about earlier checks
    catch_up([{**LONG, "opened_at": "?"}], marks, state, NOW, candles)
    assert asked == []
    catch_up([LONG], marks, {"observed_at": (NOW - timedelta(days=5)).isoformat(), "mids": marks}, NOW, candles)    # Written by an older version
    assert asked[0][1] == "1m"                                        # Four hours, because it was opened only then
    assert asked[0][2] == SEEN.replace(second=0) - timedelta(minutes=59)
    catch_up([{**LONG, "opened_at": (NOW - timedelta(days=9)).isoformat()}], marks,
             {"observed_at": (NOW - timedelta(days=5)).isoformat(), "mids": marks}, NOW, candles)
    assert asked[1][1] == "1h" and asked[1][2] == (NOW - timedelta(days=5)).replace(second=0) + timedelta(minutes=1)


def test_a_question_without_an_answer_is_asked_again():
    state = {"seen": {"XPL": SEEN.isoformat()}}
    marks = {"XPL": 100.}
    assert catch_up([LONG], marks, state, NOW, lambda *_: []) == ({}, {"XPL": SEEN.isoformat()})
    assert catch_up([LONG], {}, state, NOW, None) == ({}, {"XPL": SEEN.isoformat()})          # No price for it now either
    fills, seen = catch_up([LONG], marks, state, NOW, lambda *_: bars((100, 101, 99), (100, 101, 90)))
    assert fills[1]["reason"] == "stop_loss" and seen == {"XPL": SEEN.isoformat()}            # Until it is booked


def test_after_a_restart_the_trade_is_closed_where_its_stop_was(monkeypatch):
    clock = [SEEN]
    monkeypatch.setattr(clock_provider, "utc_now", lambda: clock[0])
    monkeypatch.setattr(PaperTrader, "_sync_fee_tier", lambda self: None)
    db.init_db()
    db.init_paper_account(10_000)
    with db.get_connection() as conn:
        conn.execute("DELETE FROM bot_state")
        for coin, side, stop, target in (("XPL", "long", 95., 105.), ("BTC", "short", 105., 95.)):
            conn.execute(
                "INSERT INTO paper_trades (coin, side, entry_price, size, leverage, opened_at, stop_loss, take_profit, status, metadata) "
                "VALUES (?, ?, 100, 1, 1, ?, ?, ?, 'open', ?)",
                (coin, side, (SEEN - timedelta(hours=1)).isoformat(), stop, target, json.dumps({"initial_stop_loss": stop})))
    asked = []

    def candles(coin, interval, start, end, **how):
        asked.append((coin, how["retries"]))
        return bars((100, 101, 99), (100, 101, 99), (96, 97, 94) if coin == "XPL" else (100, 101, 99))

    monkeypatch.setattr(hl, "get_candles", candles)
    trader = PaperTrader()
    assert trader.check_open_positions(mids={"XPL": 100., "BTC": 100.}) == [] == asked
    clock[0] = NOW                                                    # It was down for three hours; the price is back
    closed, = trader.check_open_positions(mids={"XPL": 100., "BTC": 100.})
    assert asked == [("XPL", 1), ("BTC", 1)]
    assert closed["coin"] == "XPL" and closed["reason"] == "stop_loss" and 94.5 < closed["exit_price"] <= 95.
    with db.get_connection(for_read=True) as conn:
        rows = {row["coin"]: dict(row) for row in conn.execute("SELECT * FROM paper_trades")}
    assert rows["XPL"]["status"] == "closed" and rows["BTC"]["status"] == "open"
    assert rows["XPL"]["closed_at"] == closed["closed_at"] == (SEEN.replace(second=0) + timedelta(minutes=2)).isoformat()
    exit_decision = json.loads(rows["XPL"]["metadata"])["exit_decision"]
    assert (exit_decision["reason"], exit_decision["trigger"], exit_decision["price_source"]) == ("stop_loss", 95., "candles")
    clock[0] = NOW + timedelta(seconds=5)
    assert trader.check_open_positions(mids={"BTC": 100.}) == [] and len(asked) == 2
