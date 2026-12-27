"""Refused signals are played to their end, so a rule that is too strict shows."""
import json
from datetime import datetime, timezone

import pytest

from src.analysis import refused_signals
from src.backtest.replay.clock import ReplayClock
from src.backtest.simulator import DAY_MS, HOUR_MS
from src.core import clock_provider
from src.data import database as db

NOW = 1_800_000_000_000
FIVE_MINUTES = 300_000


class Prices:
    """BTC gains 0.1% an hour, DOGE loses it, GONE has no prices."""

    def __init__(self):
        self.asked = []

    def __call__(self, coin, interval, start_time, end_time):
        self.asked.append(coin)
        drift = {"GONE": None, "DOGE": -0.001}.get(coin, 0.001)
        if drift is None:
            return []
        rows, first = [], start_time // FIVE_MINUTES * FIVE_MINUTES
        for index in range((end_time - first) // FIVE_MINUTES):
            opened, closed = (100 * (1 + drift) ** ((first + at * FIVE_MINUTES - NOW) / HOUR_MS) for at in (index, index + 1))
            rows.append({"t": first + index * FIVE_MINUTES, "o": str(opened), "c": str(closed),
                         "h": str(max(opened, closed)), "l": str(min(opened, closed))})
        return rows


@pytest.fixture
def prices(monkeypatch):
    db.init_db()
    with db.get_connection() as conn:
        for table in ("decision_snapshots", "bot_state", "paper_trades"):
            conn.execute(f"DELETE FROM {table}")
    fake = Prices()
    monkeypatch.setattr(refused_signals.hyperliquid_client, "get_candles", fake)
    before = clock_provider.install(ReplayClock(start_ts_ms=NOW, label="refused-signals"))
    yield fake
    clock_provider.restore(before)


def decide(hours_ago, coin="BTC", side="long", reason="Low confidence 14% < 40%", source="strategy", trade=None, stop=0.10):
    stamp = datetime.fromtimestamp((NOW - hours_ago * HOUR_MS) / 1000, timezone.utc).isoformat()
    with db.get_connection() as conn:
        number = conn.execute("SELECT count(*) FROM decision_snapshots").fetchone()[0]
        conn.execute("""
            INSERT INTO decision_snapshots (decision_id, created_at, updated_at, coin, side, source, source_key,
                final_status, rejection_reason, paper_trade_id, proposed_leverage, raw_signal)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 2, ?)
        """, (f"d{number}", stamp, stamp, coin, side, source, f"{source}:x", "rejected" if trade is None else "paper_opened",
              reason, trade, json.dumps({"risk": {"stop_loss_pct": stop, "take_profit_pct": 0.5, "enforce_reward_to_risk": False,
                                                  "time_limit_hours": 6.0, "trailing_stop": False, "break_even_at_r": 9}})))


def test_a_refused_signal_gets_the_result_it_would_have_had(prices):
    decide(48)
    decide(48, side="short")
    decide(48, coin="DOGE", reason="ev_below_threshold:ev=1bps<=thr=2bps")
    decide(48, trade=7, reason=None)       # it traded, so nothing was refused
    decide(20)                             # its 24 hours are not over yet
    assert refused_signals.update() == 3
    rules = refused_signals.summary()["rules"]
    assert set(rules) == {"low_confidence", "ev_below_threshold"}
    assert rules["low_confidence"]["trades"] == 2 and rules["low_confidence"]["won"] == 0.5
    rise, costs = 0.6, 2 * (4.5 + 3) / 100 + 0.0075    # six hours, fee and slippage twice, assumed funding
    assert rules["ev_below_threshold"]["average"] == pytest.approx(-rise - costs, abs=0.01)
    assert refused_signals.summary()["sources"]["strategy"]["average"] == pytest.approx((-costs * 2 - rise - costs) / 3, abs=0.01)


def test_a_refused_trade_would_have_paid_the_spread_of_its_coin(prices, monkeypatch):
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts", lambda: {"DOGE": {"impactPxs": ["99", "101"]}})
    decide(48, coin="DOGE", side="short")
    assert refused_signals.update() == 1
    rise, costs = 0.6, 2 * (4.5 + 100) / 100 - 0.0075  # half the spread is 1%, twice; a short receives the funding
    assert refused_signals.summary()["rules"]["low_confidence"]["average"] == pytest.approx(rise - costs, abs=0.03)


def test_what_was_allowed_is_measured_like_what_was_refused(prices):
    """The result was divided by the bot's own money, so with 3x leverage it looked three times as large."""
    day = datetime.fromtimestamp(NOW / 1000 - 86_400, timezone.utc).isoformat()
    with db.get_connection() as conn:
        conn.execute("INSERT INTO paper_trades (opened_at, closed_at, coin, side, entry_price, exit_price, size, leverage, pnl,"
                     " status, metadata) VALUES (?, ?, 'BTC', 'long', 100, 101, 2, 3, 6, 'closed', '{}')", (day, day))
    allowed = refused_signals.summary()["allowed"]
    assert (allowed["trades"], allowed["average"]) == (1, pytest.approx(1.0))


def test_the_same_refusal_every_few_minutes_is_one_trade(prices):
    for minutes in range(0, 12 * 60, 15):
        decide(60 - minutes / 60)
    assert refused_signals.update() == 2    # twelve hours of refusals, six hours a trade
    assert refused_signals.update() == 0
    assert prices.asked == ["BTC"]          # nothing new, so no prices either


def test_an_hour_later_the_running_trade_still_counts_as_the_same_one(prices):
    decide(25.5)
    decide(24.5)
    assert refused_signals.update() == 1
    clock_provider.install(ReplayClock(start_ts_ms=NOW + HOUR_MS, label="later"))
    assert refused_signals.update() == 0


def test_more_coins_than_one_run_may_ask_for_wait_for_the_next(prices, monkeypatch):
    monkeypatch.setattr(refused_signals, "COINS_A_RUN", 2)
    for hours, coin in ((50, "BTC"), (49, "GONE"), (48, "DOGE"), (47, "BTC")):
        decide(hours, coin=coin)
    assert (refused_signals.update(), prices.asked) == (1, ["BTC", "GONE"])
    assert (refused_signals.update(), prices.asked[2:]) == (1, ["DOGE", "BTC"])    # BTC's first trade still ran at 47


def test_the_verdict_needs_enough_trades_on_enough_days():
    days = [(day * DAY_MS, result + day / 10) for day in range(10) for result in (1.0, 1.2, 0.8)]
    assert refused_signals.measure(days)["verdict"] == "wins"
    assert refused_signals.measure([(when, -result) for when, result in days])["verdict"] == "loses"
    assert refused_signals.measure(days[:29])["verdict"] == "too early"
    one_wild_day = [(index, 1.0) for index in range(40)]
    assert refused_signals.measure(one_wild_day)["verdict"] == "too early"
    mixed = [(day * DAY_MS, (-1) ** day * result) for day in range(10) for result in (1.0, 1.1, 0.2)]
    assert refused_signals.measure(mixed)["verdict"] == "unclear"
