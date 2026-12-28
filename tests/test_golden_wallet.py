"""What copying a wallet would have paid, after our costs."""
import json

import pytest

import config
from src.data import database as db
from src.discovery import golden_wallet as gw

MIN, HOUR, DAY = gw.MINUTE_MS, gw.HOUR_MS, gw.DAY_MS
NOW = 1_798_300_800_000
WALLET = "0x" + "a1" * 20


def trades(*moves, coin="BTC", held=0.0):
    """Trades from (minutes after the first, size with its sign, price), with the position before each."""
    fills = []
    for minute, size, price in moves:
        fills.append({"coin": coin, "side": "buy" if size > 0 else "sell", "price": float(price), "size": abs(size),
                      "time": NOW - 50 * DAY + int(minute * MIN), "start_position": str(held), "closed_pnl": 0.0, "fee": 0.0,
                      "is_liquidation": False, "direction": ""})
        held += size
    return fills


def results(fills):
    return [(copy.side, round(copy.result, 6)) for copy in gw.copied_trades(fills)]


def test_a_copy_pays_our_costs_on_both_sides():
    assert gw.COST == 0.0015
    assert results(trades((0, 1, 100), (90, -1, 110))) == [("long", 0.097)]
    assert results(trades((0, -1, 100), (90, 1, 110))) == [("short", -0.103)]
    assert results(trades((0, 1, 100), (90, -1, 100.2))) == [("long", -0.001)]     # A small win is a loss for us.


@pytest.mark.parametrize("moves, expected", [
    ([(0, 1, 100), (0.5, -1, 110)], []),                                                    # Gone before the bot looks.
    ([(0, 1, 100), (0.5, 1, 102), (90, -2, 102)], [("long", -0.003)]),                  # Built over the first minute.
    ([(0, 1, 100), (60, 1, 120), (90, -2, 110)], [("long", 0.097)]),                    # Added to later: we do not.
    ([(0, 4, 100), (60, -1, 105), (90, -1, 110), (120, -2, 200)], [("long", 0.097)]),   # Out when half is gone.
    ([(0, 1, 100), (60, -3, 110), (120, 2, 100)], [("long", 0.097), ("short", round(1 - 100 / 110 - 0.003, 6))]),
    ([(0, 1, 100)], []),                                                                # Still held: that says nothing yet.
])
def test_each_position_that_a_wallet_finished_is_one_copy(moves, expected):
    assert results(trades(*moves)) == expected


def test_what_it_held_before_does_not_count():
    assert results(trades((0, -1, 100), (60, -1, 90), held=2.0)) == []


def test_the_report_adds_up():
    copies = [gw.Copy("BTC", "long", NOW - 50 * DAY, NOW - 49 * DAY, 0.10), gw.Copy("ETH", "short", NOW - 40 * DAY, NOW - 38 * DAY, -0.20),
              gw.Copy("ETH", "long", NOW - 2 * DAY, NOW, 0.05)]
    report = gw.judge(copies, NOW)
    assert report["penalised_pnl"] == pytest.approx(-50.0)      # $1,000 in each
    assert report["penalised_max_drawdown_pct"] == pytest.approx(100 * 200 / 10_100)
    assert report["win_rate"] == pytest.approx(200 / 3) and report["avg_hold_time_hours"] == pytest.approx(40)
    assert report["sharpe_ratio"] < 0
    assert (json.loads(report["coins_traded"]), report["best_coin"], report["worst_coin"]) == (["BTC", "ETH"], "BTC", "ETH")
    empty = gw.judge([], NOW)
    assert (empty["penalised_pnl"], empty["win_rate"], empty["sharpe_ratio"], empty["coins_traded"]) == (0.0, 0.0, 0.0, "[]")


def stored(table="golden_wallets"):
    with db.get_connection(for_read=True) as conn:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table}")]


def round_trips(count, gain):
    moves = [move for i in range(count) for move in ((i * 600, 1, 100), (i * 600 + 90, -1, 100 * (1 + gain)))]
    fills = trades(*moves)
    for fill in fills[1::2]:
        fill["closed_pnl"] = 100 * gain
    return fills


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    db.init_db()
    gw.init_golden_tables()


def test_a_wallet_is_golden_only_if_enough_copies_paid(tables, monkeypatch):
    monkeypatch.setattr(config, "TRADER_MIN_CLOSED_TRADES", 10)
    for count, gain, golden in ((10, 0.01, 1), (9, 0.01, 0), (10, 0.002, 0)):
        fills = round_trips(count, gain)
        gw.store(WALLET, fills, gw.copied_trades(fills), NOW)
        (row,) = stored()
        assert (row["address"], row["is_golden"], row["total_fills"]) == (WALLET, golden, 2 * count)
        assert row["penalised_pnl"] == pytest.approx(1_000 * count * (gain - 0.003))
        assert row["raw_pnl"] == pytest.approx(1_000 * count * gain)
        assert len(stored("wallet_fills")) == (2 * count if count >= 10 else 0)     # Too few say nothing.


def test_its_trades_are_stored_as_we_would_have_had_them(tables):
    fills = round_trips(10, 0.01)
    gw.store(WALLET, fills, gw.copied_trades(fills), NOW)
    bought, sold = stored("wallet_fills")[:2]
    assert (bought["side"], bought["original_price"], bought["penalised_pnl"]) == ("buy", 100.0, 0.0)
    assert bought["penalised_price"] == pytest.approx(100.15) and sold["penalised_price"] == pytest.approx(101 * 0.9985)
    assert sold["delayed_time_ms"] - sold["time_ms"] == gw.DELAY_MS
    assert sold["penalised_pnl"] == pytest.approx(1 - 2 * 101 * 0.0015)


def test_an_old_test_goes_with_its_trades(tables):
    fills = round_trips(10, 0.01)
    copies = gw.copied_trades(fills)
    for address, tested in ((WALLET, NOW), (WALLET, NOW + DAY), ("0x" + "b2" * 20, NOW - 5 * DAY)):
        gw.store(address, fills, copies, tested)
    assert len(stored()) == 2 and len(stored("wallet_fills")) == 40
    gw.forget("evaluated_at < ?", "2026-12-26T00:00:00+00:00")
    assert [row["address"] for row in stored()] == [WALLET]
    assert {row["wallet_address"] for row in stored("wallet_fills")} == {WALLET}
