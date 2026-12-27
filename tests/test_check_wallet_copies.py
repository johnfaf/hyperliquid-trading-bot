"""The test that says whether copying wallets pays, on a made-up exchange."""
import json

import numpy as np
import pytest

import config
from scripts import check_wallet_copies as check

HOUR = check.HOUR
END = 500_000 * HOUR
SINCE = END - 60 * check.DAY
ONE, TWO, BUSY, SILENT = ("0x" + digit * 40 for digit in "1234")


def fill(hour, side, price, size=1.0, held=0.0, coin="BTC"):
    return {"coin": coin, "side": side, "price": price, "size": size, "time": SINCE + int(hour * HOUR), "start_position": str(held),
            "closed_pnl": 0.0, "fee": 0.0, "direction": "", "is_liquidation": False}


def test_a_broken_run_goes_on_and_asks_only_for_what_is_missing(tmp_path, monkeypatch):
    trades, asked = {ONE: [fill(1, "buy", 100), fill(2, "buy", 5, coin="@7")], BUSY: [fill(1, "buy", 100)] * 3, SILENT: None}, []
    monkeypatch.setattr(check, "MAX_FILLS", 2)
    monkeypatch.setattr(check.hl, "get_leaderboard", lambda: {})
    monkeypatch.setattr(check, "candidates", lambda board: [{"address": address} for address in trades])
    monkeypatch.setattr(check.hl, "get_user_fills", lambda address, start_time, most: asked.append(address) or trades[address])
    monkeypatch.setattr(check.hl, "get_candles", lambda coin, *rest: asked.append(coin) or [{"t": SINCE, "o": "100"}])
    check.fetch(tmp_path, 10)
    assert check.wallets(tmp_path) == {ONE: [trades[ONE][0]], BUSY: None}       # No spot, and nobody who trades all day.
    trades[SILENT], asked[:] = [], []
    check.fetch(tmp_path, 10)
    assert asked == [SILENT] and len(check.wallets(tmp_path)) == 3
    monkeypatch.setattr(check, "candidates", lambda board: [])
    with pytest.raises(SystemExit):
        check.fetch(tmp_path / "other", 10)


def test_an_hour_without_a_trade_has_the_price_before(tmp_path):
    (tmp_path / "prices").mkdir()
    (tmp_path / "prices" / "BTC.json").write_text(json.dumps([[SINCE, 100.0], [SINCE + 3 * HOUR, 103.0], [END, 110.0], [END + HOUR, 1.0]]))
    row = check.hourly(tmp_path, END)["BTC"]
    assert len(row) == 60 * 24 + 1 and list(row[:5]) == [100, 100, 100, 103, 103] and row[-1] == 110


@pytest.mark.parametrize("prices, side, way, made", [
    ([100, 101, 99], 1, (0.025, 0.07, 18), -0.01),                  # out with the wallet
    ([100, 97, 120], 1, (0.025, 0.07, 18), -0.03),                  # stopped before it rose
    ([100, 92, 120], -1, (0.025, 0.07, 18), 0.08),                  # target of a short
    ([100, 101, 102], 1, (0.025, 0.07, 1), 0.01),                   # out of time
    ([100, 97, 120], 1, (np.inf, np.inf, np.inf), 0.20),
])
def test_the_first_way_out_counts(prices, side, way, made):
    assert check.follow(np.array(prices, float), side, 0, 2, *way) == pytest.approx(made - 0.003)


def test_what_a_wallet_still_holds_counts_and_only_what_was_finished_is_known():
    prices = {"BTC": np.linspace(100, 160, 60 * 24 + 1), "ETH": np.full(60 * 24 + 1, 50.0)}
    fills = [fill(1, "buy", 100), fill(20, "sell", 120, held=1), fill(30, "sell", 50, coin="ETH"), fill(40.1, "buy", 100), fill(40.5, "sell", 99, held=1)]
    first, held = check.copy_all(ONE, fills, prices, END)           # The third was gone before the next full hour.
    assert (first.known, first.earned) == (0, 0)
    assert first.results[1] == pytest.approx(prices["BTC"][20] / prices["BTC"][1] - 1 - 0.003)
    assert (held.known, held.earned) == (1, pytest.approx(0.197)) and held.results == [pytest.approx(-0.003)] * 2


def test_the_wallets_are_grouped_by_what_was_known(monkeypatch):
    monkeypatch.setattr(config, "TRADER_MIN_CLOSED_TRADES", 10)
    copies = ([check.Copy(ONE, 10, 0.5, [0.02, 0.0])] * 5 + [check.Copy(TWO, 10, -0.5, [-0.02, 0.0])] * 5 + [check.Copy(TWO, 9, 0.5, [0.01, 0.0])] * 5)
    rows = {name: (people, count, ranges[0][0]) for name, people, count, ranges in check.report(copies)}
    assert rows["Every copy"] == (2, 15, pytest.approx(0.05 / 15))
    assert rows["Its copies had paid before"] == (1, 5, pytest.approx(0.02))
    assert rows["Its copies had lost before"] == (1, 5, pytest.approx(-0.02))
    assert rows["Fewer than 10 copies before"] == (1, 5, pytest.approx(0.01))
    assert rows["Paid before, against all others"] == (None, None, pytest.approx(0.025))


def test_a_busy_wallet_does_not_decide_the_answer():
    copies = [check.Copy(ONE, 0, 0.0, [0.01, 0.0])] * 4_000 + [check.Copy(TWO, 0, 0.0, [-0.01, 0.0])] * 40
    (_name, _people, _count, ranges), *_rest = check.report(copies)
    assert ranges[0][0] == pytest.approx(0.0)
