"""One request, one set of numbers for everyone who needs a coin's last hours."""
from __future__ import annotations

import pytest

from src.backtest.replay.clock import ReplayClock
from src.core import api_manager, clock_provider
from src.data import hourly_inputs
from src.data.hourly_inputs import HOUR_MS

NOW = 1_800_000_000_000 // HOUR_MS * HOUR_MS + 1_234_567  # 20 minutes and some past a full hour


class _Exchange:
    def __init__(self, candles):
        self.candles, self.asked = candles, []

    def post(self, payload, **_kwargs):
        self.asked.append(payload)
        if payload["type"] == "metaAndAssetCtxs":
            return [{"universe": [{"name": "kPEPE"}]}, [{"funding": "0.0000125", "openInterest": "1", "markPx": "1"}]]
        return self.candles


@pytest.fixture
def clock():
    clock = ReplayClock(start_ts_ms=NOW, label="hourly-inputs")
    before = clock_provider.install(clock)
    yield clock
    clock_provider.restore(before)


def _candles(count, *, running_volume=1.0):
    this_hour = NOW // HOUR_MS
    return [{"t": (this_hour - back) * HOUR_MS, "o": "100", "h": "101", "l": "99", "c": str(100 + back % 2),
             "v": str(running_volume if back == 0 else 500.0)} for back in range(count - 1, -1, -1)]


def _connect(monkeypatch, candles):
    exchange = _Exchange(candles)
    monkeypatch.setattr(api_manager, "_manager", exchange)
    return exchange


def test_requests_within_the_hour_are_identical(monkeypatch, clock):
    """The request cache compares whole requests, so times to the millisecond never found anything in it."""
    exchange = _connect(monkeypatch, _candles(100))
    hourly_inputs.exchange_candles("KPEPE")
    clock.set(NOW + 59_000)
    hourly_inputs.exchange_candles("kPEPE")
    assert exchange.asked[0] == exchange.asked[1]
    asked = exchange.asked[0]["req"]
    assert asked["coin"] == "kPEPE"
    assert asked["startTime"] % HOUR_MS == asked["endTime"] % HOUR_MS == 0
    assert asked["startTime"] < NOW - 99 * HOUR_MS and asked["endTime"] > NOW


def test_running_hour_is_left_out_of_the_numbers(monkeypatch, clock):
    """Twenty minutes of volume next to full hours looked like a market that dries up, every single hour."""
    _connect(monkeypatch, _candles(100, running_volume=5.0))
    found = hourly_inputs.entry_features("kPEPE")
    assert found["volume_ratio"] == pytest.approx(1.0)
    assert found["volume_trend"] == "normal"
    assert found["funding_rate"] == pytest.approx(0.0001)  # the usual 0.01% per eight hours


@pytest.mark.parametrize("candles", [[], _candles(100)[:-4], _candles(12), None, [{"t": "x"}]])
def test_nothing_without_enough_recent_candles(monkeypatch, clock, candles):
    _connect(monkeypatch, candles)
    assert hourly_inputs.entry_features("kPEPE") == {}


def test_a_broken_exchange_gives_nothing_instead_of_an_error(monkeypatch, clock):
    class Broken:
        def post(self, *args, **kwargs):
            raise ConnectionError("no answer")

    monkeypatch.setattr(api_manager, "_manager", Broken())
    assert hourly_inputs.entry_features("BTC") == {}
