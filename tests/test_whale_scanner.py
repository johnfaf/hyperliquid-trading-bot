"""One large trade is one signal, however long the exchange keeps listing it."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.core.cycles import fast_cycle
from src.exchanges import whale_scanner


def trade(price=100_000.0, qty=5.0, timestamp=1_767_225_600_000, side="buy"):
    return {"coin": "BTC", "side": side, "price": price, "qty": qty, "notional": price * qty,
            "timestamp": timestamp, "exchange": "crypto.com"}


@pytest.fixture
def exchange(monkeypatch):
    """A scanner on a scripted exchange, with a clock that tests can move."""
    state = SimpleNamespace(now=datetime(2026, 1, 1, tzinfo=timezone.utc), listed=[])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state.now
    monkeypatch.setattr(whale_scanner, "datetime", Clock)
    client = SimpleNamespace(get_whale_trades=lambda **_kwargs: list(state.listed))
    state.scanner = whale_scanner.WhaleScanner(cryptocom_client=client, coins=["BTC"])

    def scan(*listed, minutes=1):
        state.now += timedelta(minutes=minutes)
        state.listed = list(listed)
        return [whale["price"] for whale in state.scanner.scan_whales()]
    state.scan = scan
    return state


def test_listed_trade_is_reported_once(exchange):
    # Listed for two days: longer than the scanner remembers a trade that has gone.
    assert [exchange.scan(trade(), minutes=60) for _ in range(48)] == [[100_000.0]] + [[]] * 47


def test_new_trades_are_still_reported(exchange):
    exchange.scan(trade())
    assert exchange.scan(trade(), trade(price=100_001.0), trade(timestamp=1_767_225_600_001), trade(side="sell")) == [
        100_001.0, 100_000.0, 100_000.0]


def test_failed_scans_do_not_bring_old_trades_back(exchange):
    exchange.scan(trade())
    for _ in range(30):
        assert exchange.scan() == []
    assert exchange.scan(trade()) == []


def test_memory_stays_small(exchange):
    for n in range(3):
        exchange.scan(*[trade(price=100_000.0 + n * 6_000 + k) for k in range(6_000)])
    exchange.scan()
    assert len(exchange.scanner._whale_cache) == 10_000
    exchange.scan(minutes=25 * 60)
    assert len(exchange.scanner._whale_cache) == 0


def test_strategy_queue_gets_one_signal_per_trade(exchange, monkeypatch):
    exchange.listed = [trade()]
    monkeypatch.setattr("src.data.cryptocom_client.CryptoComClient",
                        lambda: SimpleNamespace(get_whale_trades=lambda coin, **_kwargs: exchange.listed if coin == "BTC" else []))
    container = SimpleNamespace(whale_scanner=None, signal_processor=object())   # The bot sets the scanner up itself.
    for _ in range(5):   # The fast cycles between two trading cycles.
        exchange.now += timedelta(minutes=1)
        fast_cycle._scan_whale_trades(container)

    assert [(s["coin"], s["side"]) for s in container._whale_strategy_queue] == [("BTC", "long")]
