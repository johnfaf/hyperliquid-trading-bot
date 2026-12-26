import contextlib
import sqlite3

from src.trading import trade_memory as trade_memory_module


@contextlib.contextmanager
def _sqlite_ctx(conn):
    yield conn
    conn.commit()


def _memory(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    monkeypatch.setattr(trade_memory_module.db, "get_connection", lambda for_read=False: _sqlite_ctx(conn))
    monkeypatch.setattr(trade_memory_module.db, "get_backend_name", lambda: "sqlite")
    return trade_memory_module.TradeMemory()


def test_find_similar_returns_caution_for_zero_feature_vector(monkeypatch):
    memory = _memory(monkeypatch)

    result = memory.find_similar(
        {
            "volatility": 0.0,
            "volume_ratio": 0.0,
            "rsi": 0.0,
        }
    )

    assert result.recommendation == "caution"
    assert result.reason == "No feature data available"


def _record(memory, number, features, pnl):
    memory.record_trade(
        trade_id=f"t{number}", coin="BTC", side="long", strategy_type="momentum", entry_price=100.0, exit_price=101.0,
        pnl=pnl, return_pct=pnl / 100, opened_at="2026-04-21T10:00:00+00:00", closed_at="2026-04-21T11:00:00+00:00",
        features=features,
    )


NOW = {"rsi": 55.0, "funding_rate": 0.0001, "trend_strength": 0.6, "volatility": 0.02}
OPPOSITE = {"rsi": 54.0, "funding_rate": -0.0009, "trend_strength": -0.8, "volatility": 0.09}


def test_past_trades_that_cannot_be_compared_say_nothing(monkeypatch):
    memory = _memory(monkeypatch)
    _record(memory, 1, {"trend_strength": 1.0}, -5.0)
    result = memory.find_similar(NOW, coin="BTC", side="long")
    assert (result.recommendation, result.total_found) == ("proceed", 0)


def test_similar_means_similar_in_every_feature(monkeypatch):
    """RSI runs to 100 and drowned the rest: trades with the same RSI counted as alike whatever the market did."""
    memory = _memory(monkeypatch)
    for i in range(12):
        _record(memory, i, {**OPPOSITE, "rsi": 44 + 2 * i}, -10.0)
        _record(memory, 12 + i, {**NOW, "rsi": 44 + 2 * i}, 10.0)
    result = memory.find_similar(NOW, coin="BTC", side="long", top_k=20)
    assert result.recommendation == "proceed" and result.win_rate == 1.0 and result.total_found == 12
    assert memory.find_similar(OPPOSITE, coin="BTC", side="long", top_k=20).recommendation == "avoid"


def test_few_wins_are_fine_when_they_pay_for_the_losses(monkeypatch):
    memory = _memory(monkeypatch)
    for i in range(12):
        _record(memory, i, NOW, 50.0 if i % 4 == 0 else -10.0)
    assert memory.find_similar(NOW, coin="BTC", side="long", top_k=20).recommendation == "proceed"
    for i in range(12, 16):
        _record(memory, i, NOW, -60.0)
    assert memory.find_similar(NOW, coin="BTC", side="long", top_k=20).recommendation == "avoid"
