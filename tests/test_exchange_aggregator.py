from src.core.data_source_registry import DataSourceRegistry
from src.data.exchange_aggregator import ExchangeAggregator


def test_the_source_counts_as_down_when_no_exchange_answers(monkeypatch):
    registry = DataSourceRegistry()
    registry.register_source("exchange_aggregator")
    for name in ("binance", "bybit", "kraken", "coinbase", "cryptocom"):
        monkeypatch.setattr(f"src.data.exchange_aggregator._{name}_ticker", lambda symbol: None)

    assert ExchangeAggregator(source_registry=registry).get_multi_exchange_data("BTC") is None
    status = registry.get("exchange_aggregator")
    assert status["state"] == "DOWN"
    assert status["metadata"]["coin"] == "BTC"
