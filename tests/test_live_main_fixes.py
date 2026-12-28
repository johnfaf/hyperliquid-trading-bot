import sys
import types

import pytest


def test_llm_filter_applies_timeout_to_client_and_requests(monkeypatch):
    from src.signals.llm_filter import LLMFilter

    class _FakeResponse:
        content = [types.SimpleNamespace(text='{"decision":"approve","confidence_adjustment":1.0,"reason":"ok"}')]

    class _FakeClient:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.option_calls = []
            self.create_calls = []
            self.messages = types.SimpleNamespace(create=self._create)

        def with_options(self, **kwargs):
            self.option_calls.append(kwargs)
            return self

        def _create(self, **kwargs):
            self.create_calls.append(kwargs)
            return _FakeResponse()

    class _FakeAnthropicModule:
        __version__ = "test"
        last_client = None

        class Anthropic:
            def __new__(cls, **kwargs):
                client = _FakeClient(**kwargs)
                _FakeAnthropicModule.last_client = client
                return client

    monkeypatch.setitem(sys.modules, "anthropic", _FakeAnthropicModule)

    llm_filter = LLMFilter(
        {
            "anthropic_api_key": "test-key",
            "llm_timeout": 7,
            "llm_max_tokens": 64,
        }
    )
    approved, confidence, reason = llm_filter.filter(
        {"coin": "BTC", "side": "long", "confidence": 0.7, "features": {}},
        {"open_positions": [], "all_signals": []},
    )

    client = _FakeAnthropicModule.last_client
    assert approved is True
    assert confidence == pytest.approx(0.7)
    assert "approved" in reason
    assert client.init_kwargs["timeout"] == 7
    assert client.init_kwargs["max_retries"] == 0
    assert client.option_calls[0] == {"timeout": 7, "max_retries": 0}
    assert client.create_calls[0]["model"]


def test_paper_trader_preserves_synthetic_source_on_generated_signal(monkeypatch):
    from src.trading.paper_trader import PaperTrader

    monkeypatch.setattr(
        "src.trading.paper_trader.db.get_paper_account",
        lambda: {"balance": 10_000.0},
    )
    trader = PaperTrader()
    signal = trader._generate_signal(
        {
            "id": None,
            "name": "options_BTC_long",
            "strategy_type": "event_driven",
            "source": "options_flow",
            "current_score": 0.72,
            "parameters": {"coins": ["BTC"], "direction": "long"},
        },
        {"BTC": 100_000.0},
        regime_data={"overall_regime": "neutral"},
    )

    assert signal["source"] == "options_flow"
    assert signal["source_key"] == "options_flow:event_driven"


def test_paper_trader_puts_the_coins_own_trend_before_the_stored_side(monkeypatch):
    from src.trading.paper_trader import PaperTrader

    monkeypatch.setattr(
        "src.trading.paper_trader.db.get_paper_account",
        lambda: {"balance": 10_000.0},
    )
    trader = PaperTrader()
    signal = trader._generate_signal(
        {
            "id": 44,
            "name": "stale long breakout",
            "strategy_type": "breakout",
            "source": "strategy",
            "current_score": 0.72,
            "parameters": {"coins": ["BTC"], "direction": "long"},
        },
        {"BTC": 100_000.0},
        regime_data={"overall_regime": "trending_up", "overall_confidence": 0.85,
                     "per_coin": {"BTC": {"regime": "trending_down", "confidence": 0.85}}},
    )

    assert signal["side"] == "short"
