"""Data readiness gate tests."""
from __future__ import annotations

import pytest

import config
from src.core import clock_provider
from src.data.hourly_inputs import HOUR_MS
from src.signals.data_readiness import assess_signal_readiness, is_signal_data_ready


def _hours(count, *, newest_age_h=0, price=100.0):
    """Hourly candles as the exchange sends them, the newest one started ``newest_age_h`` full hours ago."""
    newest = clock_provider.unix_ms() // HOUR_MS - newest_age_h
    return [
        {"t": (newest - back) * HOUR_MS, "o": str(price), "h": str(price * 1.01), "l": str(price * 0.99),
         "c": str(price * (1 + 0.001 * (back % 3))), "v": "1000"}
        for back in range(count - 1, -1, -1)
    ]


class _FakeSide:
    def __init__(self, v): self.value = v


def _signal(*, coin="BTC", features=None, source_health=None):
    s = type("Sig", (), {})()
    s.coin = coin
    s.side = _FakeSide("long")
    ctx = {}
    if features is not None:
        ctx["features"] = features
    if source_health is not None:
        ctx["source_health"] = source_health
    s.context = ctx
    return s


@pytest.fixture(autouse=True)
def _enable_and_stub(monkeypatch):
    monkeypatch.setattr(config, "DATA_READINESS_GATE_ENABLED", True, raising=False)
    monkeypatch.setattr(
        config, "DATA_READINESS_REQUIRED_COMPONENTS",
        "candles,funding,spread,feature_vector",
        raising=False,
    )
    # Stub external data sources to controlled defaults; each test
    # overrides what it cares about.
    # Six hours: recent enough to trade on, too few to compute features from.
    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: _hours(6))
    monkeypatch.setattr(
        "src.data.hyperliquid_client.get_asset_contexts",
        lambda: {"BTC": {"funding": 0.0001, "open_interest": 1000.0}},
    )
    monkeypatch.setattr(
        "src.data.hyperliquid_client.get_all_mids",
        lambda: {"BTC": 67000.0},
    )


def test_full_readiness_passes():
    features = {
        "rsi": 55.0, "volatility": 0.02, "volume_ratio": 1.1,
        "trend_strength": 0.5, "funding_rate": 0.0001,
    }
    sig = _signal(features=features)
    ok, reason = is_signal_data_ready(sig)
    assert ok, reason
    assert reason == "ok"


def test_disabled_gate_passes_any_signal(monkeypatch):
    monkeypatch.setattr(config, "DATA_READINESS_GATE_ENABLED", False, raising=False)
    sig = _signal()
    ok, reason = is_signal_data_ready(sig)
    assert ok and reason == "gate_disabled"


def test_missing_candles_blocks(monkeypatch):
    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: [])
    features = {"rsi": 55.0, "volatility": 0.02, "volume_ratio": 1.1}
    sig = _signal(features=features)
    ok, reason = is_signal_data_ready(sig)
    assert not ok
    assert "candles" in reason


def test_missing_feature_vector_blocks():
    sig = _signal(features=None)  # no features dict
    ok, reason = is_signal_data_ready(sig)
    assert not ok
    assert "feature_vector" in reason


def test_sparse_feature_vector_blocks():
    sig = _signal(features={"rsi": 55.0})  # only 1 feature, MIN_OVERLAP=3
    ok, reason = is_signal_data_ready(sig)
    assert not ok
    assert "feature_vector" in reason


def test_payload_shape():
    features = {"rsi": 55.0, "volatility": 0.02, "volume_ratio": 1.1}
    sig = _signal(features=features)
    payload = assess_signal_readiness(sig)
    assert payload["ready"] in (True, False)
    assert "details" in payload
    assert "required" in payload
    for component in payload["required"]:
        assert component in payload["details"]


def test_missing_features_are_computed_from_the_exchange_candles(monkeypatch):
    """Options, copy, arena and whale signals carry no features; every one of them was turned down."""
    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: _hours(100))
    sig = _signal(features=None)
    ok, reason = is_signal_data_ready(sig)
    assert ok, reason
    features = sig.context["features"]
    assert {"rsi", "volatility", "trend_strength", "volume_ratio", "overall_score"} <= set(features)
    assert features["funding_rate"] == pytest.approx(0.0008)  # eight hours, like every threshold


def test_what_a_route_attached_itself_is_kept(monkeypatch):
    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: _hours(100))
    sig = _signal(features={"rsi": 12.0, "whale_score": 0.9})
    ok, reason = is_signal_data_ready(sig)
    assert ok, reason
    assert sig.context["features"]["rsi"] == 12.0
    assert sig.context["features"]["whale_score"] == 0.9
    assert "volatility" in sig.context["features"]


@pytest.mark.parametrize("spelling", ["kPEPE", "KPEPE"])
def test_mixed_case_coin_is_found_under_the_exchange_spelling(monkeypatch, spelling):
    asked = []

    def candles(coin, hours=100):
        asked.append(coin)
        return _hours(100, price=0.004)

    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", candles)
    monkeypatch.setattr("src.data.hyperliquid_client.get_asset_contexts",
                        lambda: {"kPEPE": {"funding": 0.00001, "open_interest": 5.0}})
    monkeypatch.setattr("src.data.hyperliquid_client.get_all_mids", lambda: {"kPEPE": 0.004})
    ok, reason = is_signal_data_ready(_signal(coin=spelling))
    assert ok, reason
    assert set(asked) == {"kPEPE"}


def test_old_candles_do_not_count(monkeypatch):
    """The check always promised this; until now four candles from last month were enough."""
    features = {"rsi": 55.0, "volatility": 0.02, "volume_ratio": 1.1}
    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: _hours(6, newest_age_h=5))
    payload = assess_signal_readiness(_signal(features=features))
    assert payload["details"]["candles"] == "missing:stale_candles"

    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", lambda coin, hours=100: _hours(6))
    ok, reason = is_signal_data_ready(_signal(features=features))
    assert ok, reason


def test_exchange_error_blocks_and_says_so(monkeypatch):
    def broken(coin, hours=100):
        raise ConnectionError("no answer")

    monkeypatch.setattr("src.data.hourly_inputs.exchange_candles", broken)
    features = {"rsi": 55.0, "volatility": 0.02, "volume_ratio": 1.1}
    payload = assess_signal_readiness(_signal(features=features))
    assert not payload["ready"]
    assert payload["details"]["candles"] == "missing:exchange_error:ConnectionError"


def test_no_postgres_pool_without_an_address(monkeypatch):
    """A pool without an address never connects, but every caller waited three seconds for it."""
    from src.data.db import postgres

    monkeypatch.undo()
    monkeypatch.setattr(config, "DB_BACKEND", "sqlite", raising=False)
    monkeypatch.setattr(config, "POSTGRES_DSN", "", raising=False)
    monkeypatch.setattr(postgres, "_pool", None)
    with pytest.raises(RuntimeError, match="POSTGRES_DSN"):
        postgres._get_pool()
    assert postgres._pool is None
