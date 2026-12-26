from unittest.mock import MagicMock


def test_crash_reconciliation_does_not_mutate_trending_up_guidance():
    from src.analysis.regime_detector import REGIME_STRATEGY_MAP, Regime
    from src.core.cycles.trading_cycle import _reconcile_regimes

    original_activate = list(REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["activate"])
    original_pause = list(REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["pause"])
    original_size = REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["size_modifier"]

    container = MagicMock()
    container.predictive_forecaster.predict_regime.return_value = {
        "regime": "crash",
        "confidence": 0.90,
    }
    regime_data = {
        "overall_regime": "trending_up",
        "overall_confidence": 0.95,
        "strategy_guidance": REGIME_STRATEGY_MAP[Regime.TRENDING_UP],
    }

    result = _reconcile_regimes(regime_data, container)

    assert result["regime_override"] == "forecaster_crash"
    assert result["overall_regime"] == "volatile"
    assert REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["activate"] == original_activate
    assert REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["pause"] == original_pause
    assert REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["size_modifier"] == original_size


def test_synthetic_forecaster_crash_cannot_override_detector():
    from src.analysis.regime_detector import REGIME_STRATEGY_MAP, Regime
    from src.core.cycles.trading_cycle import _reconcile_regimes

    container = MagicMock()
    container.predictive_forecaster.predict_regime.return_value = {
        "regime": "crash",
        "confidence": 0.90,
        "training_source": "synthetic",
        "synthetic_warm_start": True,
    }
    regime_data = {
        "overall_regime": "trending_up",
        "overall_confidence": 0.95,
        "strategy_guidance": REGIME_STRATEGY_MAP[Regime.TRENDING_UP],
    }

    result = _reconcile_regimes(regime_data, container)

    assert result["overall_regime"] == "trending_up"
    assert "regime_override" not in result
    assert result["forecaster_training_source"] == "synthetic"
    assert result["forecaster_synthetic_warm_start"] is True


def test_detector_returns_independent_strategy_guidance(monkeypatch):
    from src.analysis.regime_detector import (
        REGIME_STRATEGY_MAP,
        Regime,
        RegimeDetector,
        RegimeState,
    )

    detector = RegimeDetector()
    monkeypatch.setattr(
        detector,
        "detect_regime",
        lambda coin: RegimeState(
            regime=Regime.TRENDING_UP,
            confidence=0.95,
            adx=35.0,
            atr_pct=0.02,
            volume_ratio=1.2,
            trend_direction=1.0,
            momentum=0.03,
            timestamp="2026-04-22T00:00:00Z",
        ),
    )
    monkeypatch.setattr("src.analysis.regime_detector.time.sleep", lambda _: None)

    result = detector.get_market_regime(coins=["BTC"])
    result["strategy_guidance"]["activate"].clear()
    result["strategy_guidance"]["size_modifier"] = 0.0

    assert REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["activate"]
    # Equalised with TRENDING_DOWN at 0.9x (was 1.0x); the test only cares
    # that the source list wasn't mutated by a downstream consumer.
    assert REGIME_STRATEGY_MAP[Regime.TRENDING_UP]["size_modifier"] == 0.9
