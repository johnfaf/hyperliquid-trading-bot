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
