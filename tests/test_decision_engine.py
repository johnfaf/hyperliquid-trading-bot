import pytest

from src.signals.decision_engine import DecisionEngine


def test_decision_engine_skips_strategy_without_asset():
    engine = DecisionEngine({"min_decision_score": 0.0})

    result = engine.decide(
        [
            {
                "id": 1,
                "name": "generic trend",
                "strategy_type": "trend_following",
                "current_score": 0.9,
                "parameters": {},
                "metrics": {},
            }
        ],
        regime_data={"overall_regime": "trending_up", "overall_confidence": 0.9},
        open_positions=[],
    )

    assert result == []
    assert engine.stats["total_missing_asset"] == 1


def test_decision_engine_prescreens_more_than_execution_cap():
    engine = DecisionEngine(
        {
            "min_decision_score": 0.0,
            "max_trades_per_cycle": 1,
            "max_prescreen_candidates": 3,
            "max_positions": 8,
        }
    )
    strategies = [
        {
            "id": idx,
            "name": f"strategy-{idx}",
            "strategy_type": "momentum_long",
            "current_score": 0.8 - idx * 0.01,
            "parameters": {"coins": [coin]},
        }
        for idx, coin in enumerate(["BTC", "ETH", "SOL", "ARB"])
    ]

    result = engine.decide(strategies, regime_data={}, open_positions=[])

    assert len(result) == 3
    assert [item["_decision_coin"] for item in result] == ["BTC", "ETH", "SOL"]


def test_the_coins_own_trend_comes_before_the_side_stored_when_a_strategy_was_found():
    engine = DecisionEngine({"min_decision_score": 0.0})

    result = engine.decide(
        [
            {
                "id": 1,
                "name": "stale long trend",
                "strategy_type": "trend_following",
                "current_score": 0.9,
                "parameters": {"coins": ["BTC"], "direction": "long"},
                "metrics": {},
            }
        ],
        regime_data={"overall_regime": "trending_up", "overall_confidence": 0.85,
                     "per_coin": {"BTC": {"regime": "trending_down", "confidence": 0.85}}},
        open_positions=[],
    )

    assert len(result) == 1
    assert result[0]["_decision_side"] == "short"


def test_decision_engine_accepts_singular_coin_parameter():
    engine = DecisionEngine({"min_decision_score": 0.0})

    result = engine.decide(
        [
            {
                "id": 1,
                "name": "singular coin momentum",
                "strategy_type": "momentum_long",
                "current_score": 0.9,
                "parameters": {"coin": "BTC"},
                "metrics": {},
            }
        ],
        regime_data={"overall_regime": "trending_up", "overall_confidence": 0.9},
        open_positions=[],
    )

    assert len(result) == 1
    assert result[0]["_decision_coin"] == "BTC"


def test_decision_engine_does_not_default_unclear_direction_to_long():
    engine = DecisionEngine({"min_decision_score": 0.0})

    result = engine.decide(
        [
            {
                "id": 1,
                "name": "ambiguous trend",
                "strategy_type": "trend_following",
                "current_score": 0.9,
                "parameters": {"coin": "BTC"},
                "metrics": {},
            }
        ],
        regime_data={"overall_regime": "ranging", "overall_confidence": 0.9},
        open_positions=[],
    )

    assert result == []
    assert engine.stats["total_missing_direction"] == 1


def _options_signal(side):
    """As the trading cycle injects it: the side stands beside the parameters, not inside them."""
    return {"id": None, "name": f"options_flow_BTC_{side}", "strategy_type": "options_momentum", "source": "options_flow",
            "current_score": 0.6, "confidence": 0.6, "side": side, "direction": side,
            "parameters": {"coins": ["BTC"]}, "metrics": {}, "metadata": {}}


@pytest.mark.parametrize("regime", [
    {"overall_regime": "ranging", "overall_confidence": 0.8},
    {"overall_regime": "trending_up", "overall_confidence": 0.9},
    {"overall_regime": "trending_down", "overall_confidence": 0.9},
])
@pytest.mark.parametrize("side", ["long", "short"])
def test_signal_with_its_own_side_keeps_it(regime, side):
    """In a calm market these were all "no direction"; in a trend they were ranked the trend's way."""
    chosen = DecisionEngine().decide([_options_signal(side)], regime_data=regime, open_positions=[])
    assert [(s["_decision_coin"], s["_decision_side"]) for s in chosen] == [("BTC", side)]


def test_missing_direction_is_named_as_the_reason(monkeypatch):
    from src.data import decision_coverage

    told = {}
    monkeypatch.setattr(decision_coverage, "expect", lambda _route, items: [f"ref{i}" for i, _ in enumerate(items)])
    monkeypatch.setattr(decision_coverage, "resolve", lambda ref, state, reason=None, **_: told.update({ref: (state, reason)}))
    undirected = {"id": 5, "name": "swing", "strategy_type": "swing_trading", "current_score": 0.8,
                  "parameters": {"coins": ["ETH"]}, "metrics": {}}
    weak = {**_options_signal("long"), "current_score": 0.0, "confidence": 0.0}
    engine = DecisionEngine({"min_decision_score": 0.9})
    assert engine.decide([undirected, weak], regime_data={"overall_regime": "ranging", "overall_confidence": 0.8},
                         open_positions=[]) == []
    assert told == {"ref0": ("blocked", "missing_direction"), "ref1": ("blocked", "below_ranking_threshold")}
