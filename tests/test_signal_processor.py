import pytest

from src.signals.signal_processor import SignalProcessor


def _strategy(name: str, strategy_type: str, score: float, coins):
    return {
        "name": name,
        "strategy_type": strategy_type,
        "current_score": score,
        "trade_count": 25,
        "parameters": {"coins": coins},
    }


def test_resolve_conflicts_does_not_duplicate_multi_coin_strategy():
    processor = SignalProcessor({"dedup_enabled": False, "max_signals_out": 50})
    strategies = [
        _strategy("s1", "trend_following", 0.88, ["BTC", "ETH"]),
        _strategy("s2", "swing_trading", 0.74, ["SOL"]),
    ]

    resolved = processor._resolve_conflicts(
        strategies,
        regime_data={"overall_regime": "RANGING"},
    )

    assert len(resolved) == 2
    assert resolved[0]["name"] == "s1"
    assert resolved[1]["name"] == "s2"


def test_process_never_expands_strategy_count():
    processor = SignalProcessor({"max_signals_out": 100})
    strategies = [
        _strategy("s1", "trend_following", 0.88, ["BTC", "ETH"]),
        _strategy("s2", "swing_trading", 0.79, ["SOL", "XRP"]),
        _strategy("s3", "breakout", 0.81, ["DOGE", "AVAX"]),
        _strategy("s4", "momentum_short", 0.76, ["LINK", "ARB"]),
        _strategy("s5", "contrarian", 0.73, ["WIF", "SEI"]),
    ]

    out = processor.process(
        strategies,
        regime_data={"overall_regime": "RANGING"},
    )

    assert len(out) <= len(strategies)


def market(coin="BTC", phase="trending_down", sure=0.82, whole="trending_up"):
    """One coin's own phase, in a market that as a whole does the opposite."""
    return {"overall_regime": whole, "overall_confidence": 0.9, "per_coin": {coin: {"regime": phase, "confidence": sure}}}


@pytest.mark.parametrize("dedup", [True, False])
def test_a_conflict_is_settled_by_the_trend_of_the_coin_itself(dedup):
    processor = SignalProcessor({"dedup_enabled": dedup})
    strategies = [_strategy("trend", "trend_following", 0.70, ["BTC"]), _strategy("long", "momentum_long", 0.88, ["BTC"])]
    kept = processor.process(strategies, regime_data=market())
    assert [s["name"] for s in kept] == ["trend"]


def test_a_conflict_without_a_trend_goes_to_the_better_score():
    strategies = [_strategy("short", "momentum_short", 0.70, ["BTC"]), _strategy("long", "momentum_long", 0.88, ["BTC"])]
    kept = SignalProcessor().process(strategies, regime_data=market(phase="ranging"))
    assert [s["name"] for s in kept] == ["long"]
    assert SignalProcessor({"conflict_resolution": "block_both"}).process(strategies, regime_data=market()) == []


def test_the_phase_of_a_coin_outside_the_market_view_is_asked_for():
    asked = []
    def detect(coin):
        asked.append(coin)
        return {"regime": "trending_down", "confidence": 0.9}

    strategies = [_strategy("trend", "trend_following", 0.70, ["PENDLE"]), _strategy("long", "momentum_long", 0.88, ["PENDLE"])]
    kept = SignalProcessor({"coin_phase": detect}).process(strategies, regime_data=market())
    assert [s["name"] for s in kept] == ["trend"] and set(asked) == {"PENDLE"}


def test_mean_reversion_has_a_lower_bar_only_on_a_coin_without_a_trend():
    weak = [_strategy("fade", "mean_reversion", 0.20, ["BTC"])]
    assert SignalProcessor().process(weak, regime_data=market(phase="ranging")) == weak
    assert SignalProcessor().process(weak, regime_data=market(phase="trending_up", whole="ranging")) == []


def test_a_wallet_found_on_two_days_is_one_opinion():
    def found(name, wallet, score):
        strategy = _strategy(name, "momentum_long", score, ["BTC"])
        strategy["parameters"]["source_wallet"] = wallet
        return strategy

    (alone,) = SignalProcessor().process([found("mon", "0xa", 0.8), found("tue", "0xa", 0.7)])
    assert (alone["name"], alone["_dedup_count"], alone["current_score"]) == ("mon", 1, 0.8)
    (agreed,) = SignalProcessor().process([found("mon", "0xa", 0.8), found("tue", "0xb", 0.7)])
    assert (agreed["_dedup_count"], agreed["current_score"]) == (2, pytest.approx(0.84))
