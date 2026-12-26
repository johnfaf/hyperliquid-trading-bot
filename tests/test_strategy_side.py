"""Which coin a found strategy trades, and on which side."""
import pytest

from src.analysis.regime_detector import own_trend
from src.analysis.strategy_identifier import StrategyIdentifier, main_side
from src.core.coin_names import strategy_coins
from src.signals.strategy_side import KEEPS_ITS_SIDE, ONE_WAY, strategy_parameters, strategy_side


def position(coin, side="long", size=1.0, entry=100.0, profit=5.0):
    return {"coin": coin, "side": side, "size": size, "entry_price": entry, "unrealized_pnl": profit, "leverage": 5}


@pytest.fixture
def finder(monkeypatch):
    monkeypatch.setattr(StrategyIdentifier, "_refresh_market_context", lambda self: None)
    found = StrategyIdentifier()
    found.market_context = {coin: {"mark_price": 102.0, "oracle_price": 102.0} for coin in ("BTC", "ETH", "SOL", "XRP")}
    return found


# ── What the finder stores ───────────────────────────────────────

def test_the_side_with_most_of_the_money_counts_and_its_biggest_position_comes_first():
    held = [position("AAVE", size=1), position("SOL", size=5), position("BTC", size=3), position("ETH", "short", size=8)]
    assert main_side(held) == {"direction": "long", "coins": ["SOL", "BTC", "AAVE"]}
    assert main_side(held + [position("ETH", "short", size=8)]) == {"direction": "short", "coins": ["ETH"]}


def profile(held, bias="neutral", frequency="swing_trader", concentration="diversified", leverage=5.0):
    return {"address": "0x" + "a" * 40, "positions": held,
            "position_analysis": {"bias": bias, "avg_leverage": leverage, "num_positions": len(held), "concentration": concentration,
                                  "coins": sorted({p["coin"] for p in held})},
            "trade_analysis": {"total_trades": 50, "win_rate": 0.6, "trading_frequency": frequency, "profit_factor": 1.8,
                               "coins_traded": ["DOGE"]}}


def test_every_kind_that_is_found_can_be_traded(finder, monkeypatch):
    """Five of nine kinds named no coin, so they were dropped in every cycle and still held places in the list."""
    monkeypatch.setattr("config.STRATEGY_PER_TRADER_CAP", 0)
    held = [position("BTC", size=3), position("ETH", size=5)]
    kinds = {}
    for look in (profile(held, "strongly_long", concentration="concentrated"), profile(held, frequency="scalper"),
                 profile([position("BTC", entry=90.0, size=3), position("ETH", entry=90.0, size=5)])):
        kinds |= {found["type"]: found["parameters"] for found in finder.identify_strategies(look)}
    assert set(kinds) == {"momentum_long", "swing_trading", "concentrated_bet", "trend_following", "breakout", "scalping",
                          "mean_reversion"}
    assert {kind: strategy_coins(parameters)[0] for kind, parameters in kinds.items() if kind != "scalping"} == dict.fromkeys(
        set(kinds) - {"scalping"}, "ETH")
    assert {parameters.get("direction") for kind, parameters in kinds.items() if kind != "scalping"} == {"long"}


def test_a_momentum_trader_is_not_followed_into_the_coin_he_holds_the_other_way_round(finder, monkeypatch):
    monkeypatch.setattr("config.STRATEGY_PER_TRADER_CAP", 0)
    held = [position("BTC", "short", size=9), position("SOL", size=20), position("XRP", size=30)]
    found = {s["type"]: s["parameters"] for s in finder.identify_strategies(profile(held, "strongly_long"))}
    assert found["momentum_long"]["coins"] == ["XRP", "SOL"]


def test_without_open_positions_only_the_scalper_is_known(finder, monkeypatch):
    monkeypatch.setattr("config.STRATEGY_PER_TRADER_CAP", 0)
    assert finder.identify_strategies(profile([])) == []
    (scalper,) = finder.identify_strategies(profile([], frequency="scalper"))
    assert scalper["parameters"]["coins"] == ["DOGE"]


# ── Which side a stored strategy trades ──────────────────────────

def strategy(kind, stored=None, **more):
    return {"strategy_type": kind, "parameters": {"coins": ["ETH", "BTC"], **({"direction": stored} if stored else {})}, **more}


@pytest.mark.parametrize("kind, stored, trend, side", [
    ("trend_following", "long", "short", "short"),   # follows the coin
    ("breakout", "long", "", "long"),                # no trend now: the side it was found with
    ("swing_trading", None, "", "neutral"), ("scalping", None, "long", "long"),
    ("mean_reversion", "short", "long", "short"),    # turned round it would be another idea
    ("mean_reversion", None, "long", "neutral"), ("concentrated_bet", "long", "short", "long"),
    ("momentum_long", "short", "short", "long"), ("contrarian", None, "long", "short"),
    ("funding_arb", "short", "long", "neutral"),     # earns on two opposite positions
])
def test_the_side_of_a_strategy(kind, stored, trend, side):
    asked = []
    assert strategy_side(strategy(kind, stored), lambda coin: asked.append(coin) or trend) == side
    assert set(asked) <= {"ETH"}  # the first coin is the one that is traded
    assert (kind not in ONE_WAY and kind not in KEEPS_ITS_SIDE) or not asked


def test_a_signal_that_names_its_side_keeps_it():
    assert strategy_side(strategy("trend_following", side="SELL"), lambda coin: "long") == "short"


def test_parameters_are_read_from_the_text_the_database_keeps():
    assert strategy_parameters({"parameters": '{"coins": ["BTC"]}'}) == {"coins": ["BTC"]}
    assert strategy_parameters({"parameters": "{broken"}) == strategy_parameters({"parameters": "[1]"}) == strategy_parameters({}) == {}


@pytest.mark.parametrize("phase, sure, side", [
    ("trending_up", 0.6, "long"), ("trending_down", 0.9, "short"), ("trending_up", 0.59, ""), ("ranging", 0.99, ""),
])
def test_only_a_sure_trend_of_the_coin_itself_has_a_side(phase, sure, side):
    market = {"overall_regime": "trending_down", "overall_confidence": 0.99, "per_coin": {"ETH": {"regime": phase, "confidence": sure}}}
    assert own_trend("eth", market) == side
    assert own_trend("SOL", market) == ""
