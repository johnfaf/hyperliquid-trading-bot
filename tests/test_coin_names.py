"""Coins must be asked for under the exchange's own spelling."""
from __future__ import annotations

import pytest

from src.core.coin_names import PER_THOUSAND, exchange_coin, exchange_coins, strategy_coins


@pytest.mark.parametrize("given, wanted", [
    ("btc", "BTC"), (" ETH ", "ETH"), ("kPEPE", "kPEPE"), ("KPEPE", "kPEPE"), ("kpepe", "kPEPE"),
    ("KAITO", "KAITO"), ("kaito", "KAITO"), ("KAS", "KAS"), ("kNEWONE", "kNEWONE"),
    ("xyz:TSLA", "xyz:TSLA"), ("XYZ:tsla", "xyz:TSLA"), ("", ""), (None, ""), ("K", "K"), ("k", "K"),
])
def test_spelling(given, wanted):
    assert exchange_coin(given) == wanted
    assert exchange_coin(exchange_coin(given)) == wanted


def test_lists_and_single_names():
    assert exchange_coins(["btc", None, "", "KPEPE"]) == ["BTC", "kPEPE"]
    assert exchange_coins("sol") == ["SOL"]
    assert exchange_coins(None) == exchange_coins(5) == []
    assert all(exchange_coin(name.upper()) == name for name in PER_THOUSAND)


def test_strategy_coins_reads_all_three_keys():
    assert strategy_coins({"coins": ["kpepe"]}) == ["kPEPE"]
    assert strategy_coins({"coins": [], "coins_traded": ["eth"]}) == ["ETH"]
    assert strategy_coins({"coin": "sol"}) == ["SOL"]
    assert strategy_coins({}) == []


def test_a_mixed_case_coin_reaches_the_paper_trader():
    """Decision engine and paper trader looked for KPEPE among prices that are listed under kPEPE."""
    from src.data import database as db
    from src.signals.decision_engine import DecisionEngine
    from src.trading.paper_trader import PaperTrader

    db.init_db()
    db.init_paper_account(10_000.0)
    strategy = {"id": 1, "name": "pepe", "strategy_type": "momentum_long", "current_score": 0.9, "confidence": 0.9,
                "parameters": {"coins": ["kPEPE"], "direction": "long"}, "metrics": {}, "trade_count": 20}
    chosen = DecisionEngine().decide([strategy], regime_data={}, open_positions=[])
    assert [s["_decision_coin"] for s in chosen] == ["kPEPE"]
    signal = PaperTrader()._generate_signal(chosen[0], {"kPEPE": 0.0045, "BTC": 90000.0})
    assert signal and signal["coin"] == "kPEPE" and signal["price"] == 0.0045


def test_the_cycles_ask_for_the_exchange_spelling(monkeypatch):
    import config
    from src.core.cycles import reporting_cycle, trading_cycle
    from src.exchanges.hyperliquid_adapter import HyperliquidAdapter

    monkeypatch.setattr(config, "XGBOOST_REGIME_WARMUP_COINS", "btc, KPEPE,,btc", raising=False)
    assert reporting_cycle._warmup_regime_coins() == ["BTC", "kPEPE"]
    monkeypatch.setattr(config, "XGBOOST_REGIME_WARMUP_COINS", "", raising=False)
    monkeypatch.setattr(config, "ARENA_COIN_UNIVERSE", ["kpepe", "BTC"], raising=False)
    assert reporting_cycle._warmup_regime_coins() == ["kPEPE", "BTC"]
    monkeypatch.setattr(trading_cycle, "_ARENA_COIN_UNIVERSE", ["BTC", "BTC", "kPEPE"])
    monkeypatch.setattr(trading_cycle, "_ARENA_MAX_COINS", 5)
    assert trading_cycle._get_arena_coin_universe() == ["BTC", "kPEPE"]
    assert HyperliquidAdapter().normalize_coin_symbol(" kPEPE") == "kPEPE"
