"""A decent signal of every route must end as a paper trade with the settings the bot starts with.

Each gate has its own tests, and all of them passed while the bot turned down everything it saw.  The rule about the
moment of a trade is off here, because this market is a quiet one: tests/test_moments.py.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import pytest

import config
from src.backtest.replay.clock import ReplayClock
from src.core import api_manager, clock_provider
from src.core.cycles import trading_cycle as cycle
from src.data import database as db
from src.data import hyperliquid_client
from src.data.hourly_inputs import HOUR_MS
from src.signals.agent_scoring import AgentScorer
from src.signals.decision_engine import DecisionEngine
from src.signals.decision_firewall import DecisionFirewall
from src.signals.signal_processor import SignalProcessor
from src.trading import paper_watch
from src.trading.copy_trader import CopyTrader
from src.trading.paper_risk import PaperEntryBlocked
from src.trading.paper_trader import PaperTrader

NOW = 1_800_000_000_000 // HOUR_MS * HOUR_MS + 1_234_567
COINS = ("BTC", "ETH", "kPEPE")
CALM = {"overall_regime": "trending_up", "overall_confidence": 0.6, "strategy_guidance": {}}


class Exchange:
    """Answers like Hyperliquid's public address, with a market that rises a little every hour."""

    price = 105
    closes = [100 * 1.0005 ** (100 - back) * (1.001 if back % 3 else 0.998) for back in range(100, -1, -1)]

    def post(self, payload, **_kwargs):
        kind, price = payload["type"], self.price
        if kind == "candleSnapshot":
            last = NOW // HOUR_MS
            rows = []
            for back, close in zip(range(len(self.closes) - 1, -1, -1), self.closes):
                rows.append({"t": (last - back) * HOUR_MS, "T": (last - back + 1) * HOUR_MS - 1, "i": "1h",
                             "s": payload["req"]["coin"], "o": str(close * 0.999), "h": str(close * 1.004),
                             "l": str(close * 0.996), "c": str(close), "v": "500000", "n": 900})
            asked = payload["req"]
            return [row for row in rows if asked["startTime"] <= row["t"] <= asked.get("endTime", NOW)]
        if kind == "metaAndAssetCtxs":
            return [{"universe": [{"name": coin, "maxLeverage": 20, "szDecimals": 2} for coin in COINS]},
                    [{"funding": "0.0000125", "openInterest": "1000000", "markPx": str(price), "midPx": str(price),
                      "oraclePx": str(price), "prevDayPx": "104", "dayNtlVlm": "900000000"} for _ in COINS]]
        if kind == "allMids":
            return {coin: str(price) for coin in COINS}
        if kind == "l2Book":
            return {"coin": payload["coin"], "time": NOW, "levels": [
                [{"px": str(price - 0.01 * i), "sz": "5000", "n": 9} for i in range(1, 11)],
                [{"px": str(price + 0.01 * i), "sz": "5000", "n": 9} for i in range(1, 11)]]}
        return None


@pytest.fixture
def bot(monkeypatch):
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr(api_manager, "_manager", Exchange())
    monkeypatch.setattr(hyperliquid_client, "_post", lambda payload, *a, **k: Exchange().post(payload))
    monkeypatch.setattr(cycle, "is_live_trading_active", lambda _container: False)
    before = clock_provider.install(ReplayClock(start_ts_ms=NOW, label="signal-path"))
    scorer = AgentScorer()
    firewall = DecisionFirewall({})
    parts = {"firewall": firewall, "agent_scorer": scorer}
    yield SimpleNamespace(
        **parts, live_trader=None, kelly_sizer=None, exchange_agg=None,
        paper_trader=PaperTrader(**parts), copy_trader=CopyTrader(**parts),
        options_scanner=SimpleNamespace(top_convictions=[{
            "ticker": "ETH", "direction": "BULLISH", "net_flow": 40_000_000.0, "total_prints": 9,
            "conviction_pct": 85.0}]),
    )
    clock_provider.restore(before)


def as_on_the_server(bot, monkeypatch, exchange=Exchange):
    """Turns on what deploy/dashboard/hyperliquid-dashboard.compose.yml does.  Both are off by default."""
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", True)
    monkeypatch.setattr(config, "PAPER_WATCH_ENABLED", True)
    monkeypatch.setattr(paper_watch, "WATCH", paper_watch.PaperWatch())
    monkeypatch.setattr(paper_watch, "public", exchange().post)
    with ThreadPoolExecutor(2) as pool:
        paper_watch.WATCH.tick(bot.paper_trader, pool)


def strategy(bot):
    bot.paper_trader.execute_strategy_signals([{
        "id": None, "name": "a breakout", "strategy_type": "breakout", "current_score": 0.7, "side": "long",
        "parameters": {"coins": ["BTC"], "avg_leverage": 2},
    }], regime_data=dict(CALM))


def copied_wallet(bot):
    bot.copy_trader.execute_copy_signals([{
        "type": "copy_open", "coin": "kPEPE", "side": "long", "price": 105.0, "leverage": 3, "confidence": 0.7,
        "source_trader": "0x" + "5e" * 20,
    }], regime_data=dict(CALM))


def options(bot):
    cycle._execute_options_flow_trades(bot, dict(CALM))


def verdicts():
    with db.get_connection() as conn:
        return [(row["source"], row["final_status"], row["rejection_reason"]) for row in conn.execute(
            "SELECT source, final_status, rejection_reason FROM decision_snapshots ORDER BY rowid")]


@pytest.mark.parametrize("guards", [lambda *_: None, as_on_the_server], ids=["default", "server"])
@pytest.mark.parametrize("route, coin", [(strategy, "BTC"), (copied_wallet, "kPEPE"), (options, "ETH")])
def test_a_decent_signal_becomes_a_paper_trade(bot, route, coin, guards, monkeypatch):
    guards(bot, monkeypatch)
    route(bot)
    trades = db.get_open_paper_trades()
    assert [t["coin"] for t in trades] == [coin], verdicts()
    trade = trades[0]
    assert trade["side"] == "long" and trade["stop_loss"] < trade["entry_price"] < trade["take_profit"]
    planned = (trade["entry_price"] - trade["stop_loss"]) * trade["size"]
    assert 0 < planned <= 10_000 * config.PAPER_MAX_PLANNED_STOP_LOSS_PCT * 1.001
    meta = trade["metadata"] if isinstance(trade["metadata"], dict) else json.loads(trade["metadata"])
    assert meta["source_key"]


def ideas(*coins):
    return [{"id": None, "name": coin, "strategy_type": "breakout", "current_score": 0.7, "side": "long",
             "parameters": {"coins": [coin], "avg_leverage": 2}} for coin in coins]


def test_an_account_that_starts_anew_does_not_answer_for_the_old_one(bot, monkeypatch):
    """After --reset-paper to less money, the loss limits took the difference for a loss and refused every idea."""
    as_on_the_server(bot, monkeypatch)
    db.reset_paper_trades(2_000.0)
    as_on_the_server(bot, monkeypatch)
    strategy(bot)
    assert [t["coin"] for t in db.get_open_paper_trades()] == ["BTC"], verdicts()


def test_an_older_trade_without_a_price_holds_the_next_one_back(bot, monkeypatch):
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", True)
    bot.paper_trader.check_open_positions(mids={})      # Writes down what the account is worth.
    bot.paper_trader.execute_strategy_signals(ideas("BTC"), regime_data=dict(CALM))
    with db.get_connection() as conn:
        conn.execute("UPDATE paper_trades SET opened_at = '2027-01-01T00:00:00+00:00'")
    looks = [None, {"observed_at": clock_provider.iso_now(), "mids": {}}, {"observed_at": clock_provider.iso_now(), "mids": {"BTC": 105}}]
    for look, coins in zip(looks, (["BTC"], ["BTC"], ["BTC", "ETH"])):
        db.set_bot_state("paper_mark_prices", look)
        bot.paper_trader.execute_strategy_signals(ideas("ETH"), regime_data=dict(CALM))
        assert [t["coin"] for t in db.get_open_paper_trades()] == coins, verdicts()
    refused = [why.split(":")[0] for _, _, why in verdicts() if why]        # Other tests left some here before.
    assert refused[-2:] == ["portfolio_marks_unavailable", "position_risk_unmeasured"]


def test_a_round_can_open_more_than_one_trade(bot, monkeypatch):
    """With the server's guards all ideas but the first were refused: the trade that had opened a moment before had not
    been looked at again, though its own entry is the newest price there is."""
    as_on_the_server(bot, monkeypatch)
    bot.paper_trader.execute_strategy_signals(ideas("BTC", "ETH"), regime_data=dict(CALM))
    copied_wallet(bot)
    assert [t["coin"] for t in db.get_open_paper_trades()] == ["BTC", "ETH", "kPEPE"], verdicts()


def test_a_trade_that_opens_while_the_prices_are_fetched_holds_no_other_back(bot, monkeypatch):
    """That look cannot know it.  The bot took its account for half measured, and refused every idea until the next look."""
    as_on_the_server(bot, monkeypatch)
    bot.paper_trader.execute_strategy_signals(ideas("BTC"), regime_data=dict(CALM))
    answer = Exchange().post

    def slow(payload):
        monkeypatch.setattr(paper_watch, "public", answer)
        bot.paper_trader.execute_strategy_signals(ideas("ETH"), regime_data=dict(CALM))
        clock_provider.install(ReplayClock(start_ts_ms=NOW + 1_000, label="a second later"))
        return answer(payload)

    monkeypatch.setattr(paper_watch, "public", slow)
    with ThreadPoolExecutor(2) as pool:
        paper_watch.WATCH.tick(bot.paper_trader, pool)
    copied_wallet(bot)
    assert [t["coin"] for t in db.get_open_paper_trades()] == ["BTC", "ETH", "kPEPE"], verdicts()


def test_an_idea_without_a_strategy_leaves_a_copied_trade_alone(bot):
    """Neither has a strategy number.  The bot took the copy for the idea's own older trade, and wanted to replace it."""
    copied_wallet(bot)
    copied = db.get_open_paper_trades()
    bot.paper_trader.execute_strategy_signals([{
        "id": None, "name": "without_a_number", "strategy_type": "breakout",
        "current_score": 0.7, "side": "long", "parameters": {"coins": ["BTC"], "avg_leverage": 2},
    }], regime_data=dict(CALM))
    trades = db.get_open_paper_trades()
    assert [t["coin"] for t in trades] == ["kPEPE", "BTC"], verdicts()
    assert trades[0]["id"] == copied[0]["id"]


def test_the_last_place_goes_to_the_next_idea_when_the_best_is_refused(bot, monkeypatch):
    """All good ideas go on while one place is free, and the rules still let only one of them have it."""
    monkeypatch.setattr(bot.firewall, "max_positions", 1)
    ideas = [{"id": None, "name": coin, "strategy_type": "breakout", "current_score": score, "side": "long",
              "parameters": {"coins": [coin], "avg_leverage": 2}} for coin, score in (("BTC", 0.9), ("ETH", 0.8), ("kPEPE", 0.7))]
    chosen = DecisionEngine({"max_positions": 1}).decide(ideas, regime_data=dict(CALM), open_positions=[])
    assert len(chosen) == 3
    real = bot.firewall.validate
    monkeypatch.setattr(bot.firewall, "validate", lambda signal, **kw: (
        (False, "not this one") if signal.coin == "BTC" else real(signal, **kw)))
    bot.paper_trader.execute_strategy_signals(chosen, regime_data=dict(CALM))
    assert [t["coin"] for t in db.get_open_paper_trades()] == ["ETH"], verdicts()


@pytest.mark.parametrize("own, whole, side", [
    ("trending_up", "trending_down", "long"), ("trending_down", "trending_up", "short"),
])
def test_a_coin_that_goes_its_own_way_is_traded_against_the_market(bot, own, whole, side):
    """The market as a whole forbade one side for every coin, in 83% of all hours (docs/entry-rules.md)."""
    market = {"overall_regime": whole, "overall_confidence": 0.9, "strategy_guidance": {}, "per_coin": {
        "BTC": {"regime": whole, "confidence": 0.9}, "ETH": {"regime": own, "confidence": 0.8}}}
    found = {"id": None, "name": "found on a trader", "strategy_type": "trend_following", "current_score": 0.7, "total_pnl": 900.0,
             "trade_count": 40, "win_rate": 0.6, "parameters": json.dumps({"coins": ["ETH"], "avg_leverage": 2, "direction": "long"})}
    chosen = DecisionEngine().decide(SignalProcessor().process([found], market), regime_data=market, open_positions=[])
    bot.paper_trader.execute_strategy_signals(chosen, regime_data=market)
    assert [(t["coin"], t["side"]) for t in db.get_open_paper_trades()] == [("ETH", side)], verdicts()


def test_a_refused_copy_keeps_what_the_bot_saw(bot, monkeypatch):
    """The minute scan has no market read of its own.  The decision page showed an empty one, although the rules had looked."""
    monkeypatch.setattr(bot.firewall, "_detect_phase", lambda _coin: {"regime": "trending_up", "confidence": 0.9})
    bot.copy_trader.execute_copy_signals([{
        "type": "copy_open", "coin": "kPEPE", "side": "short", "price": 105.0, "leverage": 3, "confidence": 0.7,
        "source_trader": "0x" + "5e" * 20,
    }])
    assert verdicts()[-1][1:] == ("firewall_prescreen_rejected", "Current market read blocks short: kPEPE is trending_up (90% sure)")
    with db.get_connection() as conn:
        row = conn.execute("SELECT metadata FROM decision_snapshots ORDER BY rowid DESC LIMIT 1").fetchone()
    seen = json.loads(row["metadata"])["market_side_alignment"]
    assert (seen["regime"], seen["confidence"]) == ("trending_up", 0.9)


def test_a_ranked_coin_without_a_price_is_not_swapped_for_another(bot):
    """The side was chosen for the first coin.  The next one in the list may move the other way."""
    idea = {"id": None, "name": "x", "strategy_type": "breakout", "current_score": 0.7, "_decision_coin": "SOL",
            "_decision_side": "short", "parameters": {"coins": ["BTC", "SOL"]}}
    assert bot.paper_trader._generate_signal(idea, {"BTC": "105"}, dict(CALM)) is None
    assert idea["_decision_skip_reason"] == "missing_price"
    signal = bot.paper_trader._generate_signal(idea, {"BTC": "105", "SOL": "50"}, dict(CALM))
    assert (signal["coin"], signal["side"]) == ("SOL", "short")


def test_a_cheap_coin_keeps_its_own_stop_and_a_weak_strategy_is_named(bot):
    """Two decimals turned the stop of a coin at 5 cents into 0.05, or into its own price."""
    idea = {"id": None, "name": "a breakout", "strategy_type": "breakout", "current_score": 0.7, "side": "long",
            "parameters": {"coins": ["PENNY"], "avg_leverage": 2}}
    signal = bot.paper_trader._generate_signal(dict(idea), {"PENNY": "0.05123"}, dict(CALM))
    btc = bot.paper_trader._generate_signal({**idea, "parameters": {"coins": ["BTC"], "avg_leverage": 2}},
                                            {"BTC": "105"}, dict(CALM))
    for level in ("stop_loss", "take_profit"):
        assert signal[level] / signal["price"] == pytest.approx(btc[level] / btc["price"])
    weak = {**idea, "current_score": 0.2}
    assert bot.paper_trader._generate_signal(weak, {"PENNY": "0.05123"}, dict(CALM)) is None
    assert weak["_decision_skip_reason"] == "score_too_low: 0.20 < 0.30"


@pytest.mark.parametrize("route", [strategy, copied_wallet, options])
def test_what_did_not_open_holds_nothing_back(bot, monkeypatch, route):
    """The firewall counted its own yes as a trade: 15 minutes of "traded" for the coin, a place less for the source."""
    real = db.open_paper_trade

    def refuse(*_args, **_kwargs):
        raise PaperEntryBlocked("watch_cooldown", "not now")

    for name in ("src.trading.paper_trader.db", "src.trading.copy_trader.db", "src.core.cycles.trading_cycle.db"):
        monkeypatch.setattr(f"{name}.open_paper_trade", refuse)
    before = dict(bot.firewall._source_signal_counts)
    route(bot)
    assert db.get_open_paper_trades() == []
    assert verdicts()[-1][2] == "watch_cooldown: not now"
    assert {k: v for k, v in bot.firewall._source_signal_counts.items() if v} == before
    monkeypatch.setattr(db, "open_paper_trade", real)
    route(bot)
    assert len(db.get_open_paper_trades()) == 1, verdicts()
