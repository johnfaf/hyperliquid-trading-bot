"""An idea is only as good as its moment: what the table says, and what the bot makes of it on every route."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import config
from src.backtest import moment_study as study
from src.backtest.replay.clock import ReplayClock
from src.core import api_manager, clock_provider
from src.core.cycles import trading_cycle as cycle
from src.core.health_registry import SubsystemHealthRegistry
from src.core.subsystem_registry import build_subsystems
from src.data import database as db
from src.data import hyperliquid_client, refusals
from src.data.hourly_inputs import HOUR_MS
from src.signals import moments
from src.signals.decision_engine import DecisionEngine
from src.signals.decision_firewall import DecisionFirewall
from src.signals.moments import LEAST, Moment, expected, moment
from src.signals.risk_policy import RiskPolicyEngine
from src.signals.signal_processor import SignalProcessor
from src.signals.signal_schema import RiskParams, SignalSide, SignalSource, TradeSignal
from tests.test_signal_path import CALM, NOW, Exchange, as_on_the_server, copied_wallet, options, strategy, verdicts

DAY = study.DAY_MS
ROOT = Path(__file__).resolve().parent.parent


# ── The table ─────────────────────────────────────────────────────

def test_the_table_lets_only_deep_falls_pass_and_no_short():
    known = moments.table()
    assert (known["week"], known["distance"]) == (list(study.WEEK), list(study.DISTANCE))
    longs, shorts = np.array(known["long"]), np.array(known["short"])
    assert longs.shape == shorts.shape == np.array(known["weeks"]).shape == (len(study.WEEK) + 1, len(study.DISTANCE) + 1)
    assert 0 < (longs >= LEAST).sum() < 12 and shorts.max() < LEAST
    assert (longs[:, 2:] < LEAST).all()                                 # Nothing less than 7% below the average
    assert np.array(known["weeks"])[longs >= LEAST].min() > 100         # None of it rests on a few weeks


def test_the_guide_says_when_the_table_buys():
    """A new table needs a new guide (docs/coin-dip-buyer.md) and a new row on the page with the tests."""
    known, guide = moments.table(), " ".join((ROOT / "docs/coin-dip-buyer.md").read_text(encoding="utf-8").split())
    assert np.argwhere(np.array(known["long"]) >= LEAST).tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [8, 0], [9, 0], [9, 1]]
    assert (known["distance"][:2], known["week"][1], known["week"][7:10]) == ([-.1, -.07], -.3, [.15, .3, .6])
    for words in ("| at least 7% | fell by 30% or more, or rose by 30% to 60% |", "| at least 10% | did one of these, or rose by 15% to 30% |",
                  f"{len(known['coins'])} coins", f"{known['hours']:,} in all", f"costs {known['cost']:.2%}", f"at least {LEAST:.1%}",
                  f"in {known['good']:.1%} of all hours", f"their best moment brought {np.max(known['short']):.1%}"):
        assert words in guide, words
    page = (ROOT / "src/ui/v2/templates/tested.html").read_text(encoding="utf-8")
    for number in ("+26%", "16%", "14 June 2026", "+0.1%", "1 of 100"):
        assert number in guide and number in page, number


def test_a_moment_is_looked_up_between_the_right_edges():
    known = moments.table()
    assert moment(92, 100, 80) == (pytest.approx(0.15), pytest.approx(-0.08))
    for week, distance, row, column in ((-.41, -.11, 0, 0), (-.40, -.10, 1, 1), (-.0001, -.0001, 5, 6), (0, 0, 6, 7), (.6, .1, 10, 10), (9, 9, 10, 10)):
        for side in ("long", "short"):
            assert expected(Moment(week, distance), side) == known[side][row][column], (week, distance)


@pytest.mark.parametrize("price, average, week_ago", [(None, 1, 1), (0, 1, 1), (1, None, 1), (1, 1, None), (1, 0, 1), (1, 1, 0), (1, 1, float("nan")), ("x", 1, 1)])
def test_nothing_is_said_about_a_moment_that_is_not_known(price, average, week_ago):
    assert moment(price, average, week_ago) is None and expected(None) is None


# ── How it was made ───────────────────────────────────────────────

def coin(closes, first=0, rate=0.0):
    """Hourly candles that open where the last one closed."""
    closes = np.asarray(closes, dtype=float)
    time = first + np.arange(len(closes)) * HOUR_MS
    opens = np.r_[closes[0], closes[:-1]]
    settled = time[time % (8 * HOUR_MS) == 0]
    return {"time": time, "open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes), "close": closes,
            "dollars": np.full(len(closes), 1e6), "funding_time": settled, "funding_rate": np.full(len(settled), rate)}


def random_coins(count=4, days=900, seed=1):
    rng = np.random.default_rng(seed)
    return {f"C{i}": coin(100 * np.exp(np.cumsum(rng.normal(0, .012, days * 24))), study._ms("2021-01-01")) for i in range(count)}


def test_every_hour_gets_its_moment_and_what_came_of_it():
    steps = np.arange(60 * 24)
    prices = {"UP": coin(100 * 1.001 ** steps, rate=.0001), "GONE": coin(np.r_[np.full(40 * 24, 50.0), np.full(10, 25.0)])}
    found = study.hours(prices)
    up = found["coin"] == 0
    assert found["names"] == ["UP", "GONE"] and (np.diff(found["time"]) >= 0).all()
    assert found["time"].min() == 14 * DAY                              # The ranking needs 14 days, a moment one week
    assert found["week"][up] == pytest.approx(1.001 ** 168 - 1)
    assert found["distance"][up] == pytest.approx(1.001 ** 19 / np.mean(1.001 ** np.arange(20)) - 1)
    assert found["long"][up][:-8] == pytest.approx(1.001 ** 24 - 1 - 3 * .0001 - study.COST)       # Three funding payments a day
    assert found["short"][up][:-8] == pytest.approx(-(1.001 ** 24 - 1) + 3 * .0001 - study.COST)
    last = found["long"][~up][-10:]
    assert last.min() == pytest.approx(-.5 - study.COST)                # A coin that is dropped is sold at its last price


def test_a_year_is_judged_with_the_years_before_only():
    prices = random_coins()
    said = study.walk_forward(study.hours(prices))
    for p in prices.values():                                           # Another year 2023 changes nothing that was said before
        late = p["time"] >= study._ms("2023-01-01")
        for name in ("open", "high", "low", "close"):
            p[name] = np.where(late, p[name] * 3, p[name])
    found = study.hours(prices)
    years = found["time"].astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    again = study.walk_forward(found)
    assert np.isnan(said[years == 2021]).all() and np.isfinite(said[years > 2021]).all()
    assert (said[years == 2022] == again[years == 2022]).all()


def test_a_cell_with_little_evidence_stays_near_the_average():
    found = study.hours(random_coins())
    table, weeks = study.learn(found)
    average = np.clip(found["long"], -study.CLIP, study.CLIP).mean()
    near = np.lib.stride_tricks.sliding_window_view(np.pad(weeks, 1), (3, 3)).sum((2, 3))       # Weeks seen in a cell and around it
    assert (near == 0).any() and table[near == 0] == pytest.approx(average)
    assert np.abs(table - average).max() < .015                         # These coins move at random: there is nothing to learn


def test_the_saved_table_is_the_learned_one(tmp_path, monkeypatch):
    found = study.hours(random_coins())
    study.save(found, tmp_path / "moments.json")
    monkeypatch.setattr(moments, "FILE", tmp_path / "moments.json")
    moments.table.cache_clear()
    try:
        assert np.array(moments.table()["long"]) == pytest.approx(study.learn(found)[0], abs=1e-5)
        assert (moments.table()["from"], moments.table()["hours"]) == (study._day(found["time"][0]), len(found["time"]))
        said = [expected(Moment(w, d)) for w, d in zip(found["week"][:500], found["distance"][:500])]
        assert said == pytest.approx(study.learn(found)[0].ravel()[study.cells(found)][:500], abs=1e-5)
    finally:
        moments.table.cache_clear()


def test_the_strategy_check_sees_every_buy_and_when_the_coin_was_there():
    prices = random_coins()
    found = study.hours(prices)
    said = np.where(found["distance"] < -.05, .02, 0.0)
    buys = study.orders(found, said)
    assert len(buys) == (said > 0).sum() and {(o.side, o.exits.max_hold_ms, o.fraction) for o in buys} == {(1, DAY, moments.SHARE)}
    there = {"C1": (study._ms("2022-01-01"), study._ms("2022-06-01"))}
    assert {o.coin for o in study.orders(found, said, there)} == {"C1"}
    assert all(there["C1"][0] <= o.time <= there["C1"][1] for o in study.orders(found, said, there))
    report = study.judge(prices, buys, "2021-03-01", "2022-03-01")
    assert not report["passed"] and report["chance_allowed"] == pytest.approx(.05 / study.TRIED)


# ── The rule and the plan ─────────────────────────────────────────

def idea(price=92.0, average=100.0, week_ago=75.0, side="long", leverage=3.0):
    """By default a coin that is 23% higher than a week ago and 8% below its average."""
    numbers = {"average_price": average, "week_ago_price": week_ago, "rsi": 30.0, "volatility": .02, "volume_ratio": 1.0, "overall_score": 0.0}
    return TradeSignal(coin="BTC", side=SignalSide(side), confidence=.7, source=SignalSource.STRATEGY, reason="", entry_price=price,
                       leverage=leverage, risk=RiskParams(stop_loss_pct=.05, take_profit_pct=.2, risk_basis="roe"), context={"features": numbers})


def test_the_rule_refuses_what_brought_nothing_and_says_how_much_it_was():
    firewall = DecisionFirewall({"min_expected_gain": LEAST})
    good = idea(week_ago=70.0)
    assert firewall._apply_moment_rule(good) == (True, "") and good.leverage == 1.0
    assert good.context["expected_gain"] == expected(Moment(.31, -.08)) >= LEAST
    for bad, words in ((idea(price=100.0), "a long brought -0."), (idea(side="short"), "a short brought -")):
        passed, why = firewall._apply_moment_rule(bad)
        assert not passed and words in why and why.endswith("It takes +1.5%") and bad.leverage == 3.0
        assert refusals.name(why) == "poor_moment"
    passed, why = firewall._apply_moment_rule(idea(week_ago=None))
    assert not passed and why == "No good moment: nothing is known about it, as the coin has no price of a week ago"
    assert refusals.name(why) == "poor_moment"
    off = idea(price=100.0)
    assert DecisionFirewall({})._apply_moment_rule(off) == (True, "") and "expected_gain" not in off.context and off.leverage == 3.0


@pytest.mark.parametrize("leverage", [1.0, 3.0])
def test_a_good_moment_is_held_for_a_day_with_a_stop_far_away(leverage):
    planned = RiskPolicyEngine({"min_expected_gain": LEAST}).apply(idea(week_ago=70.0, leverage=leverage))
    assert planned.risk.resolve_trigger_prices(100.0, "long", leverage) == (75.0, 200.0)
    policy = planned.context["risk_policy"]
    assert (policy["time_limit_hours"], policy["trailing_enabled"]) == (24.0, False) and policy["breakeven_at_r"] > 4
    assert policy["rationale"] == ["held for a day: +1.6% on average after such a fall"]
    usual = RiskPolicyEngine({}).apply(idea(week_ago=70.0, leverage=leverage)).context["risk_policy"]
    for engine, signal in ((RiskPolicyEngine({"min_expected_gain": LEAST}), idea(price=100.0, leverage=leverage)),
                           (RiskPolicyEngine({}), idea(price=100.0, leverage=leverage))):
        assert engine.apply(signal).context["risk_policy"]["stop_roe_pct"] == usual["stop_roe_pct"] < .2


class Loser:
    """Keeps the record of a source whose trades lost, and that may open no more of them."""
    def get_source_policy(self, source):
        return {"status": "paused", "blocked": True, "completed_trades": 30, "avg_return": -.02, "size_multiplier": .2, "max_signals_per_day": 1}

    def get_scorecard(self):
        return []


def test_at_a_good_moment_it_does_not_matter_who_had_the_idea(monkeypatch):
    monkeypatch.setattr(config, "DATA_READINESS_GATE_ENABLED", False)
    monkeypatch.setattr("src.signals.decision_firewall.check_costs", lambda _signal: (True, "", {}))

    def verdict(least, **live):
        doubtful = idea(week_ago=70.0)
        doubtful.confidence, doubtful.position_pct = .1, .02
        firewall = DecisionFirewall({"min_expected_gain": least, "min_confidence": .4})
        firewall.agent_scorer = Loser()
        passed, why = firewall.validate(doubtful, open_positions=[], account_balance=10_000.0, dry_run=True, **live)
        return passed, why, doubtful.position_pct

    assert verdict(LEAST) == (True, "approved", .02)
    for refused in (verdict(None), verdict(LEAST, require_live_balance=True)):      # Real money wants both
        assert not refused[0] and refused[1].startswith("Low confidence")


def raw(name, coin, side, score, **more):
    return {"id": None, "name": name, "strategy_type": "breakout", "current_score": score, "side": side,
            "parameters": {"coins": [coin], "avg_leverage": 2}, **more}


def test_an_idea_at_a_good_moment_comes_first_whatever_its_score():
    """The coin's own trend points down after a fall, so its long was the one that had to go."""
    regime = {"per_coin": {"FALLEN": {"regime": "trending_down", "confidence": .9}}}
    ideas = [raw(f"S{i}", f"C{i}", "long", .9 - i / 100) for i in range(12)]
    ideas += [raw("short", "FALLEN", "short", .95), raw("long", "FALLEN", "long", .05, trade_count=40)]
    for good, first, left in ((lambda coin, side: (coin, side) == ("FALLEN", "long"), "long", True), (None, "short", False)):
        kept = SignalProcessor({"is_good_moment": good}).process([dict(i) for i in ideas], regime_data=regime)
        chosen = [s["name"] for s in DecisionEngine({"min_decision_score": .2}).decide(kept, regime_data=regime)]
        assert len(kept) == len(chosen) == 8 and ("long" in chosen) is left and ("short" in chosen) is not left
        assert chosen[0] == first or not left


# ── The whole path, with the parts the bot builds for itself ──────

class Fallen(Exchange):
    """A market that rose by 60% in a week and then lost a fifth of its price within twelve hours."""
    closes = [82 * 1.6 ** (i / 168) for i in range(169)] + [131.2 - 26.2 * i / 12 for i in range(1, 13)]


@pytest.fixture
def start(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))    # These tests let a day pass: no other test may see it
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)

    def begin(exchange, enabled=True):
        db.init_db()
        db.init_paper_account(10_000.0)
        monkeypatch.setattr(api_manager, "_manager", exchange())
        monkeypatch.setattr(hyperliquid_client, "_post", lambda payload, *a, **k: exchange().post(payload))
        monkeypatch.setattr(cycle, "is_live_trading_active", lambda _container: False)
        monkeypatch.setattr(config, "FIREWALL_MOMENT_RULE_ENABLED", enabled)
        bot = build_subsystems(SubsystemHealthRegistry(), {
            "decision_firewall", "risk_policy_engine", "agent_scorer", "feature_engine", "paper_trader", "copy_trader",
            "signal_processor", "decision_engine", "trade_memory", "kelly_sizer"})
        bot.options_scanner = SimpleNamespace(get_flow_signal=lambda _coin: None, top_convictions=[{
            "ticker": "ETH", "direction": "BULLISH", "net_flow": 40_000_000.0, "total_prints": 40, "conviction_pct": 85.0}])
        return bot

    before = clock_provider.install(ReplayClock(start_ts_ms=NOW, label="moments"))
    yield begin
    clock_provider.restore(before)


ROUTES = pytest.mark.parametrize("route, coin", [(strategy, "BTC"), (copied_wallet, "kPEPE"), (options, "ETH")])


@ROUTES
@pytest.mark.parametrize("server", [False, True], ids=["default", "server"])
def test_after_a_deep_fall_an_idea_is_bought_and_held_for_a_day(start, monkeypatch, route, coin, server):
    bot = start(Fallen)
    if server:
        as_on_the_server(bot, monkeypatch, Fallen)
    route(bot)
    trades = db.get_open_paper_trades()
    assert [(t["coin"], t["side"], t["leverage"]) for t in trades] == [(coin, "long", 1)], verdicts()
    trade = trades[0]
    assert trade["stop_loss"] == pytest.approx(105 * .75, rel=2e-3) and trade["take_profit"] == pytest.approx(210, rel=2e-3)
    planned = (trade["entry_price"] - trade["stop_loss"]) * trade["size"]
    assert 0 < planned <= 10_000 * config.PAPER_MAX_PLANNED_STOP_LOSS_PCT * 1.001
    look = {name: 105 * .80 for name in ("BTC", "ETH", "kPEPE")}        # 20% lower: the usual stop would have sold long ago
    for hours, left in ((23, 1), (24.1, 0)):
        clock_provider.install(ReplayClock(start_ts_ms=NOW + int(hours * HOUR_MS), label="later"))
        bot.paper_trader.check_open_positions(mids=look)
        assert len(db.get_open_paper_trades()) == left
    with db.get_connection() as conn:
        last = conn.execute("SELECT metadata FROM paper_trades ORDER BY id DESC LIMIT 1").fetchone()
    assert json.loads(last["metadata"])["close_reason"] == "time_limit"


@ROUTES
def test_in_a_quiet_market_every_route_is_refused_and_says_why(start, route, coin):
    class Quiet(Exchange):
        closes = [100 * 1.0005 ** i * (1.001 if i % 3 else 0.998) for i in range(180)]
        price = closes[-1]

    route(start(Quiet))
    assert db.get_open_paper_trades() == []
    assert verdicts()[-1][2].startswith("No good moment: after one like it, a long brought -0."), verdicts()


def test_earlier_losses_do_not_stand_in_the_way_of_a_good_moment(start, monkeypatch):
    """From the list of strategies to the open trade, past everything that judges an idea by its record."""
    bot = start(Fallen)
    for part in (bot.signal_processor, bot.decision_engine, bot.paper_trader.trade_memory, bot.paper_trader.agent_scorer):
        assert part is not None
    monkeypatch.setattr(bot.agent_scorer, "get_source_policy", Loser().get_source_policy)
    monkeypatch.setattr(bot.paper_trader.trade_memory, "find_similar", lambda **_: pytest.fail("asked about trades of another kind"))
    chosen = bot.signal_processor.process([raw("bad", "BTC", "long", .05, trade_count=40)], regime_data=dict(CALM))
    chosen = bot.decision_engine.decide(chosen, regime_data=dict(CALM), open_positions=[])
    bot.paper_trader.execute_strategy_signals(chosen, regime_data=dict(CALM))
    assert [(t["coin"], t["side"]) for t in db.get_open_paper_trades()] == [("BTC", "long")], verdicts()


def test_without_the_rule_the_bot_does_what_it_did_before(start):
    bot = start(Fallen, enabled=False)
    assert bot.firewall.min_expected_gain is None and bot.risk_policy_engine.min_expected_gain is None
    strategy(bot)
    trade = db.get_open_paper_trades()[0]
    assert trade["leverage"] > 1 and trade["stop_loss"] > 105 * .9


def test_the_best_moment_goes_first_when_places_are_few(start, monkeypatch):
    """The other numbers that ideas were ranked by never told anything about the result."""
    bot = start(Fallen)
    monkeypatch.setattr(config, "PAPER_EXECUTION_MAX_TRADES_PER_CYCLE", 1)
    gains = {"BTC": .016, "ETH": .029, "kPEPE": .02}
    monkeypatch.setattr("src.signals.decision_firewall.expected_for", lambda signal: gains[signal.coin])
    bot.paper_trader.execute_strategy_signals([
        {"id": None, "name": name, "strategy_type": "breakout", "current_score": score, "side": "long",
         "parameters": {"coins": [name], "avg_leverage": 2}} for name, score in (("BTC", .9), ("ETH", .6), ("kPEPE", .8))],
        regime_data=dict(CALM))
    assert [t["coin"] for t in db.get_open_paper_trades()] == ["ETH"], verdicts()
