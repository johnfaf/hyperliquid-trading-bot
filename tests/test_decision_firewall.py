"""
Unit tests for DecisionFirewall.
"""

import pytest
from unittest.mock import patch, MagicMock

import config


@pytest.fixture(autouse=True)
def _bypass_new_gates(monkeypatch):
    """The legacy firewall tests predate the data-readiness and EV gates
    and use minimal MockSignal fixtures without populated context. Bypass
    both gates here so the pre-existing tests keep exercising the
    schema/source/confidence/risk math they were written for. Dedicated
    coverage for the new gates lives in their own test files."""
    monkeypatch.setattr(config, "DATA_READINESS_GATE_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "EV_GATE_ENABLED", False, raising=False)


class MockSignal:
    """Minimal mock of TradeSignal for testing."""
    def __init__(self, coin="BTC", side_val="long", confidence=0.5,
                 leverage=3, size=0.1, entry_price=50000,
                 position_pct=0.05, strategy_type="momentum",
                 source_accuracy=0.0, context=None):
        self.coin = coin
        self.side = MagicMock()
        self.side.value = side_val
        self.confidence = confidence
        self.leverage = leverage
        self.size = size
        self.entry_price = entry_price
        self.position_pct = position_pct
        self.strategy_type = strategy_type
        self.source_accuracy = source_accuracy
        self.regime_size_modifier = 1.0
        self.source = "test"
        self.context = dict(context or {})

    def validate(self):
        return True


class _FakeScorer:
    def __init__(self, policy):
        self._policy = policy

    def get_source_policy(self, source_key):
        return {
            "source_key": source_key,
            "status": "active",
            "rank": 1,
            "blocked": False,
            "max_signals_per_day": 0,
            "size_multiplier": 1.0,
            "min_confidence": 0.0,
            "dynamic_weight": 0.6,
            "weighted_accuracy": 0.6,
            "completed_trades": 10,
            "recent_pnl": 0.0,
            **self._policy,
        }

    def get_scorecard(self):
        return [self.get_source_policy("test:momentum")]


class _FakeEventScanner:
    def __init__(self, payload):
        self.payload = payload

    def get_risk_state(self):
        return dict(self.payload)


@patch("src.signals.decision_firewall.db")
def test_firewall_passes_valid_signal(mock_db):
    """Valid signal should pass all checks."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False})
    signal = MockSignal(confidence=0.5)
    passed, reason = fw.validate(signal)
    assert passed is True
    assert reason == "approved"


@patch("src.signals.decision_firewall.db")
def test_firewall_rejects_low_confidence(mock_db):
    """Signals below min_confidence should be rejected."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"min_confidence": 0.3, "enable_predictive_derisk": False,
                           "funding_risk_enabled": False})
    signal = MockSignal(confidence=0.1)
    passed, reason = fw.validate(signal)
    assert passed is False
    assert "confidence" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_regime_size_modifier_scales_size_and_position_pct(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall({
        "enable_predictive_derisk": False,
        "funding_risk_enabled": False,
        "cooldown_seconds": 0,
        "same_side_cooldown_seconds": 0,
    })
    signal = MockSignal(confidence=0.8, size=2.0, position_pct=0.10)

    passed, reason = fw.validate(
        signal,
        regime_data={"strategy_guidance": {"size_modifier": 0.4}},
        open_positions=[],
        account_balance=1000000,
    )

    assert passed is True
    assert reason == "approved"
    assert signal.regime_size_modifier == 0.4
    assert signal.size == 0.8
    assert signal.position_pct == pytest.approx(0.04)


def _own(phase, sure=0.74, coin="BTC", whole="ranging", **more):
    """The market phase of one coin, whatever the market as a whole does."""
    return {"overall_regime": whole, "overall_confidence": 0.9, "per_coin": {coin: {"regime": phase, "confidence": sure}}, **more}


def _judge(signal, regime_data, **cfg):
    """The whole firewall without the parts that need prices or money."""
    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False, "cooldown_seconds": 0,
                           "same_side_cooldown_seconds": 0, **cfg})
    with patch("src.signals.decision_firewall.db") as mock_db:
        mock_db.get_open_paper_trades.return_value = []
        mock_db.get_paper_account.return_value = {"balance": 1000000}
        mock_db.get_paper_trade_history.return_value = []
        mock_db.audit_log = MagicMock()
        return fw.validate(signal, regime_data=regime_data, open_positions=[], account_balance=1000000)


@pytest.mark.parametrize("side, phase, whole, allowed", [
    ("long", "trending_down", "trending_up", False), ("short", "trending_up", "trending_down", False),
    # The market as a whole refuses nothing: coins without a trend of their own did not follow it.
    ("long", "ranging", "trending_down", True), ("short", "ranging", "trending_up", True),
    ("long", "trending_up", "trending_down", True), ("short", "trending_down", "trending_up", True),
])
def test_only_the_coins_own_trend_speaks_against_a_side(side, phase, whole, allowed):
    signal = MockSignal(side_val=side, confidence=0.8)
    passed, reason = _judge(signal, _own(phase, whole=whole))
    assert passed is allowed, reason
    assert signal.context["market_side_alignment"]["regime"] == phase
    if not allowed:
        assert reason == f"Current market read blocks {side}: BTC is {phase} (74% sure)"


def test_an_unsure_trend_refuses_nothing():
    assert _judge(MockSignal(side_val="long"), _own("trending_down", sure=0.55))[0] is True


def test_the_phase_of_a_coin_outside_the_market_view_is_asked_for():
    asked = []
    def detect(coin):
        asked.append(coin)
        return {"regime": "trending_up", "confidence": 0.9}

    passed, reason = _judge(MockSignal(coin="PENDLE", side_val="short"), _own("trending_down"), coin_phase=detect)
    assert (passed, set(asked)) == (False, {"PENDLE"}) and "PENDLE is trending_up" in reason


@pytest.mark.parametrize("price, allowed", [(95, True), (98, False)])
def test_a_long_after_a_steep_fall_may_go_against_the_trend(price, allowed):
    """More than 3.5% below the 20-hour average, longs did better than all others; a little below, worse."""
    signal = MockSignal(side_val="long", entry_price=price, strategy_type="mean_reversion",
                        context={"features": {"average_price": 100.0}})
    passed, reason = _judge(signal, _own("trending_down"))
    assert passed is allowed, reason


@pytest.mark.parametrize("kind, side, phase, sure, allowed", [
    ("breakout", "long", "ranging", 0.80, False), ("trend_following", "long", "ranging", 0.80, False),
    ("momentum_long", "long", "ranging", 0.80, False), ("mean_reversion", "short", "ranging", 0.80, True),
    ("mean_reversion", "long", "trending_up", 0.80, False), ("breakout", "long", "trending_up", 0.80, True),
    ("concentrated_bet", "long", "trending_up", 0.80, True), ("breakout", "long", "ranging", 0.40, True),
])
def test_a_strategy_rests_by_the_phase_of_its_coin(kind, side, phase, sure, allowed):
    """The market as a whole trends up here.  That neither lets a strategy trade nor makes it rest."""
    passed, reason = _judge(MockSignal(side_val=side, strategy_type=kind), _own(phase, sure=sure, whole="trending_up"))
    assert passed is allowed, reason
    assert passed or reason == f"Regime pauses {kind}: BTC is {phase} (conf {sure:.0%})"


def _msg_guard_fw(**extra):
    from src.signals.decision_firewall import DecisionFirewall
    cfg = {
        "enable_predictive_derisk": False,
        "funding_risk_enabled": False,
        "market_side_guard_enabled": True,
        "market_side_guard_min_confidence": 0.60,
    }
    cfg.update(extra)
    return DecisionFirewall(cfg)


@pytest.mark.parametrize("side, phase", [("long", "trending_down"), ("short", "trending_up")])
@pytest.mark.parametrize("conviction, allowed", [(1.0, True), (0.5, False)])
def test_a_clear_lean_of_options_traders_may_go_against_the_trend(side, phase, conviction, allowed):
    signal = MockSignal(side_val=side, confidence=conviction, strategy_type="options")
    signal.source = "options_flow"
    ok, reason = _msg_guard_fw()._apply_market_side_guard(signal, side, regime_data=_own(phase))
    assert ok is allowed, reason
    if allowed:
        assert signal.context["market_side_alignment"]["source"] == "options_flow"
    else:
        assert f"blocks {side}" in reason


@pytest.mark.parametrize("source", ["test", "options_flow"])
@pytest.mark.parametrize("side, allowed", [("long", False), ("short", True)])
def test_a_forecast_crash_lets_no_new_longs_in(side, allowed, source):
    """It also paused every strategy of the phase, and stopped shorts while the market still went up."""
    signal = MockSignal(side_val=side, confidence=1.0, strategy_type="breakout")
    signal.source = source
    passed, reason = _judge(signal, _own("volatile", sure=0.3, regime_override="forecaster_crash",
                                         detector_regime="trending_up", forecaster_confidence=0.8))
    assert passed is allowed, reason
    assert passed or reason == "Forecast crash blocks long entries (detector=trending_up, forecaster 80% sure)"


@patch("src.signals.decision_firewall.db")
def test_firewall_rejects_max_positions(mock_db):
    """Should reject when max positions reached."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "ETH", "side": "long", "size": 1, "entry_price": 3000, "leverage": 1},
        {"coin": "SOL", "side": "long", "size": 1, "entry_price": 100, "leverage": 1},
        {"coin": "ARB", "side": "long", "size": 1, "entry_price": 1, "leverage": 1},
        {"coin": "DOGE", "side": "long", "size": 1, "entry_price": 0.1, "leverage": 1},
        {"coin": "AVAX", "side": "long", "size": 1, "entry_price": 30, "leverage": 1},
    ]
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"max_positions": 5, "enable_predictive_derisk": False,
                           "funding_risk_enabled": False})
    signal = MockSignal(coin="BTC")
    passed, reason = fw.validate(signal)
    assert passed is False
    assert "max positions" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_can_preview_past_position_cap(mock_db):
    """Preview checks should ignore the hard cap without mutating stats or cooldowns."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "ETH", "side": "long", "size": 1, "entry_price": 3000, "leverage": 1},
        {"coin": "SOL", "side": "long", "size": 1, "entry_price": 100, "leverage": 1},
        {"coin": "ARB", "side": "long", "size": 1, "entry_price": 1, "leverage": 1},
        {"coin": "DOGE", "side": "long", "size": 1, "entry_price": 0.1, "leverage": 1},
        {"coin": "AVAX", "side": "long", "size": 1, "entry_price": 30, "leverage": 1},
    ]
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"max_positions": 5, "enable_predictive_derisk": False,
                           "funding_risk_enabled": False})
    signal = MockSignal(coin="BTC")

    passed, reason = fw.validate(signal, ignore_position_limit=True, dry_run=True)
    assert passed is True
    assert reason == "approved"
    assert fw.get_stats()["total_signals"] == 0


@patch("src.signals.decision_firewall.db")
def test_firewall_rejects_conflict(mock_db):
    """Should reject opposing positions on same coin."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "BTC", "side": "short", "size": 1, "entry_price": 50000, "leverage": 1},
    ]
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False})
    signal = MockSignal(coin="BTC", side_val="long")
    passed, reason = fw.validate(signal)
    assert passed is False
    assert "conflict" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_clamps_leverage(mock_db):
    """Leverage above max should be clamped, not rejected."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    # Isolate the generic max-leverage clamp: disable the cold-start
    # leverage clamp (its own coverage is in
    # tests/test_coldstart_leverage_clamp.py) so it doesn't further
    # reduce 5x -> 3x on this no-calibration-history signal.
    fw = DecisionFirewall({"max_leverage": 5, "enable_predictive_derisk": False,
                           "funding_risk_enabled": False,
                           "coldstart_leverage_clamp_enabled": False})
    signal = MockSignal(leverage=10)
    passed, reason = fw.validate(signal)
    assert passed is True
    assert signal.leverage == 5


@patch("src.signals.decision_firewall.db")
def test_firewall_cooldown(mock_db):
    """Should enforce cooldown between trades on same coin."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"cooldown_seconds": 300, "enable_predictive_derisk": False,
                           "funding_risk_enabled": False})

    signal1 = MockSignal(coin="ETH")
    passed1, _ = fw.validate(signal1)
    assert passed1 is True

    signal2 = MockSignal(coin="ETH")
    passed2, reason2 = fw.validate(signal2)
    assert passed2 is False
    assert "cooldown" in reason2.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_same_side_cooldown_blocks_pyramiding(mock_db):
    """Same-side re-entries on the same coin should respect the anti-pyramiding cooldown."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "cooldown_seconds": 0,
            "same_side_cooldown_seconds": 900,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    passed1, _ = fw.validate(MockSignal(coin="BTC", side_val="short", confidence=0.7))
    passed2, reason2 = fw.validate(MockSignal(coin="BTC", side_val="short", confidence=0.72))

    assert passed1 is True
    assert passed2 is False
    assert "pyramiding" in reason2.lower()
    assert fw.get_stats()["rejected_pyramiding"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_same_side_position_limit_blocks_stacking(mock_db):
    """The firewall should stop stacking beyond the same-side per-coin limit."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "ETH", "side": "short", "size": 1, "entry_price": 2000, "leverage": 2},
        {"coin": "ETH", "side": "short", "size": 1, "entry_price": 1990, "leverage": 2},
    ]
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_same_side_positions_per_coin": 2,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    passed, reason = fw.validate(MockSignal(coin="ETH", side_val="short", confidence=0.8))

    assert passed is False
    assert "pyramiding" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_blocks_losing_same_side_averaging(mock_db):
    """A new same-side entry cannot add to a losing position without explicit thesis update."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "BTC", "side": "long", "size": 1, "entry_price": 100.0, "leverage": 5},
    ]
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "block_losing_averaging": True,
            "averaging_max_loss_roe_pct": 0.05,
            "cooldown_seconds": 0,
            "same_side_cooldown_seconds": 0,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    passed, reason = fw.validate(MockSignal(coin="BTC", side_val="long", entry_price=98.0))

    assert passed is False
    assert "average-down" in reason.lower()
    assert fw.get_stats()["rejected_pyramiding"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_allows_losing_scale_in_with_new_information(mock_db):
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "BTC", "side": "long", "size": 1, "entry_price": 100.0, "leverage": 5},
    ]
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "block_losing_averaging": True,
            "averaging_max_loss_roe_pct": 0.05,
            "cooldown_seconds": 0,
            "same_side_cooldown_seconds": 0,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    signal = MockSignal(
        coin="BTC",
        side_val="long",
        entry_price=98.0,
        context={"new_information": True},
    )
    passed, reason = fw.validate(signal)

    assert passed is True
    assert reason == "approved"


@pytest.mark.parametrize("side, price, allowed", [
    ("short", 95, False), ("short", 97, True), ("short", 105, True), ("long", 105, True), ("long", 95, True),
])
@patch("src.signals.decision_firewall.db")
def test_no_short_far_below_the_20_hour_average(mock_db, side, price, allowed):
    """After such a fall prices rather recover; a long far above the average did better than other longs."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False})
    signal = MockSignal(coin="BTC", side_val=side, entry_price=price, context={"features": {"average_price": 100.0}})

    passed, reason = fw.validate(signal)

    assert passed is allowed, reason
    assert fw.get_stats()["rejected_entry_location"] == (0 if allowed else 1)
    if not allowed:
        assert reason == "Entry too extended for short: 5.0% below the 20-hour average"


@pytest.mark.parametrize("phase, blocked", [
    ("ranging", None), ("low_liquidity", None), ("unknown", None), ("trending_up", "short"), ("trending_down", "long"),
])
@pytest.mark.parametrize("move", [0.02, -0.02])
@patch("src.signals.decision_firewall.db")
def test_only_a_trend_speaks_against_a_side(mock_db, phase, blocked, move):
    """"91% sure that there is no trend" was read as "91% sure that it goes up" after a move of 0.3%."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    market = {"overall_regime": "ranging", "overall_confidence": 0.7,
              "per_coin": {"ETH": {"regime": phase, "confidence": 0.91, "momentum": move, "trend_direction": move}}}
    for side in ("long", "short"):
        fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False})
        passed, reason = fw.validate(MockSignal(coin="ETH", side_val=side), regime_data=market)
        assert passed is (side != blocked), reason
        assert passed or f"current market read blocks {side}" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_stats(mock_db):
    """Stats should track rejections accurately."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall
    fw = DecisionFirewall({"enable_predictive_derisk": False, "funding_risk_enabled": False})

    fw.validate(MockSignal(confidence=0.5))
    fw.validate(MockSignal(coin="ETH", confidence=0.05))

    stats = fw.get_stats()
    assert stats["total_signals"] == 2
    assert stats["passed"] == 1
    assert stats["rejected_confidence"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_enforces_per_source_day_cap(mock_db):
    """Approved signals per source should stop at configured daily cap."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_signals_per_source_per_day": 1,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    # Source must resolve to a fully-tagged source_key
    # (``copy_trade:0x...``); the firewall now blocks bare ``copy_trade``
    # without a trader_address as an upstream tagging gap.
    trader = "0x" + "a" * 40
    first = MockSignal(coin="BTC", confidence=0.6)
    first.source = "copy_trade"
    first.trader_address = trader
    second = MockSignal(coin="ETH", confidence=0.6)
    second.source = "copy_trade"
    second.trader_address = trader

    passed1, _ = fw.validate(first)
    passed2, reason2 = fw.validate(second)

    assert passed1 is True
    assert passed2 is False
    assert "source/day cap" in reason2.lower()
    stats = fw.get_stats()
    assert stats["rejected_source_cap"] == 1
    assert stats["source_signal_counts"][f"copy_trade:{trader}"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_canary_mode_tightens_position_limit(mock_db):
    """Canary mode should force max_positions down to canary max."""
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "ETH", "side": "long", "size": 1, "entry_price": 3000, "leverage": 1},
        {"coin": "SOL", "side": "long", "size": 1, "entry_price": 100, "leverage": 1},
    ]
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_positions": 8,
            "canary_mode": True,
            "canary_max_positions": 2,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    passed, reason = fw.validate(MockSignal(coin="BTC", confidence=0.8))
    assert passed is False
    assert "max positions" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_rejects_paused_source_policy(mock_db):
    """Allocator-paused sources should be blocked before consuming capacity."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "agent_scorer": _FakeScorer({"status": "paused", "blocked": True}),
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(confidence=0.9)
    signal.source = "strategy"

    passed, reason = fw.validate(signal)

    assert passed is False
    assert "allocator paused" in reason.lower()
    assert fw.get_stats()["rejected_source_policy"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_derisks_degraded_sources_and_uses_policy_cap(mock_db):
    """Degraded sources should trade smaller and respect the tighter policy cap."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_signals_per_source_per_day": 2,
            "agent_scorer": _FakeScorer(
                {
                    "status": "degraded",
                    "max_signals_per_day": 1,
                    "size_multiplier": 0.5,
                    "min_confidence": 0.55,
                    "dynamic_weight": 0.18,
                    "recent_pnl": -25.0,
                }
            ),
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    first = MockSignal(coin="BTC", confidence=0.60, size=0.2, position_pct=0.10)
    first.source = "strategy"
    second = MockSignal(coin="ETH", confidence=0.60, size=0.2, position_pct=0.10)
    second.source = "strategy"

    passed1, _ = fw.validate(first)
    passed2, reason2 = fw.validate(second)

    assert passed1 is True
    assert first.size == 0.1
    assert first.position_pct == 0.05
    assert passed2 is False
    assert "source/day cap" in reason2.lower()


@patch("src.signals.decision_firewall.db")
def test_a_missing_optional_forecast_input_does_not_count_against_the_trade(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    class _PartialForecaster:
        def predict_regime(self, coin):
            return {
                "signal": 0.0,
                "regime": "neutral",
                "confidence": 0.1,
                "components": {},
                "active_inputs": ["funding_slope", "imbalance"],
                "active_input_count": 2,
                "partial_signal": True,
                "partial_inputs": ["polymarket"],
            }

    fw = DecisionFirewall(
        {
            "min_confidence": 0.3,
            "forecaster": _PartialForecaster(),
            "enable_predictive_derisk": True,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(confidence=0.5)

    passed, reason = fw.validate(signal)

    # Polymarket, options flow and Arkham are optional inputs of the forecast.  One of them being away makes the
    # forecast weaker, not the trade; halving every confidence meant that nothing could pass as long as it lasted.
    assert passed is True, reason
    assert signal.confidence == 0.5


@patch("src.signals.decision_firewall.db")
def test_firewall_blocks_on_active_event_risk(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "event_scanner": _FakeEventScanner(
                {"block_new_entries": True, "size_multiplier": 1.0, "reasons": ["Outage at Coinbase: API"]}
            ),
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )

    passed, reason = fw.validate(MockSignal(confidence=0.8))

    assert passed is False
    assert reason == "Event risk: Outage at Coinbase: API"
    assert fw.get_stats()["rejected_event_risk"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_derisks_on_upcoming_event_window(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "min_confidence": 0.3,
            "event_scanner": _FakeEventScanner(
                {"block_new_entries": False, "size_multiplier": 0.5, "reasons": ["Consumer Price Index at 13:30 UTC"]}
            ),
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(confidence=0.8, size=0.2, position_pct=0.1)

    passed, reason = fw.validate(signal)

    assert passed is True
    assert reason == "approved"
    assert signal.confidence == 0.8
    assert signal.size == 0.1
    assert signal.position_pct == 0.05


@patch("src.signals.decision_firewall.db")
def test_firewall_blocks_shorts_when_recent_shorts_are_bad(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"side": "short", "pnl": -0.7, "metadata": "{}"},
        {"side": "short", "pnl": -0.4, "metadata": "{}"},
        {"side": "short", "pnl": -0.2, "metadata": "{}"},
        {"side": "short", "pnl": 0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "short_hardening_enabled": True,
            "short_hardening_min_closed_trades": 4,
            "short_hardening_block_win_rate": 0.35,
            "short_hardening_block_net_pnl": -1.0,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="short", confidence=0.8)

    passed, reason = fw.validate(signal)

    assert passed is False
    assert "underperforming" in reason.lower()
    assert fw.get_stats()["rejected_side_policy"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_blocks_longs_when_recent_longs_are_bad(mock_db):
    """Mirror of the short-hardening blocking test. Without long_hardening,
    the bot was running 88-90% long because losing longs faced no equivalent
    gate. With this gate, a streak of losing longs blocks new long entries
    the same way losing shorts have always blocked new shorts.
    """
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"side": "long", "pnl": -0.7, "metadata": "{}"},
        {"side": "long", "pnl": -0.4, "metadata": "{}"},
        {"side": "long", "pnl": -0.2, "metadata": "{}"},
        {"side": "long", "pnl": 0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "long_hardening_enabled": True,
            "long_hardening_min_closed_trades": 4,
            "long_hardening_block_win_rate": 0.35,
            "long_hardening_block_net_pnl": -1.0,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="long", confidence=0.8)

    passed, reason = fw.validate(signal)

    assert passed is False
    assert "underperforming" in reason.lower()
    assert fw.get_stats()["rejected_side_policy"] == 1


@patch("src.signals.decision_firewall.db")
def test_firewall_long_hardening_can_be_disabled(mock_db):
    """Disabling long_hardening must not also disable short_hardening — and
    a healthy long signal must pass through cleanly when the gate is off."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"side": "long", "pnl": -0.7, "metadata": "{}"},
        {"side": "long", "pnl": -0.4, "metadata": "{}"},
        {"side": "long", "pnl": -0.2, "metadata": "{}"},
        {"side": "long", "pnl": 0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "long_hardening_enabled": False,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="long", confidence=0.8)
    passed, _ = fw.validate(signal)
    assert passed is True


@patch("src.signals.decision_firewall.db")
def test_firewall_long_hardening_degrades_size_when_recent_longs_are_marginal(mock_db):
    """Marginal-but-not-blocked recent longs should reduce size+confidence,
    mirroring what short_hardening does in the degraded state."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    # 5 trades, 2 wins -> WR 40%. Net PnL slightly negative but above
    # block_net_pnl=-1.0. degrade_win_rate=0.48 catches this; block_win_rate=
    # 0.35 does not.
    mock_db.get_paper_trade_history.return_value = [
        {"side": "long", "pnl": +0.2, "metadata": "{}"},
        {"side": "long", "pnl": -0.3, "metadata": "{}"},
        {"side": "long", "pnl": +0.1, "metadata": "{}"},
        {"side": "long", "pnl": -0.2, "metadata": "{}"},
        {"side": "long", "pnl": -0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "long_hardening_enabled": True,
            "long_hardening_min_closed_trades": 4,
            "long_hardening_degrade_win_rate": 0.48,
            "long_hardening_block_win_rate": 0.30,
            "long_hardening_block_net_pnl": -5.0,
            "long_hardening_confidence_multiplier": 0.80,
            "long_hardening_size_multiplier": 0.50,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="long", confidence=0.80, size=0.2, position_pct=0.1)
    passed, _ = fw.validate(signal)
    assert passed is True
    # Confidence and size halved/0.8x'd by the degrade path.
    assert signal.confidence == pytest.approx(0.80 * 0.80)
    assert signal.size == pytest.approx(0.2 * 0.50)
    assert signal.position_pct == pytest.approx(0.1 * 0.50)


@patch("src.signals.decision_firewall.db")
def test_firewall_allows_high_confidence_shorts_in_bearish_regime(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"side": "short", "pnl": -0.7, "metadata": "{}"},
        {"side": "short", "pnl": -0.4, "metadata": "{}"},
        {"side": "short", "pnl": -0.2, "metadata": "{}"},
        {"side": "short", "pnl": 0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "short_hardening_enabled": True,
            "short_hardening_min_closed_trades": 4,
            "short_hardening_block_win_rate": 0.35,
            "short_hardening_block_net_pnl": -1.0,
            "short_hardening_block_override_enabled": True,
            "short_hardening_block_override_min_confidence": 0.70,
            "short_hardening_block_override_min_regime_confidence": 0.60,
            "short_hardening_block_override_size_multiplier": 0.35,
            "short_hardening_confidence_multiplier": 0.80,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="short", confidence=0.85, size=0.2, position_pct=0.1)

    passed, reason = fw.validate(
        signal,
        regime_data=_own("trending_down", sure=0.75),
    )

    assert passed is True
    assert reason == "approved"
    assert signal.confidence == pytest.approx(0.68)
    assert signal.size == pytest.approx(0.07)
    assert signal.position_pct == pytest.approx(0.035)
    assert signal.context["short_side_policy_override"]["status"] == "override"


@patch("src.signals.decision_firewall.db")
def test_firewall_market_adaptive_override_allows_scoped_short_block(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"coin": "BTC", "side": "short", "pnl": -0.7, "metadata": {"source_key": "test:momentum"}},
        {"coin": "BTC", "side": "short", "pnl": -0.4, "metadata": {"source_key": "test:momentum"}},
        {"coin": "BTC", "side": "short", "pnl": -0.2, "metadata": {"source_key": "test:momentum"}},
        {"coin": "BTC", "side": "short", "pnl": 0.1, "metadata": {"source_key": "test:momentum"}},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "short_hardening_enabled": True,
            "short_hardening_min_closed_trades": 4,
            "short_hardening_block_win_rate": 0.35,
            "short_hardening_block_net_pnl": -1.0,
            "short_hardening_source_guard_enabled": True,
            "short_hardening_source_min_closed_trades": 3,
            "short_hardening_source_block_net_pnl": -0.25,
            "short_hardening_coin_guard_enabled": True,
            "short_hardening_coin_min_closed_trades": 4,
            "short_hardening_coin_block_net_pnl": -0.25,
            "short_hardening_block_override_enabled": True,
            "short_hardening_block_override_min_confidence": 0.70,
            "short_hardening_block_override_min_regime_confidence": 0.60,
            "short_hardening_block_override_size_multiplier": 0.35,
            "short_hardening_market_adaptive_scoped_size_multiplier": 0.25,
            "short_hardening_confidence_multiplier": 0.80,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="short", confidence=0.85, size=0.2, position_pct=0.1)

    passed, reason = fw.validate(
        signal,
        regime_data={
            "overall_regime": "trending_down",
            "overall_confidence": 0.75,
            "per_coin": {
                "BTC": {
                    "regime": "trending_down",
                    "confidence": 0.82,
                    "momentum": -0.012,
                    "trend_direction": -0.01,
                }
            },
        },
    )

    assert passed is True
    assert reason == "approved"
    assert signal.size == pytest.approx(0.05)
    assert signal.position_pct == pytest.approx(0.025)
    assert signal.context["short_side_policy_override"]["scope"] == "scoped"
    assert signal.context["short_side_policy_override"]["market_alignment"]["source"] == "coin:BTC"


@patch("src.signals.decision_firewall.db")
def test_firewall_derisks_shorts_when_recent_shorts_need_caution(mock_db):
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 10000}
    mock_db.get_paper_trade_history.return_value = [
        {"side": "short", "pnl": -0.3, "metadata": "{}"},
        {"side": "short", "pnl": -0.2, "metadata": "{}"},
        {"side": "short", "pnl": 0.4, "metadata": "{}"},
        {"side": "short", "pnl": -0.1, "metadata": "{}"},
    ]
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "short_hardening_enabled": True,
            "short_hardening_min_closed_trades": 4,
            "short_hardening_degrade_win_rate": 0.45,
            "short_hardening_block_win_rate": 0.20,
            "short_hardening_block_net_pnl": -5.0,
            "short_hardening_confidence_multiplier": 0.75,
            "short_hardening_size_multiplier": 0.5,
            "min_confidence": 0.3,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
        }
    )
    signal = MockSignal(side_val="short", confidence=0.8, size=0.2, position_pct=0.1)

    passed, reason = fw.validate(signal)

    assert passed is True
    assert reason == "approved"
    assert signal.confidence == pytest.approx(0.6)
    assert signal.size == 0.1
    assert signal.position_pct == 0.05


# ─────────────────────────────────────────────────────────────────
# AUDIT M1 — aggregate margin cap is an independent, leverage-agnostic
# capital-at-risk check that runs alongside the legacy leveraged-notional
# exposure cap.  These tests cover:
#   - margin cap rejects when exposure cap would allow
#   - exposure cap rejects when margin cap would allow
#   - disabling margin cap (<=0) reverts to legacy-only behavior
#   - both caps approved = signal approved
# ─────────────────────────────────────────────────────────────────


@patch("src.signals.decision_firewall.db")
def test_firewall_margin_cap_rejects_when_notional_cap_allows(mock_db):
    """High-leverage signal: notional cap passes, margin cap blocks."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    # Generous notional cap (200%), strict margin cap (10%).
    # Signal with size=7, price=$100, leverage=5:
    #   - leveraged notional = 7 × 100 × 5 = 3500 → 350% → blows notional cap
    # So instead pick size=3 at 5x leverage:
    #   - leveraged notional = 3 × 100 × 5 = 1500 → 150% (fits 200% cap)
    #   - margin            = 3 × 100 / 5 = 60    →  6% (fits 10% cap)
    # Then size=6 at 5x leverage:
    #   - leveraged notional = 6 × 100 × 5 = 3000 → 300% (fails 200%)
    # To isolate margin cap we need exposure cap forgiving AND margin cap tight.
    fw = DecisionFirewall(
        {
            "max_aggregate_exposure": 10.0,      # effectively disabled
            "max_aggregate_margin_pct": 0.10,    # 10% margin cap
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "min_confidence": 0.2,
        }
    )

    # Size=3 @ $100 @ 5x lev → notional=300, margin=60 → 60/1000 = 6% (passes)
    ok_signal = MockSignal(
        coin="BTC", confidence=0.8,
        size=3.0, entry_price=100.0, leverage=5, position_pct=0.0,
    )
    passed, reason = fw.validate(ok_signal)
    assert passed is True, f"Expected approval, got: {reason}"

    # Size=6 @ $100 @ 5x lev → notional=600, margin=120 → 120/1000 = 12% (fails 10%)
    # With NO existing positions to add to.  Exposure = 600/1000 = 60% (fits 1000% cap).
    mock_db.get_open_paper_trades.return_value = []  # reset — no persisted positions
    big_signal = MockSignal(
        coin="ETH", confidence=0.8,
        size=6.0, entry_price=100.0, leverage=5, position_pct=0.0,
    )
    passed, reason = fw.validate(big_signal)
    assert passed is False
    assert "aggregate margin" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_notional_cap_still_rejects_when_margin_cap_allows(mock_db):
    """Low-leverage high-notional signal: margin cap passes, notional cap blocks."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    # Tight notional cap (50% leveraged), generous margin cap (80%).
    # Size=7 @ $100 @ 1x lev → notional (leveraged) = 700, margin = 700
    #   700/1000 = 70% → fails 50% exposure cap
    #   700/1000 = 70% → fits 80% margin cap
    fw = DecisionFirewall(
        {
            "max_aggregate_exposure": 0.50,
            "max_aggregate_margin_pct": 0.80,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "min_confidence": 0.2,
        }
    )
    signal = MockSignal(
        coin="BTC", confidence=0.8,
        size=7.0, entry_price=100.0, leverage=1, position_pct=0.0,
    )
    passed, reason = fw.validate(signal)
    assert passed is False
    assert "aggregate exposure" in reason.lower()
    # The margin-cap branch should NOT appear in the rejection reason.
    assert "aggregate margin" not in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_firewall_margin_cap_disabled_when_nonpositive(mock_db):
    """max_aggregate_margin_pct <= 0 turns off the margin cap entirely."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_aggregate_exposure": 10.0,      # effectively disabled
            "max_aggregate_margin_pct": 0.0,     # disabled via 0
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "min_confidence": 0.2,
        }
    )
    # size=9 @ $100 @ 5x lev → margin 180 (18% of balance).  With cap=0, allowed.
    signal = MockSignal(
        coin="BTC", confidence=0.8,
        size=9.0, entry_price=100.0, leverage=5, position_pct=0.0,
    )
    passed, reason = fw.validate(signal)
    assert passed is True, f"Expected approval with margin cap disabled, got: {reason}"


@patch("src.signals.decision_firewall.db")
def test_firewall_both_caps_approve_signal(mock_db):
    """Both caps satisfied → signal is approved."""
    mock_db.get_open_paper_trades.return_value = []
    mock_db.get_paper_account.return_value = {"balance": 1000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "max_aggregate_exposure": 1.50,
            "max_aggregate_margin_pct": 0.60,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "min_confidence": 0.2,
        }
    )
    # size=2 @ $100 @ 3x lev → notional 600 (60% of balance), margin 67 (6.7%)
    signal = MockSignal(
        coin="BTC", confidence=0.8,
        size=2.0, entry_price=100.0, leverage=3, position_pct=0.0,
    )
    passed, reason = fw.validate(signal)
    assert passed is True, f"Expected approval, got: {reason}"


@patch("src.signals.decision_firewall.db")
def test_firewall_margin_cap_aggregates_over_existing_positions(mock_db):
    """Margin cap must sum across already-open positions (per-position margin)."""
    mock_db.get_paper_account.return_value = {"balance": 1000}
    mock_db.audit_log = MagicMock()

    from src.signals.decision_firewall import DecisionFirewall

    # Three existing 5x-leveraged positions, each with margin = 20 (= 2%),
    # leveraged notional = 500 each → total leveraged notional = 1500.
    # Margin cap = 40% → total margin budget = 400.
    mock_db.get_open_paper_trades.return_value = [
        {"coin": "BTC", "side": "long", "size": 1, "entry_price": 100, "leverage": 5},
        {"coin": "ETH", "side": "long", "size": 1, "entry_price": 100, "leverage": 5},
        {"coin": "SOL", "side": "long", "size": 1, "entry_price": 100, "leverage": 5},
    ]

    # Exposure cap set very loose (100.0 = 10000% of balance) so the leveraged-
    # notional guard won't fire — we isolate the margin-cap behavior.
    fw = DecisionFirewall(
        {
            "max_aggregate_exposure": 100.0,      # effectively disabled
            "max_aggregate_margin_pct": 0.40,
            "max_positions": 8,
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "min_confidence": 0.2,
        }
    )
    # Candidate 1: size=2.5 @ 5x → margin 50 (5%).  Total projected = 60 + 50 = 110 (11%) → passes 40%.
    small = MockSignal(
        coin="DOGE", confidence=0.8,
        size=2.5, entry_price=100.0, leverage=5, position_pct=0.0,
    )
    passed, reason = fw.validate(small)
    assert passed is True, f"Expected approval, got: {reason}"

    # Candidate 2: size=20 @ 5x → margin 400 (40%).  Total projected = 60 + 400 = 460 (46%) → fails 40%.
    big = MockSignal(
        coin="AVAX", confidence=0.8,
        size=20.0, entry_price=100.0, leverage=5, position_pct=0.0,
    )
    passed, reason = fw.validate(big)
    assert passed is False
    assert "aggregate margin" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_side_imbalance_guard_blocks_low_confidence_same_side(mock_db):
    mock_db.get_paper_trade_history.return_value = [
        {"side": "long"} for _ in range(12)
    ]
    mock_db.get_open_paper_trades.return_value = []

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "entry_location_filter_enabled": False,
            "cooldown_seconds": 0,
            "same_side_cooldown_seconds": 0,
            "min_confidence": 0.40,
            "side_imbalance_max_share": 0.80,
            "side_imbalance_confidence_bump": 0.15,
            "side_imbalance_min_samples": 10,
        }
    )
    signal = MockSignal(confidence=0.50, side_val="long", size=1.0, entry_price=100)

    passed, reason = fw.validate(
        signal,
        open_positions=[],
        account_balance=1_000_000,
        dry_run=True,
    )

    assert passed is False
    assert "side imbalance" in reason.lower()


@patch("src.signals.decision_firewall.db")
def test_side_imbalance_guard_derisks_high_confidence_same_side(mock_db):
    mock_db.get_paper_trade_history.return_value = [
        {"side": "long"} for _ in range(12)
    ]
    mock_db.get_open_paper_trades.return_value = []

    from src.signals.decision_firewall import DecisionFirewall

    fw = DecisionFirewall(
        {
            "enable_predictive_derisk": False,
            "funding_risk_enabled": False,
            "entry_location_filter_enabled": False,
            "cooldown_seconds": 0,
            "same_side_cooldown_seconds": 0,
            "max_aggregate_exposure": 100.0,
            "min_confidence": 0.40,
            "side_imbalance_max_share": 0.80,
            "side_imbalance_confidence_bump": 0.15,
            "side_imbalance_min_samples": 10,
            "side_imbalance_size_multiplier": 0.50,
        }
    )
    signal = MockSignal(confidence=0.75, side_val="long", size=1.0, entry_price=100)

    passed, reason = fw.validate(
        signal,
        open_positions=[],
        account_balance=1_000_000,
        dry_run=True,
    )

    assert passed is True
    assert reason == "approved"
    assert signal.size == pytest.approx(0.5)
    assert signal.position_pct == pytest.approx(0.025)
