from decimal import Decimal
from types import SimpleNamespace

import pytest

from scripts import run_recovery_shadow as shadow
from scripts.audit_builder_fees import audit
from scripts.mainnet_pilot import halt, limits, preflight
from scripts.recovery_mainnet import PAIRS, check_pairs, funding
from src.backtest.lower_turnover import Candle
from src.backtest.portfolio_recovery import (
    CAPITAL, DAY, FEE, HOUR, STEP, WEEK, RecoveryWeek, new_account, plan, settle,
)
from src.backtest.portfolio_selection import Order
from src.trading.live_trader import LiveTrader
from src.trading.live_trader_signing import HyperliquidSigner

W = 1796601600000
USER, AGENT = "0x" + "1" * 40, "0x" + "2" * 40


def market(rate=0., *, fee=FEE, gain=0., hourly=True):
    tape = {u: Candle(100., 100., 100., 100.) for u in range(W, W + WEEK, STEP)}
    tape[W + WEEK - STEP] = Candle(*([100. + gain] * 4))
    rates = {u: rate for u in range(W, W + WEEK, HOUR)}
    return RecoveryWeek(W, {"ETH": tape}, {"ETH": rates}, {"ETH": tape}, hourly=hourly, fee=fee)


def test_charged_both_legs_and_all_hourly_funding_only_once():
    order = Order("ETH", -1, 1., "basis", 7)
    used, fill, up, down = market(.0001, fee=.001117).leg(order, "stress", CAPITAL)
    qty = fill["quantity"]
    assert used == pytest.approx(qty * (1.001117 * fill["entry"] + 1.0007 * fill["spot_entry"]))
    assert .999 * CAPITAL < used <= CAPITAL
    assert fill["funding"] == pytest.approx(-167 * qty * .01)
    assert fill["net"] == pytest.approx(fill["spot_net"] + fill["perp_net"])
    assert up[-1] == pytest.approx(down[-1])
    assert up[-1] == pytest.approx(fill["net"])
    assert fill["net"] == pytest.approx(-sum(fill[k] for k in ("fees", "spread", "slippage", "funding")))
    old = market(.0001, hourly=False).leg(order, "stress", CAPITAL)[1]
    assert old["funding"] == pytest.approx(-20 * old["quantity"] * .01)


def test_partial_recovery_without_erasing_earlier_drawdown():
    book = new_account("rebuild", "stress", [])
    leg = Order("ETH", 1, 1, "direction", 7)
    settle(book, market(gain=-10.), [leg])
    assert book["tier"] == 1
    peak, drawdown = book["peak"], book["dd"]
    state = {"sides": {"ETH": 1}, "breadth": 1, "eth_leads": False,
             "sigma": {"ETH": .02}, "carry": dict.fromkeys(("ETH", "BTC", "SOL"), {"eligible": False})}
    legs = plan(book, W, state)
    assert legs[0].weight == pytest.approx(1 / 6)
    settle(book, market(), [])
    assert book["tier"] == 1
    settle(book, market(gain=5.), legs)
    assert book["tier"] == 2 and book["recoveries"] == 1
    assert book["peak"] == peak and book["dd"] >= drawdown


def test_reserve_can_hold_cash_without_avoiding_hosting():
    book = new_account("reserve", "stress", [W + DAY])
    book["peak"] = 12000
    state = {"sides": {"ETH": 1}, "breadth": 1, "eth_leads": False,
             "sigma": {"ETH": .01}, "carry": dict.fromkeys(("ETH", "BTC", "SOL"), {"eligible": False})}
    assert plan(book, W, state) == []
    settle(book, market(), [])
    assert book["cash"] == 9980 and book["paid"] == 20


def test_no_backfill_or_rewriting_plan(monkeypatch):
    reg = shadow.protocol("1" * 40, W - HOUR)
    cursor = shadow.initial(reg)
    monkeypatch.setattr(shadow, "latest", lambda *_: cursor)
    with pytest.raises(ValueError, match="missed"):
        shadow.tick(None, reg, W + STEP)
    monkeypatch.setattr(shadow.feed, "decision", lambda _: {})
    monkeypatch.setattr(shadow.feed, "complete", lambda *_: market())
    monkeypatch.setattr(shadow, "plan", lambda *_: [])
    shadow.transition(cursor, reg, {"warm": {"w": W}, "elapsed": None})
    assert cursor["due"] == W + WEEK
    cursor["plans"]["combined_off"] = "bad"
    with pytest.raises(ValueError, match="plan"):
        shadow.transition(cursor, reg, {"warm": {"w": W + WEEK}, "elapsed": {"w": W}})


def test_rejects_unconfirmed_spot_or_missing_funding():
    with pytest.raises(ValueError):
        check_pairs({"tokens": [], "universe": []})
    assert set(PAIRS) == {"BTC", "ETH", "SOL"}
    with pytest.raises(ValueError):
        funding({str(W): 0}, W, W + 2 * HOUR)


@pytest.mark.parametrize("action", [
    {"type": "order", "builder": {"b": AGENT, "f": 90}},
    {"type": "order", "orders": [{"builder": None}]},
    {"type": "approveBuilderFee"},
])
def test_no_builder_instructions_reach_signer_or_wire(action):
    trader = LiveTrader.__new__(LiveTrader)
    assert trader._post_order(action)["reason"] == "builder_instruction_blocked"
    with pytest.raises(ValueError, match="builder"):
        HyperliquidSigner.__new__(HyperliquidSigner).sign_action(action, 1)


def test_fee_audit_does_not_attribute_counterparty():
    f = dict(coin="BTC", feeToken="USDC", crossed=True, fee="0.135", builderFee="0.09",
             sz="1", px="100", side="A", oid=1, tid=2, hash="hash")
    data = [f, f, {**f, "hash": "other", "tid": 3}]
    summary = audit(USER, lambda q: data if q["type"] == "userFills" else 90,
                    lambda h: {"hash": h, "user": USER if h == "hash" else AGENT,
                               "action": {"type": "order", "builder": {"b": AGENT, "f": 90}}})
    assert summary["charged"] == 2 and summary["matched_hashes"] == 1
    assert summary["verified_builders"][AGENT]["fills"] == 1
    assert summary["unresolved_fills"] == {"other_account": 1}
    assert Decimal(summary["fee_usdc"]) == Decimal(".27")


def test_pilot_cannot_send_and_preserves_halt(tmp_path):
    venue = SimpleNamespace(network="mainnet", user=USER, agents=lambda: {AGENT},
                            positions=lambda: ({}, 100), assets={"BTC": (0, 5)},
                            book=lambda _: (Decimal("49000"), Decimal("49001")),
                            account=lambda q: {"userRole": {"role": "user"}, "openOrders": [],
                                               "userFees": {"userCrossRate": ".00045"}}[q])
    proposal = dict(capital_usd=100, entry_usd=15, total_loss_usd=2, agent=AGENT, coin="BTC")
    assert "no_agreed_limits" in preflight(venue, None, False)["blockers"]
    normal = preflight(venue, proposal, False)
    assert "no_live_release" in normal["blockers"] and normal["orders_sent"] == 0
    assert not normal["orders_enabled"]
    with pytest.raises(ValueError):
        limits({**proposal, "entry_usd": 101})
    assert "loss_limit" in preflight(venue, proposal, False, pnl=-2)["blockers"]
    halt(tmp_path)
    assert "operator_halt" in preflight(venue, proposal, (tmp_path / "HALT").exists())["blockers"]
