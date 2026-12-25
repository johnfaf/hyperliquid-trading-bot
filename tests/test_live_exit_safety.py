"""Live exits must keep working when prices jump, stops trail, or storage and APIs fail.

The venue is faked at the HTTP boundary (``api_manager.post``), so the real
order building, journaling, classification and retry code runs in every test.
"""
import sqlite3
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import config
from src.core.cycles import fast_cycle
from src.trading import live_trader as live_trader_module
from src.trading.live_trader import LiveTrader

ENTRY = 100.0
LEVERAGE = 5.0


class AllowAllFirewall:
    def validate(self, signal, **kwargs):
        return True, "ok"


class Venue:
    """One-coin exchange: resting reduce-only triggers, IOC fills, and switchable outages."""

    def __init__(self, size=1.0, coin="ETH"):
        self.coin = coin
        self.price = ENTRY
        self.size = size  # signed: positive long, negative short
        self.entry = ENTRY
        self.orders = {}
        self.submitted = []
        self.down = set()
        self.next_oid = 100
        self.calls = []

    @property
    def side(self):
        return "long" if self.size > 0 else "short"

    def stops(self):
        return sorted(float(o["triggerPx"]) for o in self.orders.values() if o["orderType"] == "Stop Market")

    def rest(self, kind, trigger, *, size=None, side=None):
        self.next_oid += 1
        closing = side or ("A" if self.size > 0 else "B")
        above = (closing == "A") == (kind == "tp")
        self.orders[self.next_oid] = {
            "coin": self.coin, "oid": self.next_oid, "side": closing, "isTrigger": True, "isPositionTpsl": False,
            "reduceOnly": True, "orderType": "Stop Market" if kind == "sl" else "Take Profit Market",
            "sz": str(size or abs(self.size)), "origSz": str(size or abs(self.size)), "triggerPx": str(trigger),
            "triggerCondition": f"Price {'above' if above else 'below'} {trigger}",
        }
        return self.next_oid

    def post(self, payload, **kwargs):
        kind = payload.get("type") or payload["action"]["type"]
        self.calls.append(kind)
        if kind in self.down:
            return None
        if kind == "allMids":
            return {self.coin: str(self.price)}
        if kind == "clearinghouseState":
            position = {"coin": self.coin, "szi": str(self.size), "entryPx": str(self.entry),
                        "leverage": {"type": "cross", "value": LEVERAGE}}
            return {"assetPositions": [{"position": position}] if self.size else []}
        if kind in {"frontendOpenOrders", "openOrders"}:
            return [dict(order) for order in self.orders.values()]
        if kind == "cancel":
            gone = self.orders.pop(payload["action"]["cancels"][0]["o"], None)
            return self._reply("success" if gone else {"error": "unknown order"})
        if kind == "order":
            return self._order(payload["action"]["orders"][0])
        return []

    @staticmethod
    def _reply(status):
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [status]}}}

    def _order(self, order):
        self.submitted.append(order)
        trigger = order["t"].get("trigger")
        if trigger:
            side = "B" if order["b"] else "A"
            return self._reply({"resting": {"oid": self.rest(
                trigger["tpsl"], float(trigger["triggerPx"]), size=float(order["s"]), side=side)}})
        limit, quantity = float(order["p"]), float(order["s"])
        if (limit < self.price) if order["b"] else (limit > self.price):
            return self._reply({"error": "Order could not immediately match against any resting orders."})
        if order["r"]:
            if not self.size or (self.size > 0) == order["b"]:
                return self._reply({"error": "Reduce only order would increase position."})
            quantity = min(quantity, abs(self.size))
        self.size = round(self.size + (quantity if order["b"] else -quantity), 8)
        self.next_oid += 1
        return self._reply({"filled": {"oid": self.next_oid, "totalSz": str(quantity), "avgPx": str(self.price)}})


class Clock:
    """Stands in for the ``time`` module inside live_trader, so cycles are minutes apart."""

    def __init__(self):
        self.now = float(int(time.time()))

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live_trader_module, "time", clock)
    return clock


@pytest.fixture
def make(monkeypatch, tmp_path, clock):
    def credentials(self):
        self.signer = type("Signer", (), {
            "address": "0x" + "1" * 40, "sign_action": lambda self, *a, **kw: {"r": "0x1", "s": "0x2", "v": 27},
        })()
        self.agent_wallet_address = self.signer.address
        self.public_address = "0x" + "2" * 40
        self.status_reason = "credentials_loaded"

    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(LiveTrader, "_load_credentials", credentials)
    monkeypatch.setattr(LiveTrader, "_load_asset_index_map", lambda self: None)
    monkeypatch.setattr(LiveTrader, "reconcile_positions", lambda self: None)
    monkeypatch.setattr("src.notifications.telegram_bot.is_configured", lambda: False)

    def build(size=1.0, coin="ETH"):
        venue = Venue(size, coin)
        trader = LiveTrader(firewall=AllowAllFirewall(), dry_run=False, max_order_usd=1_000_000)
        trader.api_manager = venue
        trader.asset_index_map = {coin: 1}
        trader.sz_decimals_map = {coin: 4}
        trader.regime_reversal_manager = None
        return trader, venue

    return build


@pytest.fixture
def shadow(monkeypatch):
    """The paper trade whose metadata carries the live stop between cycles."""
    def attach(trader, venue):
        trade = {
            "id": 1, "coin": venue.coin, "side": venue.side, "entry_price": venue.entry, "size": abs(venue.size),
            "leverage": LEVERAGE, "opened_at": datetime.now(timezone.utc).isoformat(),
            "metadata": {"risk_policy": {
                "stop_roe_pct": 0.05, "take_profit_roe_pct": 0.60, "reward_multiple": 12.0, "time_limit_hours": 18.0,
                "breakeven_at_r": 1.0, "breakeven_buffer_roe_pct": 0.005, "trail_after_r": 1.5,
                "trailing_enabled": True, "trailing_distance_roe_pct": 0.0375,
            }},
        }

        def record(trades, *, stop_loss=None, take_profit=None, metadata_updates=None):
            trade["metadata"].update(metadata_updates or {})

        monkeypatch.setattr("src.trading.live_trader.db.get_open_paper_trades", lambda: [trade])
        monkeypatch.setattr(trader, "_update_shadow_trade_risk_levels", record)
        return trade
    return attach


def establish_baseline(trader):
    assert trader._get_mid_price("ETH") == ENTRY
    assert trader._get_mid_price("ETH") == ENTRY


# --- 1. A large move must not block an exit -------------------------------------------------

@pytest.mark.parametrize("size", [1.0, -1.0])
@pytest.mark.parametrize("price", [60.0, 88.0, 112.0, 150.0])
def test_close_position_works_after_a_move_over_ten_percent(make, size, price):
    trader, venue = make(size)
    establish_baseline(trader)
    venue.price = price

    result = trader.close_position("ETH")

    assert trader._is_order_result_success(result), result
    assert venue.size == 0
    assert [order["r"] for order in venue.submitted] == [True]


def test_close_position_uses_last_accepted_price_when_prices_are_unavailable(make):
    trader, venue = make()
    establish_baseline(trader)
    venue.down.add("allMids")

    assert trader._is_order_result_success(trader.close_position("ETH"))
    assert venue.size == 0


@pytest.mark.parametrize("size,bad_price", [(1.0, 1000.0), (-1.0, 1.0)])
def test_corrupt_price_cannot_make_a_close_unfillable(make, monkeypatch, size, bad_price):
    trader, venue = make(size)
    establish_baseline(trader)
    real_post = venue.post
    monkeypatch.setattr(venue, "post", lambda payload, **kw: (
        {"ETH": str(bad_price)} if payload.get("type") == "allMids" else real_post(payload, **kw)))

    assert trader._is_order_result_success(trader.close_position("ETH"))
    assert venue.size == 0


def test_new_entries_still_reject_an_unconfirmed_price_jump(make):
    trader, venue = make()
    establish_baseline(trader)
    venue.price = 88.0

    result = trader.place_market_order("ETH", "buy", 1.0)

    assert not trader._is_order_result_success(result)
    assert venue.submitted == []


def test_new_price_level_needs_two_independent_matching_samples(make, clock):
    trader, venue = make()
    establish_baseline(trader)
    venue.price = 88.0
    assert trader._get_mid_price("ETH") is None
    clock.now += 4  # Inside the price cache lifetime: possibly the same bad response again.
    assert trader._get_mid_price("ETH") is None
    clock.now += 30
    assert trader._get_mid_price("ETH") == 88.0
    venue.price = 90.0
    assert trader._get_mid_price("ETH") == 90.0


def test_isolated_bad_prices_never_become_the_new_level(make, clock):
    trader, venue = make()
    establish_baseline(trader)
    for price, accepted in ((50.0, False), (100.0, True), (50.0, False), (20.0, False), (101.0, True)):
        venue.price = price
        clock.now += 60
        assert (trader._get_mid_price("ETH") == price) is accepted, price
    clock.now += 60
    venue.price = 50.0
    assert trader._get_mid_price("ETH") is None
    clock.now += 7200  # An old sample is not confirmation of a new one.
    assert trader._get_mid_price("ETH") is None


# --- 2. Live stops only ever tighten --------------------------------------------------------

@pytest.mark.parametrize("size", [1.0, -1.0])
def test_trailing_stop_never_loosens_when_price_pulls_back(make, shadow, clock, size):
    trader, venue = make(size)
    shadow(trader, venue)
    direction = 1 if size > 0 else -1
    seen = []
    for move in (0, 1.0, 1.8, 3.0, 4.0, 3.6, 3.3, 3.31, 4.5, 4.0):
        venue.price = ENTRY + direction * move
        clock.now += 60
        trader.manage_open_positions()
        assert len(venue.stops()) == 1
        seen.append(venue.stops()[0] * direction)

    assert seen == sorted(seen)
    assert seen[0] == pytest.approx(direction * (ENTRY - direction * 1.0))
    assert seen[-1] == pytest.approx(direction * (ENTRY + direction * 4.5) * (1 - direction * 0.0075), rel=1e-3)


def test_held_stop_is_not_replaced_every_cycle(make, shadow, clock):
    trader, venue = make()
    shadow(trader, venue)
    for price in (100.0, 104.0):
        venue.price = price
        clock.now += 60
        trader.manage_open_positions()
    orders = len(venue.submitted)

    for price in (103.9, 103.7, 103.5, 103.3):
        venue.price = price
        clock.now += 60
        assert trader.manage_open_positions()["skipped"] == 1

    assert len(venue.submitted) == orders


@pytest.mark.parametrize("outage", ["rejected_jump", "no_prices"])
def test_trailing_stop_survives_an_unusable_price(make, shadow, clock, outage):
    trader, venue = make()
    shadow(trader, venue)
    for price in (100.0, 100.0, 104.0):
        venue.price = price
        clock.now += 60
        trader.manage_open_positions()
    locked = venue.stops()
    assert locked[0] > ENTRY

    if outage == "no_prices":
        venue.down.add("allMids")
    venue.price = 116.0
    trader.manage_open_positions()

    assert venue.stops() == locked


@pytest.mark.parametrize("coin", ["ETH", "kPEPE"])
def test_exchange_stop_wins_when_local_record_is_missing(make, shadow, clock, coin):
    trader, venue = make(coin=coin)
    trade = shadow(trader, venue)
    for price in (100.0, 104.0):
        venue.price = price
        clock.now += 60
        trader.manage_open_positions()
    locked = venue.stops()
    trade["metadata"].pop("live_risk_state")  # e.g. the database write after placement was lost
    venue.price = 103.5
    clock.now += 60

    trader.manage_open_positions()

    assert venue.stops() == locked


def test_stop_is_left_alone_when_open_orders_cannot_be_read(make, shadow, clock):
    trader, venue = make()
    trade = shadow(trader, venue)
    for price in (100.0, 104.0):
        venue.price = price
        clock.now += 60
        trader.manage_open_positions()
    locked, orders = venue.stops(), len(venue.submitted)
    trade["metadata"].pop("live_risk_state")
    venue.down |= {"frontendOpenOrders", "openOrders"}
    venue.price = 103.5

    assert trader.manage_open_positions()["failed"] == 1
    assert venue.stops() == locked and len(venue.submitted) == orders


def test_stop_recorded_for_an_older_position_is_not_reused(make, shadow):
    trader, venue = make()
    trade = shadow(trader, venue)
    trade["metadata"]["live_risk_state"] = {
        "stop_loss": 103.2, "take_profit": 112.0, "entry_price": 98.0, "updated_at": trade["opened_at"],
    }

    trader.manage_open_positions()

    assert venue.stops() == [99.0]


# --- 3. The protection sweep must not undo a profit-locking stop ----------------------------

@pytest.mark.parametrize("size,stop,take_profit,price", [
    (1.0, 103.2, 112.0, 104.0), (1.0, 100.0, 112.0, 101.0), (-1.0, 96.8, 88.0, 96.0),
])
@pytest.mark.parametrize("price_available", [True, False])
def test_sweep_keeps_a_stop_that_locks_in_profit(make, size, stop, take_profit, price, price_available):
    trader, venue = make(size)
    venue.price = price
    venue.rest("sl", stop)
    venue.rest("tp", take_profit)
    if not price_available:
        venue.down.add("allMids")

    summary = trader.protect_orphaned_positions()

    assert venue.stops() == [stop]
    assert (summary["skipped"], summary["stale_cancelled"], venue.submitted) == (1, 0, [])


def test_sweep_keeps_the_tightest_of_two_stops(make):
    trader, venue = make()
    venue.price = 104.0
    venue.rest("sl", 103.2)
    venue.rest("sl", 97.0)
    venue.rest("tp", 112.0)

    trader.protect_orphaned_positions()

    assert venue.stops() == [103.2]


def test_sweep_still_replaces_a_stop_the_market_has_already_passed(make):
    trader, venue = make()
    venue.price = 104.0
    venue.rest("sl", 110.0)  # Should have fired long ago, so it is not protecting anything.
    venue.rest("tp", 112.0)

    trader.protect_orphaned_positions()

    assert venue.stops() == [97.0]


def test_trailing_and_sweep_together_never_loosen_the_stop(make, shadow, clock):
    trader, venue = make()
    shadow(trader, venue)
    stops = []
    for step in range(60):
        venue.price = round(ENTRY + (0.1 * step if step <= 45 else 4.5 - 0.05 * (step - 45)), 4)
        clock.now += 60
        trader.manage_open_positions()
        if step % 5 == 0:
            trader.audit_live_order_hygiene(repair=True)
        assert len(venue.stops()) == 1
        stops += venue.stops()

    assert stops == sorted(stops)
    assert stops[-1] > 103.5


# --- 4. Local storage failures must not stop an exit ----------------------------------------

def break_journal(monkeypatch, method):
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr(f"src.trading.order_journal.OrderJournal.{method}", fail)


@pytest.mark.parametrize("method", ["__init__", "reserve", "observe"])
def test_exit_is_sent_and_reported_when_the_journal_fails(make, monkeypatch, method, caplog):
    trader, venue = make()
    break_journal(monkeypatch, method)

    result = trader.close_position("ETH")

    assert trader._is_order_result_success(result), result
    assert venue.size == 0
    assert "without a journal record" in caplog.text


@pytest.mark.parametrize("method", ["__init__", "reserve"])
def test_stop_and_target_are_placed_when_the_journal_fails(make, monkeypatch, method):
    trader, venue = make()
    break_journal(monkeypatch, method)

    assert trader.protect_orphaned_positions()["protected"] == 1
    assert venue.stops() == [97.0]


@pytest.mark.parametrize("method", ["__init__", "reserve"])
def test_entry_is_still_refused_when_the_journal_fails(make, monkeypatch, method):
    trader, venue = make(0.0)
    monkeypatch.setattr("src.data.decision_coverage.entry_allowed", lambda: True)
    monkeypatch.setattr(trader, "check_daily_loss", lambda refresh_from_fills=True: False)
    monkeypatch.setattr(trader, "ensure_exchange_leverage", lambda *a, **kw: {"status": "success"})
    trader.max_position_size = 1_000
    break_journal(monkeypatch, method)

    result = trader.place_market_order("ETH", "buy", 1.0)

    assert not trader._is_order_result_success(result)
    assert venue.submitted == [] and venue.size == 0


def test_exit_without_a_journal_still_needs_a_clear_exchange_answer(make, monkeypatch):
    trader, venue = make()
    break_journal(monkeypatch, "reserve")
    monkeypatch.setattr(venue, "_order", lambda order: {"status": "ok"})

    assert trader.close_position("ETH")["reason"] == "submission_unknown"


def test_risk_management_continues_past_a_failed_database_write(make, shadow, monkeypatch):
    trader, venue = make()
    write = LiveTrader._update_shadow_trade_risk_levels
    shadow(trader, venue)
    monkeypatch.setattr(trader, "_update_shadow_trade_risk_levels", write.__get__(trader))

    def fail():
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr("src.trading.live_trader.db.get_connection", fail)

    summary = trader.manage_open_positions()

    assert (summary["status"], summary["updated"]) == ("ok", 1)
    assert venue.stops() == [99.0]


# --- 5. Emergency close must not give up on one failed request -------------------------------

def fail_requests(monkeypatch, venue, kind, count):
    real_post, remaining = venue.post, [count]

    def post(payload, **kwargs):
        if payload.get("type") == kind and remaining[0] > 0:
            remaining[0] -= 1
            return None
        return real_post(payload, **kwargs)
    monkeypatch.setattr(venue, "post", post)


def test_emergency_close_retries_a_failed_positions_request(make, monkeypatch):
    trader, venue = make()
    fail_requests(monkeypatch, venue, "clearinghouseState", 1)

    results = trader.emergency_close_all()

    assert venue.size == 0
    assert [trader._is_order_result_success(result) for result in results] == [True]
    assert trader.kill_switch_active is True


@pytest.mark.parametrize("size", [1.0, -1.0])
def test_emergency_close_uses_last_known_positions_when_the_info_api_is_down(make, monkeypatch, size):
    alerts = []
    monkeypatch.setattr("src.notifications.telegram_bot.notify_emergency_close_incomplete",
                        lambda detail: alerts.append(detail))
    trader, venue = make(size)
    establish_baseline(trader)
    assert trader.get_positions(force_fresh=True)
    venue.down |= {"clearinghouseState", "allMids", "frontendOpenOrders", "openOrders"}

    trader.emergency_close_all()

    assert venue.size == 0
    assert all(order["r"] is True for order in venue.submitted)
    assert len(alerts) == 1  # Closed, but nobody could confirm it, so the operator must be told.


def test_emergency_close_does_not_wait_on_a_hanging_positions_request(make, monkeypatch, clock):
    trader, venue = make()
    trader.get_positions(force_fresh=True)
    real_post = venue.post
    waited = []

    def post(payload, **kwargs):
        if payload.get("type") == "clearinghouseState":
            if not venue.submitted:
                waited.append(payload)
            clock.now += 40
            return None
        return real_post(payload, **kwargs)
    monkeypatch.setattr(venue, "post", post)

    trader.emergency_close_all()

    assert venue.size == 0
    assert len(waited) == 1


def test_emergency_close_alerts_when_it_has_nothing_to_act_on(make, monkeypatch):
    alerts = []
    monkeypatch.setattr("src.notifications.telegram_bot.notify_emergency_close_incomplete",
                        lambda detail: alerts.append(detail))
    trader, venue = make()
    venue.down.add("clearinghouseState")

    assert trader.emergency_close_all() == []
    assert venue.submitted == [] and len(alerts) == 1


def test_emergency_close_survives_kill_switch_and_cancel_failures(make, monkeypatch):
    trader, venue = make()

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(trader, "activate_kill_switch", fail)
    monkeypatch.setattr(trader, "cancel_entry_orders_detailed", fail)

    trader.emergency_close_all()

    assert venue.size == 0


def test_emergency_close_is_quiet_when_already_flat(make, monkeypatch):
    alerts = []
    monkeypatch.setattr("src.notifications.telegram_bot.notify_emergency_close_incomplete",
                        lambda detail: alerts.append(detail))
    trader, venue = make(0.0)

    assert trader.emergency_close_all() == []
    assert alerts == [] and venue.submitted == []


def test_last_known_positions_forget_a_closed_position(make):
    trader, venue = make()
    trader.get_positions(force_fresh=True)
    venue.size = 0
    trader.get_positions(force_fresh=True)
    venue.down.add("clearinghouseState")

    trader.emergency_close_all()

    assert venue.submitted == []


@pytest.mark.parametrize("alert,action", [
    ("notify_emergency_close_incomplete", "check the account"),
    ("notify_entry_cancel_unconfirmed", "check open orders"),
])
def test_operator_alerts_are_escaped_and_actionable(monkeypatch, alert, action):
    from src.notifications import telegram_bot
    sent = []
    monkeypatch.setattr(telegram_bot, "is_configured", lambda: True)
    monkeypatch.setattr(telegram_bot, "_send_message", sent.append)

    getattr(telegram_bot, alert)("Still open: <ETH> 1.0")

    assert "&lt;ETH&gt; 1.0" in sent[0] and action in sent[0]


# --- 6. The kill file must keep cancelling until the exchange confirms -----------------------

class CancelOnlyTrader:
    dry_run = False

    def __init__(self, failures):
        self.failures = failures
        self.attempts = 0

    def activate_kill_switch(self, *args, **kwargs):
        pass

    def cancel_entry_orders_detailed(self):
        self.attempts += 1
        success = self.attempts > self.failures
        return {"success": success, "fetch_succeeded": success, "cancelled_count": int(success), "reason": "test"}


@pytest.fixture
def kill_file(monkeypatch, tmp_path, clock):
    path = tmp_path / "KILL_SWITCH"
    path.write_text("kill", encoding="utf-8")
    monkeypatch.setenv("LIVE_EXTERNAL_KILL_SWITCH_FILE", str(path))
    monkeypatch.setattr(fast_cycle, "time", clock)
    return path


@pytest.fixture
def cancel_alerts(monkeypatch):
    alerts = []
    monkeypatch.setattr("src.notifications.telegram_bot.notify_entry_cancel_unconfirmed", alerts.append)
    return alerts


def test_kill_file_retries_a_failed_cancel_until_confirmed(kill_file, clock):
    trader = CancelOnlyTrader(failures=3)
    container = SimpleNamespace(live_trader=trader)
    times = []
    for _ in range(60):
        before = trader.attempts
        assert fast_cycle.check_file_kill_switch(container) is True
        if trader.attempts > before:
            times.append(clock.now)
        clock.now += 1

    assert trader.attempts == 4
    assert min(later - earlier for earlier, later in zip(times, times[1:])) >= 5  # Never hammers the API.


def test_kill_file_cancels_a_real_resting_entry_once_the_api_recovers(make, kill_file, clock):
    trader, venue = make()
    stop = venue.rest("sl", 97.0)
    entry = venue.rest("sl", 95.0)
    venue.orders[entry].update(isTrigger=False, reduceOnly=False, orderType="Limit", triggerPx="0.0", triggerCondition="N/A")
    container = SimpleNamespace(live_trader=trader)
    venue.down |= {"frontendOpenOrders", "openOrders"}
    fast_cycle.check_file_kill_switch(container)
    assert set(venue.orders) == {stop, entry}

    venue.down.clear()
    clock.now += 10
    fast_cycle.check_file_kill_switch(container)

    assert set(venue.orders) == {stop}


def test_shutdown_keeps_cancelling_until_confirmed(kill_file, cancel_alerts):
    trader = CancelOnlyTrader(failures=3)
    container = SimpleNamespace(live_trader=trader)

    assert fast_cycle.cancel_live_orders_until_confirmed(container, "run_loop_exit", timeout_s=60) is True
    assert trader.attempts == 4 and cancel_alerts == []


def test_shutdown_gives_up_in_time_and_alerts_the_operator(kill_file, cancel_alerts, clock):
    trader = CancelOnlyTrader(failures=10_000)
    container = SimpleNamespace(live_trader=trader)
    started = clock.now

    assert fast_cycle.cancel_live_orders_until_confirmed(container, "run_loop_exit", timeout_s=60) is False
    assert 55 <= clock.now - started <= 60
    assert len(cancel_alerts) == 1


@pytest.mark.parametrize("live_trader", [
    None, SimpleNamespace(dry_run=True), SimpleNamespace(dry_run=False),  # The last cannot tell entries from exits.
])
def test_shutdown_does_not_wait_when_there_is_nothing_it_can_cancel(kill_file, cancel_alerts, clock, live_trader):
    started = clock.now

    fast_cycle.cancel_live_orders_until_confirmed(SimpleNamespace(live_trader=live_trader), "test", timeout_s=60)

    assert clock.now == started and cancel_alerts == []


def test_bot_shutdown_retries_and_records_the_confirmed_cancel(kill_file, cancel_alerts, monkeypatch):
    import main
    bot = main.HyperliquidResearchBot.__new__(main.HyperliquidResearchBot)
    bot.container = SimpleNamespace(live_trader=CancelOnlyTrader(failures=2))
    bot._shutdown_orders_cancelled = False

    bot._cancel_live_orders_for_shutdown("run_loop_exit")

    assert bot.container.live_trader.attempts == 3
    assert bot._shutdown_orders_cancelled is True


# --- 7. Bookkeeping failures must not skip live stop management ------------------------------

@pytest.mark.parametrize("broken", ["paper", "daily_pnl", "reconcile", "manage", "audit", None])
def test_fast_cycle_runs_every_live_exit_step_despite_a_failure(monkeypatch, broken):
    ran = []

    def step(name, result=None):
        def run(*args, **kwargs):
            ran.append(name)
            if name == broken:
                raise sqlite3.OperationalError("database or disk is full")
            return result
        return run

    container = SimpleNamespace(
        paper_trader=SimpleNamespace(check_open_positions=step("paper", [])),
        live_trader=SimpleNamespace(
            snapshot_balance=lambda: None, update_daily_pnl_from_fills=step("daily_pnl"),
            manage_open_positions=step("manage", {}), audit_live_order_hygiene=step("audit", {}),
        ),
        copy_trader=SimpleNamespace(scan_top_traders=step("new_copy_trades", [])),
    )
    monkeypatch.setattr(fast_cycle, "check_file_kill_switch", lambda container: False)
    monkeypatch.setattr(fast_cycle, "is_live_trading_active", lambda container: True)
    monkeypatch.setattr(fast_cycle, "sync_shadow_book_to_live", step("reconcile", []))
    monkeypatch.setattr(fast_cycle, "_scan_whale_trades", lambda container: None)

    fast_cycle.run_fast_cycle(container, cycle_count=5)

    assert ran[:5] == ["paper", "daily_pnl", "reconcile", "manage", "audit"]
    # A broken step still counts towards the kill switch and still stops new trades.
    assert ("new_copy_trades" in ran) is (broken is None)
    assert container._fast_cycle_consecutive_failures == (0 if broken is None else 1)


# --- 8. Exits must work for coins the exchange lists in mixed case ---------------------------

def test_mixed_case_coin_gets_a_trailing_stop(make, shadow, clock):
    trader, venue = make(coin="kPEPE")
    shadow(trader, venue)
    for price in (100.0, 104.0, 103.5):
        venue.price = price
        clock.now += 60
        assert trader.manage_open_positions()["failed"] == 0

    assert venue.stops() == [pytest.approx(103.22)]


def test_mixed_case_coin_is_closed_on_its_time_limit(make, shadow):
    trader, venue = make(coin="kPEPE")
    shadow(trader, venue)["opened_at"] = "2020-01-01T00:00:00+00:00"

    assert trader.manage_open_positions()["closed"] == 1
    assert venue.size == 0


@pytest.mark.parametrize("name", ["kPEPE", "KPEPE", "kpepe"])
def test_close_position_accepts_any_case(make, name):
    trader, venue = make(coin="kPEPE")

    assert trader._is_order_result_success(trader.close_position(name))
    assert venue.size == 0


def test_mixed_case_coin_is_closed_and_cleaned_up_on_a_regime_reversal(make, shadow):
    from src.trading.regime_reversal_manager import RegimeReversalConfig, RegimeReversalManager
    trader, venue = make(coin="kPEPE")
    shadow(trader, venue)["opened_at"] = datetime.now(timezone.utc).isoformat()
    venue.rest("sl", 97.0)
    trader.regime_reversal_manager = RegimeReversalManager(
        RegimeReversalConfig(close_enabled=True, confirm_cycles=1, min_position_age_seconds=0))
    trader.regime_forecaster = SimpleNamespace(
        predict_regime=lambda coin: {"regime": "bearish", "confidence": 0.99, "signal": -0.9})

    assert trader.manage_open_positions()["closed"] == 1
    assert venue.size == 0 and venue.stops() == []


def test_mixed_case_position_is_recognised_as_still_open(make):
    trader, venue = make(coin="kPEPE")

    assert trader._position_still_open_same_side("kPEPE", "long") is True
    assert trader._position_still_open_same_side("kPEPE", "short") is False


def test_optional_regime_flip_exit_handles_mixed_case_coins(make, shadow, monkeypatch):
    from src.trading import regime_flip_exit
    trader, venue = make(coin="kPEPE")
    shadow(trader, venue)["opened_at"] = "2020-01-01T00:00:00+00:00"
    for name, value in (("ENABLED", True), ("DRY_RUN", False), ("MIN_CONSECUTIVE_CYCLES", 1),
                        ("REQUIRE_FORECASTER_AGREE", False)):
        monkeypatch.setattr(config, f"REGIME_FLIP_EXIT_{name}", value)
    monkeypatch.setattr(regime_flip_exit, "_coin_direction", lambda data: data.get("direction", ""))
    monkeypatch.setattr(regime_flip_exit, "_coin_confidence", lambda data: data.get("confidence", 0.0))
    monkeypatch.setattr(regime_flip_exit, "is_live_trading_active", lambda container: True)
    monkeypatch.setattr(regime_flip_exit, "get_live_trader", lambda container: trader)

    regime_flip_exit.evaluate_regime_flip_exits(
        SimpleNamespace(), {"per_coin": {"kPEPE": {"direction": "down", "confidence": 0.95}}})

    assert venue.size == 0


@pytest.mark.parametrize("policy", ["break_even_stop", "trailing_stop", "time_decay_sl"])
def test_optional_stop_policies_handle_mixed_case_coins(make, shadow, monkeypatch, policy):
    import importlib
    module = importlib.import_module(f"src.trading.{policy}")
    trader, venue = make(coin="kPEPE")
    shadow(trader, venue)["opened_at"] = "2020-01-01T00:00:00+00:00"
    venue.price = 104.0
    venue.rest("sl", 97.0)
    monkeypatch.setattr(config, f"{policy.upper()}_ENABLED", True)
    monkeypatch.setattr(config, f"{policy.upper()}_DRY_RUN", False)
    monkeypatch.setattr(module, "get_all_mids", lambda: {"kPEPE": "104.0"})
    monkeypatch.setattr(module, "is_live_trading_active", lambda container: True)
    monkeypatch.setattr(module, "get_live_trader", lambda container: trader)

    getattr(module, f"evaluate_{policy}")(SimpleNamespace())

    assert len(venue.stops()) == 1 and venue.stops()[0] > 97.0
