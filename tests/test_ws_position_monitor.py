import logging
import time

import pytest

from src.notifications.ws_position_monitor import (
    PositionMonitor,
    _TransientWebSocketLibraryLogFilter,
)


def test_default_gap_warn_threshold_is_30s_when_not_overridden(monkeypatch):
    import src.notifications.ws_position_monitor as monitor_module

    monkeypatch.delattr(monitor_module.config, "POSITION_MONITOR_GAP_WARN_S", raising=False)
    monkeypatch.setattr(
        monitor_module.config,
        "POSITION_MONITOR_WATCHDOG_TIMEOUT_S",
        30.0,
        raising=False,
    )

    monitor = monitor_module.PositionMonitor()
    assert monitor._gap_warn_threshold_s == 30.0


def test_watchdog_trigger_uses_transport_activity_and_cooldown():
    monitor = PositionMonitor()
    monitor._connected = True
    monitor._watchdog_timeout_s = 30.0
    monitor._watchdog_reconnect_cooldown_s = 120.0
    monitor._last_ws_activity_time = 80.0
    monitor._last_msg_time = 0.0
    monitor._last_watchdog_reconnect_time = 0.0

    with monitor._lock:
        first_idle = monitor._consume_watchdog_trigger_locked(120.0)
    assert first_idle == 40.0
    assert monitor._last_watchdog_reconnect_time == 120.0

    with monitor._lock:
        second_idle = monitor._consume_watchdog_trigger_locked(150.0)
    assert second_idle is None

    with monitor._lock:
        third_idle = monitor._consume_watchdog_trigger_locked(241.0)
    assert third_idle == 161.0
    assert monitor._last_watchdog_reconnect_time == 241.0


def test_watchdog_uses_last_pong_timestamp_as_activity():
    class _FakeWs:
        def __init__(self, last_pong_tm: float):
            self.last_pong_tm = last_pong_tm

    monitor = PositionMonitor()
    monitor._connected = True
    monitor._watchdog_timeout_s = 30.0
    monitor._watchdog_reconnect_cooldown_s = 120.0
    monitor._last_ws_activity_time = 0.0
    monitor._last_msg_time = 0.0
    monitor._last_watchdog_reconnect_time = 0.0

    ws = _FakeWs(last_pong_tm=200.0)
    with monitor._lock:
        idle = monitor._consume_watchdog_trigger_locked(220.0, ws=ws)
    assert idle is None

    with monitor._lock:
        idle = monitor._consume_watchdog_trigger_locked(241.0, ws=ws)
    assert idle == 41.0


def test_watchdog_respects_startup_grace_window():
    monitor = PositionMonitor()
    monitor._connected = True
    monitor._watchdog_timeout_s = 30.0
    monitor._watchdog_reconnect_cooldown_s = 120.0
    monitor._last_ws_activity_time = 100.0
    monitor._last_msg_time = 100.0
    monitor._last_watchdog_reconnect_time = 0.0
    monitor._watchdog_grace_until = 145.0

    with monitor._lock:
        idle = monitor._consume_watchdog_trigger_locked(140.0)
    assert idle is None

    with monitor._lock:
        idle = monitor._consume_watchdog_trigger_locked(146.0)
    assert idle == 46.0


def test_on_pong_updates_transport_activity(monkeypatch):
    monitor = PositionMonitor()
    monkeypatch.setattr("src.notifications.ws_position_monitor.time.time", lambda: 123.45)
    monitor._on_pong(None, b"")
    assert monitor._last_ws_activity_time == 123.45


def test_on_message_updates_transport_activity_on_non_json_frame(monkeypatch):
    monitor = PositionMonitor()
    monitor._last_msg_time = 100.0
    monitor._gap_warn_threshold_s = 9999.0
    monkeypatch.setattr("src.notifications.ws_position_monitor.time.time", lambda: 130.0)

    monitor._on_message(None, "not-json")

    assert monitor._last_msg_time == 130.0
    assert monitor._last_ws_activity_time == 130.0


def test_transient_ws_close_error_detection_recognizes_inactive():
    assert PositionMonitor._is_transient_ws_close_error(
        "fin=1 opcode=8 data=b'\\x03\\xe8Inactive' - goodbye"
    )


def test_transient_ws_close_error_detection_recognizes_expired():
    assert PositionMonitor._is_transient_ws_close_error(
        "fin=1 opcode=8 data=b'\\x03\\xe8Expired'"
    )


def test_transient_ws_close_error_detection_rejects_generic_error():
    assert not PositionMonitor._is_transient_ws_close_error("ssl cert verify failed")


def test_on_error_reconnects_quickly_for_inactive_active_stream(caplog):
    monitor = PositionMonitor()
    monitor._running = True
    monitor._inactive_rest_only_interval_s = 123.0
    monitor._inactive_active_reconnect_s = 7.0
    monitor._active_position_addresses = {"0x" + "1" * 40}

    with caplog.at_level(logging.INFO):
        monitor._on_error(None, "fin=1 opcode=8 data=b'\\x03\\xe8Inactive' - goodbye")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 7.0
    assert reason == "inactive userEvents stream"
    assert monitor.get_stats()["transport_mode"] == "reconnecting"
    assert "refreshing active subscription" in caplog.text.lower()
    assert "rest-only mode" not in caplog.text.lower()


def test_on_error_uses_rest_only_for_inactive_flat_stream(caplog):
    monitor = PositionMonitor()
    monitor._running = True
    monitor._inactive_rest_only_interval_s = 123.0

    with caplog.at_level(logging.INFO):
        monitor._on_error(None, "fin=1 opcode=8 data=b'\\x03\\xe8Inactive' - goodbye")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 123.0
    assert reason == "inactive userEvents stream"
    assert monitor.get_stats()["transport_mode"] == "rest_only"
    assert "rest-only mode" in caplog.text.lower()


def test_on_error_logs_warning_for_non_transient_error(caplog):
    monitor = PositionMonitor()
    monitor._running = True

    with caplog.at_level(logging.WARNING):
        monitor._on_error(None, "ssl cert verify failed")

    assert "websocket error" in caplog.text.lower()


def test_on_error_expired_requests_fast_reconnect(caplog):
    monitor = PositionMonitor()
    monitor._running = True

    with caplog.at_level(logging.INFO):
        monitor._on_error(None, "fin=1 opcode=8 data=b'\\x03\\xe8Expired'")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 1.0
    assert reason == "expired WebSocket session"
    assert "session expired" in caplog.text.lower()


def test_on_close_inactive_requests_idle_rest_only_wait(caplog):
    monitor = PositionMonitor()
    monitor._running = True
    monitor._inactive_rest_only_interval_s = 321.0
    monitor._subscribed_addresses = {"0x" + "1" * 40}

    with caplog.at_level(logging.INFO):
        monitor._on_close(None, None, "Inactive")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 321.0
    assert reason == "inactive userEvents stream"
    assert monitor._subscribed_addresses == set()
    assert monitor._reconnect_wake_event.is_set() is False
    assert "rest-only mode" in caplog.text.lower()


def test_on_close_inactive_with_active_positions_reconnects_quickly(caplog):
    monitor = PositionMonitor()
    monitor._running = True
    monitor._inactive_rest_only_interval_s = 321.0
    monitor._inactive_active_reconnect_s = 6.0
    monitor._active_position_addresses = {"0x" + "4" * 40}

    with caplog.at_level(logging.INFO):
        monitor._on_close(None, None, "Inactive")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 6.0
    assert reason == "inactive userEvents stream"
    assert monitor.get_stats()["transport_mode"] == "reconnecting"
    assert "refreshing subscription" in caplog.text.lower()


def test_repeated_inactive_active_stream_uses_rest_fallback_window(caplog):
    monitor = PositionMonitor()
    monitor._running = True
    monitor._inactive_active_reconnect_s = 6.0
    monitor._inactive_active_rest_only_after = 2
    monitor._inactive_active_rest_only_s = 120.0
    monitor._active_position_addresses = {"0x" + "4" * 40}

    monitor._on_close(None, None, "Inactive")
    _wait, _reason = monitor._consume_reconnect_wait()

    with caplog.at_level(logging.INFO):
        monitor._on_close(None, None, "Inactive")

    wait, reason = monitor._consume_reconnect_wait()
    assert wait == 120.0
    assert reason == "inactive userEvents stream"
    assert monitor.get_stats()["transport_mode"] == "rest_only"
    assert "parking websocket" in caplog.text.lower()


def test_inactive_active_counter_survives_reconnect_until_real_event(monkeypatch):
    monitor = PositionMonitor()
    address = "0x" + "4" * 40
    monitor._running = True
    monitor._inactive_active_reconnect_s = 6.0
    monitor._inactive_active_rest_only_after = 2
    monitor._inactive_active_rest_only_s = 120.0
    monitor._tracked_addresses = {address}
    monitor._active_position_addresses = {address}
    monitor._position_cache = {
        address: {
            "BTC": {
                "size": 1.0,
                "side": "long",
                "entry_price": 100.0,
                "leverage": 2.0,
                "unrealized_pnl": 0.0,
            }
        }
    }

    monkeypatch.setattr(monitor, "_filter_active_addresses", lambda addresses: (list(addresses), 0))
    monkeypatch.setattr(monitor, "_bootstrap_positions", lambda _address: None)
    monkeypatch.setattr(monitor, "_subscribe_to_address", lambda _address: None)

    monitor._on_close(None, None, "Inactive")
    _wait, _reason = monitor._consume_reconnect_wait()
    monitor._on_open(object())

    assert monitor._consecutive_inactive_active_closes == 1

    monitor._on_close(None, None, "Inactive")
    wait, reason = monitor._consume_reconnect_wait()

    assert wait == 120.0
    assert reason == "inactive userEvents stream"
    assert monitor.get_stats()["transport_mode"] == "rest_only"


def test_note_disconnect_preserves_backoff_for_short_lived_flaps(monkeypatch):
    monitor = PositionMonitor()
    monitor._connected = True
    monitor._connected_since = 100.0
    monitor._reconnect_count = 3
    monitor._stable_connection_reset_s = 180.0

    monkeypatch.setattr("src.notifications.ws_position_monitor.time.time", lambda: 150.0)
    monitor._note_disconnect(transient=True)

    assert monitor._connected is False
    assert monitor._reconnect_count == 3
    assert monitor._transient_disconnects == 1


def test_note_disconnect_resets_backoff_after_stable_connection(monkeypatch):
    monitor = PositionMonitor()
    monitor._connected = True
    monitor._connected_since = 100.0
    monitor._reconnect_count = 3
    monitor._stable_connection_reset_s = 120.0

    monkeypatch.setattr("src.notifications.ws_position_monitor.time.time", lambda: 260.0)
    monitor._note_disconnect(transient=True)

    assert monitor._reconnect_count == 0


def test_rest_reconcile_once_detects_changes_while_disconnected(monkeypatch):
    monitor = PositionMonitor()
    monitor._connected = False
    monitor._tracked_addresses = {"0xabc"}
    monitor._position_cache = {
        "0xabc": {
            "BTC": {
                "size": 1.0,
                "side": "long",
                "entry_price": 100.0,
                "leverage": 2.0,
                "unrealized_pnl": 0.0,
            }
        }
    }
    monitor._mids_cache = {"ETH": 200.0}

    monkeypatch.setattr(
        monitor,
        "_fetch_positions_snapshot",
        lambda address: {
            "BTC": {
                "size": 1.0,
                "side": "long",
                "entry_price": 100.0,
                "leverage": 2.0,
                "unrealized_pnl": 0.0,
            },
            "ETH": {
                "size": 2.0,
                "side": "long",
                "entry_price": 200.0,
                "leverage": 3.0,
                "unrealized_pnl": 0.0,
            },
        },
    )

    emitted = monitor._rest_reconcile_once()

    assert emitted == 1
    signal = monitor.drain_signals()[0]
    assert signal["type"] == "copy_open"
    assert signal["coin"] == "ETH"
    assert monitor.get_stats()["rest_fallback_cycles"] == 1


def test_websocket_library_filter_suppresses_transient_close_frame_errors():
    filt = _TransientWebSocketLibraryLogFilter(PositionMonitor._TRANSIENT_CLOSE_MARKERS)
    transient = logging.LogRecord(
        name="websocket",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="fin=1 opcode=8 data=b'\\x03\\xe8Inactive' - goodbye",
        args=(),
        exc_info=None,
    )
    non_transient = logging.LogRecord(
        name="websocket",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="ssl cert verify failed",
        args=(),
        exc_info=None,
    )

    assert filt.filter(transient) is False
    assert filt.filter(non_transient) is True


def test_on_open_without_active_positions_switches_to_rest_only_mode(monkeypatch):
    monitor = PositionMonitor()
    address = "0x" + "1" * 40
    monitor._tracked_addresses = {address}

    reasons = []
    monkeypatch.setattr(monitor, "_bootstrap_positions", lambda _address: {})
    monkeypatch.setattr(monitor, "_enter_idle_rest_only_mode", lambda reason: reasons.append(reason))

    monitor._on_open(object())

    assert reasons == ["no active tracked positions"]
    assert monitor._subscribed_addresses == set()


def test_rest_reconcile_subscribes_watch_only_trader_when_position_appears(monkeypatch):
    monitor = PositionMonitor()
    address = "0x" + "2" * 40
    monitor._connected = True
    monitor._tracked_addresses = {address}
    monitor._position_cache = {address: {}}  # Seen flat before.
    monitor._subscribed_addresses = set()
    monitor._mids_cache = {"BTC": 100.0}

    subscribed = []
    monkeypatch.setattr(
        monitor,
        "_fetch_positions_snapshot",
        lambda _address: {
            "BTC": {
                "size": 1.0,
                "side": "long",
                "entry_price": 100.0,
                "leverage": 2.0,
                "unrealized_pnl": 0.0,
            }
        },
    )
    monkeypatch.setattr(monitor, "_subscribe_to_address", lambda addr: subscribed.append(addr))

    emitted = monitor._rest_reconcile_once()

    assert emitted == 1
    assert subscribed == [address]


def test_process_user_events_empty_positions_marks_trader_flat_and_idles(monkeypatch):
    monitor = PositionMonitor()
    address = "0x" + "3" * 40
    monitor._connected = True
    monitor._tracked_addresses = {address}
    monitor._subscribed_addresses = {address}
    monitor._active_position_addresses = {address}
    monitor._position_cache = {
        address: {
            "BTC": {
                "size": 1.0,
                "side": "long",
                "entry_price": 100.0,
                "leverage": 2.0,
                "unrealized_pnl": 0.0,
            }
        }
    }

    reasons = []
    monkeypatch.setattr(monitor, "_enter_idle_rest_only_mode", lambda reason: reasons.append(reason))

    monitor._process_user_events({"user": address, "positions": []})

    assert address not in monitor._subscribed_addresses
    assert address not in monitor._active_position_addresses
    assert reasons == ["all tracked positions are flat"]


def test_activity_filter_skips_recently_attempted_empty_wallets():
    """Regression: empty wallets used to be re-bootstrapped on every reconnect
    because `_last_active_ts` was only set when positions were found, leaving
    them in the 'never observed' branch forever."""
    monitor = PositionMonitor()
    monitor._activity_filter_enabled = True
    monitor._activity_lookback_s = 21600.0  # 6h
    monitor._full_refresh_s = 86400.0       # 24h
    monitor._last_full_refresh_ts = time.time()  # within full-refresh window

    addr_active = "0x" + "a" * 40
    addr_empty_recent = "0x" + "b" * 40
    addr_empty_stale = "0x" + "c" * 40
    addr_never_seen = "0x" + "d" * 40

    now = time.time()
    monitor._last_active_ts[addr_active] = now - 60       # active 1min ago
    monitor._last_attempted_ts[addr_active] = now - 60
    monitor._last_attempted_ts[addr_empty_recent] = now - 120     # attempted 2min ago, no pos
    monitor._last_attempted_ts[addr_empty_stale] = now - 30000    # attempted 8h+ ago

    addrs = [addr_active, addr_empty_recent, addr_empty_stale, addr_never_seen]
    kept, skipped = monitor._filter_active_addresses(addrs)

    assert addr_active in kept            # recently active -> include
    assert addr_empty_recent not in kept   # attempted recently, came up empty -> skip
    assert addr_empty_stale in kept       # stale empty -> retry
    assert addr_never_seen in kept        # never tried -> baseline
    assert skipped == 1


def test_bootstrap_records_attempted_timestamp_for_empty_wallets(monkeypatch):
    """The activity filter relies on _last_attempted_ts being set on every
    bootstrap, including ones that came back empty. Otherwise empty wallets
    sit in the 'never seen' branch and get re-bootstrapped every reconnect."""
    monitor = PositionMonitor()
    addr = "0x" + "9" * 40
    monkeypatch.setattr(monitor, "_fetch_positions_snapshot", lambda _a: {})

    monitor._bootstrap_positions(addr)

    assert addr in monitor._last_attempted_ts
    assert addr not in monitor._last_active_ts
    assert addr not in monitor._active_position_addresses


# --- a wallet we could not look up has not closed its positions --------------------------

WALLET = "0x" + "ab" * 20
LOOKUP_FAILS = None
LOOKUP_CRASHES = ConnectionError("down")
FLAT = {"positions": []}


def _holding(*coins, size=1.0):
    return {"positions": [
        {"coin": coin, "side": "long", "size": size, "entry_price": 100.0, "leverage": 3, "unrealized_pnl": 0}
        for coin in coins
    ]}


@pytest.fixture
def watched(monkeypatch):
    """A monitor following one wallet, with the exchange's replies scripted in order."""
    monitor = PositionMonitor()
    monitor._running = True
    monitor._tracked_addresses = {WALLET}
    replies = []

    def reply(_address):
        answer = replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr("src.notifications.ws_position_monitor.hl.get_user_state", reply)

    class Socket:
        def send(self, _message):
            pass

        def close(self):
            pass
    monitor._ws = Socket()

    def connect(answer):
        replies.append(answer)
        monitor._on_open(monitor._ws)
        return [(s["type"], s["coin"]) for s in monitor.drain_signals()]

    def disconnect():
        monitor._note_disconnect(transient=True)
        monitor._reconnect_count = 1

    def poll(answer):
        replies.append(answer)
        monitor._rest_reconcile_once()
        asked = not replies
        replies.clear()
        return [(s["type"], s["coin"]) for s in monitor.drain_signals()] if asked else "not asked"

    monitor.connect, monitor.disconnect, monitor.poll = connect, disconnect, poll
    return monitor


@pytest.mark.parametrize("failure", [LOOKUP_FAILS, LOOKUP_CRASHES])
def test_failed_poll_is_not_an_exit(watched, failure):
    watched.connect(_holding("BTC", "ETH"))
    watched.disconnect()

    assert watched.poll(failure) == []
    assert watched.poll(_holding("BTC", "ETH")) == []
    assert watched.poll(failure) == []
    assert watched.poll(_holding("ETH")) == [("copy_close", "BTC")]   # A real exit still counts.
    assert watched.poll(FLAT) == [("copy_close", "ETH")]


@pytest.mark.parametrize("failure", [LOOKUP_FAILS, LOOKUP_CRASHES])
def test_failed_lookup_while_reconnecting_keeps_known_positions(watched, failure):
    watched.connect(_holding("BTC"))
    watched.disconnect()

    assert watched.connect(failure) == []
    assert watched.poll(_holding("BTC")) == []          # Asked again soon, and nothing had changed.
    watched.disconnect()
    assert watched.connect(failure) == []
    assert watched.poll(FLAT) == [("copy_close", "BTC")]


def test_exit_during_a_disconnect_is_reported_on_reconnect(watched):
    watched.connect(_holding("BTC", "ETH"))
    watched.disconnect()

    assert sorted(watched.connect(_holding("ETH", "SOL"))) == [("copy_close", "BTC"), ("copy_open", "SOL")]


@pytest.mark.parametrize("failure", [LOOKUP_FAILS, LOOKUP_CRASHES])
def test_first_successful_look_is_only_a_starting_point(watched, failure):
    """If the first lookup fails, positions the wallet already had must not look newly opened."""
    assert watched.connect(failure) == []
    assert watched.poll(failure) == []
    assert watched.poll(_holding("BTC")) == []           # Retried at once, not after hours.
    assert watched.poll(_holding("BTC", "ETH")) == [("copy_open", "ETH")]


def test_flat_wallet_found_after_a_failed_start_is_not_polled_nonstop(watched):
    watched.connect(LOOKUP_FAILS)
    assert watched.poll(FLAT) == []
    assert watched.poll(FLAT) == "not asked"


def test_wallet_that_became_active_later_is_still_polled(watched):
    watched._last_full_refresh_ts = time.time()
    watched.connect(FLAT)
    watched._process_user_events({"user": WALLET, "positions": [{"coin": "BTC", "szi": "1", "entryPx": "100"}]})
    assert [s["type"] for s in watched.drain_signals()] == ["copy_open"]
    watched.disconnect()

    assert watched.poll(FLAT) == [("copy_close", "BTC")]


def test_looking_again_at_a_flat_wallet_counts_as_a_new_attempt(watched):
    watched.connect(FLAT)
    watched._last_attempted_ts[WALLET] = time.time() - 30_000
    watched.disconnect()
    watched.connect(FLAT)

    assert time.time() - watched._last_attempted_ts[WALLET] < 60


def test_one_crashing_lookup_does_not_stop_the_other_wallets(watched, monkeypatch):
    others = {f"0x{n:040x}" for n in range(1, 6)}
    watched._tracked_addresses |= others
    asked = []

    def crash(address):
        asked.append(address)
        raise LOOKUP_CRASHES
    monkeypatch.setattr("src.notifications.ws_position_monitor.hl.get_user_state", crash)
    watched._rest_reconcile_once()

    assert set(asked) == others | {WALLET}
    assert watched.get_stats()["failed_lookups"] == 6


def test_slow_old_lookup_does_not_undo_a_newer_one(watched, monkeypatch):
    watched.connect(_holding("BTC"))
    watched.disconnect()

    def slow(_address):
        monkeypatch.setattr("src.notifications.ws_position_monitor.hl.get_user_state", lambda _a: FLAT)
        watched._bootstrap_positions(WALLET)            # Another thread asks later but hears back first.
        return _holding("BTC")
    monkeypatch.setattr("src.notifications.ws_position_monitor.hl.get_user_state", slow)
    watched._rest_reconcile_once()

    assert [s["type"] for s in watched.drain_signals()] == ["copy_close"]
    assert watched._position_cache[WALLET] == {}


def test_failed_lookups_are_visible_but_not_repeated_in_the_log(watched, caplog):
    watched.connect(_holding("BTC"))
    watched.disconnect()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            watched.poll(LOOKUP_FAILS)

    assert watched.get_stats()["failed_lookups"] == 1
    assert len([r for r in caplog.records if "could not look up" in r.message]) == 1
    watched.poll(_holding("BTC"))
    assert watched.get_stats()["failed_lookups"] == 0


def test_failed_lookup_does_not_close_the_copied_trade(watched, monkeypatch):
    """From the wallet monitor all the way to the copy trader's own position."""
    from src.trading.copy_trader import CopyTrader
    trader = CopyTrader.__new__(CopyTrader)
    trade = {"id": 7, "coin": "BTC", "metadata": {"is_copy_trade": True, "source_trader": WALLET}}
    closed = []
    monkeypatch.setattr(trader, "_close_trade", lambda trade, **_kwargs: closed.append(trade["id"]) or {"trade_id": 7})

    def act():
        for signal in watched.drain_signals():
            trader._close_copy_trades(signal, [trade], {"BTC": 100.0})
    watched.connect(_holding("BTC"))
    watched.disconnect()
    for answer, expected in ((LOOKUP_FAILS, []), (FLAT, [7])):
        monkeypatch.setattr("src.notifications.ws_position_monitor.hl.get_user_state", lambda _a, answer=answer: answer)
        watched._rest_reconcile_once()
        act()
        assert closed == expected
