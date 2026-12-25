"""Wallets outside the copy trader's scan are followed through the live feed and one-minute checks."""
import asyncio
import gc
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

import config
from src.core.cycles import fast_cycle
from src.notifications import ws_position_monitor as module
from src.notifications.ws_position_monitor import PositionMonitor, _TransientWebSocketLibraryLogFilter
from src.trading.copy_trader import CopyTrader

WALLET = "0x" + "ab" * 20
FLAT = {"positions": []}
LOOKUP_FAILS = None
LOOKUP_CRASHES = ConnectionError("down")
FAILURES = pytest.mark.parametrize("failure", [LOOKUP_FAILS, LOOKUP_CRASHES])


def address(n):
    return f"0x{n:040x}"


def row(n_or_address, **extra):
    wallet = n_or_address if isinstance(n_or_address, str) else address(n_or_address)
    return {"address": wallet, "win_rate": 0.6, "trade_count": 50, "total_pnl": 1_000.0, **extra}


def holding(*coins, side="long", size=1.0):
    return {"positions": [
        {"coin": coin, "side": side, "size": size, "entry_price": 100.0, "leverage": 3, "unrealized_pnl": 0}
        for coin in coins
    ]}


def fills(wallet=WALLET, **extra):
    return json.dumps({"channel": "userFills", "data": {
        "user": wallet, "fills": [{"coin": "BTC", "px": "100", "sz": "1", "side": "B", "dir": "Open Long"}], **extra}})


@pytest.fixture
def exchange(monkeypatch):
    """Positions by wallet, the lookups made, and a clock that tests move themselves."""
    state = SimpleNamespace(now=1_000.0, holds={}, asked=[])

    def get_user_state(wallet, *, force_fresh=False):
        assert force_fresh, "a cached answer can predate the trade that prompted the look"
        state.asked.append(wallet)
        answer = state.holds.get(wallet, FLAT)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(module.hl, "get_user_state", get_user_state)
    monkeypatch.setattr(module.hl, "get_all_mids", lambda: {"BTC": "100", "ETH": "100", "SOL": "100"})
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", False)
    return state


@pytest.fixture
def monitor(exchange):
    """A monitor following one wallet; ``after`` moves time, then returns what the bot would act on."""
    monitor = PositionMonitor(CopyTrader()._detect_position_changes)
    monitor._running = True
    monitor.follow([row(WALLET)])

    def after(seconds, holds=...):
        if holds is not ...:
            exchange.holds[WALLET] = holds
        exchange.asked.clear()
        exchange.now += seconds
        monitor._look_at_due_wallets()
        return [(s["type"], s["coin"]) for s in monitor.drain_signals()]
    monitor.after = after
    return monitor


# --- checking wallets -------------------------------------------------------------------------

def test_every_wallet_is_checked_each_minute_without_the_feed(monitor, exchange):
    assert monitor.after(1, holding("BTC")) == []                       # It already held this: not a new trade.
    assert monitor.after(30, holding("BTC", "ETH")) == [] and exchange.asked == []
    assert monitor.after(30) == [("copy_open", "ETH")]
    assert monitor.after(60, holding("ETH")) == [("copy_close", "BTC")]
    assert monitor.after(60, holding("ETH", side="short")) == [("copy_flip", "ETH")]
    assert monitor.after(60, FLAT) == [("copy_close", "ETH")]
    assert monitor.after(60) == []


def test_fill_on_the_feed_prompts_a_check_at_once(monitor, exchange):
    monitor.after(1, FLAT)
    exchange.now += 20
    monitor._on_message(None, fills())
    assert monitor.after(0, holding("BTC")) == [] and exchange.asked == []   # The exchange needs a moment.
    assert monitor.after(1) == [("copy_open", "BTC")]
    assert monitor.after(20) == [] and exchange.asked == []                  # Nothing more until the next fill.


def test_busy_wallet_is_checked_at_most_every_ten_seconds(monitor, exchange):
    monitor.after(1, FLAT)
    looks = 0
    for _ in range(200):   # Fills never pause long enough for the last one to settle.
        monitor._on_message(None, fills())
        monitor.after(0.5)
        looks += len(exchange.asked)
    assert looks == 10


@pytest.mark.parametrize("message", [
    "Websocket connection established.", "[]", "{}", '{"channel": "pong"}', '{"channel": "userFills", "data": null}',
    fills(isSnapshot=True), fills(address(5)), json.dumps({"channel": "userFills", "data": {"user": WALLET, "fills": []}}),
    json.dumps({"channel": "subscriptionResponse", "data": {"method": "subscribe"}}),
])
def test_messages_that_are_not_new_fills_are_ignored(monitor, exchange, message):
    monitor.after(1, FLAT)
    monitor._on_message(None, message)
    monitor.after(20)
    assert exchange.asked == [] and monitor.get_stats()["feed_fills"] == 0


def test_errors_from_the_feed_are_logged(monitor, caplog):
    monitor._on_message(None, json.dumps({"channel": "error", "data": "Cannot track more than 10 total users."}))
    assert "Cannot track more than 10" in caplog.text


# --- a wallet we could not look up has not closed its positions ---------------------------------

@FAILURES
def test_failed_lookup_is_not_an_exit(monitor, exchange, failure):
    monitor.after(1, holding("BTC", "ETH"))
    assert monitor.after(60, failure) == []
    assert monitor.after(5) == [] and exchange.asked == []
    assert monitor.after(5, holding("BTC", "ETH")) == [] and exchange.asked == [WALLET]   # Asked again soon.
    assert monitor.after(60, failure) == []
    assert monitor.after(10, holding("ETH")) == [("copy_close", "BTC")]                   # A real exit still counts.


@FAILURES
def test_first_successful_look_is_only_a_starting_point(monitor, failure):
    assert monitor.after(1, failure) == []
    assert monitor.after(10, holding("BTC")) == []
    assert monitor.after(60, holding("BTC", "ETH")) == [("copy_open", "ETH")]


@FAILURES
def test_fill_is_not_forgotten_when_the_lookup_fails(monitor, failure):
    monitor.after(1, FLAT)
    monitor.after(20)
    monitor._on_message(None, fills())
    assert monitor.after(1, failure) == []
    assert monitor.after(10, holding("BTC")) == [("copy_open", "BTC")]


def test_fill_during_a_lookup_prompts_another(monitor, exchange, monkeypatch):
    monitor.after(1, FLAT)

    def slow(_wallet, force_fresh):
        monitor._on_message(None, fills())   # It trades just after the exchange took our snapshot.
        return FLAT
    with monkeypatch.context() as patch:
        patch.setattr(module.hl, "get_user_state", slow)
        assert monitor.after(60) == []
    assert monitor.after(10, holding("BTC")) == [("copy_open", "BTC")]


def test_one_crashing_lookup_does_not_stop_the_others(monitor, exchange):
    monitor.follow([row(n) for n in range(1, 6)])
    exchange.holds = {address(n): LOOKUP_CRASHES for n in range(1, 6)}
    monitor.after(1)
    assert exchange.asked == [address(n) for n in range(1, 6)]


def test_long_outage_is_reported_once(monitor, caplog):
    monitor.after(1, holding("BTC"))
    with caplog.at_level(logging.WARNING):
        for _ in range(60):
            monitor.after(10, LOOKUP_FAILS)
    assert len([r for r in caplog.records if "could not be looked up" in r.message]) == 1
    assert monitor.get_stats()["unreachable_wallets"] == 1
    monitor.after(10, holding("BTC"))
    assert monitor.get_stats()["unreachable_wallets"] == 0


# --- turning changes into signals ------------------------------------------------------------------

def test_signals_come_from_the_copy_trader_itself(monitor, exchange):
    """Same scoring as scanned wallets, and the whole address."""
    monitor.after(1, FLAT)
    exchange.holds[WALLET] = holding("BTC")
    exchange.now += 60
    monitor._look_at_due_wallets()

    (signal,) = monitor.drain_signals()

    assert signal["source_trader"] == WALLET and signal["price"] == 100.0
    assert signal["confidence"] == CopyTrader()._calculate_signal_confidence("copy_open", 0.6) < 0.85


def test_trade_opened_and_closed_between_cycles_is_not_copied_late(monitor, exchange):
    monitor.after(1, FLAT)
    for held in (holding("BTC"), FLAT):
        exchange.holds[WALLET] = held
        exchange.now += 60
        monitor._look_at_due_wallets()
    assert monitor.drain_signals() == []


def test_change_is_not_lost_when_comparing_fails(monitor, monkeypatch):
    monitor.after(1, FLAT)
    detect = monitor._detect
    monitor._detect = lambda *_args: 1 / 0
    assert monitor.after(60, holding("BTC")) == []
    monitor._detect = detect
    assert monitor.after(0) == [("copy_open", "BTC")]


def test_wallet_followed_only_for_exits_never_opens(monitor):
    monitor.follow([row(WALLET, exits_only=True)])
    monitor.after(1, holding("BTC", "ETH"))
    assert monitor.after(60, holding("BTC", "ETH", "SOL")) == []                                   # Opened
    assert monitor.after(60, holding("BTC", "ETH", "SOL", size=2.0)) == []                         # Added
    assert sorted(monitor.after(60, holding("BTC", "ETH"))) == [
        ("copy_close", "SOL"), ("copy_scale_out", "BTC"), ("copy_scale_out", "ETH")]
    assert sorted(monitor.after(60, holding("BTC", "ETH", side="short"))) == [                     # Left our side
        ("copy_close", "BTC"), ("copy_close", "ETH")]


# --- which wallets are followed -------------------------------------------------------------------

class Socket:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(json.loads(message))

    def close(self):
        self.sent.append("closed")


def test_follow_replaces_the_list_and_stays_within_the_limit(monitor):
    monitor._ws = Socket()
    monitor._on_open(monitor._ws)
    monitor.follow([row(n) for n in range(1, 15)] + [row(1), row("not-an-address")])

    assert list(monitor._wallets) == [address(n) for n in range(1, 11)]
    sent = [(m["method"], m["subscription"]["user"], m["subscription"]["type"]) for m in monitor._ws.sent]
    assert sent[:2] == [("subscribe", WALLET, "userFills"), ("unsubscribe", WALLET, "userFills")]
    assert sent[2:] == [("subscribe", address(n), "userFills") for n in range(1, 11)]
    monitor._ws.sent.clear()
    monitor.follow([row(n) for n in range(1, 11)])
    assert monitor._ws.sent == []


def test_wallet_that_leaves_the_scan_continues_from_what_the_scan_knew(monitor):
    monitor.follow([])
    known = {p["coin"]: p for p in holding("BTC", "ETH")["positions"]}
    monitor.follow([row(WALLET, known_positions=known)])
    assert monitor.after(1, holding("ETH", "SOL")) in (
        [("copy_open", "SOL"), ("copy_close", "BTC")], [("copy_close", "BTC"), ("copy_open", "SOL")])


@pytest.fixture
def book(monkeypatch):
    """Ranked wallets 1..30 and the open paper trades."""
    state = SimpleNamespace(ranked=[row(n) for n in range(1, 31)], trades=[])
    monkeypatch.setattr("src.data.database.get_copyable_traders", lambda **_kwargs: state.ranked)
    monkeypatch.setattr("src.data.database.get_open_paper_trades", lambda: state.trades)
    monkeypatch.setattr(config, "COPY_TRADER_SCAN_TOP_N", 10)
    monkeypatch.setattr(config, "COPY_TRADER_EDGE_RANK_ENABLED", False)
    return state


def copied(n, as_text=False, **extra):
    meta = {"is_copy_trade": True, "source_trader": address(n), **extra}
    return {"coin": "BTC", "side": "long", "metadata": json.dumps(meta) if as_text else meta}


def follows(copy_trader=None):
    chosen = fast_cycle._wallets_to_follow(copy_trader or CopyTrader())
    return [(int(w["address"], 16), bool(w.get("exits_only"))) for w in chosen]


def test_follows_the_wallets_ranked_below_the_scan(book):
    assert follows() == [(n, False) for n in range(11, 21)]


def test_wallets_scanned_by_the_trading_cycle_are_left_to_it(book, monkeypatch):
    monkeypatch.setattr(config, "COPY_TRADER_SCAN_TOP_N", 25)
    assert follows() == [(n, False) for n in range(26, 31)]


def test_wallets_we_hold_copies_from_come_first(book):
    # 3 is scanned, 15 is ranked, 28 has dropped down and 99 is no longer copyable at all.
    book.trades = [copied(3), copied(28), copied(15, as_text=True), copied(99), {"coin": "ETH", "metadata": "{}"},
                   {"coin": "ETH", "metadata": None}, copied(77, is_copy_trade=False)]
    assert follows()[:4] == [(28, True), (15, False), (99, True), (11, False)]
    assert len({n for n, _ in follows()}) == len(follows())


def test_what_the_scan_knew_is_passed_on(book):
    trader, known = CopyTrader(), {"BTC": holding("BTC")["positions"][0]}
    trader._position_cache = {address(12): known, address(99): known}
    book.trades = [copied(99)]
    passed_on = {w["address"]: w["known_positions"] for w in fast_cycle._wallets_to_follow(trader)}
    assert passed_on[address(12)] is known and passed_on[address(99)] is known and passed_on[address(13)] is None


def test_edge_ranking_is_the_scans_own(book, monkeypatch):
    monkeypatch.setattr(config, "COPY_TRADER_EDGE_RANK_ENABLED", True)
    trader = CopyTrader()
    monkeypatch.setattr(trader, "_rank_traders_by_edge", lambda traders, top_n: traders[::-1][:top_n])
    assert follows(trader) == [(n, False) for n in range(20, 10, -1)]


def run_fast_cycle(monkeypatch, container):
    monkeypatch.setattr(fast_cycle, "check_file_kill_switch", lambda _container: False)
    monkeypatch.setattr(fast_cycle, "is_live_trading_active", lambda _container: False)
    monkeypatch.setattr(fast_cycle, "_scan_whale_trades", lambda _container: None)
    monkeypatch.setattr(fast_cycle, "get_execution_open_positions", lambda _container: [])
    fast_cycle.run_fast_cycle(container, 1)


def test_fast_cycle_acts_on_followed_wallets(book, exchange, monkeypatch):
    """A wallet that dropped out of the ranking closes: our copy of it must close within the minute."""
    trader, acted = CopyTrader(), []
    monkeypatch.setattr(trader, "scan_top_traders", lambda top_n: [])
    monkeypatch.setattr(trader, "execute_copy_signals", lambda signals, **_kwargs: acted.extend(signals) or [])
    monitor = PositionMonitor(trader._detect_position_changes)
    container = SimpleNamespace(paper_trader=None, live_trader=None, copy_trader=trader, position_monitor=monitor)
    book.trades = [copied(99)]
    exchange.holds[address(99)] = holding("BTC")
    for held in (holding("BTC"), holding("BTC"), FLAT):
        exchange.holds[address(99)] = held
        run_fast_cycle(monkeypatch, container)
        exchange.now += 60
        monitor._look_at_due_wallets()
    assert acted == []
    run_fast_cycle(monkeypatch, container)

    assert acted == [{"type": "copy_close", "coin": "BTC", "source_trader": address(99)}]
    assert monitor.get_stats()["followed_wallets"] == 10 and monitor.get_stats()["exits_only_wallets"] == 1


def test_trouble_choosing_wallets_does_not_lose_signals_or_stop_the_cycle(book, exchange, monkeypatch):
    trader = CopyTrader()
    monitor = SimpleNamespace(drain_signals=lambda: ["signal"], follow=lambda wallets: 1 / 0)
    assert fast_cycle._followed_wallet_signals(SimpleNamespace(position_monitor=monitor, copy_trader=trader)) == ["signal"]
    assert fast_cycle._followed_wallet_signals(SimpleNamespace(position_monitor=None, copy_trader=trader)) == []


# --- noticing a broken feed ---------------------------------------------------------------------------

def test_feed_that_announces_nothing_is_noticed(monitor, exchange, caplog):
    monitor._ws = Socket()
    monitor._on_open(monitor._ws)
    monitor.after(1, FLAT)
    for held in (holding("BTC"), FLAT, holding("ETH"), FLAT, holding("SOL")):
        monitor.after(60, held)
    assert len([r for r in caplog.records if "feed itself seems broken" in r.message]) == 1
    assert monitor.get_stats()["feed_missed_changes"] == 5


def test_working_or_disconnected_feed_is_not_blamed(monitor, exchange, caplog):
    monitor.after(1, FLAT)
    monitor.after(60, holding("BTC"))                    # Not connected yet.
    monitor._ws = Socket()
    monitor._on_open(monitor._ws)
    monitor.after(60, FLAT)                              # May have happened before connecting.
    for held in (holding("BTC"), FLAT, holding("ETH"), FLAT):
        exchange.now += 30
        monitor._on_message(None, fills())
        monitor.after(1, held)
    assert monitor.get_stats()["feed_missed_changes"] == 0

    for held in (holding("BTC"), FLAT, holding("ETH")):  # Now and then a change slips past a working feed.
        monitor.after(60, held)
    assert monitor.get_stats()["feed_missed_changes"] == 3 and "broken" not in caplog.text


def test_transport_mode_for_the_health_report(monitor, exchange):
    monitor._disconnected_at = exchange.now
    mode = lambda: monitor.get_stats()["transport_mode"]  # noqa: E731
    assert mode() == "reconnecting"
    exchange.now += 121
    assert mode() == "rest_only"
    monitor._on_open(None)
    assert mode() == "websocket"
    monitor._on_close(None, 1000, "Inactive")
    assert mode() == "reconnecting" and "Inactive" in monitor.get_stats()["transport_reason"]
    monitor.follow([])
    assert mode() == "idle"
    monitor.stop()
    assert mode() == "stopped"


def test_websocket_library_filter_suppresses_transient_close_frame_errors():
    filt = _TransientWebSocketLibraryLogFilter(PositionMonitor._TRANSIENT_CLOSE_MARKERS)
    record = lambda text: logging.LogRecord("websocket", logging.ERROR, __file__, 1, text, (), None)  # noqa: E731
    assert filt.filter(record("fin=1 opcode=8 data=b'\\x03\\xe8Inactive' - goodbye")) is False
    assert filt.filter(record("ssl cert verify failed")) is True


# --- the real websocket client against a stand-in for the exchange ---------------------------------------

class Exchange:
    """Follows the documented rules: 10 wallets at most, a snapshot first, quiet connections are closed."""
    QUIET_S = 0.6

    def __init__(self):
        self.users, self.connections, self.pings, self.errors = set(), 0, 0, []
        self.loop, self.ready, self.socket = asyncio.new_event_loop(), threading.Event(), None
        threading.Thread(target=self.loop.run_until_complete, args=(self.serve(),), daemon=True).start()
        assert self.ready.wait(5)

    async def serve(self):
        from websockets.asyncio.server import serve
        self.done = asyncio.Event()
        async with serve(self.client, "127.0.0.1", 0) as server:
            self.port = server.sockets[0].getsockname()[1]
            self.ready.set()
            await self.done.wait()

    async def client(self, socket):
        self.connections += 1
        self.users, self.socket, self.last_sent = set(), socket, time.monotonic()
        closer = asyncio.create_task(self.close_when_quiet(socket))
        await self.send("Websocket connection established.")
        try:
            async for raw in socket:
                message = json.loads(raw)
                if message == {"method": "ping"}:
                    self.pings += 1
                    await self.send({"channel": "pong"})
                    continue
                user = message["subscription"]["user"]
                assert message["subscription"] == {"type": "userFills", "user": user}
                if message["method"] == "unsubscribe":
                    self.users.discard(user)
                elif len(self.users) >= 10:
                    self.errors.append(user)
                    await self.send({"channel": "error", "data": "Cannot track more than 10 total users."})
                else:
                    self.users.add(user)
                    await self.send({"channel": "userFills", "data": {"isSnapshot": True, "user": user, "fills": [{"coin": "OLD"}]}})
        finally:
            closer.cancel()

    async def close_when_quiet(self, socket):
        while time.monotonic() - self.last_sent < self.QUIET_S:
            await asyncio.sleep(0.05)
        await socket.close(1000, "Inactive")

    async def send(self, message):
        self.last_sent = time.monotonic()
        await self.socket.send(message if isinstance(message, str) else json.dumps(message))

    def do(self, coroutine):
        asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(5)

    def stop(self):
        self.loop.call_soon_threadsafe(self.done.set)


def eventually(condition, seconds=8.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def live(monkeypatch):
    pytest.importorskip("websockets.asyncio.server")
    pytest.importorskip("websocket")
    held = {}
    monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", False)
    monkeypatch.setattr(module.hl, "get_user_state", lambda wallet, force_fresh: held.get(wallet, FLAT))
    monkeypatch.setattr(module.hl, "get_all_mids", lambda: {"BTC": "100"})
    monkeypatch.setattr(module, "HEARTBEAT_S", 0.2)
    monkeypatch.setattr(module, "LOOK_GAP_S", 0.1)
    monkeypatch.setattr(module, "SETTLE_S", 0.0)
    monkeypatch.setattr(module, "RECONNECT_S", (0.1,))
    exchange = Exchange()
    monkeypatch.setattr(PositionMonitor, "WS_URL", f"ws://127.0.0.1:{exchange.port}")
    monitor = PositionMonitor(CopyTrader()._detect_position_changes)
    monitor.start()
    gc.disable()   # It would hide connections that we forget to close.
    yield SimpleNamespace(exchange=exchange, monitor=monitor, held=held)
    gc.enable()
    monitor.stop()
    exchange.stop()


def test_live_feed_end_to_end(live):
    exchange, monitor = live.exchange, live.monitor
    monitor.follow([row(n) for n in range(1, 11)])
    assert eventually(lambda: len(exchange.users) == 10)
    assert eventually(lambda: all(w.positions is not None for w in monitor._wallets.values()))

    # A trade is noticed through the feed: the next routine check is a minute away.
    live.held[address(4)] = holding("BTC")
    exchange.do(exchange.send(json.loads(fills(address(4)))))
    seen = []
    assert eventually(lambda: seen.extend(monitor.drain_signals()) or seen)
    assert [(s["type"], s["coin"], s["source_trader"]) for s in seen] == [("copy_open", "BTC", address(4))]

    # Heartbeats keep a quiet connection open well past the exchange's limit.
    time.sleep(exchange.QUIET_S * 2)
    assert exchange.connections == 1 and exchange.pings >= 3 and monitor.get_stats()["transport_mode"] == "websocket"

    # Replacing wallets never exceeds the limit.
    monitor.follow([row(n) for n in range(6, 16)])
    assert eventually(lambda: exchange.users == {address(n) for n in range(6, 16)}) and exchange.errors == []

    # A dropped connection is closed on our side too, and comes back with every wallet.
    exchange.do(exchange.socket.close())
    assert eventually(lambda: exchange.connections == 2 and len(exchange.users) == 10)
    assert monitor.get_stats()["feed_missed_changes"] == 0
