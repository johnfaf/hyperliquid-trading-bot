"""The signal recorder: keeps what each source said, never invents an exit, never disturbs trading."""
import json
import sqlite3
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import config
from scripts import strategy_check as command
from src.backtest.recorded import signal_orders
from src.backtest.simulator import HOUR_MS, Exits
from src.core import clock_provider
from src.data import signal_log

WALLET = "0x" + "ab" * 20
MINUTE = 60_000
T0 = 1_767_225_600_000   # 2026-01-01


class Clock:
    now = T0

    def unix_ms(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(clock_provider, "unix_ms", clock.unix_ms)
    return clock


@pytest.fixture
def log(monkeypatch, tmp_path, clock):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", True)
    monkeypatch.setattr(config, "SIGNAL_LOG_MIN_FREE_MB", 0.0)
    monkeypatch.setattr(signal_log, "_current", None)
    return signal_log.current()


def rows(log, source=None):
    return signal_log.read(log.path, source) if log.path.exists() else []


def position(side="long", size=1.0, entry=100.0):
    return {"side": side, "size": size, "entry_price": entry, "leverage": 3}


# --- the log itself -----------------------------------------------------------------------

def test_signals_are_kept_with_the_time_they_were_known(log, clock):
    signal_log.record("polymarket", [{"coin": "BTC", "side": "buy", "confidence": 0.6, "price": "100", "actor": "Will it?", "why": "odds"}])

    (row,) = rows(log)
    assert (row["observed_ms"], row["source"], row["actor"], row["coin"], row["side"]) == (T0, "polymarket", "Will it?", "BTC", "long")
    assert (row["price"], row["confidence"], row["details"]) == (100.0, 0.6, {"why": "odds"})


def test_signals_without_a_direction_or_coin_are_skipped(log):
    assert signal_log.record("x", [{"coin": "BTC", "side": "NEUTRAL"}, {"side": "long"}, {"coin": "ETH"}]) == 0
    assert rows(log) == []


def test_repeated_event_is_kept_once(log, clock):
    for _ in range(3):
        signal_log.record("whale_trade", [{"coin": "BTC", "side": "buy", "event_key": "a"}])
        clock.now += MINUTE
    # A new event in the same batch as a repeated one is still kept.
    signal_log.record("whale_trade", [{"coin": "BTC", "side": "buy", "event_key": k} for k in "ab"])

    assert [r["observed_ms"] - T0 for r in rows(log)] == [0, 3 * MINUTE]
    assert log.failures == 0


@pytest.mark.parametrize("sql", ["UPDATE signals SET side = 'short'", "DELETE FROM signals"])
def test_history_cannot_be_rewritten(log, sql):
    signal_log.record("x", [{"coin": "BTC", "side": "long"}])
    with sqlite3.connect(log.path) as db, pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute(sql)
    assert rows(log)[0]["side"] == "long"


# --- copied wallets -----------------------------------------------------------------------

def look(clock, positions, minutes=1, **kwargs):
    clock.now += minutes * MINUTE
    return signal_log.observe_wallet("copy_trade", WALLET.upper().replace("0X", "0x"), positions, **kwargs)


def changes(log):
    return [(r["coin"], r["side"], r["details"]["change"]) for r in rows(log, "copy_trade")]


def test_wallet_changes_are_recorded_and_steady_positions_are_not(log, clock):
    look(clock, {"BTC": position()})
    look(clock, {"BTC": position(), "ETH": position("short")})
    for _ in range(5):
        look(clock, {"BTC": position(size=1.1), "ETH": position("short")})
    look(clock, {"BTC": position(size=1.6), "ETH": position("long")})
    look(clock, {"BTC": position(size=0.7), "ETH": position("long")})
    look(clock, {"ETH": position("long")})
    look(clock, {})

    assert changes(log) == [
        ("BTC", "long", "already_open"), ("ETH", "short", "open"), ("BTC", "long", "add"), ("ETH", "long", "flip"),
        ("BTC", "flat", "reduce"), ("BTC", "flat", "close"), ("ETH", "flat", "close"),
    ]
    assert {r["actor"] for r in rows(log)} == {WALLET}


def test_slow_changes_add_up(log, clock):
    for size in (1.0, 1.2, 1.4, 1.55):
        look(clock, {"BTC": position(size=size)})

    assert changes(log)[-1] == ("BTC", "long", "add")
    assert rows(log)[-1]["details"]["previous_size"] == 1.0


def test_restart_continues_from_the_last_known_positions(log, clock, monkeypatch):
    look(clock, {"BTC": position()})
    monkeypatch.setattr(signal_log, "_current", None)
    look(clock, {"BTC": position()}, minutes=30)
    look(clock, {}, minutes=1)

    assert changes(log) == [("BTC", "long", "already_open"), ("BTC", "flat", "close")]


def test_time_unseen_is_recorded(log, clock, monkeypatch):
    look(clock, {})
    monkeypatch.setattr(signal_log, "_current", None)
    look(clock, {"BTC": position()}, minutes=300)

    assert rows(log)[-1]["details"]["unseen_s"] == 300 * 60


def test_an_older_look_cannot_undo_a_newer_one(log, clock):
    look(clock, {"BTC": position()})
    look(clock, {})
    stale = clock.now - 30_000

    assert signal_log.observe_wallet("copy_trade", WALLET, {"BTC": position()}, looked_ms=stale) == 0
    assert changes(log)[-1] == ("BTC", "flat", "close")


def test_simultaneous_looks_record_a_change_once(log, clock):
    look(clock, {})
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for n in range(20):
            clock.now += MINUTE
            held, gate = {"BTC": position()} if n % 2 == 0 else {}, threading.Barrier(4)

            def observe(k):
                gate.wait()
                signal_log.observe_wallet("copy_trade", WALLET, held, looked_ms=clock.now + k)
            threads = [threading.Thread(target=observe, args=(k,)) for k in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(switch)

    assert changes(log) == [("BTC", "long", "open"), ("BTC", "flat", "close")] * 10


def test_change_missed_by_a_failed_write_is_recorded_later(log, clock, monkeypatch):
    look(clock, {"BTC": position()})
    monkeypatch.setattr(config, "SIGNAL_LOG_MIN_FREE_MB", 1e12)
    look(clock, {})
    assert log.failures == 1
    monkeypatch.setattr(config, "SIGNAL_LOG_MIN_FREE_MB", 0.0)
    look(clock, {})

    assert changes(log) == [("BTC", "long", "already_open"), ("BTC", "flat", "close")]


# --- it must never disturb trading ----------------------------------------------------------

@pytest.mark.parametrize("trouble", ["disk", "path", "locked", "off"])
def test_trouble_is_quiet(log, clock, monkeypatch, trouble, caplog):
    holder = None
    if trouble == "disk":
        monkeypatch.setattr(config, "SIGNAL_LOG_MIN_FREE_MB", 1e12)
    elif trouble == "path":
        monkeypatch.setattr(config, "DB_PATH", "/nonexistent/bot.db")
    elif trouble == "locked":
        signal_log.beat()
        holder = sqlite3.connect(log.path)
        holder.execute("BEGIN EXCLUSIVE")
        connect = sqlite3.connect
        monkeypatch.setattr(signal_log.sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "timeout": 0.05}))
    else:
        monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", False)
    for _ in range(3):
        assert signal_log.record("x", [{"coin": "BTC", "side": "long"}]) == 0
        assert signal_log.observe_wallet("copy_trade", WALLET, {"BTC": position()}) == 0
        assert signal_log.daily_roster("copy_trade", list) is False and signal_log.beat() is False
        clock.now += MINUTE

    warnings = [r for r in caplog.records if "NOT being recorded" in r.message]
    assert len(warnings) == (0 if trouble == "off" else 1)   # Said once, not every minute.
    if holder:
        holder.close()


def test_bad_input_is_quiet(log):
    assert signal_log.record("x", [None]) == 0
    assert signal_log.observe_wallet("copy_trade", WALLET, {"BTC": None}) == 0
    assert signal_log.daily_roster("x", lambda: 1 / 0) is False


# --- every source is connected ----------------------------------------------------------------

def test_websocket_monitor_records_wallets_but_not_failed_lookups(log, clock, monkeypatch):
    from src.notifications import ws_position_monitor as module
    monitor = module.PositionMonitor()
    state = {"positions": [{"coin": "BTC", "unrealized_pnl": 0, **position()}]}
    replies = iter([state, None, state, {"positions": []}])
    monkeypatch.setattr(module.hl, "get_user_state", lambda address: next(replies))
    for _ in range(4):
        clock.now += MINUTE
        monitor._fetch_positions_snapshot(WALLET)
    clock.now += MINUTE
    monitor._process_user_events({"user": WALLET, "positions": [{"coin": "ETH", "szi": "-2", "entryPx": "50"}]})

    assert changes(log) == [("BTC", "long", "already_open"), ("BTC", "flat", "close"), ("ETH", "short", "open")]


def test_slow_lookup_does_not_override_a_live_update(log, clock, monkeypatch):
    from src.notifications import ws_position_monitor as module
    monitor = module.PositionMonitor()
    look(clock, {"BTC": position()})
    clock.now += MINUTE

    def slow_reply(address):
        clock.now += 5_000
        monitor._process_user_events({"user": WALLET, "positions": []})   # Closed while we waited.
        clock.now += 5_000
        return {"positions": [{"coin": "BTC", "unrealized_pnl": 0, **position()}]}
    monkeypatch.setattr(module.hl, "get_user_state", slow_reply)
    monitor._fetch_positions_snapshot(WALLET)

    assert changes(log) == [("BTC", "long", "already_open"), ("BTC", "flat", "close")]


def test_fast_cycle_records_the_copy_scan_once_known_and_the_wallet_list(log, clock, monkeypatch):
    from src.core.cycles import fast_cycle
    traders = [{"address": WALLET, "total_pnl": 5, "win_rate": 0.6, "metadata": "large"}, {"address": "0xother", "total_pnl": 1}]
    monkeypatch.setattr("src.data.database.get_copyable_traders", lambda **kwargs: traders)
    trader = SimpleNamespace(_position_cache={WALLET: {"BTC": position()}}, _position_cache_ts={WALLET: (T0 - 5_000) / 1000},
                             scan_top_traders=lambda top_n: [])
    monkeypatch.setattr(fast_cycle, "check_file_kill_switch", lambda container: False)
    monkeypatch.setattr(fast_cycle, "is_live_trading_active", lambda container: False)
    monkeypatch.setattr(fast_cycle, "_scan_whale_trades", lambda container: None)
    container = SimpleNamespace(paper_trader=None, live_trader=None, copy_trader=trader)

    fast_cycle.run_fast_cycle(container, 1)
    fast_cycle.run_fast_cycle(container, 2)

    # The scan began five seconds ago, but its result is known only now.
    assert [r["observed_ms"] for r in rows(log, "copy_trade")] == [T0]
    assert log._wallets[("copy_trade", WALLET)]["seen_ms"] == T0 - 5_000
    with sqlite3.connect(log.path) as db:
        assert db.execute("SELECT cycles FROM recording_days").fetchall() == [(2,)]
        ((members,),) = db.execute("SELECT members FROM wallet_rosters").fetchall()
    assert [(m["rank"], m["watched"], m["address"]) for m in json.loads(members)] == [(1, True, WALLET), (2, False, "0xother")]


def test_golden_wallets_record_positions_and_every_candidate(log, clock, monkeypatch):
    from src.discovery import golden_bridge
    monkeypatch.setattr(golden_bridge, "get_live_golden_wallets", lambda: [{"address": WALLET, "win_rate": 60}])
    monkeypatch.setattr("src.discovery.golden_wallet.get_all_wallet_reports",
                        lambda: [{"address": WALLET, "is_golden": 1, "raw_equity_curve": "x" * 999}, {"address": "0xloser", "is_golden": 0}])
    held = [{"coin": "BTC", **position()}]
    monkeypatch.setattr(golden_bridge.hl, "get_user_state", lambda address: {"positions": list(held)})
    for _ in range(3):
        clock.now += MINUTE
        assert len(golden_bridge.get_golden_copy_signals(mids={"BTC": 101.0})) == 1
    held.clear()
    clock.now += MINUTE
    golden_bridge.get_golden_copy_signals(mids={"BTC": 102.0})

    assert [(r["side"], r["price"]) for r in rows(log, "golden_copy")] == [("long", 101.0), ("flat", 102.0)]
    with sqlite3.connect(log.path) as db:
        ((members,),) = db.execute("SELECT members FROM wallet_rosters").fetchall()
    assert [m["is_golden"] for m in json.loads(members)] == [1, 0] and "equity" not in members


def test_whale_prints_are_recorded_once_even_though_the_scanner_repeats_them(log, clock):
    from src.exchanges.whale_scanner import WhaleScanner
    scanner = WhaleScanner(coins=["BTC"], cache_ttl=0.0)
    whale = {"coin": "BTC", "side": "buy", "price": 100.0, "qty": 5000.0, "notional": 5e5, "timestamp": 1, "exchange": "crypto.com"}
    scanner._get_cryptocom_client = lambda: SimpleNamespace(get_whale_trades=lambda **kwargs: [whale])

    assert [len(scanner.scan_whales()) for _ in range(3)] == [1, 1, 1]

    (row,) = rows(log, "whale_trade")
    assert (row["side"], row["actor"], row["details"]["notional"]) == ("long", "crypto.com", 5e5)


def test_options_flow_is_recorded_even_below_the_trading_threshold(log, monkeypatch):
    from src.data.options_flow import OptionsFlowScanner
    scanner = OptionsFlowScanner()
    monkeypatch.setattr(scanner, "_persist_summary_history", lambda: 0)
    monkeypatch.setattr(scanner, "get_spot_price", lambda ticker: 90_000.0)
    monkeypatch.setattr(scanner, "TRACKED_CURRENCIES", [])
    flow = {"bullish_prints": 3, "bearish_prints": 1, "prints": []}
    monkeypatch.setattr(scanner, "_rebuild_net_flow", lambda: scanner.net_flow.update(
        BTC={**flow, "bullish_notional": 55_000, "bearish_notional": 45_000},
        ETH={**flow, "bullish_notional": 50_000, "bearish_notional": 50_000}))
    monkeypatch.setattr("src.data.options_flow.TRACKED_CURRENCIES", [])

    scanner.scan_flow()

    (row,) = rows(log, "options_flow")   # ETH was perfectly balanced: no direction, no signal.
    assert (row["coin"], row["side"], row["price"], row["confidence"]) == ("BTC", "long", 90_000.0, 0.1)


def test_polymarket_signals_are_recorded_with_their_market(log, monkeypatch):
    from src.data import polymarket_scanner as module
    scanner = module.PolymarketScanner()
    title = "Will Bitcoin reach $200k in 2026?"
    move = SimpleNamespace(market_id="m", smart_money_score=0.5, direction="up", title=title, magnitude=0.1,
                           timeframe="1h", current_probability=0.4, volume_move=9_000.0)
    monkeypatch.setattr(scanner, "scan_markets", lambda: [object()])
    monkeypatch.setattr(scanner, "detect_odds_movements", lambda markets: [move])
    monkeypatch.setattr(scanner, "_market_cache", {"m": object()})

    signals = scanner.generate_signals()

    (row,) = rows(log, "polymarket")
    assert (row["coin"], row["side"], row["actor"]) == (signals[0]["coin"], signals[0]["side"], title)
    assert row["details"]["probability"] == 0.4


def test_liquidation_signals_are_recorded(log, monkeypatch):
    from src.analysis.liquidation_strategy import LiquidationStrategy
    strategy = LiquidationStrategy()
    setup = SimpleNamespace(side="short", confidence=0.7, funding_rate=0.001, oi_change=0.1, price_change=0.05,
                            exhaustion_score=0.6, crowding_score=0.4, setup_type="long_squeeze")
    monkeypatch.setattr(strategy, "analyze", lambda coin, features: setup)

    signal = strategy.generate_signal("SOL", {}, 150.0)

    (row,) = rows(log, "liquidation")
    assert (row["coin"], row["side"], row["price"]) == ("SOL", "short", 150.0)
    assert row["details"]["stop_loss"] == signal["stop_loss"] and signal["source"] == "liquidation_strategy"


def test_llm_filter_verdicts_are_recorded_separately(log, monkeypatch):
    from src.signals.llm_filter import LLMFilter
    llm = LLMFilter()
    verdicts = iter([(True, 0.5, "fine"), (False, 0.0, "Memory block")])
    monkeypatch.setattr(llm, "_decide", lambda signal, context: next(verdicts))
    signal = {"coin": "BTC", "side": "long", "price": 100, "confidence": 0.6, "strategy_type": "momentum"}

    assert [llm.filter(signal, {})[0] for _ in range(2)] == [True, False]

    assert [(r["source"], r["actor"], r["details"]["reason"]) for r in rows(log)] == [
        ("llm_approved", "momentum", "fine"), ("llm_rejected", "momentum", "Memory block")]


# --- from log to verdict ----------------------------------------------------------------------

def test_copied_position_is_held_until_the_wallet_exits(log, clock):
    look(clock, {"SOL": position()})                                     # Already open: when is unknown.
    look(clock, {"SOL": position(), "BTC": position()})                  # +2 min
    look(clock, {"SOL": position(), "BTC": position(size=2.0)}, 10)      # Added
    look(clock, {"SOL": position(), "ETH": position("short")}, 10)       # BTC closed, ETH opened
    look(clock, {}, 60 * 48)                                             # Next look two days later

    orders, skipped = signal_orders(rows(log), ["BTC", "ETH"], Exits(0.05), fraction=0.1)

    assert [(o.coin, o.side, (o.time - T0) // MINUTE, o.exits.max_hold_ms // MINUTE) for o in orders] == [
        ("BTC", 1, 2, 20), ("BTC", 1, 12, 10), ("ETH", -1, 22, 24 * 60)]
    assert skipped == {"position was open before recording started": 1}


def test_unusable_signals_are_left_out_and_counted(log, clock):
    look(clock, {})
    look(clock, {"BTC": position()}, minutes=16)
    signal_log.record("copy_trade", [{"coin": "RARE", "side": "long"}])

    orders, skipped = signal_orders(rows(log), ["BTC"], Exits(0.05), fraction=0.1)

    assert orders == []
    assert skipped == {"wallet had not been seen for over 15 minutes": 1, "no price history for RARE": 1}


@pytest.fixture
def market(tmp_path):
    """Sixty days of BTC and ETH, as the download command stores them."""
    folder, rng, prices = tmp_path / "history", np.random.default_rng(4), {}
    folder.mkdir()
    for coin in ("BTC", "ETH"):
        bars = 288 * 60
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0012, bars)))
        open_ = np.r_[100, close[:-1]]
        settled = T0 + np.arange(0, bars * 300_000, 8 * HOUR_MS)
        np.savez(folder / f"{coin}.npz", time=T0 + np.arange(bars) * 300_000, open=open_, close=close,
                 high=np.maximum(open_, close), low=np.minimum(open_, close), volume=np.ones(bars),
                 funding_time=settled, funding_rate=np.zeros(len(settled)))
        prices[coin] = close
    return folder, prices


def trade_wallet(clock, prices, skill, seed=0):
    """A wallet that opens every four hours and closes two hours later, right with probability ``skill``."""
    rng, start = np.random.default_rng(seed), clock.now
    look(clock, {}, minutes=0)
    for coin, close in prices.items():
        for bar in range(48, len(close) - 48, 48):
            up = close[bar + 24] > close[bar]
            side = "long" if up == (rng.random() < skill) else "short"
            opened = start + bar * 300_000 + 1
            for minutes, held in ((-1, {}), (0, {coin: position(side)}), (120, {})):
                clock.now = opened + minutes * MINUTE
                signal_log.observe_wallet("copy_trade", f"{WALLET}{coin}", held)
    clock.now = start
    signal_log.beat()
    clock.now += 60 * 24 * 60 * MINUTE
    signal_log.beat()


@pytest.mark.parametrize("skill,verdict", [(0.75, "1 of 1 passed"), (0.5, "0 of 1 passed")])
def test_recorded_copy_trades_get_a_verdict(log, clock, market, capsys, skill, verdict):
    folder, prices = market
    trade_wallet(clock, prices, skill)
    options = ["--signals", str(log.path)]

    assert command.main(["recorded", *options]) == 0
    assert "copy_trade" in capsys.readouterr().out
    command.main(["run", "--folder", str(folder), "--strategies", "recorded:copy_trade", "--runs", "100", *options])

    out = capsys.readouterr().out
    assert "2 coins, recorded signals" in out and verdict in out


def test_recorded_command_explains_what_is_missing(log, market, tmp_path):
    folder, _ = market
    with pytest.raises(SystemExit, match="no signal log"):
        command.main(["recorded", "--signals", str(tmp_path / "none.sqlite3")])
    with pytest.raises(SystemExit, match="separately"):
        command.main(["run", "--folder", str(folder), "--strategies", "recorded:x,rsi", "--signals", str(log.path)])
    log._write(lambda db: db.execute("INSERT INTO recording_days VALUES ('2027-01-01', 'b', ?, ?, 1)", (T0 + 10**11, T0 + 10**11)))
    with pytest.raises(SystemExit, match="price history ends 2026-03-02"):
        command.main(["run", "--folder", str(folder), "--strategies", "recorded:x", "--signals", str(log.path)])


def test_status_line_tells_the_truth(log, clock, monkeypatch):
    assert "NOT RECORDING" in signal_log.status_line()
    signal_log.record("polymarket", [{"coin": "BTC", "side": "long"}])
    signal_log.beat()
    assert "polymarket 1; 1 day(s) recorded" in signal_log.status_line()
    monkeypatch.setattr(config, "SIGNAL_LOG_MIN_FREE_MB", 1e12)
    signal_log.beat()
    assert "1 FAILED WRITES" in signal_log.status_line()
    monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", False)
    assert signal_log.status_line().startswith("off")
