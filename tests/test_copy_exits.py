"""A copy closes once the wallet it came from no longer holds that side, however we learn of it."""
import json
import logging
from types import SimpleNamespace

import pytest

import config
from src.core import clock_provider
from src.data import database as db
from src.notifications import ws_position_monitor
from src.trading import copy_trader as module
from src.trading.copy_trader import CopyTrader

WALLET, OTHER = "0x" + "ab" * 20, "0x" + "cd" * 20


def holds(**sides):
    return {"positions": [
        {"coin": coin, "side": side, "size": 1.0, "entry_price": 100.0, "leverage": 2, "unrealized_pnl": 0}
        for coin, side in sides.items()
    ]}


@pytest.fixture
def world(monkeypatch):
    """One scanned wallet, a real paper account, and prices.  ``minute`` runs one scan and acts on it."""
    db.init_db()
    db.init_paper_account(10_000.0)
    monkeypatch.setattr(config, "SIGNAL_LOG_ENABLED", False)
    state = SimpleNamespace(holds={WALLET: holds()}, prices={"BTC": "100", "ETH": "100", "kPEPE": "100"}, trader=CopyTrader())
    state.trader.max_new_trades_per_cycle = 0
    ranked = [{"address": WALLET, "win_rate": 0.6, "trade_count": 50, "total_pnl": 1_000.0}]
    monkeypatch.setattr(module.db, "get_copyable_traders", lambda **_kwargs: ranked)
    monkeypatch.setattr(module.hl, "get_user_state", lambda address, **_kwargs: state.holds.get(address))
    monkeypatch.setattr(module.hl, "get_all_mids", lambda: state.prices)

    def minute(held=...):
        if held is not ...:
            state.holds[WALLET] = held
        state.trader.execute_copy_signals(state.trader.scan_top_traders(top_n=10))
        return copies()
    state.minute = minute
    return state


def copies():
    return sorted((t["coin"], t["side"]) for t in db.get_open_paper_trades())


def reasons():
    return [json.loads(t["metadata"])["close_reason"] for t in db.get_paper_trade_history(limit=10)]


def test_flip_closes_our_copy_and_follows_the_new_side(world):
    world.minute()
    assert world.minute(holds(BTC="long")) == [("BTC", "long")]
    assert world.minute(holds(BTC="short")) == [("BTC", "short")]
    assert reasons() == ["source_exit"]
    assert world.minute() == [("BTC", "short")]


def test_exit_while_the_bot_was_down_is_noticed_at_the_first_look(world):
    world.minute(holds(BTC="long", ETH="long"))
    world.trader = CopyTrader()                                    # Restart: it remembers no earlier look.
    assert world.minute(holds(ETH="long")) == [("ETH", "long")]


def test_flip_while_the_bot_was_down_is_noticed(world):
    world.minute(holds(BTC="long"))
    world.trader = CopyTrader()
    assert ("BTC", "long") not in world.minute(holds(BTC="short"))


def test_close_that_fails_is_tried_again(world):
    world.minute(holds(BTC="long"))
    price = world.prices.pop("BTC")
    assert world.minute(holds()) == [("BTC", "long")]              # No price, so it cannot close yet.
    world.prices["BTC"] = price
    assert world.minute() == []


def test_copy_stays_while_its_wallet_holds_or_cannot_be_looked_up(world):
    world.minute(holds(BTC="long"))
    for held in (holds(BTC="long"), None, holds(BTC="long", ETH="short"), None):
        assert ("BTC", "long") in world.minute(held)
    world.trader = CopyTrader()
    assert ("BTC", "long") in world.minute(None)


def test_copy_of_a_mixed_case_coin_closes_when_its_wallet_does(world):
    assert world.minute(holds(kPEPE="long")) == [("kPEPE", "long")]
    assert world.minute() == [("kPEPE", "long")]
    assert world.minute(holds()) == []


def test_coin_spelling_alone_is_not_an_exit(world):
    open_trade("KNEWCOIN", is_copy_trade=True, source_trader=WALLET)   # An old row in a coin we cannot repair.
    assert ("KNEWCOIN", "long") in world.minute(holds(kNEWCOIN="long"))


@pytest.mark.parametrize("stored", ["kPEPE", "KPEPE"])
def test_stop_works_for_mixed_case_coins_and_old_rows_are_repaired(world, monkeypatch, caplog, stored):
    from src.trading import paper_trader
    db.open_paper_trade(None, stored, "long", 100.0, 1.0, stop_loss=95.0, take_profit=110.0, metadata={"source": "copy_trade"})
    db.open_paper_trade(None, "KAS", "long", 100.0, 1.0, stop_loss=95.0, take_profit=110.0, metadata={})
    with caplog.at_level(logging.WARNING):
        db.init_db()
    assert copies() == [("KAS", "long"), ("kPEPE", "long")]
    assert ("no working stop" in caplog.text) == (stored == "KPEPE")

    monkeypatch.setattr(paper_trader.hl, "get_all_mids", lambda: {"kPEPE": 90.0, "KAS": 100.0})
    monkeypatch.setattr(paper_trader.hl, "get_asset_contexts", dict)
    paper_trader.PaperTrader().check_open_positions()
    assert copies() == [("KAS", "long")]


def test_opposite_or_repeated_positions_are_still_recognised_in_any_spelling(world):
    from src.trading.paper_risk import PaperEntryBlocked
    open_trade("kPEPE")
    with pytest.raises(PaperEntryBlocked, match="Opposing"):
        open_trade("KPEPE", side="short")


def open_trade(coin="BTC", side="long", **meta):
    return db.open_paper_trade(None, coin, side, 100.0, 1.0, metadata=meta)


def test_other_trades_are_left_alone(world):
    open_trade(is_copy_trade=True, source_trader=OTHER)
    open_trade(source="strategy", source_trader=WALLET)
    open_trade("ETH", source="arena")
    assert world.trader.scan_top_traders(top_n=10) == []
    assert len(world.minute(holds())) == 3


def test_each_exit_is_signalled_once(world):
    world.minute(holds(BTC="long", ETH="long"))
    world.holds[WALLET] = holds(ETH="short")
    signals = [(s["type"], s["coin"]) for s in world.trader.scan_top_traders(top_n=10)]
    assert sorted(signals) == [("copy_close", "BTC"), ("copy_close", "ETH"), ("copy_flip", "ETH")]


@pytest.mark.parametrize("book", [lambda: 1 / 0, lambda: [{"id": 1, "metadata": {"is_copy_trade": True, "source_trader": WALLET}}]])
def test_unreadable_book_does_not_hide_ordinary_exits(world, monkeypatch, caplog, book):
    world.minute(holds(BTC="long"))
    world.holds[WALLET] = holds()
    monkeypatch.setattr(module.db, "get_open_paper_trades", book)
    with caplog.at_level(logging.WARNING):
        assert [s["type"] for s in world.trader.scan_top_traders(top_n=10)] == ["copy_close"]
    assert "open copies" in caplog.text


# --- wallets followed by the monitor -----------------------------------------------------------------

@pytest.fixture
def followed(world, monkeypatch):
    """The monitor on a clock that tests move; ``look`` checks the wallet, ``act`` does what the fast cycle does."""
    clock = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(ws_position_monitor, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(clock_provider, "unix_ms", lambda: int(clock.now * 1000))
    monkeypatch.setattr(ws_position_monitor.hl, "get_user_state", lambda address, **_kwargs: world.holds.get(address))
    monitor = ws_position_monitor.PositionMonitor(world.trader._detect_position_changes)

    def look(held):
        clock.now += 60
        world.holds[WALLET] = held
        monitor._look_at_due_wallets()

    def act():
        world.trader.execute_copy_signals(monitor.drain_signals())
        return copies()

    def opened(**meta):
        """A copy opened at this moment."""
        trade = open_trade(is_copy_trade=True, source_trader=WALLET, **meta)
        at = clock_provider.datetime.fromtimestamp(clock.now).astimezone().isoformat()
        with db.get_connection() as conn:
            conn.execute("UPDATE paper_trades SET opened_at = ? WHERE id = ?", (at, trade))
    return SimpleNamespace(monitor=monitor, look=look, act=act, opened=opened, clock=clock)


@pytest.mark.parametrize("exits_only", [True, False])
@pytest.mark.parametrize("now_holds", [holds(), holds(BTC="short")])
def test_exit_while_the_bot_was_down_closes_a_followed_copy(followed, exits_only, now_holds):
    followed.opened()
    followed.monitor.follow([{"address": WALLET, "exits_only": exits_only}])
    followed.look(now_holds)
    assert followed.act() == []   # At the very first look.


def test_flip_of_a_wallet_followed_for_exits_closes_without_following(followed):
    followed.opened()
    followed.monitor.follow([{"address": WALLET, "exits_only": True}])
    followed.look(holds(BTC="long"))
    assert followed.act() == [("BTC", "long")]
    followed.look(holds(BTC="short"))
    assert followed.act() == []


def test_copy_opened_after_the_look_is_not_judged_by_it(followed):
    """A copy can be opened just after the monitor saw the wallet flat, for example by the scan."""
    followed.monitor.follow([{"address": WALLET, "known_positions": {}}])
    followed.look(holds())
    followed.clock.now += 30
    followed.opened()
    assert followed.act() == [("BTC", "long")]
    followed.look(holds(BTC="long"))
    assert followed.act() == [("BTC", "long")]
    followed.look(holds())
    assert followed.act() == []
